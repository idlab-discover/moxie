# Adapted from scikit-learn sklearn/feature_extraction/text.py.
# Copyright (c) scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause

from std.collections import Set
from std.io import FileHandle

from moxie.feature_extraction._big5 import big5_byte_pairs
from moxie.feature_extraction._euc_jp import JIS_X_0208, JIS_X_0212
from moxie.feature_extraction._gbk import GB18030_BMP_RANGES, chinese_byte_tables
from moxie.feature_extraction._iso8859 import iso8859_extensions
from moxie.feature_extraction._korean import (
    HANGUL_FINAL,
    HANGUL_INITIAL,
    HANGUL_MEDIAL,
    KOREAN_PAIRS,
    korean_codec_is_euc,
)
from moxie.feature_extraction._legacy_codecs import legacy_codepage_extensions
from moxie.feature_extraction._shift_jis import japanese_byte_tables
from moxie.feature_extraction._stop_words import ENGLISH_STOP_WORDS
from moxie.feature_extraction._unicode_data import (
    ACCENT_CHARACTERS,
    ACCENT_OFFSETS,
    CASED_RANGES,
    CASE_IGNORABLE_RANGES,
    DECIMAL_RANGES,
    IDENTIFIER_CONTINUE_RANGES,
    IDENTIFIER_START_RANGES,
    LOWERCASE_PAIRS,
    REGEX_CASE_MEMBERS,
    REGEX_CASE_OFFSETS,
    REGEX_WIDE_RANGE_CASES,
    WHITESPACE_RANGES,
    WORD_RANGES,
)
from moxie.feature_extraction._unicode_names import (
    DERIVED_NAME_RANGES,
    HANGUL_NAMES,
    UNICODE_NAMES,
)
from moxie.feature_extraction._windows_codepages import windows_codepage_extensions

comptime DEFAULT_TOKEN_PATTERN = "(?u)\\b\\w\\w+\\b"
comptime TextPreprocessor = def(String) thin raises -> String
comptime TextTokenizer = def(String) thin raises -> List[String]


def _read_codepoint[width: Int = 6](table: Span[UInt8, _], index: Int) -> Int:
    var value = 0
    for i in range(width * index, width * (index + 1)):
        var digit = Int(table[i])
        value = 16 * value + (digit - 48 if digit <= 57 else digit - 87)
    return value


def _find_pair(table: StaticString, cp: Int) -> Int:
    # Find the last pair whose first element is <= cp.
    var data = table.as_bytes()
    var left = 0
    var right = len(data) // 12
    while left < right:
        var mid = left + (right - left) // 2
        if _read_codepoint(data, 2 * mid) <= cp:
            left = mid + 1
        else:
            right = mid
    return left - 1


def _in_ranges(table: StaticString, cp: Int) -> Bool:
    var index = _find_pair(table, cp)
    return index >= 0 and cp <= _read_codepoint(table.as_bytes(), 2 * index + 1)


def _is_word(cp: Int) -> Bool:
    if cp < 128:
        return 48 <= cp <= 57 or 65 <= cp <= 90 or 97 <= cp <= 122 or cp == 95
    return _in_ranges(WORD_RANGES, cp)


def _is_whitespace(cp: Int) -> Bool:
    if cp < 128:
        return 9 <= cp <= 13 or 28 <= cp <= 32
    return _in_ranges(WHITESPACE_RANGES, cp)


def _utf8_width(cp: Int) -> Int:
    if cp < 0x80:
        return 1
    if cp < 0x800:
        return 2
    return 3 if cp < 0x10000 else 4


def _append_codepoint(mut bytes: List[UInt8], cp: Int):
    var width = _utf8_width(cp)
    if width == 1:
        bytes.append(UInt8(cp))
        return
    var prefix = 256 - (256 >> width)
    bytes.append(UInt8(prefix | (cp >> (6 * (width - 1)))))
    for shift in range(6 * (width - 2), -1, -6):
        bytes.append(UInt8(0x80 | ((cp >> shift) & 0x3F)))


def _append_hangul_jamo(mut output: List[UInt8], syllable: Int):
    # Unicode 16.0, section 3.12.2. There are 21 vowels and 28 tail slots.
    var tail = syllable % 28
    _append_codepoint(output, 0x1100 + syllable // (21 * 28))
    _append_codepoint(output, 0x1161 + (syllable // 28) % 21)
    if tail != 0:
        _append_codepoint(output, 0x11A7 + tail)


def _strip_accents[ascii_only: Bool](s: String) raises -> String:
    var output = List[UInt8](capacity=s.byte_length())
    var offsets = ACCENT_OFFSETS.as_bytes()
    var characters = ACCENT_CHARACTERS.as_bytes()
    for scalar in s.codepoints():
        var cp = Int(scalar)
        if cp < 128:
            output.append(UInt8(cp))
            continue
        if 0xAC00 <= cp <= 0xD7A3:
            comptime if not ascii_only:
                _append_hangul_jamo(output, cp - 0xAC00)
            continue
        var index = 2 * _find_pair(ACCENT_OFFSETS, cp)
        if index < 0 or _read_codepoint(offsets, index) != cp:
            comptime if not ascii_only:
                _append_codepoint(output, cp)
            continue
        var start = _read_codepoint(offsets, index + 1)
        var end = _read_codepoint(offsets, index + 3)
        # Canonical ordering only moves nonzero combining classes, which
        # neither output retains. The table already omits those characters.
        for i in range(start, end):
            var character = _read_codepoint(characters, i)
            comptime if ascii_only:
                if character < 128:
                    output.append(UInt8(character))
            else:
                _append_codepoint(output, character)
    return String(from_utf8=Span(output))


def strip_accents_ascii(s: String) raises -> String:
    """Return the ASCII characters of the Unicode 16.0 NFKD decomposition."""
    return _strip_accents[True](s)


def strip_accents_unicode(s: String) raises -> String:
    """Return the Unicode 16.0 NFKD decomposition without nonzero combining classes."""
    return _strip_accents[False](s)


def _lowercase(document: String) raises -> String:
    var output = List[UInt8](capacity=document.byte_length())
    var previous_cased = False
    var pending_sigma = -1
    for scalar in document.codepoints():
        var cp = Int(scalar)
        var ignorable = _in_ranges(CASE_IGNORABLE_RANGES, cp) if cp >= 128 else (
            cp == 39 or cp == 46 or cp == 58 or cp == 94 or cp == 96
        )
        if not ignorable:
            var cased = _in_ranges(CASED_RANGES, cp) if cp >= 128 else (
                65 <= cp <= 90 or 97 <= cp <= 122
            )
            if pending_sigma >= 0 and cased:
                # Restore ordinary sigma after seeing another cased character.
                output[pending_sigma] = 0x83
            pending_sigma = -1
            if cp == 0x03A3 and previous_cased:
                pending_sigma = len(output) + 1
                _append_codepoint(output, 0x03C2)
                previous_cased = cased
                continue
            previous_cased = cased
        if cp < 128:
            output.append(UInt8(cp + 32 if 65 <= cp <= 90 else cp))
        elif cp == 0x0130:
            _append_codepoint(output, 0x0069)
            _append_codepoint(output, 0x0307)
        else:
            var index = _find_pair(LOWERCASE_PAIRS, cp)
            var table = LOWERCASE_PAIRS.as_bytes()
            if index >= 0 and _read_codepoint(table, 2 * index) == cp:
                cp = _read_codepoint(table, 2 * index + 1)
            _append_codepoint(output, cp)
    return String(from_utf8=Span(output))


def _default_word_tokens(document: String) -> List[String]:
    var tokens = List[String]()
    var start = 0
    var offset = 0
    var length = 0
    for scalar in document.codepoints():
        var cp = Int(scalar)
        if _is_word(cp):
            if length == 0:
                start = offset
            length += 1
        else:
            if length >= 2:
                tokens.append(String(document[byte=start:offset]))
            length = 0
        offset += _utf8_width(cp)
    if length >= 2:
        tokens.append(String(document[byte=start:offset]))
    return tokens^


def _character_offsets(document: String) -> List[Int]:
    var offsets: List[Int] = [0]
    var offset = 0
    for cp in document.codepoints():
        offset += _utf8_width(Int(cp))
        offsets.append(offset)
    return offsets^


struct _BracketClass(Copyable, Movable):
    var _low: UInt64
    var _high: UInt64
    var _negated: Bool
    var _non_ascii: List[Tuple[Int, Int]]
    var categories: Set[Int]

    def __init__(out self, negated: Bool):
        self._low = 0
        self._high = 0
        self._negated = negated
        self._non_ascii = []
        self.categories = Set[Int]()

    def add_range(mut self, lower: Int, upper: Int):
        for cp in range(lower, min(upper, 127) + 1):
            var bit = UInt64(1) << UInt64(cp % 64)
            if cp < 64:
                self._low |= bit
            else:
                self._high |= bit
        if upper >= 128:
            self._non_ascii.append((max(128, lower), upper))

    def add_pattern_range(mut self, lower: Int, upper: Int, flags: UInt8):
        self.add_range(lower, upper)
        if (flags & _PATTERN_IGNORE_CASE) == 0:
            return
        if (flags & _PATTERN_ASCII) != 0:
            comptime bases = (ord("A"), ord("a"))
            comptime for i in range(2):
                comptime base = bases[i]
                var start = max(lower, base)
                var stop = min(upper, base + 25)
                if start <= stop:
                    self.add_range(start ^ 32, stop ^ 32)
            return
        # Add case equivalents when parsing, so matching can use the same
        # character membership test and keep the original document slices.
        var offsets = REGEX_CASE_OFFSETS.as_bytes()
        var members = REGEX_CASE_MEMBERS.as_bytes()
        var index = _find_pair(REGEX_CASE_OFFSETS, lower - 1) + 1
        while index < len(offsets) // 12:
            if _read_codepoint(offsets, 2 * index) > upper:
                break
            var group = _read_codepoint(offsets, 2 * index + 1)
            var size = _read_codepoint(members, group)
            for i in range(group + 1, group + 1 + size):
                var cp = _read_codepoint(members, i)
                if not self._has_literal(cp):
                    self.add_range(cp, cp)
            index += 1
        if upper > 0xFFFF:
            # CPython's wide-range opcode also checks the simple uppercase
            # of the lowercased input, including the first of an expansion.
            var wide_cases = REGEX_WIDE_RANGE_CASES.as_bytes()
            var entry = _find_pair(REGEX_WIDE_RANGE_CASES, lower - 1) + 1
            while entry < len(wide_cases) // 12:
                if _read_codepoint(wide_cases, 2 * entry) > upper:
                    break
                var cp = _read_codepoint(wide_cases, 2 * entry + 1)
                if not self._has_literal(cp):
                    self.add_range(cp, cp)
                entry += 1

    def _has_literal(self, cp: Int) -> Bool:
        if cp < 128:
            var bits = self._low if cp < 64 else self._high
            return ((bits >> UInt64(cp % 64)) & 1) != 0
        for bounds in self._non_ascii:
            if bounds[0] <= cp <= bounds[1]:
                return True
        return False

    def contains(self, cp: Int, ascii_only: Bool) -> Bool:
        if self._has_literal(cp):
            return not self._negated
        for category in self.categories:
            if _category_contains(category, cp, ascii_only):
                return not self._negated
        return self._negated


def _category_contains(category: Int, cp: Int, ascii_only: Bool) -> Bool:
    var present = False
    if not ascii_only or cp < 128:
        if category in (ord("d"), ord("D")):
            present = 48 <= cp <= 57 if cp < 128 else _in_ranges(DECIMAL_RANGES, cp)
        elif category in (ord("s"), ord("S")):
            present = (9 <= cp <= 13 or cp == 32) if ascii_only else _is_whitespace(cp)
        else:
            present = _is_word(cp)
    return present != (category < ord("a"))


def _char_ngrams(
    document: String, min_n: Int, max_n: Int, padded_word: Bool, mut output: List[String]
):
    var offsets = _character_offsets(document)
    var length = len(offsets) - 1
    var first = min(min_n, length) if padded_word else min_n
    for n in range(first, min(max_n, length) + 1):
        for i in range(length - n + 1):
            output.append(String(document[byte=offsets[i]:offsets[i + n]]))


def _normalize_whitespace(document: String) -> String:
    var output = String()
    var offset = 0
    var start = 0
    var last_nonspace = 0
    var spaces = 0
    for scalar in document.codepoints():
        var cp = Int(scalar)
        if _is_whitespace(cp):
            if spaces == 0:
                last_nonspace = offset
            spaces += 1
        else:
            if spaces >= 2:
                output += document[byte=start:last_nonspace]
                output += " "
                start = offset
            spaces = 0
        offset += _utf8_width(cp)
    if spaces >= 2:
        output += document[byte=start:last_nonspace]
        output += " "
    else:
        output += document[byte=start:offset]
    return output^


def _word_char_ngrams(document: String, min_n: Int, max_n: Int) -> List[String]:
    var output = List[String]()
    var offset = 0
    var start = 0
    for scalar in document.codepoints():
        var cp = Int(scalar)
        var end = offset + _utf8_width(cp)
        if _is_whitespace(cp):
            if start < offset:
                var padded = String(" ", document[byte=start:offset], " ")
                _char_ngrams(padded, min_n, max_n, True, output)
            start = end
        offset = end
    if start < offset:
        var padded = String(" ", document[byte=start:offset], " ")
        _char_ngrams(padded, min_n, max_n, True, output)
    return output^


def strip_tags(s: String) -> String:
    """Replace each match of <([^>]+)> with one ASCII space."""
    var output = String()
    var bytes = s.as_bytes()
    var start = 0
    var opening = -1
    for i in range(len(bytes)):
        if bytes[i] == 60 and opening == -1:
            opening = i
        elif bytes[i] == 62 and opening >= 0:
            if i > opening + 1:
                output += s[byte=start:opening]
                output += " "
                start = i + 1
            opening = -1
    output += s[byte=start:len(bytes)]
    return output^


struct DocumentPreprocessor(Copyable, Movable):
    var lowercase: Bool
    var callback: Optional[TextPreprocessor]
    var _accent_function: Optional[TextPreprocessor]

    def __init__(
        out self, lowercase: Bool, callback: Optional[TextPreprocessor],
        accent_function: Optional[TextPreprocessor] = None,
    ):
        self.lowercase = lowercase
        self.callback = callback
        self._accent_function = accent_function

    def __call__(self, var document: String) raises -> String:
        if self.callback:
            return self.callback.value()(document^)
        if self.lowercase:
            document = _lowercase(document)
        if self._accent_function:
            return self._accent_function.value()(document^)
        return document^


def _repetition_bound(digits: Span[UInt8, _]) raises -> Int:
    # CPython reserves 2**32 - 1 for an unbounded repetition.
    comptime max_repeat = 4294967294
    var count = 0
    for byte in digits:
        var digit = Int(byte) - 48
        if count > (max_repeat - digit) // 10:
            raise Error("ValueError: token_pattern repetition is too large")
        count = 10 * count + digit
    return count


def _category_escape(bytes: Span[UInt8, _], i: Int) -> Optional[Int]:
    if i + 1 < len(bytes) and Int(bytes[i]) == ord("\\"):
        var escape = Int(bytes[i + 1])
        if escape in (ord("d"), ord("D"), ord("s"), ord("S"), ord("w"), ord("W")):
            return escape
    return None


def _parse_bracket_class(body: String, mut i: Int, flags: UInt8) raises -> _BracketClass:
    var bytes = body.as_bytes()
    i += 1
    var negated = i < len(bytes) and Int(bytes[i]) == ord("^")
    var characters = _BracketClass(negated)
    i += Int(negated)
    var first = i
    while i < len(bytes):
        if i > first and Int(bytes[i]) == ord("]"):
            i += 1
            return characters^
        var category = _category_escape(bytes, i)
        var lower = 0
        if category:
            i += 2
        else:
            lower = _literal_character(body, i, in_class=True)
        var upper = lower
        if i + 1 < len(bytes) and Int(bytes[i]) == ord("-") and Int(bytes[i + 1]) != ord("]"):
            i += 1
            if category or _category_escape(bytes, i):
                raise Error("ValueError: token_pattern character range requires literal endpoints")
            upper = _literal_character(body, i, in_class=True)
            if upper < lower:
                raise Error("ValueError: token_pattern character range is reversed")
        if category:
            characters.categories.add(category.value())
        else:
            characters.add_pattern_range(lower, upper, flags)
    raise Error("ValueError: token_pattern character class is unterminated")


comptime _PATTERN_ASCII = UInt8(1)
comptime _PATTERN_UNICODE = UInt8(2)
comptime _PATTERN_DOTALL = UInt8(4)
comptime _PATTERN_MULTILINE = UInt8(8)
comptime _PATTERN_VERBOSE = UInt8(16)
comptime _PATTERN_IGNORE_CASE = UInt8(32)
comptime _PATTERN_CHARACTER_MODES = _PATTERN_ASCII | _PATTERN_UNICODE


struct _TokenStep(Copyable, Movable):
    comptime REPEAT = 0
    comptime BOUNDARY = 1
    comptime CAPTURE_START = 2
    comptime CAPTURE_END = 3
    comptime ALTERNATIVES = 4
    comptime NON_BOUNDARY = 5
    comptime DOCUMENT_START = 6
    comptime DOCUMENT_END = 7
    comptime END_OR_FINAL_NEWLINE = 8
    comptime LINE_START = 9
    comptime LINE_END = 10
    comptime GROUP_REPEAT = 11
    comptime POSITIVE_LOOKAROUND = 12
    comptime NEGATIVE_LOOKAROUND = 13
    comptime ATOMIC_GROUP = 14
    comptime POSSESSIVE_GROUP = 15
    comptime BACKREFERENCE = 16
    comptime CAPTURE_CONDITIONAL = 17

    var kind: Int
    var characters: _BracketClass
    var minimum: Int
    var maximum: Int
    var lazy: Bool
    var possessive: Bool
    var group_consumes: Bool
    var group_width: Int
    var ascii_only: Bool
    var branch_offsets: List[Int]
    var lookbehind_width: Int
    var ignore_case: Bool

    def __init__(
        out self, kind: Int, var characters: _BracketClass,
        minimum: Int = 1, maximum: Int = 1, lazy: Bool = False,
        var branch_offsets: List[Int] = [], *, ascii_only: Bool = False,
        lookbehind_width: Int = 0, possessive: Bool = False,
        group_consumes: Bool = False, group_width: Int = -1, ignore_case: Bool = False,
    ):
        self.kind = kind
        self.characters = characters^
        self.minimum = minimum
        self.maximum = maximum
        self.lazy = lazy
        self.possessive = possessive
        self.group_consumes = group_consumes
        self.group_width = group_width
        self.ascii_only = ascii_only
        self.branch_offsets = branch_offsets^
        self.lookbehind_width = lookbehind_width
        self.ignore_case = ignore_case


def _pattern_byte(bytes: Span[UInt8, _], i: Int) -> Int:
    return Int(bytes[i]) if i < len(bytes) else -1


def _take_braced_quantifier(
    bytes: Span[UInt8, _], mut i: Int,
) raises -> Optional[Tuple[Int, Int]]:
    var lower_start = i + 1
    var lower_end = lower_start
    while ord("0") <= _pattern_byte(bytes, lower_end) <= ord("9"):
        lower_end += 1
    var comma = _pattern_byte(bytes, lower_end) == ord(",")
    var stop = lower_end
    if comma:
        stop += 1
        while ord("0") <= _pattern_byte(bytes, stop) <= ord("9"):
            stop += 1
    # Leave a literal brace for the atom parser. Interpret the bounds only
    # after recognizing the entire quantifier, even if the digits overflow.
    if _pattern_byte(bytes, stop) != ord("}") or (not comma and stop == lower_start):
        return None
    var lower = _repetition_bound(bytes[lower_start:lower_end])
    var upper = lower
    if comma:
        upper = Int.MAX if stop == lower_end + 1 else _repetition_bound(bytes[lower_end + 1:stop])
        if upper < lower:
            raise Error("ValueError: token_pattern repetition bounds are reversed")
    i = stop + 1
    return (lower, upper)


def _take_position_assertion(
    bytes: Span[UInt8, _], mut i: Int, multiline: Bool,
) -> Optional[Int]:
    var byte = Int(bytes[i])
    if byte == ord("^"):
        i += 1
        return _TokenStep.LINE_START if multiline else _TokenStep.DOCUMENT_START
    if byte == ord("$"):
        i += 1
        return _TokenStep.LINE_END if multiline else _TokenStep.END_OR_FINAL_NEWLINE
    if byte != ord("\\"):
        return None
    var escape = _pattern_byte(bytes, i + 1)
    if escape not in (ord("b"), ord("B"), ord("A"), ord("Z"), ord("z")):
        return None
    i += 2
    if escape == ord("b"):
        return _TokenStep.BOUNDARY
    if escape == ord("B"):
        return _TokenStep.NON_BOUNDARY
    if escape == ord("A"):
        return _TokenStep.DOCUMENT_START
    return _TokenStep.DOCUMENT_END


def _hex_digit(byte: Int) -> Int:
    if ord("0") <= byte <= ord("9"):
        return byte - ord("0")
    if ord("a") <= byte <= ord("f"):
        return byte - ord("a") + 10
    if ord("A") <= byte <= ord("F"):
        return byte - ord("A") + 10
    return -1


def _hex_escape(bytes: Span[UInt8, _], mut i: Int, width: Int) raises -> Int:
    var cp = 0
    for _ in range(width):
        var digit = _hex_digit(_pattern_byte(bytes, i))
        if digit < 0:
            raise Error("ValueError: incomplete hexadecimal escape in token_pattern")
        cp = 16 * cp + digit
        i += 1
    if cp > 0x10FFFF:
        raise Error("ValueError: Unicode escape out of range in token_pattern")
    return cp


def _name_record_separator(byte: Int) -> Bool:
    return byte == ord("|") or byte == ord("\n")


def _find_unicode_name(name: StringSpan, table: StaticString) -> Int:
    var key = name.as_bytes()
    var data = table.as_bytes()
    var left = 0
    var right = len(data)
    while left < right:
        var start = left + (right - left) // 2
        # Step over a separator at the midpoint by searching backward to the
        # record it terminates. Both bounds are already record boundaries.
        while start > left and not _name_record_separator(Int(data[start - 1])):
            start -= 1
        var end = start
        while end < right and not _name_record_separator(Int(data[end])):
            end += 1
        var name_end = end - 6
        var width = name_end - start
        var comparison = len(key) - width
        for j in range(min(len(key), width)):
            if key[j] != data[start + j]:
                comparison = Int(key[j]) - Int(data[start + j])
                break
        if comparison == 0:
            return _read_codepoint(data[name_end:end], 0)
        if comparison < 0:
            right = start
        else:
            left = end + 1
    return -1


def _derived_name_codepoint(suffix: StringSpan, ranges: StaticString) -> Int:
    var bytes = suffix.as_bytes()
    if not 4 <= len(bytes) <= 6 or Int(bytes[0]) == ord("0"):
        return -1
    var cp = 0
    for byte in bytes:
        var digit = _hex_digit(Int(byte))
        if digit < 0:
            return -1
        cp = 16 * cp + digit
    return cp if _in_ranges(ranges, cp) else -1


def _unicode_name_codepoint(raw_name: StringSpan) raises -> Int:
    # Unicode names use ASCII. Fold only its lowercase letters, preserving
    # spaces and hyphens as part of the name.
    if raw_name.byte_length() > 256:
        return -1
    var bytes = List[UInt8](capacity=raw_name.byte_length())
    for byte in raw_name.as_bytes():
        if byte >= 128:
            return -1
        if ord("a") <= Int(byte) <= ord("z"):
            bytes.append(byte - 32)
        else:
            bytes.append(byte)
    var name = String(from_utf8=Span(bytes))
    comptime hangul_prefix = "HANGUL SYLLABLE "
    if name.startswith(hangul_prefix):
        return _find_unicode_name(name[byte=hangul_prefix.byte_length():name.byte_length()], HANGUL_NAMES)
    comptime for index in range(len(DERIVED_NAME_RANGES)):
        comptime prefix, ranges = DERIVED_NAME_RANGES[index]
        if name.startswith(prefix):
            var cp = _derived_name_codepoint(name[byte=prefix.byte_length():name.byte_length()], ranges)
            if cp >= 0:
                return cp
    return _find_unicode_name(name[byte=0:name.byte_length()], UNICODE_NAMES)


def _named_escape(pattern: String, mut i: Int) raises -> Int:
    var bytes = pattern.as_bytes()
    if _pattern_byte(bytes, i) != ord("{"):
        raise Error("ValueError: missing { after Unicode name escape in token_pattern")
    i += 1
    var start = i
    while i < len(bytes) and Int(bytes[i]) != ord("}"):
        i += 1
    if i == len(bytes):
        raise Error("ValueError: unterminated Unicode name escape in token_pattern")
    if i == start:
        raise Error("ValueError: empty Unicode name escape in token_pattern")
    var name = pattern[byte=start:i]
    var cp = _unicode_name_codepoint(name)
    if cp < 0:
        raise Error(String("ValueError: undefined character name in token_pattern: ", name))
    i += 1
    return cp


def _is_octal_digit(byte: Int) -> Bool:
    return ord("0") <= byte <= ord("7")


def _escaped_literal(pattern: String, mut i: Int, in_class: Bool) raises -> Int:
    var bytes = pattern.as_bytes()
    var quoted = _pattern_byte(bytes, i + 1)
    i += 2
    if quoted == ord("a"):
        return 7
    if quoted == ord("b") and in_class:
        return 8
    if quoted == ord("f"):
        return 12
    if quoted == ord("n"):
        return ord("\n")
    if quoted == ord("r"):
        return ord("\r")
    if quoted == ord("t"):
        return ord("\t")
    if quoted == ord("v"):
        return 11
    if quoted == ord("x"):
        return _hex_escape(bytes, i, 2)
    if quoted == ord("u"):
        return _hex_escape(bytes, i, 4)
    if quoted == ord("U"):
        return _hex_escape(bytes, i, 8)
    if quoted == ord("N"):
        return _named_escape(pattern, i)

    if _is_octal_digit(quoted) and (
        in_class or quoted == ord("0") or
        (_is_octal_digit(_pattern_byte(bytes, i)) and _is_octal_digit(_pattern_byte(bytes, i + 1)))
    ):
        var cp = quoted - ord("0")
        for _ in range(2):
            var byte = _pattern_byte(bytes, i)
            if not _is_octal_digit(byte):
                break
            cp = 8 * cp + byte - ord("0")
            i += 1
        if cp > 0xFF:
            raise Error("ValueError: octal escape out of range in token_pattern")
        return cp

    if quoted >= 0 and not (
        ord("A") <= quoted <= ord("Z") or
        ord("a") <= quoted <= ord("z") or
        ord("0") <= quoted <= ord("9")
    ):
        for scalar in pattern[byte=i - 1:pattern.byte_length()].codepoints():
            var cp = Int(scalar)
            i += _utf8_width(cp) - 1
            return cp
    raise Error("NotImplementedError: unsupported word token_pattern escape")


def _literal_character(pattern: String, mut i: Int, *, in_class: Bool = False) raises -> Int:
    var byte = _pattern_byte(pattern.as_bytes(), i)
    if byte == ord("\\"):
        return _escaped_literal(pattern, i, in_class)
    if byte >= 0 and (in_class or byte not in (
        ord("."), ord("^"), ord("$"), ord("*"), ord("+"), ord("?"),
        ord("["), ord("("), ord(")"), ord("|"),
    )):
        for scalar in pattern[byte=i:pattern.byte_length()].codepoints():
            var cp = Int(scalar)
            i += _utf8_width(cp)
            return cp
    raise Error("NotImplementedError: unsupported word token_pattern")


def _skip_pattern_trivia(bytes: Span[UInt8, _], mut i: Int, verbose: Bool) raises:
    while i < len(bytes):
        var byte = Int(bytes[i])
        var terminator: Int
        if verbose and (byte == ord(" ") or 9 <= byte <= 13):
            i += 1
            continue
        if verbose and byte == ord("#"):
            i += 1
            terminator = ord("\n")
        elif byte == ord("(") and _pattern_byte(bytes, i + 1) == ord("?") and _pattern_byte(bytes, i + 2) == ord("#"):
            i += 3
            terminator = ord(")")
        else:
            break

        # A backslash and the following character are one regex token.
        while i < len(bytes) and Int(bytes[i]) != terminator:
            if Int(bytes[i]) == ord("\\"):
                i += 1
                if i == len(bytes):
                    raise Error("ValueError: incomplete escape in token_pattern comment")
            i += 1
        if i < len(bytes):
            i += 1
        elif terminator == ord(")"):
            raise Error("ValueError: unterminated comment in token_pattern")


def _take_quantifier(
    bytes: Span[UInt8, _], mut i: Int, verbose: Bool,
) raises -> Tuple[Int, Int, Bool, Bool]:
    _skip_pattern_trivia(bytes, i, verbose)
    var byte = _pattern_byte(bytes, i)
    var minimum = 1
    var maximum = Int.MAX
    if byte == ord("{"):
        minimum, maximum = _take_braced_quantifier(bytes, i).or_else((1, 1))
    elif byte == ord("+"):
        i += 1
    elif byte == ord("*") or byte == ord("?"):
        i += 1
        minimum = 0
        if byte == ord("?"):
            maximum = 1
    else:
        return (1, 1, False, False)
    var modifier = _pattern_byte(bytes, i)
    var lazy = modifier == ord("?")
    var possessive = modifier == ord("+")
    i += Int(lazy or possessive)
    return (minimum, maximum, lazy, possessive)


def _pattern_flag(byte: Int) -> UInt8:
    if byte == ord("a"):
        return _PATTERN_ASCII
    if byte == ord("u"):
        return _PATTERN_UNICODE
    if byte == ord("s"):
        return _PATTERN_DOTALL
    if byte == ord("m"):
        return _PATTERN_MULTILINE
    if byte == ord("x"):
        return _PATTERN_VERBOSE
    if byte == ord("i"):
        return _PATTERN_IGNORE_CASE
    return 0


def _take_pattern_flags(bytes: Span[UInt8, _], mut i: Int) -> UInt8:
    var flags = UInt8(0)
    while True:
        var flag = _pattern_flag(_pattern_byte(bytes, i))
        if flag == 0:
            return flags
        flags |= flag
        i += 1


def _take_scoped_flags(bytes: Span[UInt8, _], mut i: Int, inherited: UInt8) raises -> UInt8:
    # The caller has consumed '(' and is positioned at '?'.
    i += 1
    var enabled = _take_pattern_flags(bytes, i)
    var disabled = UInt8(0)
    if _pattern_byte(bytes, i) == ord("-"):
        i += 1
        disabled = _take_pattern_flags(bytes, i)
        if disabled == 0 or (disabled & _PATTERN_CHARACTER_MODES) != 0:
            raise Error("ValueError: invalid flags to disable in token_pattern")
    if _pattern_byte(bytes, i) != ord(":"):
        raise Error("NotImplementedError: unsupported word token_pattern group")
    if (enabled & _PATTERN_CHARACTER_MODES) == _PATTERN_CHARACTER_MODES:
        raise Error("ValueError: token_pattern flags 'a' and 'u' are incompatible")
    if (enabled & disabled) != 0:
        raise Error("ValueError: token_pattern flags cannot be enabled and disabled together")
    i += 1
    var flags = inherited & ~disabled
    if (enabled & _PATTERN_CHARACTER_MODES) != 0:
        flags &= ~_PATTERN_CHARACTER_MODES
    return flags | enabled


# Widths count code points. A negative width denotes variable length.
# Cap fixed widths one above CPython's assertion operand limit so even
# deeply nested repetitions cannot overflow during parsing.
comptime _LOOKBEHIND_MAX_WIDTH = 4294967295


def _extend_pattern_width(width: Int, atom_width: Int, minimum: Int, maximum: Int) -> Int:
    if maximum == 0 or atom_width == 0:
        return width
    if width < 0 or atom_width < 0 or minimum != maximum:
        return -1
    if minimum > (_LOOKBEHIND_MAX_WIDTH - width) // atom_width:
        return _LOOKBEHIND_MAX_WIDTH + 1
    return width + minimum * atom_width


def _take_capture_name(
    pattern: String, mut i: Int, terminator: Int,
) raises -> String:
    var bytes = pattern.as_bytes()
    var start = i
    while i < len(bytes) and Int(bytes[i]) != terminator:
        i += 1
    if i == len(bytes):
        raise Error("ValueError: unterminated group name in token_pattern")
    if i == start:
        raise Error("ValueError: missing group name in token_pattern")
    var allowed = IDENTIFIER_START_RANGES
    for scalar in pattern[byte=start:i].codepoints():
        if not _in_ranges(allowed, Int(scalar)):
            raise Error("ValueError: bad character in group name in token_pattern")
        allowed = IDENTIFIER_CONTINUE_RANGES
    var name = String(pattern[byte=start:i])
    i += 1
    return name^


struct _TokenCapture(Movable):
    var name: String
    var width: Int
    var declared: Bool
    var open: Bool
    var referenced: Bool

    def __init__(out self):
        self.name = String()
        self.width = -1
        self.declared = False
        self.open = False
        self.referenced = False


def _take_backreference(
    pattern: String, bytes: Span[UInt8, _], mut i: Int, capture: _TokenCapture, allowed: Bool,
) raises -> Bool:
    if _pattern_byte(bytes, i) == ord("\\"):
        var digit = _pattern_byte(bytes, i + 1)
        if not (ord("1") <= digit <= ord("9")):
            return False
        var next_digit = _pattern_byte(bytes, i + 2)
        if ord("0") <= next_digit <= ord("9"):
            if (
                _is_octal_digit(digit) and _is_octal_digit(next_digit)
                and _is_octal_digit(_pattern_byte(bytes, i + 3))
            ):
                return False
            raise Error("ValueError: invalid group reference in token_pattern")
        if digit != ord("1") or not capture.declared:
            raise Error("ValueError: invalid group reference in token_pattern")
        i += 2
    elif (
        _pattern_byte(bytes, i) == ord("(") and _pattern_byte(bytes, i + 1) == ord("?")
        and _pattern_byte(bytes, i + 2) == ord("P") and _pattern_byte(bytes, i + 3) == ord("=")
    ):
        i += 4
        var name = _take_capture_name(pattern, i, ord(")"))
        if name != capture.name:
            raise Error("ValueError: unknown group name in token_pattern")
    else:
        return False
    if capture.open:
        raise Error("ValueError: cannot refer to an open group in token_pattern")
    if not allowed:
        raise Error("ValueError: cannot refer to a group defined in the same lookbehind in token_pattern")
    return True


def _take_conditional_reference(
    pattern: String, mut i: Int, capture: _TokenCapture,
    in_lookbehind: Bool, reference_allowed: Bool,
) raises:
    var bytes = pattern.as_bytes()
    var start = i
    while _pattern_byte(bytes, i) == ord("0"):
        i += 1
    var digit = _pattern_byte(bytes, i)
    if i != start or ord("1") <= digit <= ord("9"):
        if digit != ord("1") or _pattern_byte(bytes, i + 1) != ord(")"):
            raise Error("ValueError: invalid group reference in token_pattern conditional")
        i += 2
    else:
        var name = _take_capture_name(pattern, i, ord(")"))
        if name != capture.name:
            raise Error("ValueError: unknown group name in token_pattern")
    if in_lookbehind:
        if capture.open or not capture.declared:
            raise Error("ValueError: cannot refer to an open group in token_pattern lookbehind")
        if not reference_allowed:
            raise Error("ValueError: cannot refer to a group defined in the same lookbehind in token_pattern")


def _parse_token_group(
    pattern: String, mut i: Int, mut steps: List[_TokenStep], mut capture_state: _TokenCapture,
    flags: UInt8, *, require_close: Bool, reference_allowed: Bool = True,
    in_lookbehind: Bool = False, conditional: Bool = False,
) raises -> Tuple[Bool, Int]:
    var bytes = pattern.as_bytes()
    var verbose = (flags & _PATTERN_VERBOSE) != 0
    var ascii_only = (flags & _PATTERN_ASCII) != 0
    var branch_offsets: List[Int] = [len(steps)]
    var branch_consumes = False
    var all_branches_consume = True
    var branch_width = 0
    var first_branch_width = 0
    var equal_widths = True
    while True:
        _skip_pattern_trivia(bytes, i, verbose)
        if i >= len(bytes):
            break
        var byte = Int(bytes[i])
        var empty = _BracketClass(False)
        if byte in (ord("\\"), ord("(")) and _take_backreference(
            pattern, bytes, i, capture_state, reference_allowed,
        ):
            capture_state.referenced = True
            var minimum, maximum, lazy, possessive = _take_quantifier(bytes, i, verbose)
            branch_consumes |= minimum > 0 and capture_state.width > 0
            branch_width = _extend_pattern_width(
                branch_width, capture_state.width, minimum, maximum,
            )
            steps.append(_TokenStep(
                _TokenStep.BACKREFERENCE, empty^, minimum, maximum, lazy,
                ascii_only=ascii_only, possessive=possessive,
                ignore_case=(flags & _PATTERN_IGNORE_CASE) != 0,
            ))
            continue
        if byte == ord("("):
            var group_start = len(steps)
            i += 1
            var capture = _pattern_byte(bytes, i) != ord("?")
            if not capture and _pattern_byte(bytes, i + 1) == ord("P"):
                var extension = _pattern_byte(bytes, i + 2)
                if extension == ord("<"):
                    i += 3
                    capture_state.name = _take_capture_name(pattern, i, ord(">"))
                    capture = True
            var group_flags = flags
            var lookaround = -1
            var lookbehind = False
            var atomic = False
            var capture_conditional = False
            if capture:
                if capture_state.declared:
                    raise Error("ValueError: More than 1 capturing group in token pattern")
                capture_state.declared = True
                capture_state.open = True
                steps.append(_TokenStep(_TokenStep.CAPTURE_START, empty^))
            else:
                var prefix = _pattern_byte(bytes, i + 1)
                if prefix == ord("<"):
                    lookbehind = True
                    prefix = _pattern_byte(bytes, i + 2)
                    if prefix not in (ord("="), ord("!")):
                        raise Error("ValueError: invalid lookbehind in token_pattern")
                if prefix == ord("=") or prefix == ord("!"):
                    lookaround = (
                        _TokenStep.POSITIVE_LOOKAROUND if prefix == ord("=")
                        else _TokenStep.NEGATIVE_LOOKAROUND
                    )
                    i += 3 if lookbehind else 2
                elif prefix == ord(">"):
                    atomic = True
                    i += 2
                elif prefix == ord("("):
                    i += 2
                    _take_conditional_reference(
                        pattern, i, capture_state, in_lookbehind, reference_allowed,
                    )
                    capture_state.referenced = True
                    capture_conditional = True
                else:
                    group_flags = _take_scoped_flags(bytes, i, flags)
            var parsed = _parse_token_group(
                pattern, i, steps, capture_state, group_flags, require_close=True,
                reference_allowed=reference_allowed and (not lookbehind or capture_state.declared),
                in_lookbehind=in_lookbehind or lookbehind,
                conditional=capture_conditional,
            )
            var group_consumes, group_width = parsed
            if capture:
                capture_state.open = False
                capture_state.width = group_width
                steps.append(_TokenStep(_TokenStep.CAPTURE_END, _BracketClass(False)))
            if lookaround >= 0:
                if lookbehind and group_width < 0:
                    raise Error("ValueError: token_pattern lookbehind requires fixed width")
                if lookbehind and group_width > _LOOKBEHIND_MAX_WIDTH:
                    raise Error("ValueError: token_pattern lookbehind width is too large")
                steps.append(_TokenStep(
                    lookaround, _BracketClass(False), branch_offsets=[group_start],
                    lookbehind_width=group_width if lookbehind else 0,
                ))
                group_consumes = False
                group_width = 0
            elif atomic:
                steps.append(_TokenStep(
                    _TokenStep.ATOMIC_GROUP, _BracketClass(False), branch_offsets=[group_start],
                ))
            var bounds = _take_quantifier(bytes, i, verbose)
            var minimum, maximum, lazy, possessive = bounds
            branch_consumes |= minimum > 0 and group_consumes
            branch_width = _extend_pattern_width(branch_width, group_width, minimum, maximum)
            if possessive and maximum > 0:
                steps.append(_TokenStep(
                    _TokenStep.POSSESSIVE_GROUP, _BracketClass(False),
                    minimum, maximum, branch_offsets=[group_start],
                ))
            elif maximum > 1:
                steps.append(_TokenStep(
                    _TokenStep.GROUP_REPEAT, _BracketClass(False),
                    minimum, maximum, lazy, branch_offsets=[group_start],
                    group_consumes=group_consumes, group_width=group_width,
                ))
            elif bounds[1] == 0:
                while len(steps) > group_start:
                    _ = steps.pop()
            elif bounds[0] == 0:
                # Optional groups are ordered alternatives with an empty branch.
                var group_end = len(steps)
                var split = group_start if bounds[2] else group_end
                steps.append(_TokenStep(
                    _TokenStep.ALTERNATIVES, _BracketClass(False),
                    branch_offsets=[group_start, split, group_end],
                ))
        elif byte == ord(")"):
            if not require_close:
                raise Error("ValueError: unmatched closing parenthesis in token_pattern")
            break
        elif byte == ord("|"):
            if conditional and len(branch_offsets) == 2:
                raise Error("ValueError: token_pattern conditional has more than two branches")
            if len(branch_offsets) == 1:
                first_branch_width = branch_width
            equal_widths &= first_branch_width == branch_width
            branch_width = 0
            branch_offsets.append(len(steps))
            all_branches_consume &= branch_consumes
            branch_consumes = False
            i += 1
        else:
            var assertion = _take_position_assertion(
                bytes, i, (flags & _PATTERN_MULTILINE) != 0,
            ).or_else(-1)
            if assertion >= 0:
                steps.append(_TokenStep(assertion, empty^, ascii_only=ascii_only))
                continue
            var characters: _BracketClass
            var category = _category_escape(bytes, i)
            if byte == ord("["):
                characters = _parse_bracket_class(pattern, i, flags)
            elif byte == ord("."):
                characters = _BracketClass(True)
                if (flags & _PATTERN_DOTALL) == 0:
                    characters.add_range(ord("\n"), ord("\n"))
                i += 1
            elif category:
                empty.categories.add(category.value())
                characters = empty^
                i += 2
            else:
                if byte == ord("{") and _take_braced_quantifier(bytes, i):
                    raise Error("ValueError: nothing to repeat or multiple repeat in token_pattern")
                var literal = _literal_character(pattern, i)
                empty.add_pattern_range(literal, literal, flags)
                characters = empty^
            var bounds = _take_quantifier(bytes, i, verbose)
            branch_consumes |= bounds[0] > 0
            branch_width = _extend_pattern_width(branch_width, 1, bounds[0], bounds[1])
            steps.append(_TokenStep(
                _TokenStep.REPEAT, characters^, bounds[0], bounds[1], bounds[2],
                ascii_only=ascii_only, possessive=bounds[3],
            ))
    if require_close:
        if i == len(bytes):
            raise Error("ValueError: unterminated group in token_pattern")
        i += 1
    if conditional and len(branch_offsets) == 1:
        # An omitted no-branch matches the empty string.
        branch_offsets.append(len(steps))
        branch_width = 0 if branch_width == 0 else -1
        all_branches_consume = False
    if len(branch_offsets) > 1:
        if not equal_widths or first_branch_width != branch_width:
            branch_width = -1
        # The marker follows its branch ranges so reverse evaluation reaches it
        # before any branch, with the group's continuation already computed.
        branch_offsets.append(len(steps))
        steps.append(_TokenStep(
            _TokenStep.CAPTURE_CONDITIONAL if conditional else _TokenStep.ALTERNATIVES,
            _BracketClass(False), branch_offsets=branch_offsets^,
        ))
    return (all_branches_consume and branch_consumes, branch_width)


struct _TokenMatch(ImplicitlyCopyable, Equatable):
    var end: Int
    var capture_start: Int
    var capture_end: Int

    def __init__(out self, end: Int = -1):
        self.end = end
        self.capture_start = -1
        self.capture_end = -1

    def __eq__(self, other: Self) -> Bool:
        return (
            self.end == other.end and self.capture_start == other.capture_start
            and self.capture_end == other.capture_end
        )


struct _TokenChoices(ImplicitlyCopyable, Equatable):
    var first: _TokenMatch
    var nonempty: _TokenMatch

    def __init__(
        out self, first: _TokenMatch = _TokenMatch(), nonempty: _TokenMatch = _TokenMatch(),
    ):
        self.first = first
        self.nonempty = nonempty

    def __eq__(self, other: Self) -> Bool:
        return self.first == other.first and self.nonempty == other.nonempty


def _empty_matches(end: Int) -> List[_TokenChoices]:
    var matches = List[_TokenChoices](capacity=end + 1)
    for i in range(end + 1):
        matches.append(_TokenChoices(_TokenMatch(i)))
    return matches^


def _prepend_capture(body: _TokenMatch, mut suffix: _TokenMatch):
    if body.capture_start >= 0 and suffix.end >= 0 and suffix.capture_start < 0:
        suffix.capture_start = body.capture_start
        suffix.capture_end = body.capture_end


def _repeat_matches(
    step: _TokenStep, codepoints: List[Int],
    suffix: List[_TokenChoices], mut current: List[_TokenChoices], mut reachable: List[Int],
):
    var end = len(codepoints)
    var closest = -1
    for j in range(end + 1):
        var position = end - j if step.lazy else j
        if suffix[position].first.end >= 0:
            closest = position
        reachable[position] = closest

    var run_end = end
    for i in range(end, -1, -1):
        if i < end and not step.characters.contains(codepoints[i], step.ascii_only):
            run_end = i
        current[i] = _TokenChoices()
        if step.minimum > run_end - i:
            continue
        var lower = i + step.minimum
        var upper = i + min(step.maximum, run_end - i)
        # A possessive atom consumes its full run up to the upper bound.
        var position = upper if step.possessive else reachable[lower if step.lazy else upper]
        if lower <= position <= upper and suffix[position].first.end >= 0:
            var match_result = suffix[position].first
            var nonempty = match_result
            # After an empty match, findall retries at the same position.
            if match_result.end == i:
                nonempty = suffix[i].nonempty
                if nonempty.end < 0 and i < upper:
                    var next = reachable[i + 1]
                    if i < next <= upper:
                        nonempty = suffix[next].first
            current[i] = _TokenChoices(match_result, nonempty)


def _finish_committed_match(
    start: Int, body: _TokenMatch, suffix: List[_TokenChoices],
) -> _TokenChoices:
    if body.end < 0:
        return _TokenChoices()
    var tail = suffix[body.end]
    var nonempty = tail.first if body.end > start else tail.nonempty
    _prepend_capture(body, tail.first)
    _prepend_capture(body, nonempty)
    return _TokenChoices(tail.first, nonempty)


def _repeat_committed_group(
    step: _TokenStep, body_matches: List[_TokenChoices],
) -> List[_TokenMatch]:
    var end = len(body_matches) - 1
    var repeated = List[_TokenMatch](capacity=end + 1)
    for i in range(end + 1):
        repeated.append(_TokenMatch(i))

    var remaining = step.maximum - step.minimum
    if remaining > end:
        # An advancing match points into the completed portion of the table.
        for i in range(end, -1, -1):
            var body = body_matches[i].first
            if body.end >= 0:
                var tail = repeated[body.end]
                _prepend_capture(body, tail)
                repeated[i] = tail
    else:
        for _ in range(remaining):
            # Ascending order reads results from the previous pass.
            for i in range(end + 1):
                var body = body_matches[i].first
                if body.end >= 0:
                    var tail = repeated[body.end]
                    _prepend_capture(body, tail)
                    repeated[i] = tail

    # An empty body match can be repeated until the minimum is met. It is
    # idempotent because the body cannot read captures or change position.
    for _ in range(min(step.minimum, end + 1)):
        var changed = False
        for i in range(end + 1):
            var body = body_matches[i].first
            var tail = repeated[body.end] if body.end >= 0 else _TokenMatch()
            _prepend_capture(body, tail)
            changed |= repeated[i] != tail
            repeated[i] = tail
        if not changed:
            break
    return repeated^


def _prefer_repeat(body: _TokenChoices, stop: _TokenChoices, lazy: Bool) -> _TokenChoices:
    var preferred = stop if lazy else body
    var fallback = body if lazy else stop
    return _TokenChoices(
        preferred.first if preferred.first.end >= 0 else fallback.first,
        preferred.nonempty if preferred.nonempty.end >= 0 else fallback.nonempty,
    )


def _match_nullable_group(
    steps: List[_TokenStep], start_step: Int, stop_step: Int,
    codepoints: List[Int], boundaries: List[UInt8],
    mut suffix: List[_TokenChoices], mut current: List[_TokenChoices], mut reachable: List[Int],
):
    ref step = steps[stop_step]
    var end = len(codepoints)
    var stop = suffix.copy()
    var remaining = step.maximum - step.minimum

    # With room for every advancing iteration plus one empty iteration,
    # the upper bound cannot restrict the optional part. Evaluate from right
    # to left so advancing matches use the already-computed repeat result.
    if step.group_width != 0 and remaining > end:
        for i in range(end, -1, -1):
            if step.lazy and stop[i].nonempty.end >= 0:
                continue
            var body = suffix.copy()
            _match_token_steps(
                steps, start_step, stop_step, codepoints, boundaries,
                body, current, reachable,
            )
            suffix[i] = _prefer_repeat(body[i], stop[i], step.lazy)
        return

    if step.group_width == 0:
        remaining = 1
    for _ in range(remaining):
        var body = suffix.copy()
        _match_token_steps(
            steps, start_step, stop_step, codepoints, boundaries,
            body, current, reachable,
        )
        var result = stop.copy()
        for i in range(end + 1):
            if step.lazy and stop[i].nonempty.end >= 0:
                continue
            if suffix[i] != stop[i]:
                # An empty iteration goes directly to the original tail.
                # Preserve the body's alternative order and let advancing
                # alternatives use the previous repeat layer.
                var with_empty_stop = suffix.copy()
                with_empty_stop[i] = stop[i]
                _match_token_steps(
                    steps, start_step, stop_step, codepoints, boundaries,
                    with_empty_stop, current, reachable,
                )
                body[i] = with_empty_stop[i]
            result[i] = _prefer_repeat(body[i], stop[i], step.lazy)
        if result == suffix:
            break
        suffix = result^


def _token_position_matches(
    step: _TokenStep, i: Int, codepoints: List[Int], boundaries: List[UInt8],
    end_anchor_start: Int,
) -> Bool:
    var end = len(codepoints)
    var word_mode = _PATTERN_ASCII if step.ascii_only else _PATTERN_UNICODE
    return not (
        (step.kind == _TokenStep.BOUNDARY and (boundaries[i] & word_mode) == 0)
        or (step.kind == _TokenStep.NON_BOUNDARY and (boundaries[i] & word_mode) != 0)
        or (step.kind == _TokenStep.DOCUMENT_START and i != 0)
        or (step.kind == _TokenStep.DOCUMENT_END and i != end)
        or (step.kind == _TokenStep.END_OR_FINAL_NEWLINE and i < end_anchor_start)
        or (step.kind == _TokenStep.LINE_START and i > 0 and codepoints[i - 1] != ord("\n"))
        or (step.kind == _TokenStep.LINE_END and i < end and codepoints[i] != ord("\n"))
    )


def _match_token_steps(
    steps: List[_TokenStep], start_step: Int, stop_step: Int,
    codepoints: List[Int], boundaries: List[UInt8],
    mut suffix: List[_TokenChoices], mut current: List[_TokenChoices], mut reachable: List[Int],
):
    var end = len(codepoints)
    var end_anchor_start = end - Int(end > 0 and codepoints[end - 1] == ord("\n"))
    var k = stop_step
    while k > start_step:
        k -= 1
        ref step = steps[k]
        if step.kind in (_TokenStep.POSITIVE_LOOKAROUND, _TokenStep.NEGATIVE_LOOKAROUND):
            var group_start = step.branch_offsets[0]
            # The asserted body chooses its first match independently of
            # the outer suffix and never advances the outer match.
            var width = step.lookbehind_width
            var asserted = List[_TokenChoices]()
            if width <= end:
                asserted = _empty_matches(end)
                _match_token_steps(
                    steps, group_start, k, codepoints, boundaries,
                    asserted, current, reachable,
                )
            var positive = step.kind == _TokenStep.POSITIVE_LOOKAROUND
            for i in range(end + 1):
                var match_result = asserted[i - width].first if i >= width else _TokenMatch()
                if (match_result.end >= 0) != positive:
                    suffix[i] = _TokenChoices()
                else:
                    _prepend_capture(match_result, suffix[i].first)
                    _prepend_capture(match_result, suffix[i].nonempty)
            k = group_start
            continue
        if step.kind in (_TokenStep.ATOMIC_GROUP, _TokenStep.POSSESSIVE_GROUP):
            var group_start = step.branch_offsets[0]
            var committed = _empty_matches(end)
            _match_token_steps(
                steps, group_start, k, codepoints, boundaries,
                committed, current, reachable,
            )
            if step.kind == _TokenStep.POSSESSIVE_GROUP:
                var repeated = _repeat_committed_group(step, committed)
                for i in range(end + 1):
                    current[i] = _finish_committed_match(i, repeated[i], suffix)
            else:
                for i in range(end + 1):
                    current[i] = _finish_committed_match(i, committed[i].first, suffix)
            swap(suffix, current)
            k = group_start
            continue
        if step.kind == _TokenStep.GROUP_REPEAT:
            var group_start = step.branch_offsets[0]
            if step.minimum != step.maximum and not step.group_consumes:
                _match_nullable_group(
                    steps, group_start, k, codepoints, boundaries, suffix, current, reachable,
                )
            elif step.minimum != step.maximum:
                # Each iteration consumes at least one code point.
                if step.minimum > end:
                    for i in range(end + 1):
                        suffix[i] = _TokenChoices()
                    k = group_start
                    continue
                var continuation = suffix.copy()
                for _ in range(min(step.maximum, end) - step.minimum):
                    var previous = suffix.copy()
                    _match_token_steps(
                        steps, group_start, k, codepoints, boundaries,
                        suffix, current, reachable,
                    )
                    # A greedy repeat tries the body first. A lazy repeat
                    # tries the continuation before any further iterations.
                    for i in range(end + 1):
                        suffix[i] = _prefer_repeat(suffix[i], continuation[i], step.lazy)
                    if suffix == previous:
                        break
            # Each pass prepends one required iteration to the continuation.
            # An identical table is a fixed point, even for a nullable body.
            for _ in range(step.minimum):
                var previous = suffix.copy()
                _match_token_steps(
                    steps, group_start, k, codepoints, boundaries,
                    suffix, current, reachable,
                )
                if suffix == previous:
                    break
            k = group_start
            continue
        if step.kind == _TokenStep.ALTERNATIVES:
            var continuation = suffix.copy()
            # Evaluate each branch against the same continuation. The earlier
            # branch wins independently for ordinary and nonempty matches.
            var last_branch = len(step.branch_offsets) - 2
            _match_token_steps(
                steps, step.branch_offsets[last_branch], step.branch_offsets[last_branch + 1],
                codepoints, boundaries, suffix, current, reachable,
            )
            for branch in range(last_branch - 1, -1, -1):
                var branch_matches = continuation.copy()
                _match_token_steps(
                    steps, step.branch_offsets[branch], step.branch_offsets[branch + 1],
                    codepoints, boundaries, branch_matches, current, reachable,
                )
                for i in range(end + 1):
                    if branch_matches[i].first.end >= 0:
                        suffix[i].first = branch_matches[i].first
                    if branch_matches[i].nonempty.end >= 0:
                        suffix[i].nonempty = branch_matches[i].nonempty
            k = step.branch_offsets[0]
            continue
        if step.kind == _TokenStep.REPEAT:
            _repeat_matches(step, codepoints, suffix, current, reachable)
        else:
            for i in range(end + 1):
                var choices = suffix[i]
                if step.kind == _TokenStep.CAPTURE_START:
                    # A later participating iteration has already set its span.
                    if choices.first.end >= 0 and choices.first.capture_start < 0:
                        choices.first.capture_start = i
                    if choices.nonempty.end >= 0 and choices.nonempty.capture_start < 0:
                        choices.nonempty.capture_start = i
                elif step.kind == _TokenStep.CAPTURE_END:
                    if choices.first.end >= 0 and choices.first.capture_end < 0:
                        choices.first.capture_end = i
                    if choices.nonempty.end >= 0 and choices.nonempty.capture_end < 0:
                        choices.nonempty.capture_end = i
                elif not _token_position_matches(step, i, codepoints, boundaries, end_anchor_start):
                    choices = _TokenChoices()
                current[i] = choices
        swap(suffix, current)


# The suffix matcher can combine independently computed captures with a tail.
# Backreferences and capture conditionals make the tail depend on the path taken so far.
# Compile those patterns to forward instructions with explicit choice points.
struct _TokenInstruction(ImplicitlyCopyable):
    comptime SPLIT = -1
    comptime REPEAT = -2
    comptime ITERATION_END = -3
    comptime POSSESSIVE = -4

    var kind: Int
    var next: Int
    var step_index: Int
    var body: Int

    def __init__(out self, kind: Int, next: Int, step_index: Int = -1, body: Int = -1):
        self.kind = kind
        self.next = next
        self.step_index = step_index
        self.body = body


def _emit_token_instruction(
    mut program: List[_TokenInstruction], instruction: _TokenInstruction,
) -> Int:
    var index = len(program)
    program.append(instruction)
    return index


def _compile_forward_tokens(
    steps: List[_TokenStep], start_step: Int, stop_step: Int, next: Int,
    mut program: List[_TokenInstruction],
) -> Int:
    var entry = next
    var k = stop_step
    while k > start_step:
        k -= 1
        ref step = steps[k]
        if step.kind == _TokenStep.ALTERNATIVES:
            var tail = entry
            ref offsets = step.branch_offsets
            var last_branch = len(offsets) - 2
            entry = _compile_forward_tokens(
                steps, offsets[last_branch], offsets[last_branch + 1], tail, program,
            )
            for i in range(last_branch - 1, -1, -1):
                var branch = _compile_forward_tokens(steps, offsets[i], offsets[i + 1], tail, program)
                entry = _emit_token_instruction(
                    program, _TokenInstruction(_TokenInstruction.SPLIT, branch, body=entry),
                )
            k = offsets[0]
        elif step.kind == _TokenStep.CAPTURE_CONDITIONAL:
            ref offsets = step.branch_offsets
            var yes = _compile_forward_tokens(steps, offsets[0], offsets[1], entry, program)
            var no = _compile_forward_tokens(steps, offsets[1], offsets[2], entry, program)
            entry = _emit_token_instruction(program, _TokenInstruction(step.kind, yes, body=no))
            k = offsets[0]
        elif step.kind in (
            _TokenStep.ATOMIC_GROUP, _TokenStep.POSITIVE_LOOKAROUND, _TokenStep.NEGATIVE_LOOKAROUND,
        ):
            var group_start = step.branch_offsets[0]
            var body = _compile_forward_tokens(steps, group_start, k, -1, program)
            entry = _emit_token_instruction(program, _TokenInstruction(step.kind, entry, k, body))
            k = group_start
        elif step.kind in (
            _TokenStep.REPEAT, _TokenStep.BACKREFERENCE,
            _TokenStep.GROUP_REPEAT, _TokenStep.POSSESSIVE_GROUP,
        ):
            var group = step.kind in (_TokenStep.GROUP_REPEAT, _TokenStep.POSSESSIVE_GROUP)
            var possessive = step.possessive or step.kind == _TokenStep.POSSESSIVE_GROUP
            var group_start = step.branch_offsets[0] if group else k
            if step.maximum > 0:
                if step.minimum == 1 and step.maximum == 1 and not possessive:
                    entry = _emit_token_instruction(program, _TokenInstruction(step.kind, entry, k))
                else:
                    var opcode = _TokenInstruction.POSSESSIVE if possessive else _TokenInstruction.REPEAT
                    var loop = _emit_token_instruction(program, _TokenInstruction(opcode, entry, k))
                    var body_tail = -1 if possessive else _emit_token_instruction(
                        program, _TokenInstruction(_TokenInstruction.ITERATION_END, loop),
                    )
                    var body = (
                        _compile_forward_tokens(steps, group_start, k, body_tail, program)
                        if group else _emit_token_instruction(
                            program, _TokenInstruction(step.kind, body_tail, k),
                        )
                    )
                    program[loop].body = body
                    entry = loop
            k = group_start
        else:
            entry = _emit_token_instruction(program, _TokenInstruction(step.kind, entry, k))
    return entry


@fieldwise_init
struct _TokenRepeatFrame(ImplicitlyCopyable):
    var parent: Int
    var count: Int
    var before: _TokenMatch
    var choices_before: Int


@fieldwise_init
struct _TokenChoicePoint(ImplicitlyCopyable):
    var pc: Int
    var match_result: _TokenMatch
    var frame: Int
    var frame_count: Int


def _regex_simple_lower(cp: Int, ascii_only: Bool) -> Int:
    if cp < 128:
        return cp + 32 if ord("A") <= cp <= ord("Z") else cp
    if ascii_only:
        return cp
    if cp == 0x0130:
        # This is the only lowercase expansion in the preprocessing table's
        # Unicode version. Backreferences need its single-code-point mapping.
        return ord("i")
    var index = _find_pair(LOWERCASE_PAIRS, cp)
    var table = LOWERCASE_PAIRS.as_bytes()
    if index >= 0 and _read_codepoint(table, 2 * index) == cp:
        return _read_codepoint(table, 2 * index + 1)
    return cp


def _backreference_end(step: _TokenStep, codepoints: List[Int], state: _TokenMatch) -> Int:
    var width = state.capture_end - state.capture_start
    if state.capture_start < 0 or width < 0 or width > len(codepoints) - state.end:
        return -1
    for i in range(width):
        var captured = codepoints[state.capture_start + i]
        var candidate = codepoints[state.end + i]
        if captured == candidate:
            continue
        if not step.ignore_case or (
            _regex_simple_lower(captured, step.ascii_only)
            != _regex_simple_lower(candidate, step.ascii_only)
        ):
            return -1
    return state.end + width


def _run_forward_tokens(
    steps: List[_TokenStep], program: List[_TokenInstruction], entry: Int,
    codepoints: List[Int], boundaries: List[UInt8], initial: _TokenMatch,
    *, reject_end: Int = -1,
) -> _TokenMatch:
    var choices = List[_TokenChoicePoint]()
    # Choices share immutable parent frames. A saved length lets backtracking
    # release the frames allocated while exploring a failed choice.
    var frames = List[_TokenRepeatFrame]()
    var frame = -1
    var state = initial
    var pc = entry
    var count = 0
    var stalled = False
    var end = len(codepoints)
    var end_anchor_start = end - Int(end > 0 and codepoints[end - 1] == ord("\n"))
    while True:
        if pc < 0:
            if state.end != reject_end:
                return state
        else:
            var instruction = program[pc]
            var kind = instruction.kind
            pc = instruction.next
            if kind == _TokenInstruction.SPLIT:
                choices.append(_TokenChoicePoint(instruction.body, state, frame, len(frames)))
                continue
            if kind == _TokenStep.CAPTURE_CONDITIONAL:
                if state.capture_start < 0 or state.capture_end < state.capture_start:
                    pc = instruction.body
                continue
            if kind == _TokenInstruction.ITERATION_END:
                var iteration = frames[frame]
                count = iteration.count + 1
                var minimum = steps[program[pc].step_index].minimum
                stalled = iteration.count >= minimum and state.end == iteration.before.end
                if len(choices) == iteration.choices_before:
                    # No pending choice can return to this iteration's frames.
                    while len(frames) > frame:
                        _ = frames.pop()
                    if count < minimum and state == iteration.before:
                        # The remaining required passes will leave the same state.
                        count = minimum
                frame = iteration.parent
                continue

            ref step = steps[instruction.step_index]
            if kind == _TokenInstruction.REPEAT:
                if not stalled and count < step.maximum:
                    var optional = count >= step.minimum
                    if optional and not step.lazy:
                        choices.append(_TokenChoicePoint(pc, state, frame, len(frames)))
                    var body_frame = len(frames)
                    # A lazy stop choice is attempted before entering the body.
                    frames.append(_TokenRepeatFrame(
                        frame, count, state, len(choices),
                    ))
                    if optional and step.lazy:
                        choices.append(_TokenChoicePoint(
                            instruction.body, state, body_frame, len(frames),
                        ))
                    else:
                        frame = body_frame
                        pc = instruction.body
                count = 0
                stalled = False
                continue
            if kind == _TokenInstruction.POSSESSIVE:
                var repeats = 0
                while repeats < step.maximum:
                    var result = _run_forward_tokens(
                        steps, program, instruction.body, codepoints, boundaries, state,
                    )
                    if result.end < 0:
                        break
                    var optional = repeats >= step.minimum
                    repeats += 1
                    if result == state and not optional:
                        repeats = step.minimum
                    var advanced = result.end != state.end
                    state = result
                    if optional and not advanced:
                        break
                if repeats >= step.minimum:
                    continue
            elif kind in (
                _TokenStep.POSITIVE_LOOKAROUND, _TokenStep.NEGATIVE_LOOKAROUND, _TokenStep.ATOMIC_GROUP,
            ):
                var probe = state
                probe.end -= step.lookbehind_width
                var result = _TokenMatch()
                if probe.end >= 0:
                    result = _run_forward_tokens(
                        steps, program, instruction.body, codepoints, boundaries, probe,
                    )
                if kind == _TokenStep.NEGATIVE_LOOKAROUND:
                    if result.end < 0:
                        continue
                elif result.end >= 0:
                    if kind == _TokenStep.POSITIVE_LOOKAROUND:
                        result.end = state.end
                    state = result
                    continue
            elif kind == _TokenStep.CAPTURE_START:
                # A repeated group can reopen at its previous end. The old
                # end then counts as an empty capture for an inner conditional.
                state.capture_start = state.end
                continue
            elif kind == _TokenStep.CAPTURE_END:
                state.capture_end = state.end
                continue
            elif kind == _TokenStep.BACKREFERENCE:
                var stop = _backreference_end(step, codepoints, state)
                if stop >= 0:
                    state.end = stop
                    continue
            elif kind == _TokenStep.REPEAT:
                if state.end < end and step.characters.contains(codepoints[state.end], step.ascii_only):
                    state.end += 1
                    continue
            elif _token_position_matches(step, state.end, codepoints, boundaries, end_anchor_start):
                continue

        if not choices:
            return _TokenMatch()
        var choice = choices.pop()
        pc = choice.pc
        state = choice.match_result
        frame = choice.frame
        while len(frames) > choice.frame_count:
            _ = frames.pop()


def _match_token_pattern(
    document: String, steps: List[_TokenStep], has_capture: Bool,
    forward: List[_TokenInstruction], entry: Int,
) -> List[String]:
    var codepoints = List[Int]()
    var offsets: List[Int] = [0]
    var boundaries = List[UInt8]()
    var offset = 0
    var previous_word = UInt8(0)
    for scalar in document.codepoints():
        var cp = Int(scalar)
        var word = UInt8(0)
        if _is_word(cp):
            word = _PATTERN_ASCII | _PATTERN_UNICODE if cp < 128 else _PATTERN_UNICODE
        # A changed membership bit marks a boundary in that character mode.
        boundaries.append(word ^ previous_word)
        previous_word = word
        codepoints.append(cp)
        offset += _utf8_width(cp)
        offsets.append(offset)
    boundaries.append(previous_word)

    var end = len(codepoints)
    var suffix = List[_TokenChoices]()
    if not forward:
        suffix = _empty_matches(end)
        var current = List[_TokenChoices](length=end + 1, fill=_TokenChoices())
        var reachable = List[Int](length=end + 1, fill=-1)
        _match_token_steps(steps, 0, len(steps), codepoints, boundaries, suffix, current, reachable)

    var tokens = List[String]()
    var start = 0
    var after_empty = False
    while start <= end:
        var result: _TokenMatch
        if forward:
            result = _run_forward_tokens(
                steps, forward, entry, codepoints, boundaries, _TokenMatch(start),
                reject_end=start if after_empty else -1,
            )
        else:
            var choices = suffix[start]
            result = choices.nonempty if after_empty else choices.first
        if result.end < 0:
            start += 1
            after_empty = False
            continue
        if has_capture and result.capture_start < 0:
            tokens.append(String())
        else:
            var left = result.capture_start if has_capture else start
            var right = result.capture_end if has_capture else result.end
            tokens.append(String(document[byte=offsets[left]:offsets[right]]))
        after_empty = result.end == start
        start = result.end
    return tokens^


struct DocumentTokenizer(Copyable, Movable):
    var callback: Optional[TextTokenizer]
    var _steps: Optional[List[_TokenStep]]
    var _has_capture: Bool
    var _forward: List[_TokenInstruction]
    var _forward_entry: Int

    def __init__(out self, callback: Optional[TextTokenizer]):
        self.callback = callback
        self._steps = None
        self._has_capture = False
        self._forward = []
        self._forward_entry = -1

    def __init__(out self, pattern: String) raises:
        self = Self(None)
        if pattern == DEFAULT_TOKEN_PATTERN:
            return
        var bytes = pattern.as_bytes()
        var start = 0
        var flags = UInt8(0)
        while True:
            _skip_pattern_trivia(bytes, start, (flags & _PATTERN_VERBOSE) != 0)
            if _pattern_byte(bytes, start) != ord("(") or _pattern_byte(bytes, start + 1) != ord("?"):
                break
            var i = start + 2
            var enabled = _take_pattern_flags(bytes, i)
            var terminator = _pattern_byte(bytes, i)
            if enabled == 0 or terminator in (ord(":"), ord("-")):
                break
            if terminator != ord(")"):
                raise Error("NotImplementedError: unsupported word token_pattern flags")
            flags |= enabled
            start = i + 1
        if (flags & _PATTERN_CHARACTER_MODES) == _PATTERN_CHARACTER_MODES:
            raise Error("ValueError: token_pattern flags 'a' and 'u' are incompatible")
        var steps = List[_TokenStep]()
        var capture = _TokenCapture()
        _ = _parse_token_group(pattern, start, steps, capture, flags, require_close=False)
        self._has_capture = capture.declared
        if capture.referenced:
            if not capture.declared:
                raise Error("ValueError: invalid group reference in token_pattern")
            self._forward_entry = _compile_forward_tokens(steps, 0, len(steps), -1, self._forward)
        self._steps = steps^

    def __call__(self, document: String) raises -> List[String]:
        if self.callback:
            return self.callback.value()(document)
        if self._steps:
            return _match_token_pattern(
                document, self._steps.value(), self._has_capture, self._forward, self._forward_entry,
            )
        return _default_word_tokens(document)


@fieldwise_init
struct DocumentAnalyzer(Copyable, Movable):
    var input: String
    var encoding: String
    var decode_error: String
    var analyzer: String
    var callback: Optional[TextTokenizer]
    var preprocessor: DocumentPreprocessor
    var tokenizer: DocumentTokenizer
    var stop_words: Set[String]
    var ngram_range: Tuple[Int, Int]

    def __call__(self, document: String) raises -> List[String]:
        return self._analyze_string(document)

    def __call__(self, document: FileHandle) raises -> List[String]:
        return self._analyze_file(document)

    def __call__(self, document: Span[UInt8, _]) raises -> List[String]:
        check_document_input(self.input, False, byte_input=True)
        return self._analyze(decode_bytes(document, self.encoding, self.decode_error))

    def _analyze_bytes(self, document: List[UInt8]) raises -> List[String]:
        return self(Span(document))

    def _analyze_string(self, document: String) raises -> List[String]:
        return self._analyze(decode_document(document, self.input, self.encoding, self.decode_error))

    def _analyze_file(self, document: FileHandle) raises -> List[String]:
        return self._analyze(decode_document(document, self.input, self.encoding, self.decode_error))

    def _analyze(self, decoded: String) raises -> List[String]:
        if self.callback:
            return self.callback.value()(decoded)
        var text = self.preprocessor(decoded)
        var min_n = self.ngram_range[0]
        var max_n = self.ngram_range[1]
        if self.analyzer == "char_wb":
            return _word_char_ngrams(text, min_n, max_n)
        if self.analyzer == "char":
            var grams = List[String]()
            _char_ngrams(_normalize_whitespace(text), min_n, max_n, False, grams)
            return grams^
        var tokens = self.tokenizer(text)
        var filtered = List[String]()
        for token in tokens:
            if token not in self.stop_words:
                filtered.append(token)
        if min_n == 1 and max_n == 1:
            return filtered^
        var grams = List[String]()
        for n in range(min_n, min(max_n, len(filtered)) + 1):
            for i in range(len(filtered) - n + 1):
                grams.append(String(" ").join(filtered[i:i + n]))
        return grams^


def _utf8_prefix(bytes: Span[UInt8, _], offset: Int, ascii_only: Bool) -> Tuple[Int, Bool]:
    var first = Int(bytes[offset])
    if first < 128:
        return (1, True)
    if ascii_only or first < 0xC2 or first > 0xF4:
        return (1, False)
    var width = 2 if first < 0xE0 else (3 if first < 0xF0 else 4)
    for i in range(1, width):
        if offset + i >= len(bytes):
            return (i, False)
        var next_byte = Int(bytes[offset + i])
        var low = 0x80
        var high = 0xBF
        if i == 1:
            if first == 0xE0:
                low = 0xA0
            elif first == 0xED:
                high = 0x9F
            elif first == 0xF0:
                low = 0x90
            elif first == 0xF4:
                high = 0x8F
        if next_byte < low or next_byte > high:
            return (i, False)
    return (width, True)


def decode_bytes(bytes: Span[UInt8, _], encoding: String, errors: String) raises -> String:
    if errors != "strict" and errors != "ignore" and errors != "replace":
        raise Error("ValueError: decode_error must be strict, ignore or replace")
    if encoding == "utf-8":
        return _decode_utf8(bytes, encoding, errors, ascii_only=False)

    var codec = encoding.lower().replace("_", "-")
    var page_name = (
        codec.removeprefix("windows-") if codec.startswith("windows-") else codec.removeprefix("cp")
    )
    if page_name.byte_length() == 4 and page_name.startswith("125"):
        var digit = Int(page_name.as_bytes()[3]) - ord("0")
        if 0 <= digit <= 8:
            var extensions = windows_codepage_extensions(1250 + digit)
            return _decode_single_byte(bytes, encoding, errors, extensions)
    if codec == "utf-8-sig":
        if len(bytes) >= 3 and bytes[0] == 0xEF and bytes[1] == 0xBB and bytes[2] == 0xBF:
            return _decode_utf8(bytes[3:], encoding, errors, ascii_only=False)
        return _decode_utf8(bytes, encoding, errors, ascii_only=False)
    if codec == "utf-16" or codec == "utf16":
        return _decode_wide[2](bytes, encoding, errors)
    if codec == "utf-16-le" or codec == "utf-16le":
        return _decode_wide[2](bytes, encoding, errors, little_endian=True)
    if codec == "utf-16-be" or codec == "utf-16be":
        return _decode_wide[2](bytes, encoding, errors, little_endian=False)
    if codec == "utf-32" or codec == "utf32":
        return _decode_wide[4](bytes, encoding, errors)
    if codec == "utf-32-le" or codec == "utf-32le":
        return _decode_wide[4](bytes, encoding, errors, little_endian=True)
    if codec == "utf-32-be" or codec == "utf-32be":
        return _decode_wide[4](bytes, encoding, errors, little_endian=False)
    var ascii_only = codec == "ascii" or codec == "us-ascii"
    if not ascii_only and codec != "utf-8" and codec != "utf8":
        var extensions = iso8859_extensions(codec)
        if extensions:
            return _decode_single_byte(bytes, encoding, errors, extensions.value())
        var legacy = legacy_codepage_extensions(codec)
        if legacy:
            return _decode_single_byte(bytes, encoding, errors, legacy.value())
        var japanese = japanese_byte_tables(codec)
        if japanese:
            var tables = japanese.value()
            return _decode_multibyte[True](
                bytes, encoding, errors, tables[1], single_bytes=tables[0],
            )
        if codec in ("euc-jp", "eucjp", "ujis", "u-jis"):
            return _decode_euc_jp(bytes, encoding, errors)
        var chinese = chinese_byte_tables(codec)
        if chinese:
            var tables = chinese.value()
            return _decode_multibyte[False](
                bytes, encoding, errors, tables[0], first_lead=tables[1], first_trail=tables[2],
                gb18030=tables[3],
            )
        var big5 = big5_byte_pairs(codec)
        if big5:
            return _decode_multibyte[False](bytes, encoding, errors, big5.value(), first_lead=0xA1)
        var korean = korean_codec_is_euc(codec)
        if korean:
            return _decode_multibyte[False](
                bytes, encoding, errors, KOREAN_PAIRS, first_trail=0x41, euc_kr=korean.value(),
            )
        raise Error(
            "NotImplementedError: text decoding supports UTF-8, UTF-8-SIG,"
            " UTF-16, UTF-32, ASCII, ISO-8859 parts 1–11 and 13–16,"
            " Windows-1250 through Windows-1258, KOI8-R, KOI8-U,"
            " CP437, CP850, CP852, CP858, CP866, Mac Roman,"
            " Shift_JIS, CP932, EUC-JP, GBK, GB2312,"
            " GB18030, Big5, CP950, EUC-KR and CP949"
        )
    return _decode_utf8(bytes, encoding, errors, ascii_only)


def _decode_euc_jp(bytes: Span[UInt8, _], encoding: String, errors: String) raises -> String:
    var output = List[UInt8](capacity=len(bytes))
    var offset = 0
    while offset < len(bytes):
        var first = Int(bytes[offset])
        if first < 0x80:
            output.append(bytes[offset])
            offset += 1
            continue

        var width = 3 if first == 0x8F else 2
        var codepoint = 0xFFFF
        if len(bytes) - offset < width:
            # CPython checks the available length before validating any byte.
            width = len(bytes) - offset
        else:
            var second = Int(bytes[offset + 1])
            if first == 0x8E:
                if 0xA1 <= second <= 0xDF:
                    codepoint = 0xFEC0 + second
            else:
                var table = JIS_X_0208
                var row = first
                var column = second
                if first == 0x8F:
                    table = JIS_X_0212
                    row = second
                    column = Int(bytes[offset + 2])
                if 0xA1 <= row <= 0xFE and 0xA1 <= column <= 0xFE:
                    var index = (row - 0xA1) * 94 + column - 0xA1
                    codepoint = _read_codepoint[4](table.as_bytes(), index)
            if codepoint == 0xFFFF:
                width = 1

        if codepoint != 0xFFFF:
            _append_codepoint(output, codepoint)
        elif errors == "strict":
            raise Error(t"UnicodeDecodeError: invalid {encoding} at byte {offset}")
        elif errors == "replace":
            _append_codepoint(output, 0xFFFD)
        offset += width
    return String(from_utf8=Span(output))


def _decode_gb18030_scalar(first: Int, second: Int, third: Int, fourth: Int) -> Int:
    if not (0x81 <= first <= 0xFE and 0x81 <= third <= 0xFE and 0x30 <= fourth <= 0x39):
        return -1
    var pointer = (
        ((first - 0x81) * 10 + second - 0x30) * 1260
        + (third - 0x81) * 10 + fourth - 0x30
    )
    if pointer < 39420:
        var ranges = GB18030_BMP_RANGES.as_bytes()
        var index = 2 * _find_pair(GB18030_BMP_RANGES, pointer)
        return _read_codepoint(ranges, index + 1) + pointer - _read_codepoint(ranges, index)
    if pointer >= 189000:
        var scalar = 0x10000 + pointer - 189000
        if scalar <= 0x10FFFF:
            return scalar
    return -1


def _hangul_component(table: StaticString, byte: Int) -> Int:
    if 0xA1 <= byte <= 0xD4:
        return _read_codepoint[2](table.as_bytes(), byte - 0xA1)
    return 0xFF


def _decode_euc_kr_hangul(bytes: Span[UInt8, _]) -> Int:
    if bytes[2] != 0xA4 or bytes[4] != 0xA4 or bytes[6] != 0xA4:
        return -1
    var initial = _hangul_component(HANGUL_INITIAL, Int(bytes[3]))
    var medial = _hangul_component(HANGUL_MEDIAL, Int(bytes[5]))
    var final = _hangul_component(HANGUL_FINAL, Int(bytes[7]))
    if initial == 0xFF or medial == 0xFF or final == 0xFF:
        return -1
    return 0xAC00 + (initial * 21 + medial) * 28 + final


def _decode_multibyte[japanese: Bool](
    bytes: Span[UInt8, _],
    encoding: String,
    errors: String,
    byte_pairs: StaticString,
    *,
    single_bytes: StaticString = "",
    first_lead: Int = 0x81,
    first_trail: Int = 0x40,
    gb18030: Bool = False,
    euc_kr: Bool = False,
) raises -> String:
    var singles = single_bytes.as_bytes()
    var pairs = byte_pairs.as_bytes()
    comptime last_trail = 0xFC if japanese else 0xFE
    var row_width = last_trail - first_trail + 1
    var row_count = len(pairs) // (4 * row_width)
    var output = List[UInt8](capacity=len(bytes))
    var offset = 0
    while offset < len(bytes):
        var first = Int(bytes[offset])
        var codepoint: Int
        comptime if japanese:
            codepoint = _read_codepoint[4](singles, first)
            if codepoint == 0xFFFF:
                codepoint = -1
        else:
            codepoint = first if first < 0x80 else 0xFFFE
        var width = 1
        if codepoint == 0xFFFE:
            codepoint = -1
            if offset + 1 < len(bytes):
                var trail = Int(bytes[offset + 1])
                var row = first - first_lead
                comptime if japanese:
                    # Shift_JIS and CP932 skip the lead bytes 0xA0–0xDF.
                    if first >= 0xE0:
                        row -= 0xE0 - 0xA0
                if euc_kr and first == 0xA4 and trail == 0xD4:
                    # The codec checks the full length before validating components.
                    if len(bytes) - offset < 8:
                        width = len(bytes) - offset
                    else:
                        codepoint = _decode_euc_kr_hangul(bytes[offset:offset + 8])
                        if codepoint >= 0:
                            width = 8
                elif (
                    0 <= row < row_count and first_trail <= trail <= last_trail
                    and (not euc_kr or (first >= 0xA1 and trail >= 0xA1))
                ):
                    var scalar = _read_codepoint[4](pairs, row * row_width + trail - first_trail)
                    if scalar != 0xFFFF:
                        codepoint = scalar
                        width = 2
                elif gb18030 and 0x30 <= trail <= 0x39:
                    # CPython checks the available length before validating the four bytes.
                    if len(bytes) - offset < 4:
                        width = len(bytes) - offset
                    else:
                        codepoint = _decode_gb18030_scalar(
                            first, trail, Int(bytes[offset + 2]), Int(bytes[offset + 3]),
                        )
                        if codepoint >= 0:
                            width = 4
        if codepoint < 0:
            # Retry after one invalid byte, or consume the whole incomplete suffix.
            if errors == "strict":
                raise Error(t"UnicodeDecodeError: invalid {encoding} at byte {offset}")
            if errors == "replace":
                _append_codepoint(output, 0xFFFD)
        else:
            _append_codepoint(output, codepoint)
        offset += width
    return String(from_utf8=Span(output))


def _decode_single_byte(
    bytes: Span[UInt8, _], encoding: String, errors: String, extensions: Array[UInt16, 128],
) raises -> String:
    var output = List[UInt8](capacity=len(bytes))
    for offset in range(len(bytes)):
        var codepoint = Int(bytes[offset])
        if codepoint >= 0x80:
            codepoint = Int(extensions[codepoint - 0x80])
            if codepoint == 0:
                if errors == "strict":
                    raise Error(String("UnicodeDecodeError: invalid ", encoding, " at byte ", offset))
                if errors == "ignore":
                    continue
                codepoint = 0xFFFD
        _append_codepoint(output, codepoint)
    return String(from_utf8=Span(output))


def _decode_utf8(
    bytes: Span[UInt8, _], encoding: String, errors: String, ascii_only: Bool
) raises -> String:
    var output = List[UInt8]()
    var offset = 0
    var start = 0
    while offset < len(bytes):
        var prefix = _utf8_prefix(bytes, offset, ascii_only)
        if not prefix[1]:
            if errors == "strict":
                raise Error(String("UnicodeDecodeError: invalid ", encoding, " at byte ", offset))
            output.extend(bytes[start:offset])
            if errors == "replace":
                _append_codepoint(output, 0xFFFD)
            start = offset + prefix[0]
        offset += prefix[0]
    if start == 0:
        return String(from_utf8=bytes)
    output.extend(bytes[start:offset])
    return String(from_utf8=Span(output))


def _wide_unit[width: Int](
    bytes: Span[UInt8, _], offset: Int, little_endian: Bool
) -> UInt32:
    var unit = UInt32(0)
    comptime for i in range(width):
        var index = width - 1 - i if little_endian else i
        unit = (unit << 8) | UInt32(bytes[offset + index])
    return unit


def _utf16_scalar(
    bytes: Span[UInt8, _], offset: Int, little_endian: Bool
) -> Tuple[Int, Int]:
    # Return the bytes to consume and the scalar, or -1 for a malformed span.
    var remaining = len(bytes) - offset
    if remaining < 2:
        return (remaining, -1)
    var first = Int(_wide_unit[2](bytes, offset, little_endian))
    if first < 0xD800 or first >= 0xE000:
        return (2, first)
    if first >= 0xDC00:
        return (2, -1)
    if remaining < 4:
        return (remaining, -1)
    var second = Int(_wide_unit[2](bytes, offset + 2, little_endian))
    if second < 0xDC00 or second >= 0xE000:
        return (2, -1)
    return (4, 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00))


def _utf32_scalar(
    bytes: Span[UInt8, _], offset: Int, little_endian: Bool
) -> Tuple[Int, Int]:
    var remaining = len(bytes) - offset
    if remaining < 4:
        return (remaining, -1)
    var unit = _wide_unit[4](bytes, offset, little_endian)
    if unit > 0x10FFFF or (unit >= 0xD800 and unit <= 0xDFFF):
        return (4, -1)
    return (4, Int(unit))


def _decode_wide[unit_width: Int](
    bytes: Span[UInt8, _],
    encoding: String,
    errors: String,
    *,
    little_endian: Optional[Bool] = None,
) raises -> String:
    comptime assert unit_width == 2 or unit_width == 4
    comptime little_endian_bom = UInt32(0xFFFE if unit_width == 2 else 0xFFFE0000)
    var offset = 0
    var read_little_endian: Bool
    if little_endian:
        read_little_endian = little_endian.value()
    else:
        var native_one = UInt16(1)
        read_little_endian = Pointer(to=native_one).unsafe_bitcast[UInt8]()[] == 1
        if len(bytes) >= unit_width:
            var marker = _wide_unit[unit_width](bytes, 0, little_endian=False)
            if marker == 0xFEFF or marker == little_endian_bom:
                read_little_endian = marker == little_endian_bom
                offset = unit_width

    var output = List[UInt8]()
    while offset < len(bytes):
        var width: Int
        var scalar: Int
        comptime if unit_width == 2:
            width, scalar = _utf16_scalar(bytes, offset, read_little_endian)
        else:
            width, scalar = _utf32_scalar(bytes, offset, read_little_endian)
        if scalar >= 0:
            _append_codepoint(output, scalar)
        elif errors == "strict":
            raise Error(String("UnicodeDecodeError: invalid ", encoding, " at byte ", offset))
        elif errors == "replace":
            _append_codepoint(output, 0xFFFD)
        offset += width
    return String(from_utf8=Span(output))


def decode_document(document: String, mode: String, encoding: String, errors: String) raises -> String:
    if mode == "content":
        return document
    if mode == "filename":
        with open(document, "r") as file:
            return _read_document(file, encoding, errors)
    check_document_input(mode, False)
    raise Error("ValueError: input must be content, filename or file")


def decode_document(document: FileHandle, mode: String, encoding: String, errors: String) raises -> String:
    check_document_input(mode, True)
    return _read_document(document, encoding, errors)


def check_document_input(mode: String, file_input: Bool, *, byte_input: Bool = False) raises:
    if byte_input and mode != "content":
        raise Error('ValueError: byte documents require input="content"')
    if file_input and mode != "file":
        raise Error('ValueError: open FileHandle documents require input="file"')
    if mode == "file" and not file_input:
        raise Error('ValueError: input="file" requires open FileHandle documents')


def _read_document(file: FileHandle, encoding: String, errors: String) raises -> String:
    var contents = List[UInt8]()
    while True:
        var chunk = file.read_bytes(65536)
        if len(chunk) == 0:
            break
        contents.extend(Span(chunk))
    return decode_bytes(Span(contents), encoding, errors)


def stop_word_set(option: Optional[String], custom: List[String]) raises -> Set[String]:
    var words = Set[String]()
    if option:
        if option.value() != "english" or len(custom) != 0:
            raise Error("ValueError: stop_words must be 'english' or a list of terms")
        comptime for i in range(len(ENGLISH_STOP_WORDS)):
            words.add(String(ENGLISH_STOP_WORDS[i]))
    else:
        for word in custom:
            words.add(word)
    return words^
