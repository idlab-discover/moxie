# Adapted from scikit-learn sklearn/feature_extraction/text.py.
# Copyright (c) scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause

from std.collections import Set
from std.io import FileHandle

from moxie.feature_extraction._stop_words import ENGLISH_STOP_WORDS
from moxie.feature_extraction._unicode_data import (
    ACCENT_CHARACTERS,
    ACCENT_OFFSETS,
    CASED_RANGES,
    CASE_IGNORABLE_RANGES,
    LOWERCASE_PAIRS,
    WHITESPACE_RANGES,
    WORD_RANGES,
)

comptime DEFAULT_TOKEN_PATTERN = "(?u)\\b\\w\\w+\\b"
comptime TextPreprocessor = def(String) thin raises -> String
comptime TextTokenizer = def(String) thin raises -> List[String]


def _read_codepoint(table: Span[UInt8, _], index: Int) -> Int:
    var value = 0
    for i in range(6 * index, 6 * (index + 1)):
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


def _skip_word_characters(bytes: Span[UInt8, _], start: Int, count: Int) -> Int:
    var offset = start
    for _ in range(count):
        # The caller located this word by iterating valid UTF-8 code points.
        var leading_byte = bytes[offset]
        if leading_byte < 0x80:
            offset += 1
        elif leading_byte < 0xE0:
            offset += 2
        else:
            offset += 3 if leading_byte < 0xF0 else 4
    return offset


def _append_nonempty_word_matches(
    document: String, start: Int, end: Int, length: Int,
    min_length: Int, max_length: Int, start_boundary: Bool, end_boundary: Bool,
    mut tokens: List[String], *, empty_before_match: Bool,
):
    if length < min_length:
        return
    var bytes = document.as_bytes()
    if end_boundary and length > max_length:
        if not start_boundary:
            # The leftmost match ending at the boundary is the longest suffix.
            var suffix = _skip_word_characters(bytes, start, length - max_length)
            tokens.append(String(document[byte=suffix:end]))
        return
    var offset = start
    var remaining = length
    while remaining >= min_length:
        var next_offset = end
        if remaining > max_length:
            next_offset = _skip_word_characters(bytes, offset, max_length)
        if empty_before_match:
            tokens.append(String())
        tokens.append(String(document[byte=offset:next_offset]))
        if start_boundary or remaining <= max_length:
            return
        offset = next_offset
        remaining -= max_length


def _append_word_matches(
    document: String, start: Int, end: Int, length: Int,
    min_length: Int, max_length: Int, start_boundary: Bool, end_boundary: Bool,
    mut tokens: List[String], *, lazy: Bool,
):
    if max_length == 0:
        # The trailing position is handled below, so only count earlier ones.
        var empty_count = 1 if start_boundary or end_boundary else length
        for _ in range(empty_count):
            tokens.append(String())
    else:
        if min_length == 0 and end_boundary and (lazy or length > max_length):
            # An empty match reaches the boundary at the start of the word.
            tokens.append(String())
        var min_nonempty = max(1, min_length)
        # With a trailing boundary, the leftmost nonempty match must reach
        # the end of the run even for a lazy quantifier.
        var match_limit = min_nonempty if lazy and not end_boundary else max_length
        _append_nonempty_word_matches(
            document, start, end, length, min_nonempty, match_limit,
            start_boundary, end_boundary, tokens,
            empty_before_match=lazy and min_length == 0 and not end_boundary,
        )
    if min_length == 0:
        tokens.append(String())


def _word_tokens(
    document: String, min_length: Int, max_length: Int, ascii_only: Bool,
    start_boundary: Bool, end_boundary: Bool, *, lazy: Bool,
) -> List[String]:
    var tokens = List[String]()
    var start = 0
    var offset = 0
    var length = 0
    for scalar in document.codepoints():
        var cp = Int(scalar)
        if (not ascii_only or cp < 128) and _is_word(cp):
            if length == 0:
                start = offset
            length += 1
        else:
            if length != 0:
                _append_word_matches(
                    document, start, offset, length, min_length, max_length,
                    start_boundary, end_boundary, tokens,
                    lazy=lazy,
                )
            elif min_length == 0 and not (start_boundary or end_boundary):
                tokens.append(String())
            length = 0
        offset += _utf8_width(cp)
    if length != 0:
        _append_word_matches(
            document, start, offset, length, min_length, max_length,
            start_boundary, end_boundary, tokens,
            lazy=lazy,
        )
    elif min_length == 0 and not (start_boundary or end_boundary):
        tokens.append(String())
    return tokens^


def _character_offsets(document: String) -> List[Int]:
    var offsets: List[Int] = [0]
    var offset = 0
    for cp in document.codepoints():
        offset += _utf8_width(Int(cp))
        offsets.append(offset)
    return offsets^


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
        if not 0 <= digit <= 9:
            raise Error("ValueError: token_pattern repetition must use decimal digits")
        if count > (max_repeat - digit) // 10:
            raise Error("ValueError: token_pattern repetition is too large")
        count = 10 * count + digit
    return count


def _word_pattern_lengths(body: String) raises -> Tuple[Int, Int]:
    if body == "\\w":
        return (1, 1)
    if body == "\\w+":
        return (1, Int.MAX)
    if body == "\\w?":
        return (0, 1)
    if body == "\\w*":
        return (0, Int.MAX)
    if body == "\\w\\w+":
        return (2, Int.MAX)
    if body.startswith("\\w{") and body.endswith("}"):
        var repetition = String(body[byte=3:body.byte_length() - 1])
        var bounds = repetition.split(",")
        if len(bounds) == 1:
            if bounds[0].byte_length() != 0:
                var lower = _repetition_bound(bounds[0].as_bytes())
                return (lower, lower)
        elif len(bounds) == 2:
            var lower = _repetition_bound(bounds[0].as_bytes())
            if bounds[1].byte_length() == 0:
                return (lower, Int.MAX)
            var upper = _repetition_bound(bounds[1].as_bytes())
            if upper < lower:
                raise Error("ValueError: token_pattern repetition bounds are reversed")
            return (lower, upper)
    raise Error("NotImplementedError: unsupported word token_pattern")


struct DocumentTokenizer(Copyable, Movable):
    var callback: Optional[TextTokenizer]
    var _min_length: Int
    var _max_length: Int
    var _ascii_only: Bool
    var _start_boundary: Bool
    var _end_boundary: Bool
    var _lazy: Bool

    def __init__(out self, callback: Optional[TextTokenizer]):
        self.callback = callback
        self._min_length = 2
        self._max_length = Int.MAX
        self._ascii_only = False
        self._start_boundary = True
        self._end_boundary = True
        self._lazy = False

    def __init__(out self, pattern: String) raises:
        self = Self(None)
        if pattern == DEFAULT_TOKEN_PATTERN:
            return
        self._ascii_only = pattern.startswith("(?a)")
        var flag_bytes = 4 if self._ascii_only or pattern.startswith("(?u)") else 0
        var expression = String(pattern[byte=flag_bytes:pattern.byte_length()])
        self._start_boundary = expression.startswith("\\b")
        self._end_boundary = expression.endswith("\\b")
        var start = 2 if self._start_boundary else 0
        var end = expression.byte_length() - (2 if self._end_boundary else 0)
        if end < start:
            raise Error("NotImplementedError: unsupported word token_pattern")
        var body = String(expression[byte=start:end])
        if body.startswith("(") and body.endswith(")"):
            var captured = String(body[byte=1:body.byte_length() - 1])
            body = captured^
        self._lazy = body.endswith("?") and body != "\\w?"
        if self._lazy:
            var quantified = String(body[byte=0:body.byte_length() - 1])
            body = quantified^
        var lengths = _word_pattern_lengths(body)
        self._min_length = lengths[0]
        self._max_length = lengths[1]

    def __call__(self, document: String) raises -> List[String]:
        if self.callback:
            return self.callback.value()(document)
        return _word_tokens(
            document, self._min_length, self._max_length, self._ascii_only,
            self._start_boundary, self._end_boundary,
            lazy=self._lazy,
        )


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
    if codec == "latin-1" or codec == "latin1" or codec == "iso-8859-1" or codec == "iso8859-1":
        var output = List[UInt8](capacity=len(bytes))
        for byte in bytes:
            _append_codepoint(output, Int(byte))
        return String(from_utf8=Span(output))
    if codec == "cp1252" or codec == "windows-1252" or codec == "1252":
        return _decode_cp1252(bytes, encoding, errors)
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
        raise Error(
            "NotImplementedError: text decoding supports UTF-8, UTF-8-SIG,"
            " UTF-16, UTF-32, ASCII, Latin-1 and Windows-1252"
        )
    return _decode_utf8(bytes, encoding, errors, ascii_only)


def _decode_cp1252(bytes: Span[UInt8, _], encoding: String, errors: String) raises -> String:
    # Microsoft CP1252 mapping v2.01. Zero marks an undefined entry in 0x80–0x9F.
    var extensions: Array[UInt16, 32] = [
        0x20AC, 0x0000, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
        0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x0000, 0x017D, 0x0000,
        0x0000, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
        0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x0000, 0x017E, 0x0178,
    ]
    var output = List[UInt8](capacity=len(bytes))
    for offset in range(len(bytes)):
        var codepoint = Int(bytes[offset])
        if 0x80 <= codepoint < 0xA0:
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
