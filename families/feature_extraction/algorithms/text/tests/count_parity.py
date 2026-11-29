"""Compare native count vectorization to the pinned sklearn text.py bodies."""

from contextlib import ExitStack
from codecs import BOM_UTF8, BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
import json
import re
import subprocess
import sys
import unicodedata
import warnings

import numpy as np
import sklearn.feature_extraction.text as sklearn_text

from parity import BUILD, MOXIE, REFERENCE, REVISION, compiler_command, pinned_definitions


HEADER = """from std.testing import assert_equal, assert_raises
from moxie.feature_extraction.text import CountVectorizer, strip_accents_ascii, strip_accents_unicode, strip_tags
from numojo import NDArray, Shape

def check[dtype: DType](actual: NDArray[dtype], shape: Shape, expected: List[Int]) raises:
    assert_equal(actual.shape, shape)
    for i in range(len(expected)):
        assert_equal(actual.unsafe_get(i), Int64(expected[i]).cast[dtype]())

def check_bytes(name: String, actual: String, expected: String) raises:
    var actual_bytes = actual.as_bytes()
    var expected_bytes = expected.as_bytes()
    if len(actual_bytes) != len(expected_bytes):
        raise Error(String(name, " output length differs from sklearn"))
    for i in range(len(expected_bytes)):
        if actual_bytes[i] != expected_bytes[i]:
            raise Error(String(name, " differs from sklearn at byte ", i))
"""

FILE_HELPER = """from std.io import FileHandle

def open_documents(inputs: List[Tuple[String, Int]]) raises -> List[FileHandle]:
    var documents = List[FileHandle](capacity=len(inputs))
    for entry in inputs:
        var file = open(entry[0], "r")
        _ = file.read_bytes(entry[1])
        documents.append(file^)
    return documents^
"""


ACCENT_CALLBACK = """def prefix_marker(document: String) raises -> String:
    return String("MARKER ", document)
"""


def prefix_marker(document):
    return "MARKER " + document


def file_fixtures(encoding, data=None):
    BUILD.mkdir(parents=True, exist_ok=True)
    # The UTF-8 document puts a multibyte character across a read boundary.
    if data is None:
        data = (
            [b" " * 65535 + b"\xc3\xa9clair tea \xe2\x82", b"Tea coffee", b"coffee caf\xc3\xa9"]
            if encoding == "utf-8"
            else [b"Coffee \xffTea", b"Tea coffee", b"\xffcaf\xe9 coffee"]
        )
    prefix = b"skipped term\n"
    documents = []
    for index, doc in enumerate(data):
        path = BUILD / f"open-doc-{encoding}-{index}.txt"
        path.write_bytes(prefix + doc)
        documents.append((str(path), len(prefix)))
    return documents[:2], documents[2:]


def reference_documents(stack, documents, file_input):
    if not file_input:
        return documents
    files = []
    for path, offset in documents:
        file = stack.enter_context(open(path, "rb"))
        file.seek(offset)
        files.append(file)
    return files


def document_expression(documents, file_input):
    value = literal(documents)
    return f"open_documents({value})" if file_input else value


def document_type(documents, file_input):
    if file_input:
        return "FileHandle"
    return "List[UInt8]" if isinstance(documents[0], bytes) else "String"


def reference_text():
    path = "sklearn/feature_extraction/text.py"
    git = ["git", "-C", str(REFERENCE)]
    assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == REVISION
    assert not subprocess.check_output([*git, "status", "--porcelain", "--", path])
    return pinned_definitions(
        path,
        {"CountVectorizer", "_VectorizerMixin", "_preprocess", "_analyze", "_check_stop_list",
         "_document_frequency", "_make_int_array", "strip_accents_ascii",
         "strip_accents_unicode", "strip_tags"},
        vars(sklearn_text).copy(),
    )


def literal(value):
    if value is prefix_marker:
        return "prefix_marker"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bytes):
        return literal(list(value))
    if isinstance(value, (list, tuple)):
        bracket = ("[", "]") if isinstance(value, list) else ("(", ")")
        return bracket[0] + ", ".join(map(literal, value)) + bracket[1]
    if isinstance(value, dict):
        return "{" + ", ".join(f"{literal(key)}: {index}" for key, index in value.items()) + "}"
    if isinstance(value, bool):
        return str(value)
    return repr(value)


def matrix(value):
    return f"Shape({value.shape[0]}, {value.shape[1]}), {literal(value.astype(int).ravel().tolist())}"


# The train corpus and pattern come from the pinned custom-token regression.
ORDINAL_PATTERN = r"[0-9]{1,3}(?:st|nd|rd|th)\s\b(\w{2,})\b"
ORDINAL_TRAIN = [
    "This is the 1st document in my corpus.",
    "This document is the 2nd sample.",
    "And this is the 3rd one.",
    "Is this the 4th document?",
]
ORDINAL_QUERY = ["4th DOCUMENT 3rd café 2nd x 1st one", "10th sample 1st  document", ""]


def mojo_case(index, reference, train, query, inspect=None, **options):
    file_input = options.get("input") == "file"
    with warnings.catch_warnings(), ExitStack() as stack:
        warnings.simplefilter("ignore", UserWarning)
        model = reference(**options)
        X = model.fit_transform(reference_documents(stack, train, file_input)).toarray()
        Y = model.transform(reference_documents(stack, query, file_input)).toarray()
    dtype = f"DType.{X.dtype}"
    args = []
    declarations = []
    for name, value in options.items():
        if name == "dtype":
            continue
        if isinstance(value, list):
            declarations.append(f"    var {name}: List[String] = {literal(value)}")
            args.append(f"{name}={name}^")
        elif isinstance(value, dict):
            declarations.append(f"    var {name}: Dict[String, Int] = {literal(value)}")
            args.append(f"{name}={name}^")
        else:
            code = literal(value)
            if name in ("analyzer", "stop_words"):
                code = f"String({code})"
            if name in ("min_df", "max_df") and isinstance(value, float):
                code = f"Float64({code})"
            args.append(f"{name}={code}")
    element = document_type(train, file_input)
    forms = [
        "@no_inline",
        f"def case_{index}() raises:",
        *declarations,
        f"    var model = CountVectorizer[{dtype}]({', '.join(args)})",
        f"    var docs: List[{element}] = {document_expression(train, file_input)}",
        f"    var query: List[{element}] = {document_expression(query, file_input)}",
        "    var X = model.fit_transform(docs)",
        f"    check[{dtype}](X, {matrix(X)})",
        f"    check[{dtype}](model.transform(query), {matrix(Y)})",
        *([f"    docs = {document_expression(train, file_input)}"] if file_input else []),
        f"    check[{dtype}](model.transform(docs), {matrix(X)})",
        f"    assert_equal(model.get_feature_names_out(), {literal(model.get_feature_names_out().tolist())})",
        f"    assert_equal(model.fixed_vocabulary_(), {model.fixed_vocabulary_})",
        "    var inverse = model.inverse_transform(X)",
    ]
    for row, expected in enumerate(model.inverse_transform(X)):
        forms.append(f"    assert_equal(inverse[{row}], {literal(expected.tolist())})")
    if file_input:
        with ExitStack() as stack:
            [file] = reference_documents(stack, query[:1], file_input)
            decoded = model.decode(file)
            assert file.read() == b"" and not file.closed
            file.seek(query[0][1])
            terms = model.build_analyzer()(file)
        forms.extend([
            f"    docs = {document_expression(train, file_input)}",
            "    _ = model.fit(docs)",
            f"    assert_equal(model.get_feature_names_out(), {literal(model.get_feature_names_out().tolist())})",
            f"    var files = {document_expression(query[:1], file_input)}",
            f"    assert_equal(model.decode(files[0]), {literal(decoded)})",
            "    assert_equal(len(files[0].read_bytes(1)), 0)",
            f"    files = {document_expression(query[:1], file_input)}",
            f"    assert_equal(model.build_analyzer()(files[0]), {literal(terms)})",
        ])
    elif element == "List[UInt8]":
        forms.extend([
            "    _ = model.fit(docs)",
            f"    check[{dtype}](model.transform(query), {matrix(Y)})",
        ])
        for row, doc in enumerate(query):
            forms.extend([
                f"    assert_equal(model.decode(Span(query[{row}])), {literal(model.decode(doc))})",
                f"    assert_equal(model.build_analyzer()(query[{row}]), "
                f"{literal(model.build_analyzer()(doc))})",
            ])
    elif inspect is not None:
        for doc in inspect:
            forms.append(
                f"    assert_equal(model.build_analyzer()({literal(doc)}), "
                f"{literal(model.build_analyzer()(doc))})"
            )
    return "\n".join(forms)


def unicode_case(reference):
    documents = [
        "ÉTÉ Straße ΜΑΪΟΣ ΟΣ ΟΣΑ ΟΣ'Α Ῥόδος",
        "Σ ΣA AΣ AΣA AΣ. AΣ.A AΣ' AΣ'B AΣ‐B AΣ\u0345B",
        "İSTANBUL CAFE\u0301 ÉTE\u0301 𐐀𐐁 𐒠𐒡",
        "🐈‍⬛ hy-phen 日本語 ⅣⅥ ²½ ๑๒ _ __ _A x_y ሀሁ",
        "A\t\tB\tC  D\u00a0E\u2028\u2029F\u2003F",
        "a b c d x", "", " 	",
    ]
    reference_analyzer = reference().build_analyzer()
    return "\n".join([
        "def unicode_edges() raises:",
        "    var model = CountVectorizer()",
        "    var preprocess = model.build_preprocessor()",
        "    var tokenize = model.build_tokenizer()",
        *[line for doc in documents for line in [
            f"    assert_equal(preprocess({literal(doc)}), {literal(doc.lower())})",
            f"    assert_equal(tokenize({literal(doc)}), {literal(re.findall(reference().token_pattern, doc))})",
            f"    assert_equal(model.build_analyzer()({literal(doc)}), {literal(reference_analyzer(doc))})",
        ]],
    ])


def accent_case(definitions):
    assert unicodedata.unidata_version == "16.0.0"
    # Distinguish adjacent results, including empty mappings. Check mixed
    # sequences separately to exercise canonical ordering across code points.
    scalars = "|".join(chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)
    sequences = "a\u0308\u0323|\u0301\u0323|ď\u0327|ﬁancé|ﷺ|한글 ㉮|ा️"
    text = scalars + "|" + sequences
    fixture = BUILD / "accent-input.txt"
    fixture.write_bytes(text.encode())
    forms = [
        "def accent_stripping() raises:",
        f'    var input = open({literal(str(fixture))}, "r").read()',
        f"    assert_equal(input.byte_length(), {fixture.stat().st_size})",
    ]
    for mode in ("ascii", "unicode"):
        name = f"strip_accents_{mode}"
        expected = BUILD / f"accent-{mode}.txt"
        expected.write_bytes(definitions[name](text).encode())
        forms.extend([
            f'    var {mode}_expected = open({literal(str(expected))}, "r").read()',
            f"    assert_equal({mode}_expected.byte_length(), {expected.stat().st_size})",
            f'    check_bytes("{name}", {name}(input), {mode}_expected)',
            f'    assert_equal({name}(""), "")',
        ])
    return "\n".join(forms)


def latin1_byte_range(reference):
    data = bytes(range(256))
    decoded = reference(encoding="latin-1").decode(data)
    expected = BUILD / "latin1-byte-range.txt"
    expected.write_bytes(decoded.encode())
    return "\n".join([
        "def latin1_bytes() raises:",
        f"    var data: List[UInt8] = {literal(data)}",
        f'    var expected = open({literal(str(expected))}, "r").read()',
        '    var actual = CountVectorizer(encoding="ISO_8859_1").decode(Span(data))',
        '    check_bytes("Latin-1 byte range", actual, expected)',
    ])


DECODING_CHECKS = """@no_inline
def check_decoding(encoding: String, errors: String, data: List[UInt8], expected: List[UInt8]) raises:
    var actual = CountVectorizer(encoding=encoding, decode_error=errors).decode(Span(data))
    check_bytes(String(encoding, " ", errors), actual, String(from_utf8=Span(expected)))

@no_inline
def check_decoding_error(encoding: String, data: List[UInt8], offset: Int) raises:
    with assert_raises(contains=String("UnicodeDecodeError: invalid ", encoding, " at byte ", offset)):
        _ = CountVectorizer(encoding=encoding).decode(Span(data))
"""


def wide_decode_cases(reference):
    forms = [DECODING_CHECKS, "def wide_decoding() raises:"]
    fixtures = {
        2: (
            ([], b""), ([], b"\xff"),
            ([0x0041, 0x0000, 0xFEFF, 0xFFFE, 0xD800, 0xDC00, 0xDBFF, 0xDFFF], b""),
            ([0x0041, 0xDC00, 0x0042], b""), ([0xD800, 0x0042], b""),
            ([0xD800, 0xD83D, 0xDE00], b""), ([0xD800], b""), ([0xD800], b"\xff"),
            ([0xDC00], b"\xff"),
        ),
        4: (
            ([], b""), ([], b"\xff"), ([], b"\x00\x00"), ([], b"\x00\x00\xfe"),
            ([0, 0xD7FF, 0xE000, 0xFEFF, 0xFFFE, 0xFFFF, 0x10000, 0x10FFFF], b""),
            ([0xFEFF, 0xFEFF, 0x0041], b""),
            ([0x0041, 0xD800, 0xDFFF, 0x0042], b""),
            ([0x110000, 0xFFFFFFFF, 0x0041], b"\xff"),
            ([0x0041], b"\x00\x00"),
            ([0x1F600, 0x0041], b"\x01\xf6\x00"),
        ),
    }
    comparisons = {}
    for width, suffix, endian, bom in (
        (2, "le", "little", BOM_UTF16_LE), (2, "be", "big", BOM_UTF16_BE),
        (4, "le", "little", BOM_UTF32_LE), (4, "be", "big", BOM_UTF32_BE),
    ):
        bits = 8 * width
        comparisons.setdefault(bits, 0)
        for units, tail in fixtures[width]:
            payload = b"".join(unit.to_bytes(width, endian) for unit in units) + tail
            encodings = [(f"UTF_{bits}_{suffix.upper()}", payload), (f"utf-{bits}", bom + payload),
                         (f"utf-{bits}{suffix}", bom + payload)]
            if endian == sys.byteorder:
                encodings.append((f"utf{bits}", payload))
            for encoding, data in encodings:
                for errors in ("strict", "ignore", "replace"):
                    comparisons[bits] += 1
                    try:
                        expected = reference(encoding=encoding, decode_error=errors).decode(data)
                    except UnicodeDecodeError as error:
                        forms.append(
                            f'    check_decoding_error("{encoding}", {literal(data)}, {error.start})'
                        )
                    else:
                        # Mojo source literals cannot represent all these code points directly.
                        forms.append(
                            f'    check_decoding("{encoding}", "{errors}", '
                            f'{literal(data)}, {literal(expected.encode())})'
                        )
    return "\n".join(forms), comparisons


def windows_decode_cases(reference, codepage, invalid):
    forms = [f"def cp{codepage}_decoding() raises:"]
    all_bytes = bytes(range(256))
    defined = all_bytes.translate(None, invalid)
    for encoding in (f"cp{codepage}", f"WINDOWS_{codepage}", str(codepage)):
        for errors in ("strict", "ignore", "replace"):
            decoder = reference(encoding=encoding, decode_error=errors)
            data = defined if errors == "strict" else all_bytes
            expected = decoder.decode(data).encode()
            forms.append(
                f'    check_decoding("{encoding}", "{errors}", '
                f'{literal(data)}, {literal(expected)})'
            )
        for byte in invalid:
            data = b"\xe9" + bytes([byte]) + b"A"
            try:
                reference(encoding=encoding).decode(data)
            except UnicodeDecodeError as error:
                forms.append(
                    f'    check_decoding_error("{encoding}", {literal(data)}, {error.start})'
                )
            else:
                raise AssertionError(f"{encoding} accepted undefined byte 0x{byte:02x}")
    return "\n".join(forms), len(forms) - 1


WINDOWS1251_DOCS = (
    "ЧАЙ ҐАНОК 10 €".encode("cp1251"),
    "чай кава".encode("cp1251") + b"\x98" + "їжак".encode("cp1251"),
    "КАВА їжак — чай".encode("cp1251"),
)


def windows1251_count_cases(reference, start):
    train = list(WINDOWS1251_DOCS[:2])
    query = list(WINDOWS1251_DOCS[2:])
    paths = []
    for index, data in enumerate(WINDOWS1251_DOCS):
        path = BUILD / f"count-windows-1251-{index}.txt"
        path.write_bytes(data)
        paths.append(str(path))
    return [
        mojo_case(start, reference, train, query, inspect=train + query,
                  encoding="1251", decode_error="ignore"),
        mojo_case(start + 1, reference, paths[:2], paths[2:], inspect=paths,
                  input="filename", encoding="WINDOWS_1251", decode_error="replace",
                  analyzer="char", ngram_range=(1, 2)),
    ]


WILDCARD_DOCS = ["", "\n", "\n\n", "Aé😀\r\n", "x.y\nÉ😀\n", "\u2028", "é\n4z"]
WILDCARD_PATTERNS = (
    r".", r"(?s).", r"(.*?)", r"(?s)(.*?)", r"(.{2,3})",
    r"^(.*?)$", r"(?m)^(.*?)$", r"(?sm)^(.+?)$",
    r"(?m)(?s)\A(.*)\z", r"(?m)\A(.+)\Z", r"(?asm)(\w.+?)$",
    r"(?u)(?sm)(\w.+?)$", r"(?s)[.]\.(.)",
)


def wildcard_count_cases(reference, start):
    # Include literal dots followed by a newline so the last fixture can match.
    docs = WILDCARD_DOCS + ["..\n"]
    return [
        mojo_case(start + i, reference, docs, docs[::-1], inspect=docs,
                  token_pattern=pattern, lowercase=False, ngram_range=(1, 2))
        for i, pattern in enumerate(WILDCARD_PATTERNS)
    ]


LITERAL_ESCAPE_DOCS = [
    "Aaa Z café café é ê ë 日 😀😀 ! #", "A1\tB2\r\nC3\nD4 é-猫 😀",
    "@mail #tag ?end . [a] é 日", "Aa\tÆ\næ 😀 Z9 q é7 ÿ", "",
]
LITERAL_ESCAPE_PATTERNS = (
    r"(\x41\w*)", r"[\u00E9-\u00eb]+", r"(\U0001F600+)",
    r"(?a)(\u00E9+)", r"[\x41-\132]+", r"(?:\x41|\u00e9)\w*",
    r"(\141+)", r"[\11\12\15]+", r"[\t\n\r]+",
    r"(?:\x5B|\?)(\w+)", r"(\#\w+)", r"(\é+)", r"(\x41\061\t)", r"\3517", r"[\377]+",
)


def literal_escape_count_cases(reference, start):
    return [
        mojo_case(start + i, reference, LITERAL_ESCAPE_DOCS, LITERAL_ESCAPE_DOCS[::-1],
                  inspect=LITERAL_ESCAPE_DOCS, token_pattern=pattern,
                  lowercase=False, ngram_range=(1, 2))
        for i, pattern in enumerate(LITERAL_ESCAPE_PATTERNS)
    ]


ALTERNATION_DOCS = ["ab a aa 123 café 😀", "éé ٣𝟘 |a|| #x", "ab\nABC\n42\n", ""]
TOP_LEVEL_PATTERNS = (
    r"a|ab", r"ab|a", r"\w+|\d+", r"\d+|\w+",
    r"(?a)\d+|\w+|é+", r"(?m)^[A-Z]+$|^\d+$",
    r"a|(\d+)|é+", r"(\d+)|a|é+", r"ab|()a", r"(?:ab|a)b|\d+",
    r"\||[|]a", r"[|]a|\|", r"\A|\b|\w+", r"a|",
    r"|a|ab", r"a*?|ab", r"a*?|(\w+)", r"\x61|\u00e9|\U0001F600",
)


def top_level_alternation_count_cases(reference, start):
    return [
        mojo_case(start + i, reference, ALTERNATION_DOCS, ALTERNATION_DOCS[::-1],
                  inspect=ALTERNATION_DOCS, token_pattern=pattern,
                  lowercase=False, ngram_range=(1, 2))
        for i, pattern in enumerate(TOP_LEVEL_PATTERNS)
    ]


EMPTY_MATCH_DOCS = ["ab a aa é猫", "a\nb\n", "\né\n", "", "  😀"]
EMPTY_MATCH_PATTERNS = (
    "", r"(?u)", r"\b", r"(?a)\b", r"\B", r"\A\z", r"(?m)^|$",
    r"\A|\Z", r"|", r"()", r"(\b)", r"(?:)", r"(?:|a)", r"(?:a|)",
    r"(?:|a)(b?)", r"((?:|a))b??", r"(?:|a)(\w*?)", r"(?:|a)(?:|b)",
    r"(?:a|)b", r"(?m)^(?:|a)", r"(?:|é猫)|(\w+)",
)


def empty_match_count_cases(reference, start):
    return [
        mojo_case(start + i, reference, EMPTY_MATCH_DOCS, EMPTY_MATCH_DOCS[::-1],
                  inspect=EMPTY_MATCH_DOCS, token_pattern=pattern, lowercase=False)
        for i, pattern in enumerate(EMPTY_MATCH_PATTERNS)
    ]


GROUPED_ALTERNATION_DOCS = [
    "", "ab abb 42b aaab", "aaabc aaac ééc", "αβ3 ٣𝟘 😀",
    "ab\nABC\n42\néé\n", "#123 #cat #é", "| (ab) a!",
]
GROUPED_ALTERNATION_PATTERNS = (
    r"(?:[a-z]+|\d+)", r"((?:ab|\d+)|a+)b", r"(?:a+(b)|(?:a+|é+))c",
    r"(?:a+?|ab)!", r"(?:a+|a)ab", r"(?:(\b)|(?:a+?|é+))b??",
    r"(?:|\d+)(\w*?)", r"(?:a*?|\d*)(?:b??|é+)", r"(?:|(?:|a+?))",
    r"(?m)^(?:[A-Z]+|é+|\d+)$", r"(?a)(?:\w{2,}|\d+|[α-β]+)",
    r"(?:\A|(?:^|\b))(\w+|😀)", r"(?:\A\Z|\w+)",
    r"#(?:\d{2,3}|(\w+))", r"(?:\(|[|])[ab]+?",
    r"(?:(?:[|]|\()ab|\d+)b?", r"(?:(?:\w|é)|(?:\W|\s))",
)


def grouped_alternation_count_cases(reference, start):
    return [
        mojo_case(start + i, reference, GROUPED_ALTERNATION_DOCS, GROUPED_ALTERNATION_DOCS[::-1],
                  inspect=GROUPED_ALTERNATION_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(GROUPED_ALTERNATION_PATTERNS)
    ]


OPTIONAL_GROUP_DOCS = GROUPED_ALTERNATION_DOCS + ["abb ab aab b éb ééb", "aé"]


def optional_group_count_cases(reference, start):
    patterns = (
        r"(ab)?b", r"(ab)??b", r"(ab){0}b", r"(ab){1}?b",
        r"((?:a|ab){0,1})b", r"((?:ab|a){,1}?)b", r"(?:a|é)??",
        r"(?:(a)|é)?b", r"(?:(a)?|é){,1}?b", r"(?:(a)|)??",
        r"(?m)(?:^)?(\w+)$", r"(?:\A\z)?", r"(?:\d+)?(\w+)",
        r"(?:(a){0}|é)b", r"(?:(a)|b){0,0}|é", r"(?:(?:a|é)?b){1,1}",
        r"(?:)?", r"(?:é|a+)?(?:b|c)??",
    )
    return [
        mojo_case(start + i, reference, OPTIONAL_GROUP_DOCS, OPTIONAL_GROUP_DOCS[::-1],
                  inspect=OPTIONAL_GROUP_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(patterns)
    ]


FIXED_GROUP_DOCS = OPTIONAL_GROUP_DOCS + [
    "aabb aab ababb", "aé éa éé", "éabaéaa", "ababaa", "ab", "aa", "a", "",
]
FIXED_GROUP_PATTERNS = (
    r"(ab|a){2}b", r"(ab|a){2,2}?b", r"(?:(a)|é){2}", r"(a|é){2,2}",
    r"((?:|a)){2}", r"(?:|a){2}", r"((?:|a)){2}a", r"(?:a?){2}",
    r"(?:é(?:ab|a){2}){2}", r"((?:a|b){2}){2}", r"((?:a|b){2,2})",
    r"(?:(a)|){3}", r"(?:(){2}){2}", r"(?:\A\z){3}|[ab]", r"(?:\b){3}",
    r"((?:a+?|é){2})b", r"(?:(a)?b?){2}", r"((?:ab|é){2})|a",
)


def fixed_group_count_cases(reference, start):
    return [
        mojo_case(start + i, reference, FIXED_GROUP_DOCS, FIXED_GROUP_DOCS[::-1],
                  inspect=FIXED_GROUP_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(FIXED_GROUP_PATTERNS)
    ]


BOUNDED_GROUP_DOCS = FIXED_GROUP_DOCS + ["aaaaa!", "aaaaaa", "aééa!", "é😀é😀", "b\na\n"]
BOUNDED_GROUP_PATTERNS = (
    r"(ab|a){2,4}b", r"(ab|a){2,4}?b", r"(?:aa|a){2,3}", r"(?:a|aa){2,3}?",
    r"(?:(a)|é){1,3}", r"(?:(a)|é){1,3}?", r"(é|😀){,3}", r"(é|😀){0,3}?",
    r"((?:a|é){0,3}?)", r"(?:(?:a|é){1,2}b?){2,3}", r"(?:a?(?:b|é)){1,3}",
    r"(?m)(?:^a\n){,2}", r"(?x)(?a:\w){2,3} | (?u:é){,2}?",
    r"(?:a){0,4294967294}", r"(?:a){4294967293,4294967294}|b",
    r"(?:a|é){0,2}?(?:a|é)?", r"(?:a|é){0,2}(?:a|é)?",
)
INVALID_BOUNDED_GROUP_PATTERNS = (
    r"(ab){4,2}", r"(?:é){2,4294967295}", r"(?:a){2,4}??",
)


def bounded_group_count_cases(reference, start):
    for pattern in INVALID_BOUNDED_GROUP_PATTERNS:
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except (re.PatternError, OverflowError):
            pass
        else:
            raise AssertionError(f"Reference accepted invalid group repetition in {pattern!r}")
    return [
        mojo_case(start + i, reference, BOUNDED_GROUP_DOCS, BOUNDED_GROUP_DOCS[::-1],
                  inspect=BOUNDED_GROUP_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(BOUNDED_GROUP_PATTERNS)
    ]


UNBOUNDED_GROUP_DOCS = BOUNDED_GROUP_DOCS + ["aé", "abababbbc", "éaéaéa", "a\na\n"]


def unbounded_group_count_cases(reference, start):
    patterns = (
        r"(a|é)+", r"(a|é)+?", r"(?:a|é)*", r"(?:a|é)*?",
        r"(ab|a){2,}b", r"(ab|a){2,}?b", r"(?:aa|a){,}",
        r"(?:(a)|é)+", r"((?:a|é)*?)", r"(?:(?:a|é)+b?)+",
        r"(?m)(?:^a\n)+", r"(?:(?a:\w)|(?u:é)){2,}",
        r"(?:a){4294967294,}|é", r"(?:(?:a?|é)b)*",
    )
    return [
        mojo_case(start + i, reference, UNBOUNDED_GROUP_DOCS, UNBOUNDED_GROUP_DOCS[::-1],
                  inspect=UNBOUNDED_GROUP_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(patterns)
    ]


LOOKAHEAD_DOCS = [
    "", "abc ab ac aaa aa a", "éa éé a😀 😀é", "a\na\nb\n",
    "skip: keep: omit", "aé éa é", "a ab b", "c cat catch",
]


def lookahead_count_cases(reference, start):
    patterns = (
        r"\b(?!skip:)[a-z]+(?=:)", r"(?=([a-z]{2}))", r"(?=(a+))a",
        r"(?=(a+))|a", r"(?!(a)b)a|b", r"(?=(a))b|a", r"(?!(a))a|a",
        r"(?:(?=(a))a|é)+", r"((?=a)a|é)+", r"(?:(?=(a))|é){2}",
        r"(?=(?:a|é))(?!(?:ab|éé)).", r"(?m)(?=^a$)a", r"(?=)|a",
        r"(?x)(?= (?a:\w) | é) .", r"(?!(?=ab))a", r"(?=a)?é",
        r"(?=a|b)(?!a)b", r"(?=(a*?))a",
    )
    return [
        mojo_case(start + i, reference, LOOKAHEAD_DOCS, LOOKAHEAD_DOCS[::-1],
                  inspect=LOOKAHEAD_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(patterns)
    ]


LOOKBEHIND_DOCS = LOOKAHEAD_DOCS + [
    "aaab éébb Ééaa", "😀😀𐐀a", "ab: or éé: a\nb",
]
ATOMIC_GROUP_DOCS = LOOKBEHIND_DOCS + [
    "ab abb aéb aab", "b a !!!", "abbb aaaa", "ééa éa aé éé", "babb bba",
]


def atomic_group_count_cases(reference, start):
    patterns = (
        r"(?>ab|a)b", r"(?>a|ab)b", r"(?>a+)a|!", r"(?>a+?)a",
        r"(?>a??)a", r"(?>|a)b?", r"(?>|a)b??", r"(?>a*?)|a",
        r"(?>)", r"(?>(a|é)+)b", r"((?>a|é)+)b", r"(?>((?:a|é)+))b",
        r"(?>(?:(a)|é)){2,3}", r"(?>ab|a)?b", r"(?>(?>ab|a)b|a)b",
        r"(?>(?:aa|ab|a){2})", r"(?>(?=(a)))a?", r"(?>(?<=([a-z]{2})))",
        r"(?<=(?>ab|éé))\w", r"(?x)(?> (?a:\w) | é ) +",
    )
    for pattern in (r"(?>ab", r"(?>(a))(b)", r"(?<=(?>ab|a))b"):
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except (re.PatternError, ValueError):
            pass
        else:
            raise AssertionError(f"Reference accepted invalid atomic pattern {pattern!r}")
    return [
        mojo_case(start + i, reference, ATOMIC_GROUP_DOCS, ATOMIC_GROUP_DOCS[::-1],
                  inspect=ATOMIC_GROUP_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(patterns)
    ]


POSSESSIVE_DOCS = [
    "", "aba aa", "ab abb aéb aab", "aé", "aaaaé😀😀é",
    "a:b:: a+b !", "ééa éa aé éé", "a\na\nb\n",
]


def nullable_group_count_cases(reference, start):
    patterns = (
        r"(a?)*", r"(a?)*?", r"(a?)+", r"(a?)+?",
        r"(a?){2,4}", r"(a?){2,4}?", r"(a?){2,}", r"(a?){2,}?",
        r"(?:a|){0,3}", r"(?:a|){0,3}?", r"(?:|a)*b|é", r"(?:|a)*?b|é",
        r"(?:|a){0,3}b|é", r"(?:|a){0,3}?b|é",
        r"(?:(a)|é|){2,4}", r"(?:(a)|é|){2,4}?",
        r"(?:(a)|é|){2,4}b|😀", r"(?:(a)|é|){2,4}?b|😀",
        r"(?:(?:a?){1,2}|é)+?b|😀", r"(?:(?>|a)|é)*b|😀",
        r"(?:(?=([a-z]))){2,4}", r"(?:(?=([a-z]))){2,4}?",
        r"(?:(?<=(.))){0,3}", r"(?<=(?:^){1,3})a|é",
        r"(?:^){2,}", r"(?:^){2,}?", r"(?:|a){0,4294967294}b|é",
    )
    return [
        mojo_case(start + i, reference, POSSESSIVE_DOCS, POSSESSIVE_DOCS[::-1],
                  inspect=POSSESSIVE_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(patterns)
    ]


def possessive_count_cases(reference, start):
    patterns = (
        r"a*+a|b", r"a++a|b", r"a?+a|b", r"[é😀]{1,2}+é|a",
        r"\w{2}+|.", r"(?x) a {,3}+ a | \+", r"(?s:.{2,}+)a|!",
        r"(a|ab){2}+", r"(ab|a){2,}+b|é", r"(ab|a)?+b",
        r"(?:(a)|é){1,3}+", r"(?:(a)|é)++", r"(a?)*+", r"(a?){2,4}+",
        r"(?:|a)++|a", r"(?=([a-z]))*+|.", r"(?<=a{2}+)b|a",
        r"(?:(?>ab|a)|é)++b|!", r"(){5,}+|", r"(a){0}+|b",
        r"(?:a){4294967294,}+|b", r"(?:(a)|(?=é)){0,2}+é?",
        r"(?:(?:a|é){1,2}+b?){2,3}+", r"(?:(?:a|é)*+|b)?+c|!",
    )
    for pattern in (r"a*+?", r"(a)+++", r"(?x)a* +", r"(a){3,2}+", r"a{2}++"):
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except re.PatternError:
            pass
        else:
            raise AssertionError(f"Reference accepted invalid possessive pattern {pattern!r}")
    return [
        mojo_case(start + i, reference, POSSESSIVE_DOCS, POSSESSIVE_DOCS[::-1],
                  inspect=POSSESSIVE_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(patterns)
    ]


INVALID_LOOKBEHIND_PATTERNS = (
    r"(?<=a+", r"(?<!a", r"(?<a)", r"(?<=(a))(b)",
    r"(?<=a+)", r"(?<!a|bc)", r"(?<=(?:ab)?c)d",
    r"(?<=(?:ab){4294967294})",
)


def lookbehind_count_cases(reference, start):
    for pattern in INVALID_LOOKBEHIND_PATTERNS:
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except (re.PatternError, ValueError, OverflowError):
            pass
        else:
            raise AssertionError(f"Reference accepted invalid lookbehind in {pattern!r}")
    patterns = (
        r"(?<=(.))", r"(?<!é).", r"(?<=(a))|a",
        r"(?<=(?:ab|éé))\w*|c", r"(?<=a{2}|é{2,2}?)b|c",
        r"(?<=a{0,0}a)b", r"(?<=(?:a*){0}a)b", r"(?<=\b)a",
        r"(?<=)|a", r"(?<=^)|a", r"(?m)(?<=^a)a*",
        r"(?<=a(?=b))b", r"(?=(?<=a)b)b", r"(?<=(?<!é)a)b",
        r"(?<=(?a:\w))(?u:\w)", r"(?x)(?<! ab | éé ) \w+",
        r"(?<!(a))b|a", r"(?<=(a))b|a", r"(?:(?<=(a))b|é)+",
        r"(?<=(a)){2}b|é",
        r"(?<=a{4294967294}b)|é", r"(?<!a{4294967294}b).",
    )
    return [
        mojo_case(start + i, reference, LOOKBEHIND_DOCS, LOOKBEHIND_DOCS[::-1],
                  inspect=LOOKBEHIND_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(patterns)
    ]


VERBOSE_DOCS = [
    "", "aaa b a", "a # bbb a#b", "猫ab# : cd:", "# # # ", "abbb abc",
    "éé 42 é", "éé\nx # \n𐐀", "a\tb\na\rb", "a\u00a0b", "a  b", "x\ny",
]
VERBOSE_PATTERNS = (
    "(?x) # enable ASCII classes\n (?a) ([\\w# ] +?) \\s* :",
    r"(?x: a (?-x: # ) (?x: b + ))",
    r"(?# leading)(a(?# escaped \) close)+)",
    r"(?x) \# \  [# ]",
    "(?x) (?:ab|é) # before fixed repetition\n {2} | a",
    "(?x) (?:b|) # before greedy optional\n ? a",
    "(?x) (?:a|é) \t??",
    "(?x) a # escaped newline \\\n b is commented\n b",
    "(?x) a \t\v\f\r\n b | a\u00a0b",
    "(?x) a\\\nb | a\\tb",
    r"(?x) [ #\t]+ | [^ #]+",
    "(?x) # everything",
    r"(?xm) ^ (?: \w+ | \# ) $",
    r"(?xs) (?-x: . ) | .",
    r"(?x) (?:a(?:b | )) # trailing comment",
    r"(?# note)(?x) (?:a|é) (?# note) ??",
)


def verbose_count_cases(reference, start):
    return [
        mojo_case(start + i, reference, VERBOSE_DOCS, VERBOSE_DOCS[::-1],
                  inspect=VERBOSE_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(VERBOSE_PATTERNS)
    ]


SCOPED_FLAG_DOCS = [
    "", "abé écd猫 _é", "éa é猫", "éab", "é # 12 猫 # ٣",
    "x\na\nb\n", "a\nb", "a \t\u00a0\u001c٣2", "é\n猫\n",
]
SCOPED_FLAG_PATTERNS = (
    r"(?a:(\b\w+\b))(?u:\w+)",
    r"(?a)(?u:\w+)\w",
    r"(?a:\B)\w|(?u:\b)\w",
    r"(?m)(?-m:^a$)|^b$",
    r"(?s)(?-s:.)|.",
    r"(?sm-x:^(.+?)$)",
    r"(?xu: [\w]+ (?-x: # ) (?a:\d+) )",
    r"(?a:[^\W]+|[\D_])|(?u:[\s\d]+)",
    r"(?a:\s+)|(?u:\s+)",
    r"(?a:(?:\w|(?u:\w)){2})(?:\w)?",
    r"(?s:\A(?:.){2})|(?m:^\w+$)|\w\z",
    r"(?a:\b)|(?u:\B)|\w",
    r"(?a:(?u:\b)\B)\w|\w+",
    r"(?sx: a . (?-sx: [ ] . ) ) | \w+",
)
INVALID_SCOPED_FLAG_PATTERNS = (
    "(?au:a)", "(?-a:a)", "(?-u:a)", "(?m-m:a)", "(?m-:a)", "(?-:a)", "(?m :a)",
)


def scoped_flag_count_cases(reference, start):
    for pattern in INVALID_SCOPED_FLAG_PATTERNS:
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except re.PatternError:
            pass
        else:
            raise AssertionError(f"Reference accepted invalid scoped flags in {pattern!r}")
    return [
        mojo_case(start + i, reference, SCOPED_FLAG_DOCS, SCOPED_FLAG_DOCS[::-1],
                  inspect=SCOPED_FLAG_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(SCOPED_FLAG_PATTERNS)
    ]


IGNORE_CASE_DOCS = [
    "Café CAFÉ café CAFE CaFé", "Iiİı KkK Ssſ Éé",
    "Σσς Μμµ Ιιι\u0345 ẞß SS ss", "𐐀𐐁𐐨𐐩 😀 ٣ 3",
    "prefixCaFé PREFIXCAFE caféxyz CAFÉXYZ XYZ", "Éé aA Aa AA Cafe\u0301 ŉʼ",
]
IGNORE_CASE_PATTERNS = (
    r"(?i)(café)",
    r"(?ui)\b[a-z]+\b",
    r"(?ai)\b[a-z]+\b",
    r"(?ai)[éÉ]+|(?ui:é+)",
    r"(?i)[^iſkÉ\d\s]+",
    r"(?i)[S-Z\d_]+",
    r"(?i)[Μ-Ω\u0345]+",
    r"(?i)(?:σ|µ|ß|i)+",
    r"(?i)[𐐀-𐐁]+",
    r"(?i)[\u0130-\U00010401]+",
    r"(?i)[\u021f-\U00010d63]",
    r"(?i)(?<=prefix)(café)(?!xyz)|(?-i:XYZ)",
    r"(?ai)(?u:[a-z]+)(?-i:[a-z]+)",
    r"(?ix: ca f é ) | (?i: [a-z] (?-i: [a-z] ) )",
    r"(?i)(?a:[i])|(?a-i:[i])|[i]",
    r"(?i)\w+|[\W\d]",
)


def ignore_case_count_cases(reference, start):
    return [
        mojo_case(start + i, reference, IGNORE_CASE_DOCS, IGNORE_CASE_DOCS[::-1],
                  inspect=IGNORE_CASE_DOCS, token_pattern=pattern, lowercase=False,
                  ngram_range=(1, 2))
        for i, pattern in enumerate(IGNORE_CASE_PATTERNS)
    ]


def main():
    definitions = reference_text()
    reference = definitions["CountVectorizer"]
    train = ["Tea tea steep; Café", "Café COFFEE and the tea", "coffee tea latte tea", "the and"]
    query = ["TEA tea Latte latte", "unknown", "Café; and the"]
    settings = [
        {}, {"lowercase": False}, {"binary": True}, {"stop_words": "english"},
        {"stop_words": ["tea", "and"], "ngram_range": (1, 2)},
        {"ngram_range": (2, 3)}, {"min_df": 2}, {"min_df": 0.5},
        {"max_df": 2}, {"max_df": 0.5}, {"max_features": 2},
        {"vocabulary": ["tea", "Café", "absent"]},
        {"vocabulary": {"tea": 2, "café": 0, "absent": 1}}, {"dtype": np.float32},
        {"dtype": np.float64},
    ]
    cases = [mojo_case(i, reference, train, query, inspect=query, **options)
             for i, options in enumerate(settings)]
    word_train = ["a ab abc abcd abcde", "a日 Aélan Ⅳ ½ __ a_b", "ÉTÉ e\u0301té 𐐀𐐁 x_y"]
    word_query = ["abcde abcd abc ab a", "_ a_b éè é²", "😊abc😊 xyz", ""]
    for pattern in (r"\b\w\b", r"\b\w+\b", r"(?u)\b\w{003}\b", r"\b\w{3,}\b",
                    r"(?u)\b\w{2,4}\b", r"(?a)\b\w{1,3}\b", r"(?a)\b\w\w+\b"):
        cases.append(mojo_case(
            len(cases), reference, word_train, word_query, inspect=word_train + word_query,
            token_pattern=pattern, stop_words=["abc"], ngram_range=(1, 2),
        ))
    split_train = ["a ab abc abcde abcdef abcdefg", "a日ǆé𐐀日² _a_b_", "abcédeféghij"]
    split_query = ["", "😊", "é𐐀日", "abé𐐀日abǆ", "éabcdefghij", "abcde "]
    for pattern in (
        r"\w", r"\w{3}", r"\w{2,4}", r"\b\w{2,4}", r"\w{2,4}\b",
        r"\b(\w{2,4})", r"(\w{2,4})\b", r"\b(\w{2,4})\b",
        r"(?a)(\w{2,4})", r"(?a)\w{2,4}\b", r"(?u)(\w{3,})",
    ):
        cases.append(mojo_case(
            len(cases), reference, split_train, split_query, inspect=split_train + split_query,
            token_pattern=pattern, stop_words=["abcd"], ngram_range=(1, 2),
        ))
    optional_docs = ["", "😊", "é", " a äbc 日_ !!", "é𐐀日 é𐐀日", "abÉ ! x"]
    for repetition in ("?", "*", "{0}", "{0,}", "{0,2}", "{,2}", "{,}"):
        for leading, trailing in (("", ""), (r"\b", ""), ("", r"\b"), (r"\b", r"\b")):
            flag = "(?a)" if repetition == "{,2}" else "(?u)"
            cases.append(mojo_case(
                len(cases), reference, optional_docs, optional_docs, inspect=optional_docs,
                token_pattern=rf"{flag}{leading}(\w{repetition}){trailing}",
                ngram_range=(1, 2),
            ))
    lazy_docs = optional_docs + ["abcdef abcd abc ab a", "abécd", "a-b_c"]
    for body in (
        r"\w+?", r"\w\w+?", r"(\w??)", r"\w*?", r"\w{2,4}?", r"\w{2,}?",
        r"\w{2}?", r"\w{0}?", r"(\w{,2}?)", r"\w{,}?",
    ):
        for leading, trailing in (("", ""), (r"\b", ""), ("", r"\b"), (r"\b", r"\b")):
            flag = "(?a)" if body == r"(\w{,2}?)" else "(?u)"
            cases.append(mojo_case(
                len(cases), reference, lazy_docs, word_query, inspect=lazy_docs + word_query,
                token_pattern=f"{flag}{leading}{body}{trailing}", ngram_range=(1, 2),
            ))
    class_docs = [
        "", "ab ABC-123 x_y - abc---ß", "éab 12ab a-b_",
        "éé 𐐀日😊_ -- ab", "]a^z[\\b-? (a)", "ÉβγδΩ 猫😺😻 ézà",
    ]
    for pattern in (
        r"[A-Za-z]+", r"[0-9]", r"(?u)\b([a-z]{1,4})\b", r"(?a)\b([a-z]{1,4})\b",
        r"\b[a-z-]{1,4}", r"[-a-z]{1,4}?\b", r"\b[^0-9]{1,4}\b",
        r"(?a)\b([^0-9]{1,4}?)\b", r"[a-z]?", r"[a-z]??",
        r"[^a-z]*?", r"\b[a-z]{0}\b", r"\b[^a-z]{,3}?\b",
        r"[]a]", r"[\[\]\\\^\-]+", r"[(?)]", r"[A-Z_0-9]{2,}",
        "[é日𐐀]+", "[z-é]+", "[β-δé]+", "[😺-😻]{1,2}?", "[日-😻]+",
        "[^é日𐐀]{1,3}", r"(?u)\b([a-zéβ-δ]+)\b", r"(?a)\b([a-zéβ-δ]+)\b",
        "[]é-]+", "[́é]??",
    ):
        cases.append(mojo_case(
            len(cases), reference, class_docs, class_docs[::-1], inspect=class_docs,
            token_pattern=pattern, lowercase=False, ngram_range=(1, 2),
        ))
    category_docs = [
        "", "a42 ٣٤ β_² Ⅳ½", "123-٤５\tx_y\nÉ",
        "🯰 𐒡 𐐀 😺—é7", "a\u2003b\u2028猫", "-_7\\word",
    ]
    for pattern in (
        r"\d+", r"(?a)\d+", r"\b(\D{1,3}?)\b", r"(?a)\D+",
        r"\s+", r"(?a)\s+", r"\S{1,3}", r"(?a)\S+",
        r"\W+?", r"(?a)\W+", r"[\w-]+", r"(?a)[\w-]+",
        r"(?u)\b([^\D_]{,3}?)\b", r"(?a)\b([^\D_]{,3}?)\b",
        r"[\sβ-δ]+", r"(?a)[\sβ-δ]+", r"[^-\w]+",
        r"[\W\w]*?", r"[\\d]+", r"[\d\s\w\d]+",
    ):
        cases.append(mojo_case(
            len(cases), reference, category_docs, category_docs[::-1], inspect=category_docs,
            token_pattern=pattern, lowercase=False, ngram_range=(1, 2),
        ))
    cases.append(mojo_case(
        len(cases), reference, ORDINAL_TRAIN, ORDINAL_QUERY,
        inspect=ORDINAL_TRAIN + ORDINAL_QUERY, token_pattern=ORDINAL_PATTERN,
    ))
    sequence_docs = [
        "", "aa aab aaab aaa", "b ba abb ab abc abbc", "é日β é日. É",
        "aBC a a- β_2 ٤２_ 123 a日 aaβ 123x", "[a] [ab] [猫] (a |a", r"\b \\b",
    ]
    for pattern in (
        r"(a+)a", r"(a+?)a", r"(?:ab|a)b", r"(?:a|ab)(b*)",
        r"(?:ab|a)(b*)", r"(?:a|ab)c", r"(?:é|é日)\.", r"(\bé日\b)\.",
        r"(a*?)b*?", r"(a*)b*?", r"a*?()b?", r"a(b?)c?",
        r"(?a)\d+\b\w*", r"\d+\b\w*", r"(?a)[a-zé]+\b(?:日|β)",
        r"(?:\(|\|)a", r"\[(\w+)\]", r"\\b",
    ):
        cases.append(mojo_case(
            len(cases), reference, sequence_docs, sequence_docs[::-1], inspect=sequence_docs,
            token_pattern=pattern, lowercase=False, ngram_range=(1, 2),
        ))
    anchor_docs = [
        "", "\n", "\n\n", "é日", "é日\n", "é日\r\n", "é日\u2028", "a\nb",
        "aa\n\n", "a ba a", "éabc", "abcé", "xabc", "abcx", "!é!", "^a$", "a$a", "a\n",
    ]
    for pattern in (
        r"^(\w+)", r"\A([a-z]+)", r"^(\w+?)$", r"\A(\w+)\Z", r"\A(\w+)\z",
        r"\w+$", r"\w+\Z", r"\w+\z", r"(\w*)$", r"^(\w*?)$", r"^a$\s",
        r"\B(\w*?)", r"(\w*?)\B", r"\Babc", r"(?a)\Babc", r"abc\B", r"(?a)abc\B",
        r"\^(\w+)\$", r"[$^]",
    ):
        cases.append(mojo_case(
            len(cases), reference, anchor_docs, anchor_docs[::-1], inspect=anchor_docs,
            token_pattern=pattern, lowercase=False, ngram_range=(1, 2),
        ))
    cases.extend(wildcard_count_cases(reference, len(cases)))
    cases.extend(literal_escape_count_cases(reference, len(cases)))
    cases.extend(top_level_alternation_count_cases(reference, len(cases)))
    cases.extend(empty_match_count_cases(reference, len(cases)))
    cases.extend(grouped_alternation_count_cases(reference, len(cases)))
    cases.extend(optional_group_count_cases(reference, len(cases)))
    cases.extend(fixed_group_count_cases(reference, len(cases)))
    cases.extend(bounded_group_count_cases(reference, len(cases)))
    cases.extend(unbounded_group_count_cases(reference, len(cases)))
    cases.extend(lookahead_count_cases(reference, len(cases)))
    cases.extend(lookbehind_count_cases(reference, len(cases)))
    cases.extend(atomic_group_count_cases(reference, len(cases)))
    cases.extend(possessive_count_cases(reference, len(cases)))
    cases.extend(nullable_group_count_cases(reference, len(cases)))
    cases.extend(verbose_count_cases(reference, len(cases)))
    cases.extend(scoped_flag_count_cases(reference, len(cases)))
    cases.extend(ignore_case_count_cases(reference, len(cases)))
    char_train = ["A\tB\t\t猫 😺", "É Éİ 👩‍🔬", "中国 中国", "  X ", ""]
    char_query = ["x the	this", "猫 😺", ""]
    for analyzer in ("char", "char_wb"):
        for ngrams in ((1, 1), (1, 3), (2, 4), (4, 5)):
            cases.append(mojo_case(
                len(cases), reference, char_train, char_query, inspect=char_train + char_query,
                analyzer=analyzer, ngram_range=ngrams,
            ))
    accent_train = ["CAFÉ cafe\u0301 ÉTÉ", "ﬂour ① 한글 عربي", "o\u0308\u0304 Café"]
    accent_query = ["café ＦＬＯＵＲ", "한글 o\u0308"]
    for mode in ("ascii", "unicode"):
        for analyzer in ("word", "char", "char_wb"):
            cases.append(mojo_case(
                len(cases), reference, accent_train, accent_query, inspect=accent_query,
                strip_accents=mode, analyzer=analyzer, ngram_range=(1, 2),
            ))
    cases.append(mojo_case(
        len(cases), reference, accent_train, accent_query, inspect=accent_query,
        strip_accents=prefix_marker, analyzer="char", ngram_range=(1, 2),
    ))
    for binary in (False, True):
        cases.append(mojo_case(
            len(cases), reference,
            ["zeta zeta zeta zeta alpha omega", "alpha beta", "alpha beta", "gamma"],
            ["alpha beta zeta"], max_features=2, binary=binary,
        ))
    BUILD.mkdir(parents=True, exist_ok=True)
    for encoding, data in [("utf-8", b"Coffee Caf\xc3\xa9\xe2\x82 tea"),
                           ("ascii", b"Coffee \xff Tea"),
                           ("latin-1", b"Coffee Caf\xe9 tea"),
                           ("windows-1252", b"Coffee Caf\xe9 \x8cuf \x80 \x81 tea"),
                           ("utf-8-sig", BOM_UTF8 + b"Coffee Caf\xc3\xa9\xe2\x82 tea"),
                           ("utf-16", BOM_UTF16_BE + "Coffee Café 😀 tea".encode("utf-16-be") + b"\x00"),
                           ("utf-32", BOM_UTF32_BE + "Coffee Café 😀 tea".encode("utf-32-be") + b"\x00")]:
        fixture = BUILD / f"count-{encoding}.txt"
        fixture.write_bytes(data)
        for errors in ("ignore", "replace"):
            paths = [str(fixture)]
            cases.append(mojo_case(len(cases), reference, paths, paths, inspect=paths,
                                   input="filename", encoding=encoding, decode_error=errors))
    for encoding, errors, fixed in (("utf-8", "replace", False), ("ascii", "ignore", True)):
        train_files, query_files = file_fixtures(encoding)
        options = {"vocabulary": ["tea", "coffee", "absent"]} if fixed else {}
        cases.append(mojo_case(len(cases), reference, train_files, query_files,
                               input="file", encoding=encoding, decode_error=errors, **options))
    cases.extend([
        mojo_case(len(cases), reference, [b"CAF\xc3\x89 tea", b"", b"coffee TEA"],
                  [b"caf\xc3\xa9", b"TEA"], strip_accents=prefix_marker),
        mojo_case(len(cases) + 1, reference, [b"caf\xc3\xa9", b"tea\xe2\x82"],
                  [b"\xffcaf\xc3\xa9", b""], decode_error="replace",
                  analyzer="char", ngram_range=(1, 2)),
        mojo_case(len(cases) + 2, reference, [b"Coff\xffee", b"tea"],
                  [b"\xffCoffee tea"], encoding="ascii", decode_error="ignore",
                  vocabulary=["coffee", "tea", "absent"]),
        mojo_case(len(cases) + 3, reference, [b"CAF\xc9 tea", b"", b"coffee tea"],
                  [b"caf\xe9", b"TH\xc9"], encoding="Latin1", strip_accents=prefix_marker),
        mojo_case(len(cases) + 4, reference,
                  [BOM_UTF8 + b"tea", BOM_UTF8 * 2 + b"tea", b"coffee" + BOM_UTF8],
                  [BOM_UTF8, b"\xef\xbb", BOM_UTF8 + b"\xfftea"],
                  encoding="UTF_8_SIG", decode_error="replace", analyzer="char"),
    ])
    cases.append(mojo_case(
        len(cases), reference,
        ["Café 😀茶".encode("utf-16"), BOM_UTF16_BE + "Tea 茶".encode("utf-16-be")],
        ["café 茶".encode("utf-16"), BOM_UTF16_LE],
        encoding="utf-16", analyzer="char", ngram_range=(1, 2),
    ))
    cases.append(mojo_case(
        len(cases), reference,
        [BOM_UTF32_LE + "Café 😀茶".encode("utf-32-le"), BOM_UTF32_BE + "Tea 茶".encode("utf-32-be")],
        [BOM_UTF32_BE + "café 茶".encode("utf-32-be"), BOM_UTF32_LE],
        encoding="utf-32", analyzer="char", ngram_range=(1, 2),
    ))
    wide_cases, comparisons = wide_decode_cases(reference)
    cases.extend(windows1251_count_cases(reference, len(cases)))
    tags = ["a<a>é</a>ß", "<> <<x> <a", "<a\nλ>text", "α>", "<\nab> b <x<<>"]
    extra = [
        unicode_case(reference),
        accent_case(definitions),
        latin1_byte_range(reference),
        wide_cases,
        "def tags() raises:\n" + "\n".join(
            f"    assert_equal(strip_tags({literal(s)}), {literal(definitions['strip_tags'](s))})"
            for s in tags
        ),
    ]
    # Bound the generated translation units under the Mojo compiler memory cap.
    batch_size = 64
    for start in range(0, len(cases), batch_size):
        end = min(start + batch_size, len(cases))
        forms = [FILE_HELPER, HEADER, ACCENT_CALLBACK, *cases[start:end]]
        calls = [
            f'    print("count differential case {i}")\n    case_{i}()'
            for i in range(start, end)
        ]
        if end == len(cases):
            forms.extend(extra)
            calls.extend(f"    {name}()" for name in (
                "unicode_edges", "accent_stripping", "latin1_bytes",
                "wide_decoding", "tags",
            ))
        forms.append("def main() raises:\n" + "\n".join(calls) + "\n")
        source = BUILD / f"count_parity_{start}.mojo"
        output = source.with_suffix("")
        source.write_text("\n\n".join(forms), encoding="utf-8")
        subprocess.run(compiler_command([
            "mojo", "build", "-O3", "--fp-mode=contract=off", "-I", BUILD / "deps",
            source, "-o", output,
        ]), check=True, cwd=MOXIE)
        result = subprocess.run([output], capture_output=True, text=True)
        if result.returncode:
            print(result.stdout, end="")
            print(result.stderr, end="")
            result.check_returncode()
    print(f"PASS: {len(cases)} dense CountVectorizer differential cases, Latin-1 byte sweep, "
          f"{comparisons[16]} UTF-16, {comparisons[32]} UTF-32 decode comparisons, Unicode/tag fixtures "
          f"and both accent helpers over all Unicode scalar values against sklearn {REVISION}")


if __name__ == "__main__":
    main()
