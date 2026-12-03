"""Compare native ISO-8859 decoding and vectorization to scikit-learn 1.9.1."""

from encodings.aliases import aliases

import sklearn
from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from windows_parity import check_vectorizers, validate


def decoding_case(reference, part):
    encoding = f"iso8859-{part}"
    module = "latin_1" if part == 1 else f"iso8859_{part}"
    names = {key.upper() for key, value in aliases.items() if value == module}
    names.add(module.upper())
    all_bytes = bytes(range(256))
    invalid = bytes(byte for byte in all_bytes if not bytes([byte]).decode(encoding, "ignore"))
    forms = [
        f"def part_{part}() raises:",
        f"    var all_bytes: List[UInt8] = {count.literal(all_bytes)}",
    ]
    for errors in ("strict", "ignore", "replace"):
        data = all_bytes.translate(None, invalid) if errors == "strict" else all_bytes
        expected = reference(encoding=encoding, decode_error=errors).decode(data).encode()
        payload = count.literal(data) if errors == "strict" else "all_bytes.copy()"
        forms.append(f"    var {errors}_expected: List[UInt8] = {count.literal(expected)}")
        forms.append(
            f'    check_decoding("{encoding}", "{errors}", {payload}, {errors}_expected.copy())'
        )
    forms += [
        f"    var names: List[String] = {count.literal(sorted(names))}",
        "    for name in names:",
        '        check_decoding(name, "replace", all_bytes.copy(), replace_expected.copy())',
    ]
    for byte in invalid:
        data = b"abc" + bytes([byte]) + b"!"
        try:
            reference(encoding=encoding).decode(data)
        except UnicodeDecodeError as error:
            forms.append(f'    check_decoding_error("{encoding}", {count.literal(data)}, {error.start})')
        else:
            raise AssertionError(f"{encoding} accepted undefined byte 0x{byte:02x}")
    return "\n".join(forms), 3 + len(names) + len(invalid)


def check_decoding(reference):
    parts = (*range(1, 12), *range(13, 17))
    fixtures = [decoding_case(reference, part) for part in parts]
    unsupported = """def unsupported_parts() raises:
    var data: List[UInt8] = [233]
    var names: List[String] = ["iso8859-12", "iso8859-17"]
    for name in names:
        with assert_raises(contains="NotImplementedError: text decoding"):
            _ = CountVectorizer(encoding=name).decode(Span(data))
"""
    validate(
        "iso8859_decoding",
        [count.HEADER, count.DECODING_CHECKS, *(case for case, _ in fixtures), unsupported],
        [*(f"part_{part}" for part in parts), "unsupported_parts"],
    )
    checks = sum(comparisons for _, comparisons in fixtures)
    print(f"PASS: {checks} ISO-8859 decode comparisons against sklearn {sklearn.__version__}, "
          "covering every byte, all error modes and aliases. Unavailable parts 12 and 17 raise.",
          flush=True)


def vectorizer_inputs():
    latin2 = [
        "ŁÓDŹ herbata".encode("latin2"),
        "Łódź kawa".encode("latin2"),
        "KAWA herbata".encode("latin2"),
    ]
    greek = [doc.encode("iso8859-7") + b"\xff" for doc in ("ΤΣΑΪ καφές", "καφές τσάι", "τσάι")]
    paths = []
    for index, doc in enumerate(greek):
        path = BUILD / f"iso8859-greek-{index}.txt"
        path.write_bytes(doc)
        paths.append(str(path))
    thai = [doc.encode("iso8859-11") + b"\xdb" for doc in ("ชา กาแฟ", "กาแฟ เย็น", "ชา เย็น")]
    thai_train, thai_query = count.file_fixtures("iso8859-thai", thai)
    return [
        (latin2[:2], latin2[2:], {"encoding": "LATIN2"}),
        (paths[:2], paths[2:], {"input": "filename", "encoding": "ISO_8859_7", "decode_error": "replace",
          "analyzer": "char", "ngram_range": (1, 2)}),
        (thai_train, thai_query, {"input": "file", "encoding": "thai", "decode_error": "ignore"}),
    ]


def main():
    reference = CountVectorizer
    check_decoding(reference)
    check_vectorizers(reference, vectorizer_inputs(), "iso8859")


if __name__ == "__main__":
    main()
