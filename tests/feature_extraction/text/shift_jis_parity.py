"""Compare native Shift_JIS and CP932 decoding to scikit-learn 1.9.1."""

from encodings.aliases import aliases
from itertools import chain, product
from random import Random

import sklearn
from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from windows_parity import check_vectorizers, validate


CORPUS_CHECK = """def check_corpus(encoding: String, filename: String, size: Int) raises:
    var file = open(filename, "r")
    var corpus = file.read_bytes(size)
    assert_equal(len(corpus), size)
    var data = Span(corpus)
    var strict = CountVectorizer(encoding=encoding)
    var ignore = CountVectorizer(encoding=encoding, decode_error="ignore")
    var replace = CountVectorizer(encoding=encoding, decode_error="replace")
    var offset = 0
    while offset < size:
        var width = Int(data[offset])
        var error_offset = Int(data[offset + 1])
        var ignore_width = Int(data[offset + 2])
        var replace_width = Int(data[offset + 3])
        var payload = offset + 4
        var ignored = payload + width
        var replaced = ignored + ignore_width
        var end = replaced + replace_width
        var sample = data[payload:ignored]
        var expected_ignore = String(from_utf8=data[ignored:replaced])
        var expected_replace = String(from_utf8=data[replaced:end])

        if error_offset == 255:
            assert_equal(strict.decode(sample), expected_ignore)
        else:
            var message = String()
            try:
                _ = strict.decode(sample)
            except error:
                message = String(error)
            assert_equal(message, String("UnicodeDecodeError: invalid ", encoding, " at byte ", error_offset))
        assert_equal(ignore.decode(sample), expected_ignore)
        assert_equal(replace.decode(sample), expected_replace)
        offset = end
"""


def decoding_corpus(reference, codec, extra=()):
    models = [reference(encoding=codec, decode_error=mode) for mode in ("strict", "ignore", "replace")]
    rng = Random(30)
    corpus = bytearray()
    checks = 0
    for data in chain(
        [b""],
        (bytes([i]) for i in range(256)),
        map(bytes, product(range(256), repeat=2)),
        (rng.randbytes(rng.randrange(3, 31)) for _ in range(1024)),
        extra,
    ):
        ignored = models[1].decode(data).encode()
        replaced = models[2].decode(data).encode()
        try:
            expected = models[0].decode(data).encode()
        except UnicodeDecodeError as error:
            offset = error.start
        else:
            assert expected == ignored
            offset = 255
        corpus.extend(bytes([len(data), offset, len(ignored), len(replaced)]))
        corpus.extend(data + ignored + replaced)
        checks += 3
    return corpus, checks


def check_multibyte_decoding(reference, codecs, sample, stem, *, extra_cases=tuple, coverage=""):
    cases = ["def check_dialects() raises:"]
    checks = 0
    for codec in codecs:
        corpus, comparisons = decoding_corpus(reference, codec, extra_cases())
        path = BUILD / f"{codec}-oracle.bin"
        path.write_bytes(corpus)
        cases.append(f"    check_corpus({count.literal(codec)}, {count.literal(str(path))}, {len(corpus)})")
        checks += comparisons

        names = [key.upper() for key, value in aliases.items() if value == codec]
        names.append(codec.upper().replace("_", "-"))
        expected = reference(encoding=codec, decode_error="replace").decode(sample).encode()
        for name in sorted(names):
            cases.append(
                f'    check_decoding("{name}", "replace", {count.literal(sample)}, {count.literal(expected)})'
            )
        checks += len(names)
    validate(
        f"{stem}_decoding",
        [count.HEADER, count.DECODING_CHECKS, CORPUS_CHECK, "\n".join(cases)],
        ["check_dialects"],
    )
    print(f"PASS: {checks} decode comparisons for {', '.join(codecs)} against sklearn {sklearn.__version__}, "
          f"including every single byte, every byte pair, seeded sequences and codec aliases{coverage}",
          flush=True)


def check_decoding(reference):
    sample = b"\x81\x60\x81\x61\xb6\x87\x40\xf0\x40\xa0\xff"
    check_multibyte_decoding(reference, ("shift_jis", "cp932"), sample, "shift_jis")


def vectorizer_inputs():
    content = [doc.encode("shift_jis") for doc in ("東京 タワー", "東京 大学", "京都 大学")]
    paths = []
    for index, doc in enumerate(("表計算 ① ～", "大学 ② ～", "表計算 ②")):
        path = BUILD / f"cp932-document-{index}.txt"
        path.write_bytes(doc.encode("cp932") + b"\x81")
        paths.append(str(path))
    documents = [
        b" " * 65535 + "京都 大学".encode("cp932"),
        "東京 大学".encode("cp932") + b"\x81",
        "京都 東京".encode("cp932"),
    ]
    train_files, query_files = count.file_fixtures("cp932", documents)
    return [
        (content[:2], content[2:], {"encoding": "SJIS"}),
        (paths[:2], paths[2:], {"input": "filename", "encoding": "WINDOWS_31J",
                                "decode_error": "replace", "analyzer": "char", "ngram_range": (1, 2)}),
        (train_files, query_files, {"input": "file", "encoding": "CP932", "decode_error": "ignore"}),
    ]


def main():
    reference = CountVectorizer
    check_decoding(reference)
    check_vectorizers(reference, vectorizer_inputs(), "shift_jis")


if __name__ == "__main__":
    main()
