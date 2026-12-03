"""Compare native GB18030 text vectorization to scikit-learn 1.9.1."""

from itertools import chain, product

from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from shift_jis_parity import check_multibyte_decoding
from windows_parity import check_vectorizers


def four_byte_cases():
    leads = range(0x81, 0xFF)
    digits = range(0x30, 0x3A)
    sequences = product(leads, digits, leads, digits)
    prefixes = product(range(0x80, 0x100), digits, range(256))
    bad_third = product((0x80, 0x81, 0x90, 0xFE, 0xFF), digits,
                        (0, 0x30, 0x7F, 0x80, 0xFF), range(256))
    bad_fourth = product((0x80, 0x81, 0x90, 0xFE, 0xFF), digits,
                         (0x81, 0xFE), range(256))
    return map(bytes, chain(sequences, prefixes, bad_third, bad_fourth))


def vectorizer_inputs():
    documents = ("北京 𠀀𠀁", "北京 龘龘", "上海 𠀀𠀁")
    content = [doc.encode("gb18030") for doc in documents]
    paths = []
    for index, data in enumerate(content):
        path = BUILD / f"gb18030-document-{index}.txt"
        path.write_bytes(data + b"\x81\x30\xff")
        paths.append(str(path))
    train_files, query_files = count.file_fixtures(
        "gb18030", [b" " * 65535 + "𠀀𠀁 ".encode("gb18030") + content[0],
                   content[1] + b"\x81\x30", content[2]],
    )
    return [
        (content[:2], content[2:], {"encoding": "GB18030_2000"}),
        (paths[:2], paths[2:], {"input": "filename", "encoding": "GB18030",
                               "decode_error": "replace", "analyzer": "char", "ngram_range": (1, 2)}),
        (train_files, query_files, {"input": "file", "encoding": "gb18030", "decode_error": "ignore"}),
    ]


def main():
    reference = CountVectorizer
    sample = "\u0080丂\ue7c7𠀀\uffff\U0010ffff".encode("gb18030") + b"\x81\x30\xff"
    check_multibyte_decoding(
        reference, ("gb18030",), sample, "gb18030", extra_cases=four_byte_cases,
        coverage=", all structurally valid four-byte sequences, truncated prefixes and malformed suffixes",
    )
    check_vectorizers(reference, vectorizer_inputs(), "gb18030")


if __name__ == "__main__":
    main()
