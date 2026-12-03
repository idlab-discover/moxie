"""Compare native EUC-JP decoding and vectorization to scikit-learn 1.9.1."""

from itertools import product

from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from shift_jis_parity import check_multibyte_decoding
from windows_parity import check_vectorizers


def supplementary_sequences():
    for pair in product(range(256), repeat=2):
        yield b"\x8f" + bytes(pair)
    # Test illegal sequences and truncation after earlier multibyte characters.
    yield b"\xc5\xec\x8f\x20"
    yield b"\x8e\xb6\x8f\x20\x41"
    yield b"\x8f\xb0\xa1\xff"


def vectorizer_inputs():
    documents = [doc.encode("euc_jp") for doc in ("丂ｶ 東京", "東京 京都", "京都 丂ｶ")]
    paths = []
    for index, document in enumerate(documents):
        path = BUILD / f"euc-jp-document-{index}.txt"
        path.write_bytes(document + b" \x8f\x20")
        paths.append(str(path))
    train_files, query_files = count.file_fixtures(
        "euc-jp", [b" " * 65535 + documents[0], documents[1] + b"\x8f\xb0", documents[2]],
    )
    return [
        (documents[:2], documents[2:], {"encoding": "UJIS"}),
        (paths[:2], paths[2:], {
            "input": "filename", "encoding": "EUC-JP", "decode_error": "replace",
            "analyzer": "char", "ngram_range": (1, 2),
        }),
        (train_files, query_files, {
            "input": "file", "encoding": "U_JIS", "decode_error": "ignore",
        }),
    ]


def main():
    reference = CountVectorizer
    sample = "東京 丂ｶ".encode("euc_jp") + b"\x8f\x20"
    check_multibyte_decoding(
        reference, ("euc_jp",), sample, "euc_jp", extra_cases=supplementary_sequences,
        coverage=", plus all three-byte sequences beginning with 8F",
    )
    check_vectorizers(reference, vectorizer_inputs(), "euc_jp")


if __name__ == "__main__":
    main()
