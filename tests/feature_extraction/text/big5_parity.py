"""Compare native Big5 and CP950 decoding and vectorization to scikit-learn 1.9.1."""

from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from shift_jis_parity import check_multibyte_decoding
from windows_parity import check_vectorizers


def vectorizer_inputs():
    documents = ("臺北 大學", "臺北 車站", "高雄 大學")
    content = [doc.encode("big5") for doc in documents]
    # The Euro pair is specific to CP950, and A1 45 differs between the codecs.
    cp950 = b"\xa3\xe1\xa1\x45 "
    paths = []
    for index, data in enumerate(content):
        path = BUILD / f"cp950-document-{index}.txt"
        path.write_bytes(cp950 + data + b"\xff\x20\xa1")
        paths.append(str(path))
    train_files, query_files = count.file_fixtures(
        "big5", [b" " * 65535 + content[0], content[1] + b"\xa1", content[2]],
    )
    options = {"analyzer": "char", "ngram_range": (1, 2)}
    return [
        (content[:2], content[2:], {"encoding": "BIG5_TW"}),
        (paths[:2], paths[2:], {
            **options, "input": "filename", "encoding": "MS950", "decode_error": "replace",
        }),
        (train_files, query_files, {"input": "file", "encoding": "Big5", "decode_error": "ignore"}),
        ([cp950 + data for data in content[:2]], [cp950 + content[2]], {
            **options, "encoding": "950",
        }),
    ]


def main():
    reference = CountVectorizer
    sample = b"\xa1\x45\xa3\xe1\xf9\xd6\xa1\x20\xff"
    check_multibyte_decoding(reference, ("big5", "cp950"), sample, "big5")
    check_vectorizers(reference, vectorizer_inputs(), "big5")


if __name__ == "__main__":
    main()
