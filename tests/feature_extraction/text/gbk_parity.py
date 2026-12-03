"""Compare native GBK and GB2312 text vectorization to scikit-learn 1.9.1."""

from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from shift_jis_parity import check_multibyte_decoding
from windows_parity import check_vectorizers


def vectorizer_inputs():
    documents = ("北京 大学", "北京 火车站", "上海 大学")
    content = [doc.encode("gbk") for doc in documents]
    # U+4E02 uses a GBK extension outside GB2312.
    content[1] += " 丂丂".encode("gbk")
    paths = []
    for index, doc in enumerate(documents):
        path = BUILD / f"gb2312-document-{index}.txt"
        path.write_bytes(doc.encode("gb2312") + b"\xa1\x20\xff")
        paths.append(str(path))
    train_files, query_files = count.file_fixtures(
        "gbk", [b" " * 65535 + content[0], content[1] + b"\x81", content[2]],
    )
    return [
        (content[:2], content[2:], {"encoding": "CP936"}),
        (paths[:2], paths[2:], {"input": "filename", "encoding": "EUC-CN",
                               "decode_error": "replace", "analyzer": "char", "ngram_range": (1, 2)}),
        (train_files, query_files, {"input": "file", "encoding": "GBK", "decode_error": "ignore"}),
    ]


def main():
    reference = CountVectorizer
    # These pairs differ between GB2312 and GBK, followed by malformed input.
    sample = b"\xa1\xa4\xa1\xaa\xa8\x44\x81\x40\xff"
    check_multibyte_decoding(reference, ("gbk", "gb2312"), sample, "gbk")
    check_vectorizers(reference, vectorizer_inputs(), "gbk")


if __name__ == "__main__":
    main()
