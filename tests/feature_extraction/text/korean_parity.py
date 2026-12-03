"""Compare native EUC-KR and CP949 decoding and vectorization to scikit-learn 1.9.1."""

from itertools import product

from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from shift_jis_parity import check_multibyte_decoding
from windows_parity import check_vectorizers


def hangul_sequences():
    base = bytearray.fromhex("a4 d4 a4 a1 a4 bf a4 d4")
    initials = (byte for byte in range(0xA1, 0xBF)
                if bytes((0xA4, byte)).decode("euc_kr") in "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
    finals = (0xD4, *(byte for byte in range(0xA1, 0xBF) if byte not in (0xA8, 0xB3, 0xB9)))
    for initial, medial, final in product(initials, range(0xBF, 0xD4), finals):
        sample = base.copy()
        sample[3], sample[5], sample[7] = initial, medial, final
        yield bytes(sample)
    # Check malformed components and malformed prefixes that end before the
    # decoder has enough bytes to distinguish truncation from an illegal sequence.
    for position, byte in product(range(2, 8), range(256)):
        sample = base.copy()
        sample[position] = byte
        yield b"ok " + sample + b" end"
        yield b"ok " + sample[:position + 1]


def vectorizer_inputs():
    documents = ("갂 서울", "갂 부산", "서울 대학")
    euc = [doc.encode("euc_kr") for doc in documents]
    uhc = [doc.encode("cp949") for doc in documents]
    paths = []
    for index, data in enumerate(uhc):
        path = BUILD / f"cp949-document-{index}.txt"
        path.write_bytes(b"\xa4\xd4 " + data + b"\xff\x20\x81")
        paths.append(str(path))
    train_files, query_files = count.file_fixtures(
        "euc-kr", [b" " * 65535 + euc[0], euc[1] + b"\xa4\xd4\xa4", euc[2]],
    )
    return [
        (euc[:2], euc[2:], {"encoding": "KS_C_5601"}),
        (uhc[:2], uhc[2:], {"encoding": "UHC"}),
        (paths[:2], paths[2:], {
            "input": "filename", "encoding": "MS949", "decode_error": "replace",
            "analyzer": "char", "ngram_range": (1, 2),
        }),
        (train_files, query_files, {
            "input": "file", "encoding": "EUC-KR", "decode_error": "ignore",
        }),
    ]


def main():
    reference = CountVectorizer
    sample = "갂 서울".encode("euc_kr") + b"\x81\x41\xa4\xd4\x20"
    check_multibyte_decoding(
        reference, ("euc_kr", "cp949"), sample, "korean", extra_cases=hangul_sequences,
        coverage=", plus every Hangul composition and malformed component and prefix cases",
    )
    check_vectorizers(reference, vectorizer_inputs(), "korean")


if __name__ == "__main__":
    main()
