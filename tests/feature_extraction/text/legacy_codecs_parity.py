"""Compare complete legacy code pages and dense vectorizers to scikit-learn 1.9.1."""

from encodings.aliases import aliases

import sklearn
from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from parity import BUILD
from windows_parity import check_vectorizers, validate


CODECS = ("koi8_r", "koi8_u", "cp866", "cp437", "cp850", "cp852", "cp858", "mac_roman")


def check_decoding(reference):
    forms = [count.HEADER, count.DECODING_CHECKS]
    calls = []
    comparisons = 0
    for codec in CODECS:
        names = {codec, *(key for key, value in aliases.items() if value == codec)}
        names.update(name.upper().replace("_", "-") for name in tuple(names))
        data = bytes(range(256))
        oracle = reference(encoding=codec)
        expected = oracle.decode(data).encode()
        calls.append(f"decode_{codec}")
        forms.append(f"""def decode_{codec}() raises:
    var data: List[UInt8] = {count.literal(data)}
    var expected: List[UInt8] = {count.literal(expected)}
    var names: List[String] = {count.literal(sorted(names))}
    var errors: List[String] = ["strict", "ignore", "replace"]
    for name in names:
        for mode in errors:
            check_decoding(name, mode, data.copy(), expected.copy())
""")
        for name in names:
            for mode in ("strict", "ignore", "replace"):
                assert reference(encoding=name, decode_error=mode).decode(data).encode() == expected
                comparisons += len(data)
    validate("legacy_codecs_decoding", forms, calls)
    print(f"PASS: {comparisons} byte mappings across aliases and all three error modes "
          f"against sklearn {sklearn.__version__}", flush=True)


def vectorizer_inputs():
    russian = [doc.encode("koi8_r") for doc in ("КОФЕ и чай", "Чай и мёд", "Кофе с мёдом")]
    ukrainian = [doc.encode("koi8_u") for doc in ("КИЇВ і Львів", "Вітаю Київ", "Львів вітає")]
    paths = []
    for index, data in enumerate(ukrainian):
        path = BUILD / f"koi8-u-document-{index}.txt"
        path.write_bytes(data)
        paths.append(str(path))
    dos = [doc.encode("cp866") for doc in ("ЧАЙ ║ кофе", "КОФЕ и мёд", "Мёд ║ чай")]
    train_files, query_files = count.file_fixtures("cp866", dos)
    american_dos = [doc.encode("cp437") for doc in ("CAFÉ ║ piñata", "Piñata ║ café", "CAFÉ seul")]
    polish = [doc.encode("cp852") for doc in ("ŁÓDŹ herbata", "KAWA Łódź", "Herbata i kawa")]
    polish_paths = []
    for index, data in enumerate(polish):
        path = BUILD / f"cp852-document-{index}.txt"
        path.write_bytes(data)
        polish_paths.append(str(path))
    mac = [doc.encode("mac_roman") for doc in ("CAFÉ et Œuf", "ŒUF, thé et café", "Thé et œuf")]
    mac_train, mac_query = count.file_fixtures("mac-roman", mac)
    # 0xD5 distinguishes CP850 (dotless i) from CP858 (euro sign).
    western = [b"caf\x82 \xd5", b"caf\x82 caf\x82", b"\xd5"]
    return [
        (russian[:2], russian[2:], {"encoding": "CSKOI8R"}),
        (paths[:2], paths[2:], {"input": "filename", "encoding": "KOI8_U", "ngram_range": (1, 2)}),
        (train_files, query_files, {"input": "file", "encoding": "IBM866", "analyzer": "char"}),
        (american_dos[:2], american_dos[2:], {"encoding": "IBM437"}),
        (polish_paths[:2], polish_paths[2:],
         {"input": "filename", "encoding": "CSPCP852", "ngram_range": (1, 2)}),
        (mac_train, mac_query, {"input": "file", "encoding": "MACINTOSH"}),
        (western[:2], western[2:], {"encoding": "IBM850", "analyzer": "char"}),
        (western[:2], western[2:], {"encoding": "PC_MULTILINGUAL_850_EURO", "analyzer": "char"}),
    ]


def main():
    reference = CountVectorizer
    check_decoding(reference)
    check_vectorizers(reference, vectorizer_inputs(), "legacy_codecs")


if __name__ == "__main__":
    main()
