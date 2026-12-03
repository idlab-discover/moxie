"""Compare native Windows code-page decoding and vectorization to scikit-learn 1.9.1."""

import subprocess

import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import count_parity as count
from parity import BUILD, MOJO, MOXIE, compiler_command
import vectorizer_parity as tfidf


def validate(stem, forms, calls):
    source = BUILD / f"{stem}.mojo"
    output = source.with_suffix("")
    main = "def main() raises:\n" + "".join(f"    {call}()\n" for call in calls)
    source.write_text("\n\n".join([*forms, main]), encoding="utf-8")
    subprocess.run(compiler_command([
        "mojo", "build", "-O0", "--fp-mode=contract=off", "-I", BUILD / "deps",
        source, "-o", output,
    ]), check=True, cwd=MOXIE)
    subprocess.run([output], check=True)


def check_decoding(reference):
    checks = 0
    for page in range(1250, 1259):
        encoding = f"cp{page}"
        undefined = bytes(byte for byte in range(256) if not bytes([byte]).decode(encoding, "ignore"))
        fixture, comparisons = count.windows_decode_cases(reference, page, undefined)
        validate(f"{encoding}_decoding", [count.HEADER, count.DECODING_CHECKS, fixture],
                 [f"{encoding}_decoding"])
        checks += comparisons
    print(f"PASS: {checks} decode comparisons across all 256 bytes of each Windows code page "
          f"against sklearn {sklearn.__version__}", flush=True)


def vectorizer_inputs():
    polish = [
        "ŁÓDŹ herbata".encode("cp1250"),
        "Łódź ".encode("cp1250") + b"ka\x81wa",
        "KAWA herbata".encode("cp1250"),
    ]
    vietnamese = ["ĐI đây", "đi đâu", "đâu ĐÂY đe\u0309"]
    paths = []
    for index, doc in enumerate(vietnamese):
        path = BUILD / f"cp1258-document-{index}.txt"
        path.write_bytes(doc.encode("cp1258") + b"\x81")
        paths.append(str(path))
    arabic = [doc.encode("cp1256") for doc in ("شاي وقهوة", "قهوة عربية", "شاي عربي")]
    train_files, query_files = count.file_fixtures("windows-1256", arabic)
    return [
        (polish[:2], polish[2:], {"encoding": "1250", "decode_error": "ignore"}),
        (paths[:2], paths[2:], {"input": "filename", "encoding": "WINDOWS_1258",
                              "decode_error": "replace", "analyzer": "char", "ngram_range": (1, 2)}),
        (train_files, query_files, {"input": "file", "encoding": "cp1256"}),
    ]


def check_vectorizers(reference, inputs, stem):
    calls = [f"case_{index}" for index in range(len(inputs))]
    validate(f"{stem}_count_parity", [
        count.FILE_HELPER,
        count.HEADER,
        *(count.mojo_case(index, reference, train, query, inspect=train + query, **options)
          for index, (train, query, options) in enumerate(inputs)),
    ], calls)
    vectorizer = TfidfVectorizer
    tfidf_header = MOJO.replace(
        "from moxie.feature_extraction.text import TfidfTransformer",
        "from moxie.base import clone\nfrom moxie.feature_extraction.text import TfidfVectorizer",
    )
    validate(f"{stem}_tfidf_parity", [
        count.FILE_HELPER,
        tfidf_header,
        *(tfidf.mojo_case(index, vectorizer, train, query, **options)
          for index, (train, query, options) in enumerate(inputs)),
    ], calls)
    print(f"PASS: {len(inputs)} CountVectorizer and {len(inputs)} TfidfVectorizer cases "
          f"across byte content, filenames and open handles against sklearn {sklearn.__version__}", flush=True)


def main():
    reference = CountVectorizer
    check_decoding(reference)
    check_vectorizers(reference, vectorizer_inputs(), "windows")


if __name__ == "__main__":
    main()
