"""Check literal regex punctuation and repeat syntax against scikit-learn 1.9.1."""

import re
import warnings
from random import Random

import sklearn
from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from windows_parity import check_vectorizers, validate


PATTERNS = (
    r"(\w+{})",
    r"(?:é|a){xyz}",
    r"(?:a){2",
    r"a{4294967295",
    r"a{4294967295,x}",
    r"a{2,3,4}",
    r"a{２}",
    r"a{2,{3}",
    r"{{2}",
    r"{*}",
    r"{}+",
    r"a+{x}",
    r"(?x) (a) { 2 }+",
    r"a(?#comment){2}",
    r"(?<=a{})b",
    r"(a){,}",
    r"([aé]){,3}?",
    r"(?:a|é){01,03}+",
    r"\w{2,}",
    r"[[]",
    r"[a[]+",
    r"[^[]+",
    r"[Z-[]+",
    r"[[-a]+",
    r"[\[{}\]]+",
    r"[[][^[]*[}]",
    r"([[]\w+[}])",
)

INVALID = {
    r"{2}": "repeat in token_pattern",
    r"{,}a": "repeat in token_pattern",
    r"a{2}{3}": "repeat in token_pattern",
    r"a+{2}": "repeat in token_pattern",
    r"\b{2}a": "repeat in token_pattern",
    r"a{03,02}": "bounds are reversed",
    r"a{4294967295}": "repetition is too large",
    r"a{0,4294967295}": "repetition is too large",
    r"[a-[]": "character range is reversed",
    r"[[": "character class is unterminated",
}


def check_tokenizers(reference):
    rng = Random(30)
    alphabet = "aéb２0123{[},xa]Z "
    docs = [
        "", "a{} élan{}", "é{xyz} a{xyz} {2,{3} a{2,{ a{2 a{２}",
        "a{4294967295 a{4294967295,x} a{2,3,4}", "a{}b aaab éaaé",
        "[a} [é} [Z] Z[ a[ [[ {{{}}} aaa", "a{2} a { 2 }}",
    ]
    docs.extend("".join(rng.choices(alphabet, k=rng.randrange(1, 32))) for _ in range(32))
    forms = [count.HEADER]
    calls = []
    for index, pattern in enumerate(PATTERNS):
        name = f"punctuation_{index}"
        calls.append(name)
        tokenize = reference(token_pattern=pattern).build_tokenizer()
        forms.append("\n".join([
            f"def {name}() raises:",
            f"    var tokenize = CountVectorizer(token_pattern={count.literal(pattern)}).build_tokenizer()",
            *[
                f"    assert_equal(tokenize({count.literal(doc)}), {count.literal(tokenize(doc))})"
                for doc in docs
            ],
        ]))
    errors = ["def invalid_patterns() raises:"]
    for pattern, message in INVALID.items():
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except (re.PatternError, OverflowError):
            pass
        else:
            raise AssertionError(f"Reference accepted {pattern!r}")
        errors.extend([
            f"    with assert_raises(contains={count.literal(message)}):",
            f"        _ = CountVectorizer(token_pattern={count.literal(pattern)}).build_tokenizer()",
        ])
    validate("literal_pattern_tokenizer", [*forms, "\n".join(errors)], [*calls, "invalid_patterns"])
    print(f"PASS: {len(PATTERNS) * len(docs)} tokenizer comparisons and {len(INVALID)} invalid patterns "
          f"against sklearn {sklearn.__version__}", flush=True)


def main():
    reference = CountVectorizer
    documents = ["tea{} [tea} [café} a{2", "café{} [tea} a{2", "[café} tea{} [tea}"]
    raw = [document.encode() for document in documents]
    handles, query_handles = count.file_fixtures("literal-pattern", raw)
    inputs = [
        (raw, raw[::-1], {"token_pattern": PATTERNS[0]}),
        ([path for path, _ in handles], [query_handles[0][0]], {
            "token_pattern": PATTERNS[-1], "input": "filename",
        }),
        (handles, query_handles, {"token_pattern": PATTERNS[2], "input": "file"}),
    ]
    # CPython warns about a possible nested set while interpreting '[' literally.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Possible nested set", category=FutureWarning)
        check_tokenizers(reference)
        check_vectorizers(reference, inputs, "literal_pattern")


if __name__ == "__main__":
    main()
