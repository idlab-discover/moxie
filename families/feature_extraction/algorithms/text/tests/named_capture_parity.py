"""Compare named token captures to the pinned sklearn text.py bodies."""

import re
from random import Random

import count_parity as count
from parity import REVISION
from windows_parity import check_vectorizers, validate


PATTERNS = (
    r"\d+(?P<word>[a-zé]+)",
    r"(?i)\b(?P<_word>[a-zé]+)(?=:)",
    r"(?a)\b(?P<名字>\w+)\b",
    r"(?x) (?P<é2> [aé] | b ) + (?# last capture)",
    r"(?P<℘·>[bβ]{2})?|a",
    r"(?=(?P<𐐀>[aéβ]{2}))",
    r"(?<=(?P<ก่อน>ab|éβ)):",
    r"(?!(?P<negative>a))b",
    r"(?>(?P<atomic>ab|a))b",
    r"(?P<possessive>a?)*+b",
    r"(?P<nullable>a?)*?",
    r"(?:(?P<word>a)|b){2,4}c",
    r"(?P<variable>a|ab){2,4}?b",
    r"(?P<unused>a){0}b",
)

INVALID = {
    r"(?P<": "unterminated group name",
    r"(?P<abc": "unterminated group name",
    r"(?P<>a)": "missing group name",
    r"(?P<9word>a)": "bad character in group name",
    r"(?P<́e>a)": "bad character in group name",
    r"(?P<word-name>a)": "bad character in group name",
    r"(?P<word name>a)": "bad character in group name",
    r"(?P<word́😀>a)": "bad character in group name",
    r"(?P<word\u0061>a)": "bad character in group name",
    r"(?P<word>a)(b)": "More than 1 capturing group",
    r"(a)(?P<word>b)": "More than 1 capturing group",
    r"(?P<word>a)|(?P<other>b)": "More than 1 capturing group",
    r"(?P<word>a)|(?P<word>b)": "More than 1 capturing group",
}


def check_tokenizers(reference):
    rng = Random(30)
    docs = ["", "1éé ab: éβ: aabb abc", "AB: Éβ: ββ", "abb aab abab ac bbb", "aaabbbc"]
    docs.extend(
        "".join(rng.choices("abcéβ1: 😀", k=rng.randrange(1, 30)))
        for _ in range(64)
    )
    forms = [count.HEADER]
    calls = []
    for index, pattern in enumerate(PATTERNS):
        name = f"capture_{index}"
        calls.append(name)
        oracle = reference(token_pattern=pattern).build_tokenizer()
        forms.append("\n".join([
            f"def {name}() raises:",
            f"    var tokenize = CountVectorizer(token_pattern={count.literal(pattern)}).build_tokenizer()",
            *[
                f"    assert_equal(tokenize({count.literal(doc)}), {count.literal(oracle(doc))})"
                for doc in docs
            ],
        ]))
    errors = ["def invalid_names() raises:"]
    for pattern, message in INVALID.items():
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except (re.PatternError, ValueError):
            pass
        else:
            raise AssertionError(f"Reference accepted {pattern!r}")
        errors.extend([
            f"    with assert_raises(contains={count.literal(message)}):",
            f"        _ = CountVectorizer(token_pattern={count.literal(pattern)}).build_tokenizer()",
        ])
    errors.extend([
        '    with assert_raises(contains="NotImplementedError: named backreferences"):',
        '        _ = CountVectorizer(token_pattern="(?P<word>a)(?P=word)").build_tokenizer()',
    ])
    forms.append("\n".join(errors))
    validate("named_capture_tokenizer", forms, [*calls, "invalid_names"])
    print(f"PASS: {len(PATTERNS) * len(docs)} tokenizer comparisons and {len(INVALID)} invalid patterns "
          f"against sklearn {REVISION}, plus the named backreference error", flush=True)


def main():
    reference = count.reference_text()["CountVectorizer"]
    check_tokenizers(reference)
    docs = ["1éé abz: xyz: aab", "2abc: ABC: aβ", "3abc: É: abb bβ"]
    raw = [doc.encode("utf-8") for doc in docs]
    handles, query_handles = count.file_fixtures("named-captures", raw)
    validation = [
        (docs, docs[::-1], "content", PATTERNS[0]),
        (raw, raw[::-1], "content", PATTERNS[1]),
        ([path for path, _ in handles], [query_handles[0][0]], "filename", PATTERNS[2]),
        (handles, query_handles, "file", PATTERNS[3]),
    ]
    check_vectorizers(reference, [
        (train, query, {"token_pattern": pattern, "input": mode, "lowercase": False, "ngram_range": (1, 2)})
        for train, query, mode, pattern in validation
    ], "named_capture")


if __name__ == "__main__":
    main()
