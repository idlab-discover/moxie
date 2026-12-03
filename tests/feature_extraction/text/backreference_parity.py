"""Compare capture backreferences and conditionals with scikit-learn 1.9.1."""

import re
from itertools import product
from random import Random

import sklearn
from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from windows_parity import check_vectorizers, validate


PATTERNS = (
    r"(\w+)\1",
    r"\b(?P<word>\w+)[: ](?P=word)\b",
    r"(?a)(?P<名字>\w+)(?P=名字)",
    r"(?x) (?P<é> a | ab ) (?# ref) (?P=é) +? b",
    r"(a|ab)\1",
    r"(a+?)\1+?b",
    r"(ab)(?:\1|b){1,3}?b",
    r"(a)\1{1,3}+a",
    r"(a)\1*a",
    r"(ab)\1{2,}",
    r"(?:(a)|b){2}\1",
    r"(?:(a|b)|c){2,3}\1",
    r"(?:(a)|b){1,3}+\1",
    r"(?:(a)|b)*\1",
    r"(?:(a)|b)*?\1",
    r"(?:(a?)|b){2,3}\1b",
    r"(?:(a?)|b){2,3}?\1b",
    r"(?:(a?)|b){2,3}+\1b",
    r"(a?)\1*?",
    r"(a?)\1{0,3}+b",
    r"(a?)\1{4294967294}",
    r"((?:){4294967294})\1",
    r"(a)?\1|b",
    r"(a){0}\1|b",
    r"a|b(c)\1",
    r"(?:(a)|\1)+b",
    r"(?=(a|ab))\1b",
    r"(a)(?=\1)\w",
    r"(a)(?!\1)\w",
    r"(?!(a))\1|b",
    r"(?<=(a))\1",
    r"(a)(?<=\1)b",
    r"(a)(?<!b\1)b",
    r"(ab|éβ)(?<=\1):",
    r"(?>(a|ab))\1",
    r"(a)(?>\1*?)a",
    r"(?>((?:a|ab){1,3}))\1b",
    r"(a)(?:(?:\1?b){1,2}c){1,3}b",
    r"(a)(?:(?:\1?b){1,2}?c){1,3}?b",
    r"(a)(?:\1|)*b",
    r"(a)(?:|\1)*b",
    r"(?i)(.)\1",
    r"(?ai)(.)\1",
    r"(.) (?i:\1)",
    r"(?i)(.)(?-i:\1)",
    r"(.) (?ai:\1)",
    r"(a)\111\1",
    r"[\1](a)\1",
    r"(a)\08\1",
    r"(?m)^(.)\1$",
    r"(?:()\1){0}",
)

CONDITIONAL_PATTERNS = (
    r"(a)?(?(1)b|c)",
    r"(?P<名字>é)?(?(名字)β|c)",
    r"(?P<é>a)?(?(é)b|c)",
    r"(?x) (a)? (?(001) b (?# yes) | c )",
    r"(a)?(?(1)b)",
    r"(a){0}(?(1)a|b)",
    r"(a?)(?(1)b|c)",
    r"(a)?(?(1)|b)",
    r"(a)?(?(1)b|)",
    r"(a)?(?(1)|)",
    r"(a)?(?(1)(?:b|c)|(?:a|b))b",
    r"(a)?(?(1)(?(1)b|c)|(?(1)a|b))",
    r"(?(1)a|b)(c)",
    r"(?(1)(a)|b)",
    r"(a)?(?(1)b|c)|ab",
    r"(?:(a)|b)?(?(1)c|b)",
    r"(?:(a)|b){2,4}(?(1)c|b)",
    r"(?:(a)|b){2,4}?(?(1)c|b)",
    r"(?:(a)|b){2,4}+(?(1)c|b)",
    r"(a)?(?(1)b|a){1,3}b",
    r"(a)?(?(1)b|a){1,3}?b",
    r"(a)?(?(1)b|a){1,3}+b",
    r"(a)?(?(1)b|){0,4}b",
    r"(a)?(?(1)\1|b)",
    r"(?=(a)?)(?(1)a|b)",
    r"(?!(a))(?(1)b|c)",
    r"(a)?(?=(?(1)b|c)).",
    r"(a)?(?!(?(1)b|c)).",
    r"(a)?(?<=(?(1)a|b))c",
    r"(a)?(?<!(?(1)a|b))c",
    r"(a)(?<=(?(1)|))b",
    r"(a)(?<=(?(1)))b",
    r"(?>(a)?(?(1)b|c))b",
    r"((?(1)a|b))",
    r"(?P<word>(?(word)a|b))",
    r"\A((?(1)a|)){2}\Z",
    r"\A((?(1)a|)){3}\Z",
    r"\A((?(1)b|)a?){2}+\Z",
)

INVALID = {
    r"\1(a)": "invalid group reference",
    r"(a)\2": "invalid group reference",
    r"(a)\10": "invalid group reference",
    r"(a)\181\1|b": "invalid group reference",
    r"(\1)": "open group",
    r"(\1a)": "open group",
    r"(?P<name>(?P=name))": "open group",
    r"(?P=word)(?P<word>a)": "unknown group name",
    r"(a)(?P=word)": "unknown group name",
    r"(?P<word>a)(?P=missing)": "unknown group name",
    r"(?P<word>a)(?P=word": "unterminated group name",
    r"(?P<word>a)(?P=)": "missing group name",
    r"(?P<word>a)(?P=wo-rd)": "bad character in group name",
    r"(?<=(a)\1)b": "same lookbehind",
    r"(?<=(?P<word>a)(?=(?P=word)))b": "same lookbehind",
    r"(a+)(?<=\1)b": "requires fixed width",
    r"[\8](a)": "unsupported word token_pattern escape",
    r"(a)\401\1": "octal escape out of range",
}

INVALID_CONDITIONALS = {
    r"(?(1)a|b)": "invalid group reference",
    r"(?:(?(1)a|b)){0}": "invalid group reference",
    r"(a)(?(0)b|c)": "invalid group reference",
    r"(a)(?(2)b|c)": "invalid group reference",
    r"(a)(?(11111111111111111111111)b|c)": "invalid group reference",
    r"(a)(?(١)b|c)": "bad character in group name",
    r"(?(word)a|b)(?P<word>c)": "unknown group name",
    r"(?P<word>a)(?(missing)b|c)": "unknown group name",
    r"(?P<word>a)(?(word-1)b|c)": "bad character in group name",
    r"(?P<word>a)(?()b|c)": "missing group name",
    r"(?P<word>a)(?(word": "unterminated group name",
    r"(a)(?(1)b|c": "unterminated group",
    r"(a)(?(1)b|c|d)": "more than two branches",
    r"(a)(?<=(?(1)ab|c))b": "requires fixed width",
    r"(a)(?<=(?(1)a))b": "requires fixed width",
    r"(?<=(a)(?(1)b|c))": "same lookbehind",
    r"((?<=(?(1)a|b)))": "open group",
    r"(?<=(?(1)a|b))(c)": "open group",
}


def check_tokenizers(reference, patterns, invalid, stem):
    rng = Random(30)
    docs = ["".join(chars) for width in range(6) for chars in product("ab", repeat=width)]
    docs.extend([
        "abab aabaab abababab abcabc abc",
        "Éé éé éÉ étéété café:café 茶茶 𐐀𐐨 😀😀",
        "sſ ſS iİ iı KK Σσ σς Σς ss ii ıı ſſ",
        "i İ i ı s ſ Σ ς É é",
        "ab:Ié:éβ:éβ āā",
        "aIa \x01aa a\0" + "8a\nxx\naa\nbb\n",
        "aaabbcbb bc abcabcb abcb ababcb",
    ])
    docs.extend(
        "".join(rng.choices("aabbccéβ\n", k=rng.randrange(1, 33)))
        for _ in range(48)
    )
    forms = [count.HEADER]
    calls = []
    for index, pattern in enumerate(patterns):
        name = f"case_{index}"
        calls.append(name)
        oracle = reference(token_pattern=pattern).build_tokenizer()
        # Match fixed-point behavior on large bounds without asking CPython
        # to allocate a backtracking frame for every empty iteration.
        oracle = (
            reference(token_pattern=pattern.replace("4294967294", "12")).build_tokenizer()
            if "4294967294" in pattern else oracle
        )
        forms.append("\n".join([
            f"def {name}(docs: List[String]) raises:",
            f"    var tokenize = CountVectorizer(token_pattern={count.literal(pattern)}).build_tokenizer()",
            "    var expected: List[List[String]] = [",
            *(f"        {count.literal(oracle(doc))}," for doc in docs),
            "    ]",
            "    for i in range(len(docs)):",
            f"        assert_equal(tokenize(docs[i]), expected[i], msg={count.literal(pattern)})",
        ]))
    errors = ["def invalid_patterns() raises:"]
    for pattern, message in invalid.items():
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except re.PatternError:
            pass
        else:
            raise AssertionError(f"Reference accepted {pattern!r}")
        errors.extend([
            f"    with assert_raises(contains={count.literal(message)}):",
            f"        _ = CountVectorizer(token_pattern={count.literal(pattern)}).build_tokenizer()",
        ])
    forms.append("\n".join(errors))
    forms.append("\n".join([
        "def check_patterns() raises:",
        f"    var docs: List[String] = {count.literal(docs)}",
        *(f"    {call}(docs)" for call in calls),
        "    invalid_patterns()",
    ]))
    validate(f"{stem}_tokenizer", forms, ["check_patterns"])
    print(f"PASS: {len(patterns) * len(docs)} {stem} tokenizer comparisons and "
          f"{len(invalid)} invalid patterns against sklearn {sklearn.__version__}", flush=True)


def check_document_modes(reference, stem, docs, patterns):
    raw = [doc.encode("utf-8") for doc in docs]
    handles, query_handles = count.file_fixtures(stem, raw)
    check_vectorizers(reference, [
        (train, query, {"token_pattern": pattern, "input": mode, "lowercase": False,
                        "ngram_range": (1, 2)})
        for train, query, mode in (
            (raw, raw[::-1], "content"),
            ([path for path, _ in handles], [query_handles[0][0]], "filename"),
            (handles, query_handles, "file"),
        )
        for pattern in patterns
    ], stem)


def main():
    reference = CountVectorizer
    check_tokenizers(reference, PATTERNS, INVALID, "backreference")
    check_tokenizers(reference, CONDITIONAL_PATTERNS, INVALID_CONDITIONALS, "conditional")
    check_document_modes(
        reference, "backreference",
        ["café:café tea:tea tea:tea", "tea:tea coffee:coffee", "café:café tea:tea"],
        (r"(?P<term>\w+):(?P=term)", r"(\w+):\1"),
    )
    check_document_modes(
        reference, "conditional",
        ["[café] {tea} [] extra", "{coffee} [tea] trial", "[café] {tea} [unseen]"],
        (r"(?:\[(?P<term>\w*)|\{)(?(term)\]|\w+\})",
         r"(?:\[(\w*)|\{)(?(1)\]|\w+\})"),
    )


if __name__ == "__main__":
    main()
