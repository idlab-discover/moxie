"""Compare native named Unicode escapes with the scikit-learn 1.9.1 tokenizer."""

import re
import sys
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import CountVectorizer

import count_parity as count
from generate_unicode_names import derived_ranges, name_records
from parity import BUILD
from windows_parity import check_vectorizers, validate


POPULATION_CHECK = """def check_names(pattern_file: String, corpus_file: String, size: Int) raises:
    var patterns = open(pattern_file, "r").read()
    var corpus_bytes = open(corpus_file, "r").read_bytes(size)
    assert_equal(len(corpus_bytes), size)
    var corpus = String(from_utf8=Span(corpus_bytes))
    var lines = patterns.split("\\n")
    var index = 0
    for character in corpus.codepoint_slices():
        var pattern = String(lines[index])
        var expected = String(character)
        var tokenizer = CountVectorizer(token_pattern=pattern).build_tokenizer()
        var tokens = tokenizer(expected)
        if len(tokens) != 1 or tokens[0] != expected:
            raise Error(String("Named escape differs from sklearn for ", pattern))
        index += 1
    assert_equal(index, len(lines))
"""


def check_names(reference, aliases, derived_names):
    candidates = dict(name_records(aliases))
    for prefix, spans in derived_ranges(derived_names).items():
        for start, end in spans:
            candidates.update((f"{prefix}{cp:04X}", cp) for cp in range(start, end + 1))

    patterns = []
    population = bytearray()
    for index, (name, cp) in enumerate(candidates.items()):
        # Every name is exercised, including ASCII case-insensitive lookup.
        spelling = name.lower() if index % 2 else name
        pattern = rf"\N{{{spelling}}}"
        expected = chr(cp)
        assert reference(token_pattern=pattern).build_tokenizer()(expected) == [expected], pattern
        patterns.append(pattern)
        population.extend(expected.encode())

    pattern_file = BUILD / "unicode-named-patterns.txt"
    corpus_file = BUILD / "unicode-named-characters.bin"
    pattern_file.write_text("\n".join(patterns), encoding="utf-8")
    corpus_file.write_bytes(population)

    invalid = {
        r"\N": "missing {",
        r"[\NEM DASH]": "missing {",
        r"\N{EM DASH": "unterminated Unicode name",
        r"\N{}": "empty Unicode name",
        r"[\N{KEYCAP DIGIT ONE}]": "undefined character name",
        r"\N{ EM DASH}": "undefined character name",
        r"\N{EM  DASH}": "undefined character name",
        r"\N{ÉM DASH}": "undefined character name",
        r"\N{EM DASH }": "undefined character name",
        r"\N{CJK UNIFIED IDEOGRAPH-04E00}": "undefined character name",
        r"\N{CJK UNIFIED IDEOGRAPH-2A6E0}": "undefined character name",
        r"\N{CJK UNIFIED IDEOGRAPH-110000}": "undefined character name",
        r"\N{TANGUT IDEOGRAPH-187F8}": "undefined character name",
        r"\N{HANGUL SYLLABLE XX}": "undefined character name",
    }
    lines = [
        "def compare_names() raises:",
        f"    check_names({count.literal(str(pattern_file))}, "
        f"{count.literal(str(corpus_file))}, {len(population)})",
    ]
    for pattern, message in invalid.items():
        try:
            reference(token_pattern=pattern).build_tokenizer()
        except re.error:
            pass
        else:
            raise AssertionError(f"Reference accepted {pattern!r}")
        lines.extend([
            f"    with assert_raises(contains={count.literal(message)}):",
            f"        _ = CountVectorizer(token_pattern={count.literal(pattern)}).build_tokenizer()",
        ])
    validate(
        "named_escape_population", [count.HEADER, POPULATION_CHECK, "\n".join(lines)],
        ["compare_names"],
    )
    print(f"PASS: {len(patterns):,} Unicode names and {len(invalid)} invalid patterns "
          f"against sklearn {sklearn.__version__}", flush=True)


def main(aliases, derived_names):
    reference = CountVectorizer
    check_names(reference, aliases, derived_names)
    docs = ["éé ê ë—— e", "你好 한글 한글𗀀", "a\t b\t— ё ë"]
    raw = [doc.encode("utf-8") for doc in docs]
    paths = []
    for index, doc in enumerate(raw):
        path = BUILD / f"named-escape-document-{index}.txt"
        path.write_bytes(doc)
        paths.append(str(path))
    handles, query_handles = count.file_fixtures("named-escapes", raw)
    cases = [
        (docs, docs[::-1], "content",
         r"(?x)[\N{latin small letter e with acute}-\N{LATIN SMALL LETTER E WITH DIAERESIS}]+"),
        (raw, raw[::-1], "content",
         r"(\N{TANGUT IDEOGRAPH-17000}|\N{CJK UNIFIED IDEOGRAPH-4F60}\w*|\N{HANGUL SYLLABLE HAN}+)"),
        (paths, paths[::-1], "filename", r"(?a)\N{EM DASH}{1,2}|(?:\N{TAB})(\w?)"),
        (handles, query_handles, "file", r"(?i)\N{LATIN CAPITAL LETTER E WITH DIAERESIS}+"),
    ]
    check_vectorizers(reference, [
        (train, query, {"token_pattern": pattern, "input": mode, "lowercase": False, "ngram_range": (1, 2)})
        for train, query, mode, pattern in cases
    ], "named_escape")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
