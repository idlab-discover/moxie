"""Compare dense TF-IDF vectorization to the pinned sklearn text.py bodies."""

from contextlib import ExitStack
from codecs import BOM_UTF8, BOM_UTF32_BE, BOM_UTF32_LE
from itertools import product
import subprocess
import warnings

import numpy as np

from count_parity import (
    ACCENT_CALLBACK,
    ALTERNATION_DOCS,
    ATOMIC_GROUP_DOCS,
    BOUNDED_GROUP_DOCS,
    EMPTY_MATCH_DOCS,
    FILE_HELPER,
    FIXED_GROUP_DOCS,
    GROUPED_ALTERNATION_DOCS,
    IGNORE_CASE_DOCS,
    LITERAL_ESCAPE_DOCS,
    LOOKAHEAD_DOCS,
    LOOKBEHIND_DOCS,
    OPTIONAL_GROUP_DOCS,
    ORDINAL_PATTERN,
    ORDINAL_QUERY,
    ORDINAL_TRAIN,
    POSSESSIVE_DOCS,
    SCOPED_FLAG_DOCS,
    UNBOUNDED_GROUP_DOCS,
    VERBOSE_DOCS,
    WILDCARD_DOCS,
    WINDOWS1251_DOCS,
    document_expression,
    document_type,
    file_fixtures,
    literal,
    prefix_marker,
    reference_documents,
    reference_text,
)
from parity import (
    BUILD,
    MOJO,
    MOXIE,
    REVISION,
    compiler_command,
    mojo_values,
    pinned_definitions,
    reference_transformer,
)


def mojo_case(index, reference, train, query, **options):
    file_input = options.get("input") == "file"
    with warnings.catch_warnings(), ExitStack() as stack:
        warnings.simplefilter("ignore", RuntimeWarning)  # Unseen fixed terms without smoothing.
        warnings.simplefilter("ignore", UserWarning)  # Integer count dtype in sklearn.
        fitted = reference(**options)
        X = fitted.fit_transform(reference_documents(stack, train, file_input))
        Y = fitted.transform(reference_documents(stack, query, file_input))
        fit_only = reference(**options).fit(reference_documents(stack, train, file_input))
        fit_only_query = fit_only.transform(reference_documents(stack, query, file_input))
    count_dtype = np.dtype(options.get("dtype", np.float64)).name
    result_dtype = X.dtype.name
    params = []
    for name, value in options.items():
        if name == "dtype":
            continue
        argument = literal(value)
        if name == "vocabulary":
            argument = f"List[String]({argument})"
        if name in ("analyzer", "stop_words"):
            argument = f"String({argument})"
        if name in ("min_df", "max_df") and isinstance(value, float):
            argument = f"Float64({argument})"
        params.append(f"{name}={argument}")
    element = document_type(train, file_input)
    lines = [
        "@no_inline",
        f"def case_{index}() raises:",
        f"    var model = TfidfVectorizer[DType.{count_dtype}]({', '.join(params)})",
        f"    var train: List[{element}] = {document_expression(train, file_input)}",
        f"    var query: List[{element}] = {document_expression(query, file_input)}",
        f"    var X: NDArray[DType.{result_dtype}] = model.fit_transform(train)",
        f"    compare(X, {mojo_values(X.toarray())})",
        f"    compare(model.transform(query), {mojo_values(Y.toarray())})",
        f"    assert_equal(model.get_feature_names_out(), {literal(fitted.get_feature_names_out().tolist())})",
        f"    assert_equal(model.fixed_vocabulary_(), {fitted.fixed_vocabulary_})",
        "    var inverse = model.inverse_transform(X)",
    ]
    for row, terms in enumerate(fitted.inverse_transform(X)):
        lines.append(f"    assert_equal(inverse[{row}], {literal(sorted(terms.tolist(), key=fitted.vocabulary_.get))})")
    if fitted.use_idf:
        lines.append(f"    compare(model.idf_(), {mojo_values(fitted.idf_)})")
    lines.extend([
        "    var cloned = clone(model)",
        *([
            f"    train = {document_expression(train, file_input)}",
            f"    query = {document_expression(query, file_input)}",
        ] if file_input else []),
        "    _ = cloned.fit(train)",
        f"    compare(cloned.transform(query), {mojo_values(fit_only_query.toarray())})",
    ])
    return "\n".join(lines)


def reference_vectorizer():
    namespace = reference_text()
    namespace["TfidfTransformer"] = reference_transformer()
    return pinned_definitions(
        "sklearn/feature_extraction/text.py", {"TfidfVectorizer"}, namespace,
    )["TfidfVectorizer"]


def windows1251_vectorizer_cases(reference, start):
    train_files, query_files = file_fixtures("windows-1251", WINDOWS1251_DOCS)
    return [
        mojo_case(start, reference, list(WINDOWS1251_DOCS[:2]), list(WINDOWS1251_DOCS[2:]),
                  encoding="cp1251", decode_error="ignore"),
        mojo_case(start + 1, reference, train_files, query_files,
                  input="file", encoding="windows-1251", decode_error="replace",
                  analyzer="char_wb", dtype=np.float32),
    ]


def wildcard_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, WILDCARD_DOCS, WILDCARD_DOCS[::-1],
                  token_pattern=pattern, dtype=np.float32, sublinear_tf=True)
        for i, pattern in enumerate((r"(?m)^(.+?)$", r"(?us)\A(.+)\z", r"(?asm)(\w.+?)$"))
    ]


def literal_escape_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, LITERAL_ESCAPE_DOCS, LITERAL_ESCAPE_DOCS[::-1],
                  token_pattern=pattern, dtype=np.float32, sublinear_tf=True)
        for i, pattern in enumerate((
            r"[\u00e9-\u00eb]+", r"(?:\t|\x23)(\w+)", r"(\U0001f600+)",
        ))
    ]


def top_level_alternation_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, ALTERNATION_DOCS, ALTERNATION_DOCS[::-1],
                  token_pattern=pattern, dtype=np.float32, sublinear_tf=True)
        for i, pattern in enumerate((r"\d+|\w+", r"a|(\d+)|é+", r"|a|ab"))
    ]


def empty_match_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, EMPTY_MATCH_DOCS, EMPTY_MATCH_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            ("", np.float64), (r"\A\z", np.float32),
            (r"((?:|a))b??", np.float64), (r"(?:|a)(\w*?)", np.float32),
        ))
    ]


def grouped_alternation_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, GROUPED_ALTERNATION_DOCS, GROUPED_ALTERNATION_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(?:[a-z]+|\d+)", np.float32), (r"((?:ab|\d+)|a+)b", np.float64),
            (r"(?:|\d+)(\w*?)", np.float32), (r"(?m)^(?:[A-Z]+|é+|\d+)$", np.float64),
        ))
    ]


def optional_group_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, OPTIONAL_GROUP_DOCS, OPTIONAL_GROUP_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(ab)?b", np.float32), (r"(?:a|é)??", np.float64),
            (r"((?:ab|a){,1}?)b", np.float32), (r"(?:(a){0}|é)b", np.float64),
        ))
    ]


def fixed_group_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, FIXED_GROUP_DOCS, FIXED_GROUP_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(ab|a){2}b", np.float32), (r"(?:(a)|é){2,2}?", np.float64),
            (r"((?:|a)){2}", np.float32), (r"(?:é(?:ab|a){2}){2}", np.float64),
        ))
    ]


def bounded_group_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, BOUNDED_GROUP_DOCS, BOUNDED_GROUP_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(ab|a){2,4}b", np.float32), (r"(?:(a)|é){1,3}", np.float64),
            (r"(é|😀){0,3}?", np.float32), (r"(?:(?:a|é){1,2}b?){2,3}", np.float64),
        ))
    ]


def unbounded_group_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, UNBOUNDED_GROUP_DOCS, UNBOUNDED_GROUP_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(ab|a){2,}?b", np.float32), (r"(?:(a)|é)+", np.float64),
            (r"(é|😀)*?", np.float32), (r"(?:(?:a|é)+b?)+", np.float64),
        ))
    ]


def lookahead_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, LOOKAHEAD_DOCS, LOOKAHEAD_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(?=([a-z]{2}))", np.float32), (r"\b(?!skip:)[a-z]+(?=:)", np.float64),
            (r"(?:(?=(a))a|é)+", np.float32), (r"(?=(a+))|a", np.float64),
        ))
    ]


def lookbehind_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, LOOKBEHIND_DOCS, LOOKBEHIND_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(?<=(.))", np.float32), (r"(?<!é).", np.float64),
            (r"(?:(?<=(a))b|é)+", np.float32), (r"(?<=(a))|a", np.float64),
        ))
    ]


def atomic_group_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, ATOMIC_GROUP_DOCS, ATOMIC_GROUP_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(?>ab|a)b", np.float32), (r"(?>(a|é)+)b", np.float64),
            (r"(?>|a)b??", np.float32), (r"(?>(?:(a)|é)){2,3}", np.float64),
        ))
    ]


def possessive_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, POSSESSIVE_DOCS, POSSESSIVE_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"[é😀]{1,2}+é|a", np.float32), (r"(a|ab){2}+|b", np.float64),
            (r"(a?)*+", np.float32), (r"(?:(a)|é){1,3}+", np.float64),
        ))
    ]


def nullable_group_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, POSSESSIVE_DOCS, POSSESSIVE_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(a?)*", np.float32), (r"(a?)*?", np.float64),
            (r"(?:|a){0,3}b|é", np.float32), (r"(?:(a)|é|){2,4}?b|😀", np.float64),
        ))
    ]


def verbose_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, VERBOSE_DOCS, VERBOSE_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(?x: a (?-x: # ) b + ) | \w+", np.float32),
            ("(?x) (a | é) # optional capture\n ??", np.float64),
            (r"(?# note)(a(?# escaped \) close)+) | \d+", np.float32),
            (r"(?xm) ^ (?: \w+ | \# ) $", np.float64),
        ))
    ]


def scoped_flag_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, SCOPED_FLAG_DOCS, SCOPED_FLAG_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(?a:(\b\w+\b))(?u:\w+)", np.float32),
            (r"(?m)(?-m:^a$)|^b$", np.float64),
            (r"(?s)(?-s:.)|.", np.float32),
            (r"(?xu: [\w]+ (?-x: # ) (?a:\d+) )", np.float64),
        ))
    ]


def ignore_case_vectorizer_cases(reference, start):
    return [
        mojo_case(start + i, reference, IGNORE_CASE_DOCS, IGNORE_CASE_DOCS[::-1],
                  token_pattern=pattern, dtype=dtype, lowercase=False, sublinear_tf=True)
        for i, (pattern, dtype) in enumerate((
            (r"(?i)(café)", np.float32),
            (r"(?ai)[a-z]+|(?u:[^a-z\s]+)", np.float64),
            (r"(?i)[𐐀-𐐁]+|(?-i:XYZ)", np.float32),
        ))
    ]


def inverse_cases(count_reference, tfidf_reference):
    matrices = [
        ("float32", np.array([[0, -0.5], [2, 0]], dtype=np.float32)),
        ("int32", np.array([[0, 0, -3, 0], [1, 0, 0, 0]], dtype=np.int32)),
        ("bool", np.array([[False, True, False]], dtype=np.bool_)),
        ("int32", np.array([[0, 0, 0, 1]], dtype=np.int32)),
        ("float32", np.array([[np.inf]], dtype=np.float32)),
        ("int32", np.zeros((1, 0), dtype=np.int32)),
    ]
    docs = ["tea cocoa coffee", "tea tea"]
    cases = []
    for estimator, reference in (
        ("CountVectorizer", count_reference), ("TfidfVectorizer", tfidf_reference)
    ):
        model = reference().fit(docs)
        name = f"inverse_{estimator}"
        lines = [
            f"def {name}() raises:",
            f"    var documents: List[String] = {literal(docs)}",
            f"    var model = {estimator}()",
            "    _ = model.fit(documents)",
        ]
        for i, (dtype, matrix) in enumerate(matrices):
            var = f"X_{i}"
            rows, columns = matrix.shape
            lines.append(f"    var {var} = zeros[DType.{dtype}](Shape({rows}, {columns}))")
            for offset, value in enumerate(matrix.ravel().tolist()):
                entry = "inf[DType.float32]()" if np.isinf(value) else literal(value)
                lines.append(f"    {var}.unsafe_set({offset}, {entry})")
            try:
                terms = [row.tolist() for row in model.inverse_transform(matrix)]
            except IndexError:
                lines.extend([
                    '    with assert_raises(contains="IndexError:"):',
                    f"        _ = model.inverse_transform({var})",
                ])
            except ValueError:
                lines.extend([
                    '    with assert_raises(contains="ValueError:"):',
                    f"        _ = model.inverse_transform({var})",
                ])
            else:
                lines.append(f"    assert_equal(model.inverse_transform({var}), {literal(terms)})")
        cases.append((name, "\n".join(lines)))
    return cases


def main():
    reference = reference_vectorizer()
    train = ["Tea tea steep; Café", "Café COFFEE and the tea", "coffee tea latte tea", "the and"]
    query = ["TEA tea Latte latte", "unknown", "Café; and the"]
    settings = [
        dict(norm=norm, use_idf=use_idf, smooth_idf=smooth_idf, sublinear_tf=sublinear_tf, dtype=dtype)
        for norm, use_idf, smooth_idf, sublinear_tf, dtype in product(
            (None, "l1", "l2"), (False, True), (False, True), (False, True), (np.float32, np.float64)
        )
    ]
    settings.extend([
        {"dtype": np.int64, "binary": True, "use_idf": False, "norm": None},
        {"stop_words": "english", "ngram_range": (1, 2), "min_df": 2},
        {"max_df": 0.8, "max_features": 2},
        {"analyzer": "char", "ngram_range": (2, 3), "lowercase": False},
        {"analyzer": "char_wb", "ngram_range": (2, 3), "min_df": 2},
        {"vocabulary": ["tea", "café", "absent"], "smooth_idf": False},
        {"strip_accents": "ascii", "lowercase": False},
        {"strip_accents": "unicode", "analyzer": "char_wb", "ngram_range": (1, 2)},
        {"strip_accents": prefix_marker, "lowercase": True},
        {"token_pattern": r"(?u)\b\w{2,3}\b", "stop_words": "english", "ngram_range": (1, 2)},
        {"token_pattern": r"(?a)\b\w{2,4}\b", "dtype": np.float32},
        {"token_pattern": r"\b(\w{2,3})", "ngram_range": (1, 2)},
        {"token_pattern": r"(?u)(\w{2,3})\b", "dtype": np.float32},
        {"token_pattern": r"(?a)\w{2,3}", "sublinear_tf": True},
        {"token_pattern": r"(?u)\b(\w{0,2})\b", "dtype": np.float32},
        {"token_pattern": r"(?a)\w*", "ngram_range": (1, 2), "sublinear_tf": True},
        {"token_pattern": r"(?u)\w*?", "ngram_range": (1, 2), "sublinear_tf": True},
        {"token_pattern": r"(?a)(\w{,2}?)\b", "dtype": np.float32},
        {"token_pattern": r"\b\w{2,3}?", "binary": True},
        {"token_pattern": r"\b([A-Za-z]+)\b", "lowercase": False, "ngram_range": (1, 2)},
        {"token_pattern": r"(?a)\b[a-z]{1,4}\b", "dtype": np.float32},
        {"token_pattern": r"[^ a-z]{,2}?\b", "sublinear_tf": True},
        {"token_pattern": r"(?u)\b([a-zé]+)\b", "dtype": np.float32, "ngram_range": (1, 2)},
        {"token_pattern": r"(?a)\b([a-zé]+)\b", "sublinear_tf": True},
        {"token_pattern": r"[^à-ö]+?", "binary": True},
    ])
    cases = [mojo_case(i, reference, train, query, **params) for i, params in enumerate(settings)]
    category_train = ["tea 1٣ 1٣ café", "Fullwidth １２ and Ⅳ", "coffee 123\t7"]
    category_query = ["CAFÉ 1٣ 7", "٢a Ⅳ", ""]
    for pattern in (r"\d+", r"(?a)[\d_]+", r"[\w-]+", r"(?u)\S+?", r"[^\D]+"):
        cases.append(mojo_case(
            len(cases), reference, category_train, category_query,
            token_pattern=pattern, ngram_range=(1, 2),
        ))
    for dtype in (np.float32, np.float64):
        cases.append(mojo_case(
            len(cases), reference, ORDINAL_TRAIN, ORDINAL_QUERY,
            token_pattern=ORDINAL_PATTERN, sublinear_tf=True, dtype=dtype,
        ))
    anchor_train = ["Café\n", "Coffee", "\nTea", "", "Tea\nCoffee", "xTea", "éTea"]
    anchor_query = ["Café\n\n", "Coffee\n", "Tea", "Tea\r\n", "xCoffee", ""]
    for pattern in (r"^(\w+)$", r"\A(\w+)\Z", r"\A(\w*)\z", r"\B(\w+)$", r"(?a)\B(\w*)$"):
        cases.append(mojo_case(
            len(cases), reference, anchor_train, anchor_query,
            token_pattern=pattern, dtype=np.float32, sublinear_tf=True,
        ))
    train_files, query_files = file_fixtures("utf-8")
    cases.append(mojo_case(
        len(cases), reference, train_files, query_files,
        input="file", decode_error="replace", dtype=np.float32,
    ))
    cases.append(mojo_case(
        len(cases), reference, [b"CAF\xc3\x89 tea tea", b"coffee \xe2\x82", b""],
        [b"caf\xc3\xa9 \xffcoffee", b""],
        decode_error="replace", strip_accents="unicode", dtype=np.float32,
    ))
    train_files, query_files = file_fixtures("iso8859-1")
    cases.append(mojo_case(
        len(cases), reference, train_files, query_files, input="file", encoding="iso8859-1",
    ))
    cases.append(mojo_case(
        len(cases), reference, [BOM_UTF8 + b"Tea tea", b"Coffee tea"],
        [BOM_UTF8 + b"Coffee", BOM_UTF8], encoding="utf-8-sig", analyzer="char",
    ))
    train_files, query_files = file_fixtures("utf-16-be", [
        (" " * 32767 + "😀 Tea tea").encode("utf-16-be"),
        "Coffee café".encode("utf-16-be"),
        "😀 café".encode("utf-16-be"),
    ])
    cases.append(mojo_case(
        len(cases), reference, train_files, query_files,
        input="file", encoding="utf-16-be", analyzer="char_wb", dtype=np.float32,
    ))
    train_files, query_files = file_fixtures("utf-32", [
        BOM_UTF32_BE + (" " * 16383 + "😀 Tea tea").encode("utf-32-be"),
        BOM_UTF32_LE + "Coffee café".encode("utf-32-le"),
        BOM_UTF32_BE + "😀 café".encode("utf-32-be") + b"\x00\x00\xfe",
    ])
    cases.append(mojo_case(
        len(cases), reference, train_files, query_files,
        input="file", encoding="utf-32", decode_error="replace",
        analyzer="char_wb", dtype=np.float32,
    ))
    cp1252_docs = [b"CAF\xc9 \x8cuf \x80", b"Caf\xe9 co\x81coa", b"\x9cuf cocoa \x97"]
    cases.append(mojo_case(
        len(cases), reference, cp1252_docs[:2], cp1252_docs[2:],
        encoding="cp1252", decode_error="ignore",
    ))
    train_files, query_files = file_fixtures("windows-1252", cp1252_docs)
    cases.append(mojo_case(
        len(cases), reference, train_files, query_files,
        input="file", encoding="windows-1252", decode_error="replace",
        analyzer="char_wb", dtype=np.float32,
    ))
    cases.extend(windows1251_vectorizer_cases(reference, len(cases)))
    cases.extend(wildcard_vectorizer_cases(reference, len(cases)))
    cases.extend(literal_escape_vectorizer_cases(reference, len(cases)))
    cases.extend(top_level_alternation_vectorizer_cases(reference, len(cases)))
    cases.extend(empty_match_vectorizer_cases(reference, len(cases)))
    cases.extend(grouped_alternation_vectorizer_cases(reference, len(cases)))
    cases.extend(optional_group_vectorizer_cases(reference, len(cases)))
    cases.extend(fixed_group_vectorizer_cases(reference, len(cases)))
    cases.extend(bounded_group_vectorizer_cases(reference, len(cases)))
    cases.extend(unbounded_group_vectorizer_cases(reference, len(cases)))
    cases.extend(lookahead_vectorizer_cases(reference, len(cases)))
    cases.extend(lookbehind_vectorizer_cases(reference, len(cases)))
    cases.extend(atomic_group_vectorizer_cases(reference, len(cases)))
    cases.extend(possessive_vectorizer_cases(reference, len(cases)))
    cases.extend(nullable_group_vectorizer_cases(reference, len(cases)))
    cases.extend(verbose_vectorizer_cases(reference, len(cases)))
    cases.extend(scoped_flag_vectorizer_cases(reference, len(cases)))
    cases.extend(ignore_case_vectorizer_cases(reference, len(cases)))
    inverse = inverse_cases(reference_text()["CountVectorizer"], reference)
    calls = "\n".join([
        *(f"    case_{i}()" for i in range(len(cases))),
        *(f"    {name}()" for name, _ in inverse),
    ])
    source = BUILD / "tfidf_vectorizer_parity.mojo"
    output = BUILD / "tfidf_vectorizer_parity"
    header = MOJO.replace("import assert_equal, assert_true", "import assert_equal, assert_raises, assert_true").replace(
        "from moxie.feature_extraction.text import TfidfTransformer",
        "from moxie.base import clone\n"
        "from moxie.feature_extraction.text import CountVectorizer, TfidfVectorizer",
    )
    source.write_text("\n\n".join(
        [FILE_HELPER, header, ACCENT_CALLBACK, *cases, *(source for _, source in inverse),
         f"def main() raises:\n{calls}\n"]
    ), encoding="utf-8")
    subprocess.run(compiler_command([
        "mojo", "build", "-O3", "--fp-mode=contract=off", "-I", BUILD / "deps",
        source, "-o", output,
    ]), check=True, cwd=MOXIE)
    subprocess.run([output], check=True)
    print(f"PASS: {len(cases)} dense TfidfVectorizer differential cases against sklearn {REVISION}")
    print(f"PASS: CountVectorizer and TfidfVectorizer dense inverse cases against sklearn {REVISION}")


if __name__ == "__main__":
    main()
