from std.io import FileHandle
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from numojo import NDArray, NDArrayStrides, Shape, zeros
from moxie.base import clone
from moxie.feature_extraction.text import CountVectorizer, CountVectorizerParams, strip_tags
from moxie.feature_extraction.text import TfidfTransformer
from moxie.pipeline import TransformerPipeline


def split_on_comma(document: String) raises -> List[String]:
    var parts = List[String]()
    for part in document.split(","):
        parts.append(String(part))
    return parts^


def uppercase_only(document: String) raises -> String:
    return String("PRE,", document)


def reject_document(document: String) raises -> String:
    raise Error("accent callback rejected document")


def test_configuration_and_lifecycle() raises:
    var model = CountVectorizer()
    var train: List[String] = ["New York new", "York City", "new place"]
    with assert_raises(contains="NotFittedError: Vocabulary not fitted or provided"):
        _ = model.transform(train)
    with assert_raises(contains="NotFittedError: Vocabulary not fitted or provided"):
        _ = model.get_feature_names_out()
    _ = model.fit(train)
    assert_true(model.__sklearn_is_fitted__())
    assert_false(model.fixed_vocabulary_())
    assert_equal(model.get_feature_names_out(), ["city", "new", "place", "york"])
    var vocabulary = model.vocabulary_()
    assert_equal(vocabulary["york"], 3)
    vocabulary["new"] = 0
    assert_equal(model.vocabulary_()["new"], 1)
    var fitted_copy = model.copy()
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    var params = model.get_params()
    params.binary = True
    params.ngram_range = (2, 2)
    var refit: List[String] = ["New York new york"]
    var counts = model.set_params(params).fit_transform(refit)
    assert_equal(counts.shape, Shape(1, 2))
    assert_equal(counts.unsafe_get(0), 1)
    assert_equal(model.get_feature_names_out(), ["new york", "york new"])
    assert_equal(fitted_copy.get_feature_names_out(), ["city", "new", "place", "york"])
    var empty: List[String] = []
    with assert_raises(contains="empty vocabulary"):
        _ = model.fit(empty)
    assert_equal(model.transform([]).shape, Shape(0, 2))
    assert_equal(model.get_feature_names_out(), ["new york", "york new"])


def test_fixed_vocabulary_and_strided_inverse() raises:
    var dictionary: Dict[String, Int] = {"tea": 1, "coffee": 0, "cocoa": 2}
    var model = CountVectorizer(vocabulary=dictionary^)
    var docs: List[String] = ["tea tea Other", "coffee cocoa"]
    var got = model.transform(docs)
    assert_equal(got.shape, Shape(2, 3))
    assert_equal(got.unsafe_get(1), 2)
    assert_equal(got.unsafe_get(3), 1)
    assert_equal(model.get_feature_names_out(), ["coffee", "tea", "cocoa"])
    assert_true(model.fixed_vocabulary_())
    assert_false(model.__sklearn_is_fitted__())
    var base = zeros[DType.int64](Shape(10))
    base.unsafe_set(3, 1)
    base.unsafe_set(5, 2)
    base.unsafe_set(6, 3)
    var view = base.view_with_layout(Shape(2, 3), NDArrayStrides(4, -1), 3)
    var terms = model.inverse_transform(view)
    assert_equal(terms[0], ["coffee"])
    assert_equal(terms[1], ["tea", "cocoa"])
    var prefix = base.view_with_layout(Shape(2, 2), NDArrayStrides(4, -1), 3)
    var prefix_terms = model.inverse_transform(prefix)
    assert_equal(prefix_terms[0], ["coffee"])
    assert_equal(prefix_terms[1], ["tea"])
    var excess = zeros[DType.float32](Shape(1, 4))
    excess.unsafe_set(2, -1)
    assert_equal(model.inverse_transform(excess)[0], ["cocoa"])
    excess.unsafe_set(3, 1)
    with assert_raises(contains="IndexError: inverse feature index out of range"):
        _ = model.inverse_transform(excess)
    var duplicates: List[String] = ["a", "a"]
    var invalid = CountVectorizer(vocabulary=duplicates^)
    with assert_raises(contains="duplicate term"):
        _ = invalid.fit(docs)
    var invalid_map: Dict[String, Int] = {"a": 1}
    invalid = CountVectorizer(vocabulary=invalid_map^)
    with assert_raises(contains="unique and contiguous"):
        _ = invalid.fit(docs)


def test_typed_analysis_hooks() raises:
    var model = CountVectorizer(preprocessor=uppercase_only, tokenizer=split_on_comma,
                                token_pattern=None, ngram_range=(1, 2))
    assert_equal(model.build_preprocessor()("A,B"), "PRE,A,B")
    assert_equal(model.build_tokenizer()("x,y"), ["x", "y"])
    var build = model.build_analyzer()
    assert_equal(build("A,B"), ["PRE", "A", "B", "PRE A", "A B"])
    var callable = CountVectorizer(analyzer=split_on_comma, preprocessor=uppercase_only,
                                   token_pattern="unsupported", ngram_range=(2, 3))
    var docs: List[String] = ["A,B,A"]
    var counts = callable.fit_transform(docs)
    assert_equal(callable.get_feature_names_out(), ["A", "B"])
    assert_equal(counts.unsafe_get(0), 2)
    var stop: List[String] = ["remove"]
    var custom = CountVectorizer(stop_words=stop^)
    assert_true("remove" in custom.get_stop_words())
    assert_equal(custom.build_analyzer()("Remove retain"), ["retain"])


def test_accent_preprocessing() raises:
    var docs: List[String] = ["CAFÉ Café ßß", "cafe"]
    var model = CountVectorizer(strip_accents="ascii")
    var counts = model.fit_transform(docs)
    assert_equal(model.get_feature_names_out(), ["cafe"])
    assert_equal(counts.unsafe_get(0), 2)
    var snapshot = model.build_preprocessor()
    assert_equal(snapshot("ᴬÉ"), "Ae")

    var params = model.get_params()
    params.strip_accents = String("unicode")
    params.lowercase = False
    _ = model.set_params(params).fit(docs)
    assert_equal(model.get_feature_names_out(), ["CAFE", "Cafe", "cafe", "ßß"])
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.build_preprocessor()("CAFÉ"), "CAFE")
    assert_equal(snapshot("CAFÉ"), "cafe")

    with assert_raises(contains="ValueError: strip_accents"):
        _ = CountVectorizer(strip_accents="unknown").build_preprocessor()
    var custom = CountVectorizer(strip_accents="ascii", preprocessor=uppercase_only)
    assert_equal(custom.build_preprocessor()("É"), "PRE,É")
    var analyzer = CountVectorizer(strip_accents="ascii", analyzer=split_on_comma)
    assert_equal(analyzer.build_analyzer()("CAFÉ,ßß"), ["CAFÉ", "ßß"])
    var invalid = CountVectorizer(strip_accents="unknown", preprocessor=uppercase_only)
    assert_equal(invalid.build_preprocessor()("É"), "PRE,É")
    with assert_raises(contains="ValueError: strip_accents"):
        _ = invalid.fit(docs)

    params.strip_accents = uppercase_only
    params.lowercase = True
    _ = model.set_params(params)
    assert_equal(model.build_preprocessor()("CAFÉ"), "PRE,café")
    var callback_clone = clone(model)
    assert_false(callback_clone.__sklearn_is_fitted__())
    assert_equal(callback_clone.build_analyzer()("CAFÉ"), ["PRE", "café"])
    var bypass = CountVectorizer(strip_accents=reject_document, preprocessor=uppercase_only)
    assert_equal(bypass.build_preprocessor()("CAFÉ"), "PRE,CAFÉ")
    var callback_analyzer = CountVectorizer(strip_accents=reject_document, analyzer=split_on_comma)
    assert_equal(callback_analyzer.build_analyzer()("CAFÉ,ßß"), ["CAFÉ", "ßß"])

    params.strip_accents = reject_document
    _ = model.set_params(params)
    with assert_raises(contains="accent callback rejected document"):
        _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["CAFE", "Cafe", "cafe", "ßß"])
    params.strip_accents = None
    _ = model.set_params(params)
    assert_equal(model.build_preprocessor()("CAFÉ"), "café")


def test_validation_and_decode() raises:
    var docs: List[String] = ["one two", "one three"]
    var model = CountVectorizer(token_pattern="(a)\\2")
    with assert_raises(contains="invalid group reference"):
        _ = model.fit(docs)
    _ = model.set_params(CountVectorizerParams(min_df=2, max_df=Float64(0.5)))
    with assert_raises(contains="max_df corresponds"):
        _ = model.fit(docs)
    _ = model.set_params(CountVectorizerParams(min_df=2))
    var rare: List[String] = ["two", "three"]
    with assert_raises(contains="no terms remain"):
        _ = model.fit(rare)
    _ = model.set_params(CountVectorizerParams(ngram_range=(2, 1)))
    with assert_raises(contains="ngram bounds"):
        _ = model.fit(docs)
    var invalid: List[UInt8] = [65, 0xF0, 0x90, 66, 0xC0, 0x80, 0xC2, 0xA9]
    with assert_raises(contains="UnicodeDecodeError"):
        _ = CountVectorizer().decode(Span(invalid))
    assert_equal(CountVectorizer(decode_error="replace").decode(Span(invalid)), "A�B��©")
    assert_equal(CountVectorizer(decode_error="ignore").decode(Span(invalid)), "AB©")
    assert_equal(CountVectorizer(encoding="ascii", decode_error="ignore").decode(Span(invalid)), "AB")
    assert_equal(strip_tags("<a>é</a> <> <界"), " é  <> <界")


def test_whole_word_pattern_snapshots_and_validation() raises:
    var docs: List[String] = ["a abc abcde élan", "x ² ½"]
    var model = CountVectorizer(token_pattern="\\b\\w{2,4}\\b")
    var snapshot = model.build_tokenizer()
    _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["abc", "élan"])

    var params = model.get_params()
    params.token_pattern = String("(?a)\\b\\w\\b")
    _ = model.set_params(params).fit(docs)
    assert_equal(model.get_feature_names_out(), ["a", "x"])
    assert_equal(snapshot(docs[0]), ["abc", "élan"])
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.build_tokenizer()(docs[1]), ["x"])

    params.token_pattern = String("\\b\\w{4,2}\\b")
    _ = model.set_params(params)
    with assert_raises(contains="repetition bounds are reversed"):
        _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["a", "x"])
    with assert_raises(contains="repetition is too large"):
        _ = CountVectorizer(token_pattern="\\b\\w{4294967295,}\\b").build_tokenizer()
    var optional = CountVectorizer(token_pattern="\\b\\w{0,2}\\b").build_tokenizer()
    assert_equal(optional(" a öbc !"), ["a", "", "", ""])
    params.token_pattern = String("\\b(\\w{2,4}?)")
    _ = model.set_params(params).fit(docs)
    assert_equal(model.get_feature_names_out(), ["ab", "él"])
    assert_equal(clone(model).build_tokenizer()(docs[0]), ["ab", "ab", "él"])
    assert_equal(snapshot(docs[0]), ["abc", "élan"])
    with assert_raises(contains="unsupported word token_pattern"):
        _ = CountVectorizer(token_pattern="\\w+??").build_tokenizer()
    with assert_raises(contains="token_pattern must be a string"):
        _ = CountVectorizer(token_pattern=None).build_tokenizer()
    with assert_raises(contains="More than 1 capturing group in token pattern"):
        _ = CountVectorizer(token_pattern="(\\w)(\\w)").build_tokenizer()
    var custom = CountVectorizer(tokenizer=split_on_comma, token_pattern="[a-z]+|[0-9]+")
    assert_equal(custom.build_tokenizer()("x,y"), ["x", "y"])
    var characters = CountVectorizer(analyzer=String("char"), token_pattern="[a-z]+|[0-9]+")
    assert_equal(characters.build_analyzer()("A?"), ["a", "?"])


def test_token_sequence_validation_and_snapshots() raises:
    var model = CountVectorizer(token_pattern="[0-9]{1,3}(?:st|nd|rd|th)\\s\\b(\\w{2,})\\b")
    var tokenize = model.build_tokenizer()
    var docs: List[String] = ["1st document", "2nd sample 3rd one", "4th document"]
    var counts = model.fit_transform(docs)
    assert_equal(counts.shape, Shape(3, 3))
    assert_equal(model.get_feature_names_out(), ["document", "one", "sample"])

    var params = model.get_params()
    params.token_pattern = String("([0-9]{1,3}(?:st|nd|rd|th))\\s\\b(\\w{2,})\\b")
    _ = model.set_params(params)
    with assert_raises(contains="More than 1 capturing group in token pattern"):
        _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["document", "one", "sample"])
    assert_equal(tokenize("1st café 2nd café 3rd x"), ["café", "café"])

    for pattern in ["(?:a|", "(a", "a)"]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_top_level_token_alternation() raises:
    var model = CountVectorizer(token_pattern="a|ab|\\d+|é+")
    var snapshot = model.build_tokenizer()
    assert_equal(snapshot("ab 42 éé"), ["a", "42", "éé"])

    var params = model.get_params()
    params.token_pattern = String("ab|(a+)|\\d+")
    var docs: List[String] = ["ab aaaa 42"]
    _ = model.set_params(params).fit(docs)
    assert_equal(model.get_feature_names_out(), ["", "aaaa"])
    assert_equal(clone(model).build_tokenizer()(docs[0]), ["", "aaaa", ""])
    assert_equal(snapshot("ab 42 éé"), ["a", "42", "éé"])

    var empty_first = CountVectorizer(token_pattern="|a|ab").build_tokenizer()
    assert_equal(empty_first("ab"), ["", "a", "", ""])
    var retry = CountVectorizer(token_pattern="a*?|ab").build_tokenizer()
    assert_equal(retry("ab"), ["", "a", "", ""])
    var literal = CountVectorizer(token_pattern="\\||[|]a").build_tokenizer()
    assert_equal(literal("|a||"), ["|", "|", "|"])
    with assert_raises(contains="More than 1 capturing group in token pattern"):
        _ = CountVectorizer(token_pattern="(a)|(b)").build_tokenizer()


def test_grouped_token_alternation() raises:
    var backtrack = CountVectorizer(token_pattern="(?:a+(b)|(?:a+|é+))c").build_tokenizer()
    assert_equal(backtrack("aaabc aaac ééc"), ["b", "", ""])

    var capture = CountVectorizer(token_pattern="((?:ab|\\d+)|a+)b").build_tokenizer()
    assert_equal(capture("ab abb 42b aaab"), ["a", "ab", "42", "aaa"])

    var retry = CountVectorizer(token_pattern="(?:(\\b)|(?:a+?|é+))b??").build_tokenizer()
    assert_equal(retry("ab"), ["", "", ""])

    for pattern in ["(?:a|(?:b|c)", "(?:a|b))"]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()
    with assert_raises(contains="More than 1 capturing group in token pattern"):
        _ = CountVectorizer(token_pattern="(?:(a)|(?:b|(c)))").build_tokenizer()


def test_optional_token_groups() raises:
    var greedy = CountVectorizer(token_pattern="(ab)?b").build_tokenizer()
    assert_equal(greedy("abb b ab"), ["ab", "", ""])
    var lazy = CountVectorizer(token_pattern="(?:a|é)??").build_tokenizer()
    assert_equal(lazy("aé"), ["", "a", "", "é", ""])
    var fixed_zero = CountVectorizer(token_pattern="(ab){0}b").build_tokenizer()
    assert_equal(fixed_zero("abb b"), ["", "", ""])
    var fixed_one = CountVectorizer(token_pattern="(ab){1}b").build_tokenizer()
    assert_equal(fixed_one("abb b"), ["ab"])
    for pattern in ["(?:a)?*", "(?:a){1,0}"]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()
    with assert_raises(contains="More than 1 capturing group"):
        _ = CountVectorizer(token_pattern="(a){0}(b)").build_tokenizer()


def test_fixed_token_group_repetition() raises:
    var retry_suffix = CountVectorizer(token_pattern="(ab|a){2}b").build_tokenizer()
    assert_equal(retry_suffix("aabb aab ababb"), ["ab", "a", "ab"])
    var skipped_capture = CountVectorizer(token_pattern="(?:(a)|é){2,2}?").build_tokenizer()
    assert_equal(skipped_capture("aé éa éé"), ["a", "a", ""])
    var nullable = CountVectorizer(token_pattern="((?:|a)){2}").build_tokenizer()
    assert_equal(nullable("ab"), ["", "a", "", ""])
    var nested = CountVectorizer(token_pattern="(?:é(?:ab|a){2}){2}").build_tokenizer()
    assert_equal(nested("éabaéaa"), ["éabaéaa"])
    var impossible = CountVectorizer(token_pattern="(?:ab){4294967294}").build_tokenizer()
    assert_equal(len(impossible("abab")), 0)
    var stationary = CountVectorizer(token_pattern="(?:()){4294967294}").build_tokenizer()
    assert_equal(stationary("é"), ["", ""])
    for pattern in ["(?:ab){4294967295}", "(a){2}(b)"]:
        with assert_raises():
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_bounded_group_repetition() raises:
    var model = CountVectorizer(token_pattern="(a|é){2,4}")
    var greedy = model.build_tokenizer()
    assert_equal(greedy("aéaaab"), ["a"])
    var params = model.get_params()
    params.token_pattern = String("(a|é){2,4}?")
    _ = model.set_params(params)
    assert_equal(clone(model).build_tokenizer()("aéaaab"), ["é", "a"])
    assert_equal(greedy("aéaaab"), ["a"])

    for pattern in ["(ab){4,2}", "(?:é){2,4294967295}", "(?:a){2,4}??"]:
        with assert_raises():
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_nullable_group_repetition() raises:
    var greedy = CountVectorizer(token_pattern="(a?)*").build_tokenizer()
    assert_equal(greedy("aa"), ["", ""])
    var lazy = CountVectorizer(token_pattern="(a?)*?").build_tokenizer()
    assert_equal(lazy("aa"), ["", "a", "", "a", ""])
    var retry_greedy = CountVectorizer(token_pattern="(?:|a)*b").build_tokenizer()
    assert_equal(retry_greedy("aab"), ["aab"])
    var retry_lazy = CountVectorizer(token_pattern="(?:|a)*?b").build_tokenizer()
    assert_equal(retry_lazy("aab"), ["aab"])
    var finite = CountVectorizer(token_pattern="(a?){2,4}?").build_tokenizer()
    assert_equal(finite("aaaaa"), ["a", "a", "", ""])
    var stationary = CountVectorizer(token_pattern="(?:^){4294967294,}").build_tokenizer()
    assert_equal(stationary("é"), [""])


def test_unbounded_group_repetition() raises:
    var greedy = CountVectorizer(token_pattern="(a|é)+").build_tokenizer()
    assert_equal(greedy("aé éa"), ["é", "a"])
    var lazy = CountVectorizer(token_pattern="(?:a|é)*?").build_tokenizer()
    assert_equal(lazy("aé"), ["", "a", "", "é", ""])
    var suffix = CountVectorizer(token_pattern="(ab|a){2,}b").build_tokenizer()
    assert_equal(suffix("aabb aab ababb"), ["ab", "a", "ab"])
    var impossible = CountVectorizer(token_pattern="(?:a){4294967294,}|é").build_tokenizer()
    assert_equal(impossible("aé"), ["é"])


def test_token_pattern_lookahead() raises:
    var overlapping = CountVectorizer(
        token_pattern="(?=([a-z]{2}))",
    ).build_tokenizer()
    assert_equal(overlapping("abc xyz"), ["ab", "bc", "xy", "yz"])

    var exclusion = CountVectorizer(
        token_pattern="\\b(?!skip:)[a-z]+(?=:)",
    ).build_tokenizer()
    assert_equal(exclusion("skip: keep: omit"), ["keep"])

    var retry = CountVectorizer(token_pattern="(?=(a+))|a").build_tokenizer()
    assert_equal(retry("aa"), ["aa", "", "a", ""])

    for pattern in ["(?=a", "(?!a", "(?=(a))(b)"]:
        with assert_raises(contains="token"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_token_pattern_lookbehind() raises:
    var capture = CountVectorizer(token_pattern="(?<=(.))").build_tokenizer()
    assert_equal(capture("é😀"), ["é", "😀"])
    assert_equal(len(capture("")), 0)
    var exclusion = CountVectorizer(token_pattern="(?<!é).").build_tokenizer()
    assert_equal(exclusion("aé😀a"), ["a", "é", "a"])

    var retry = CountVectorizer(token_pattern="(?<=(a))|a").build_tokenizer()
    assert_equal(retry("aa"), ["", "a", "", "a"])

    for pattern in ["(?<=a+", "(?<!a", "(?<a)", "(?<=(a))(b)"]:
        with assert_raises(contains="token"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()
    for pattern in ["(?<=a+)", "(?<!a|bc)", "(?<=(?:ab)?c)d"]:
        with assert_raises(contains="lookbehind requires fixed width"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()
    with assert_raises(contains="lookbehind width is too large"):
        _ = CountVectorizer(token_pattern="(?<=(?:ab){4294967294})").build_tokenizer()


def test_token_pattern_atomic_groups() raises:
    var commit = CountVectorizer(token_pattern="(?>ab|a)b").build_tokenizer()
    assert_equal(commit("ab abb"), ["abb"])
    var capture = CountVectorizer(token_pattern="(?>((?:a|é)+))b").build_tokenizer()
    assert_equal(capture("aéb aa ab"), ["aé", "a"])
    var retry = CountVectorizer(token_pattern="(?>|a)b??").build_tokenizer()
    assert_equal(retry("ab"), ["", "", "b", ""])
    var repeated = CountVectorizer(token_pattern="(?>(?:(a)|é)){2,3}").build_tokenizer()
    assert_equal(repeated("aé éa éé"), ["a", "a", ""])
    for pattern in ["(?>ab", "(?>(a))(b)"]:
        with assert_raises(contains="token"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_token_pattern_possessive_quantifiers() raises:
    var atom = CountVectorizer(token_pattern="a++a|b").build_tokenizer()
    assert_equal(atom("aaa ab"), ["b"])
    var required = CountVectorizer(token_pattern="(a|ab){2}+").build_tokenizer()
    assert_equal(required("aba aa"), ["a"])
    var optional = CountVectorizer(token_pattern="(ab|a)?+b").build_tokenizer()
    assert_equal(optional("ab abb b"), ["", "ab", ""])
    var nullable = CountVectorizer(token_pattern="(a?)*+").build_tokenizer()
    assert_equal(nullable("aé"), ["", "", ""])
    var stationary = CountVectorizer(token_pattern="(){4294967294}+").build_tokenizer()
    assert_equal(stationary("é"), ["", ""])
    for pattern in ["a*+?", "(a)+++", "(?x)a* +", "(a){3,2}+", "a{2}++"]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_verbose_token_patterns() raises:
    var tokenize = CountVectorizer(
        token_pattern="(?x) # enable ASCII classes\n (?a) ([\\w# ] +?) \\s* :",
    ).build_tokenizer()
    assert_equal(tokenize("猫ab# : cd:"), ["ab#", " cd"])
    var scoped = CountVectorizer(
        token_pattern="(?x: a (?-x: # ) (?x: b + ))",
    ).build_tokenizer()
    assert_equal(scoped("a # bbb a#b"), ["a # bbb"])
    var comments = CountVectorizer(
        token_pattern="(?# leading)(a(?# escaped \\) close)+)",
    ).build_tokenizer()
    assert_equal(comments("aaa b a"), ["aaa", "a"])
    var escaped = CountVectorizer(token_pattern="(?x) \\# \\  [# ]").build_tokenizer()
    assert_equal(escaped("# # # "), ["# #"])
    for pattern in ["(?x)a* ?", "(?x)(? :a)", "(?# unclosed", "(?x)# trailing\\"]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_scoped_token_pattern_flags() raises:
    var mode = CountVectorizer(
        token_pattern="(?a:(\\b\\w+\\b))(?u:\\w+)",
    ).build_tokenizer()
    assert_equal(mode("abé écd猫 _é"), ["ab", "cd", "_"])
    var restored = CountVectorizer(token_pattern="(?a)(?u:\\w+)\\w").build_tokenizer()
    assert_equal(restored("éa é猫"), ["éa"])
    var boundaries = CountVectorizer(
        token_pattern="(?a:\\B)\\w|(?u:\\b)\\w",
    ).build_tokenizer()
    assert_equal(boundaries("éab"), ["é", "b"])
    var lines = CountVectorizer(token_pattern="(?m)(?-m:^a$)|^b$").build_tokenizer()
    assert_equal(lines("x\na\nb\n"), ["b"])
    var dot = CountVectorizer(token_pattern="(?s)(?-s:.)|.").build_tokenizer()
    assert_equal(dot("a\nb"), ["a", "\n", "b"])
    var mixed = CountVectorizer(
        token_pattern="(?xu: [\\w]+ (?-x: # ) (?a:\\d+) )",
    ).build_tokenizer()
    assert_equal(mixed("é # 12 猫 # ٣"), ["é # 12"])
    for pattern in ["(?au:a)", "(?-a:a)", "(?-u:a)", "(?m-m:a)", "(?m-:a)", "(?-:a)", "(?m :a)"]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_case_insensitive_token_patterns() raises:
    var model = CountVectorizer(token_pattern="(?i)([a-z]+)", lowercase=False)
    var tokenize = model.build_tokenizer()
    var doc = "Iiİı KkK Ssſ Éé"
    assert_equal(tokenize(doc), ["Iiİı", "KkK", "Ssſ"])
    var analyzer = model.build_analyzer()
    assert_equal(analyzer(doc), ["Iiİı", "KkK", "Ssſ"])
    var scoped = CountVectorizer(
        token_pattern="(?ai)[a-z]+|(?u:é+)|(?-i:ſ+)",
    ).build_tokenizer()
    assert_equal(scoped("Ssſ Éé Kk"), ["Ss", "ſ", "Éé", "k"])
    var negated = CountVectorizer(token_pattern="(?i)[^σ]+").build_tokenizer()
    assert_equal(negated("Σaσbς"), ["a", "b"])
    for pattern in ["(?i-i:a)", "a(?i)b", "(?-i)a"]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_position_assertions() raises:
    var tokenize = CountVectorizer(token_pattern="^(\\w+?)$").build_tokenizer()
    assert_equal(tokenize("é猫\n"), ["é猫"])
    assert_equal(len(tokenize("é猫\n\n")), 0)
    assert_equal(len(tokenize("é猫\r\n")), 0)
    var strict_end = CountVectorizer(token_pattern="\\A(\\w+)\\z").build_tokenizer()
    assert_equal(strict_end("é猫"), ["é猫"])
    assert_equal(len(strict_end("é猫\n")), 0)
    var non_boundary = CountVectorizer(token_pattern="\\B\\w*?").build_tokenizer()
    assert_equal(non_boundary(""), [""])
    for pattern in ["^+a", "a$*", "\\A?a", "a\\Z{2}", "\\B+a", "("]:
        with assert_raises(contains="token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_empty_token_pattern_matches() raises:
    var model = CountVectorizer(token_pattern="")
    var snapshot = model.build_tokenizer()
    var docs: List[String] = ["é猫", ""]
    var counts = model.fit_transform(docs)
    assert_equal(snapshot(docs[0]), ["", "", ""])
    assert_equal(model.get_feature_names_out(), [""])
    assert_equal(counts.shape, Shape(2, 1))
    assert_equal(counts.unsafe_get(0), 3)
    assert_equal(counts.unsafe_get(1), 1)

    var boundary = CountVectorizer(token_pattern="\\b").build_tokenizer()
    assert_equal(boundary(" a é"), ["", "", "", ""])
    var empty_document = CountVectorizer(token_pattern="\\A\\z").build_tokenizer()
    assert_equal(empty_document(""), [""])
    assert_equal(len(empty_document("é")), 0)

    var prefer_suffix = CountVectorizer(token_pattern="(?:|a)(b?)").build_tokenizer()
    assert_equal(prefer_suffix("ab"), ["", "b", ""])
    var retry_branch = CountVectorizer(token_pattern="((?:|a))b??").build_tokenizer()
    assert_equal(retry_branch("ab"), ["", "a", "", "", ""])


def test_wildcard_and_line_modes() raises:
    var model = CountVectorizer(token_pattern="^(.+?)$")
    var single_line = model.build_tokenizer()
    assert_equal(single_line("Aé😀\r\n"), ["Aé😀\r"])
    assert_equal(len(single_line("A\nB")), 0)

    var params = model.get_params()
    params.token_pattern = String("(?m)^(.+?)$")
    _ = model.set_params(params)
    assert_equal(model.build_tokenizer()("\nÉ😀\n\nB\r\n"), ["É😀", "B\r"])
    assert_equal(len(single_line("A\nB")), 0)
    assert_equal(CountVectorizer(token_pattern="(?m)^.*$").build_tokenizer()("\n"), ["", ""])
    assert_equal(len(CountVectorizer(token_pattern="(?m)\\A.+\\Z").build_tokenizer()("A\nB")), 0)

    var dotall = CountVectorizer(token_pattern="(?a)(?ms)\\A(.{2})\\z").build_tokenizer()
    assert_equal(dotall("é\n"), ["é\n"])
    var literal = CountVectorizer(token_pattern="(?s)([.]\\.)").build_tokenizer()
    assert_equal(literal("a..\n"), [".."])
    with assert_raises(contains="incompatible"):
        _ = CountVectorizer(token_pattern="(?a)(?us).").build_tokenizer()
    var case_dotall = CountVectorizer(token_pattern="(?si)a.").build_tokenizer()
    assert_equal(case_dotall("A\n"), ["A\n"])
    for pattern in ["(?sL).", "a(?m)."]:
        with assert_raises(contains="unsupported word token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_literal_pattern_punctuation() raises:
    var template = CountVectorizer(token_pattern="(\\w+{})").build_tokenizer()
    assert_equal(template("a{} abc {2} élan{}"), ["a{}", "élan{}"])
    var incomplete = CountVectorizer(token_pattern="a{4294967295").build_tokenizer()
    assert_equal(incomplete("a{4294967295"), ["a{4294967295"])
    var punctuation = CountVectorizer(token_pattern="[[][^[]*[}]").build_tokenizer()
    assert_equal(punctuation("[a} [é}"), ["[a}", "[é}"])
    var bracket_range = CountVectorizer(token_pattern="[Z-[]").build_tokenizer()
    assert_equal(bracket_range("Z[ ]"), ["Z", "["])
    for pattern in ["{2}", "a{2}{3}", "^a+{2}", "a\\b{2}"]:
        with assert_raises(contains="repeat in token_pattern"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()


def test_literal_pattern_escapes() raises:
    var bytes: List[UInt8] = [0, 7, 8, 11, 12, 65]
    var document = CountVectorizer().decode(Span(bytes))
    var controls = CountVectorizer(token_pattern="(\\0\\a[\\b]\\v\\f\\x41)").build_tokenizer()
    assert_equal(controls(document), [document])
    var model = CountVectorizer(token_pattern="([\\u00E9-\\u00eb]+)")
    var docs: List[String] = ["éé ë êé", "none"]
    _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["éé", "êé", "ë"])
    var params = model.get_params()
    params.token_pattern = String("\\xG0")
    _ = model.set_params(params)
    with assert_raises(contains="incomplete hexadecimal escape"):
        _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["éé", "êé", "ë"])
    for pattern in ["\\xG0", "[\\x0]", "\\u012", "\\U0000123"]:
        with assert_raises(contains="incomplete hexadecimal escape"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()
    for pattern in ["\\400", "[\\777]"]:
        with assert_raises(contains="octal escape out of range"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()
    with assert_raises(contains="Unicode escape out of range"):
        _ = CountVectorizer(token_pattern="\\U00110000").build_tokenizer()
    for pattern in ["a\\", "[\\8]"]:
        with assert_raises(contains="unsupported word token_pattern escape"):
            _ = CountVectorizer(token_pattern=pattern).build_tokenizer()
    var named = CountVectorizer(
        token_pattern="(?x)[\\N{latin small letter e with acute}-\\N{LATIN SMALL LETTER E WITH DIAERESIS}]+",
    )
    _ = named.fit(docs)
    assert_equal(named.get_feature_names_out(), ["éé", "êé", "ë"])
    assert_equal(clone(named).build_tokenizer()(docs[0]), ["éé", "ë", "êé"])


def test_token_backreference_snapshot_and_refit() raises:
    var model = CountVectorizer(token_pattern="([a-z]+):\\1")
    var docs: List[String] = ["tea:tea coffee:COFFEE tea:milk", "cocoa:cocoa"]
    var tokenizer = model.build_tokenizer()
    _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["cocoa", "coffee", "tea"])
    var params = model.get_params()
    params.token_pattern = String("(?P<word>[a-z]+):(?P=missing)")
    _ = model.set_params(params)
    with assert_raises(contains="unknown group name"):
        _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["cocoa", "coffee", "tea"])
    assert_equal(tokenizer(docs[0]), ["tea"])
    params.token_pattern = String("(?P<word>[a-z]+):(?P=word) coffee")
    _ = model.set_params(params)
    _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["tea"])
    assert_equal(clone(model).build_tokenizer()(docs[0]), ["tea"])


def test_capture_conditional_snapshot_and_refit() raises:
    var model = CountVectorizer(token_pattern="(?:<(?P<word>\\w+)|\\[)(?(word)>|\\w+\\])")
    var docs: List[String] = ["<tea> [milk]", "<coffee>"]
    var tokenizer = model.build_tokenizer()
    _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["", "coffee", "tea"])
    var params = model.get_params()
    params.token_pattern = String("(?(1)tea|milk)")
    _ = model.set_params(params)
    with assert_raises(contains="ValueError: invalid group reference"):
        _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["", "coffee", "tea"])
    assert_equal(tokenizer(docs[0]), ["tea", ""])
    params.token_pattern = String("(?(1)<|\\[)(\\w+)\\]")
    _ = model.set_params(params).fit(docs)
    assert_equal(model.get_feature_names_out(), ["milk"])
    assert_equal(clone(model).build_tokenizer()(docs[0]), ["milk"])


def test_bracket_class_snapshots_and_validation() raises:
    var model = CountVectorizer(token_pattern="\\b[A-Za-zÉé]+\\b")
    var docs: List[String] = ["ÉLAN abc A12 123"]
    var snapshot = model.build_tokenizer()
    _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["abc", "élan"])
    var params = model.get_params()
    params.token_pattern = String("[0-9]+")
    _ = model.set_params(params).fit(docs)
    assert_equal(model.get_feature_names_out(), ["12", "123"])
    assert_equal(clone(model).build_tokenizer()(docs[0]), ["12", "123"])
    assert_equal(snapshot(docs[0]), ["ÉLAN", "abc"])

    with assert_raises(contains="character range is reversed"):
        _ = CountVectorizer(token_pattern="[δ-β]+").build_tokenizer()
    with assert_raises(contains="character class is unterminated"):
        _ = CountVectorizer(token_pattern="[a-z").build_tokenizer()
    with assert_raises(contains="character class is unterminated"):
        _ = CountVectorizer(token_pattern="[]").build_tokenizer()
    with assert_raises(contains="character range requires literal endpoints"):
        _ = CountVectorizer(token_pattern="[\\w-z]+").build_tokenizer()
    with assert_raises(contains="character range requires literal endpoints"):
        _ = CountVectorizer(token_pattern="[A-\\d]+").build_tokenizer()
    with assert_raises(contains="unsupported word token_pattern"):
        _ = CountVectorizer(token_pattern="[\\q]+").build_tokenizer()

    var unicode_space = CountVectorizer(token_pattern="\\s+").build_tokenizer()
    var ascii_space = CountVectorizer(token_pattern="(?a)[\\s]+").build_tokenizer()
    var bytes: List[UInt8] = [28]
    var separator = model.decode(Span(bytes))
    assert_equal(unicode_space(separator), [separator])
    assert_equal(len(ascii_space(separator)), 0)


def test_byte_documents() raises:
    var docs: List[List[UInt8]] = [[84, 101, 97], [99, 97, 102, 195, 169]]
    var invalid: List[List[UInt8]] = [[99, 111, 102, 102, 101, 101], [0xFF]]
    var model = CountVectorizer()
    assert_equal(model.fit(docs).transform(docs).shape, Shape(2, 2))
    assert_equal(model.get_feature_names_out(), ["café", "tea"])
    with assert_raises(contains="UnicodeDecodeError"):
        _ = model.fit_transform(invalid)
    assert_equal(model.get_feature_names_out(), ["café", "tea"])
    assert_equal(model.transform(docs).unsafe_get(2), 1)
    assert_equal(docs[0][0], UInt8(84))

    var empty: List[List[UInt8]] = []
    var filenames = CountVectorizer(input="filename")
    with assert_raises(contains="byte documents require"):
        _ = filenames.fit(empty)
    with assert_raises(contains="byte documents require"):
        _ = filenames.build_analyzer()(Span(docs[0]))


def test_utf8_signature() raises:
    var model = CountVectorizer(encoding="utf-8-sig")
    var invalid: List[UInt8] = [0xEF, 0xBB, 0xBF, 0xFF]
    with assert_raises(contains="at byte 0"):
        _ = model.decode(Span(invalid))
    var incomplete: List[UInt8] = [0xEF, 0xBB]
    with assert_raises(contains="at byte 0"):
        _ = model.decode(Span(incomplete))
    var bytes: List[UInt8] = [0xEF, 0xBB, 0xBF, 84, 101, 97]
    var signed_text = String(from_utf8=Span(bytes))
    assert_equal(model.decode(signed_text), signed_text)
    assert_equal(CountVectorizer().decode(Span(bytes)), signed_text)
    assert_equal(model.decode(Span(bytes)), "Tea")
    with assert_raises(contains="text decoding supports"):
        _ = CountVectorizer(encoding="utf-7").decode(Span(bytes))


def test_lexical_ties() raises:
    var model = CountVectorizer(max_features=3)
    var docs: List[String] = [
        "v1 v2 v3 v4 v5 v6 v7 v8 v9 v0 u1 u2 u3 u4 u5 u6 u7 u8 u9 u0",
    ]
    _ = model.fit(docs)
    assert_equal(model.get_feature_names_out(), ["u0", "u1", "u2"])


def test_open_file_lifecycle() raises:
    var path = "builds/count-file-contract.txt"
    var prefix = "Café\n"
    with open(path, "w") as output:
        output.write(String(prefix, "Tea tea"))

    var files = List[FileHandle]()
    files.append(open(path, "r"))
    var model = CountVectorizer(input="file", encoding="ascii")
    var strings: List[String] = ["tea"]
    with assert_raises(contains="requires open FileHandle"):
        _ = model.fit(strings)
    with assert_raises(contains="require input"):
        _ = CountVectorizer().build_analyzer()(files[0])
    assert_equal(files[0].read_bytes(1)[0], UInt8(67))

    _ = files[0].seek(prefix.byte_length())
    var counts = model.fit(files).transform(files)
    assert_equal(counts.unsafe_get(0), 0)
    _ = files[0].seek(prefix.byte_length())
    assert_equal(model.transform(files).unsafe_get(0), 2)

    _ = files[0].seek(0)
    with assert_raises(contains="UnicodeDecodeError"):
        _ = model.fit_transform(files)
    assert_equal(len(files[0].read_bytes(1)), 0)
    assert_equal(model.get_feature_names_out(), ["tea"])


def test_count_tfidf_pipeline() raises:
    var pipeline = TransformerPipeline(
        CountVectorizer(token_pattern="\\b(?:(?:[a-zé]){3}[a-zé]{0,3}|\\d+)\\b"),
        TfidfTransformer[DType.int64](norm=None),
    )
    var docs: List[String] = ["thé coffee oversized", "coffee coffee xx"]
    var got: NDArray[DType.float64] = pipeline.fit_transform(docs)
    assert_equal(got.shape, Shape(2, 2))
    assert_equal(got.unsafe_get(0), 1.0)
    assert_true(got.unsafe_get(1) > 1.0)
    assert_equal(got.unsafe_get(2), 2.0)
    assert_equal(got.unsafe_get(3), 0.0)


def main() raises:
    test_configuration_and_lifecycle()
    test_fixed_vocabulary_and_strided_inverse()
    test_typed_analysis_hooks()
    test_accent_preprocessing()
    test_validation_and_decode()
    test_whole_word_pattern_snapshots_and_validation()
    test_bracket_class_snapshots_and_validation()
    test_token_sequence_validation_and_snapshots()
    test_top_level_token_alternation()
    test_grouped_token_alternation()
    test_optional_token_groups()
    test_fixed_token_group_repetition()
    test_bounded_group_repetition()
    test_nullable_group_repetition()
    test_unbounded_group_repetition()
    test_token_pattern_lookahead()
    test_token_pattern_lookbehind()
    test_token_pattern_atomic_groups()
    test_token_pattern_possessive_quantifiers()
    test_verbose_token_patterns()
    test_scoped_token_pattern_flags()
    test_case_insensitive_token_patterns()
    test_position_assertions()
    test_empty_token_pattern_matches()
    test_wildcard_and_line_modes()
    test_literal_pattern_punctuation()
    test_literal_pattern_escapes()
    test_token_backreference_snapshot_and_refit()
    test_capture_conditional_snapshot_and_refit()
    test_byte_documents()
    test_utf8_signature()
    test_lexical_ties()
    test_open_file_lifecycle()
    test_count_tfidf_pipeline()
    print("PASS: CountVectorizer contracts, native callbacks, byte decoding and Pipeline composition")
