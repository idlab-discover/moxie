# Dense text feature extraction

## TF-IDF weighting

```mojo
from moxie.feature_extraction.text import TfidfTransformer
from numojo import Shape, zeros

def main() raises:
    var counts = zeros[DType.int64](Shape(2, 3))
    counts.unsafe_set(0, 2)
    counts.unsafe_set(4, 1)
    var tfidf = TfidfTransformer[DType.int64]()
    var weighted = tfidf.fit_transform(counts)
    var idf = tfidf.idf_()
```

`TfidfTransformer[dtype]` takes a rank-two NuMojo `NDArray[dtype]` with
documents in rows and terms in columns. Float32 and Float64 retain their
dtype. Integer and Boolean counts produce Float64 weights. The input dtype is
fixed for each estimator instance and defaults to Float64. The result is an
owned dense matrix. `transform(X, copy=False)` also leaves the borrowed input
unchanged, as in scikit-learn's dense-input path. Input views may have positive
or negative strides.

The constructor defaults are `norm="l2"`, `use_idf=True`, `smooth_idf=True`
and `sublinear_tf=False`. `norm` accepts `"l1"`, `"l2"` or `None`. With
sublinear weighting, each nonzero count becomes `1 + log(count)`. Smoothing
adds one document to both the corpus size and each term's document frequency.
With smoothing disabled, an unseen feature's IDF is positive infinity.
Zero entries stay zero, even in those columns. As in scikit-learn, normalized
transforms reject nonfinite weighted values. With `norm=None`, those values
can propagate to the result.

`fit` and `set_params` return mutable borrows. `get_params` returns a
`TfidfTransformerParams` record. Pass a record or named keyword updates to
`set_params`. Clone copies configuration into an unfitted transformer.
Successful refits replace learned state, including clearing IDF when
`use_idf=False`. `idf_()` returns an independent rank-one array and raises
when the transformer has no learned IDF. `n_features_in_()` returns the fitted
width. NuMojo arrays carry no column labels. `get_feature_names_out()`
generates `x0`, `x1`, and so on, or returns the supplied `List[String]` after
checking its length.

The TF-IDF loop traverses NuMojo strides directly and allocates only the
result during transform. The weighting and row-norm accumulation run in one
pass, followed by row scaling when requested. Numax's array logarithms and
NuMojo's elementwise logarithms would add whole-matrix buffers and require
masking implicit zeros. Numax `core.libm.log` falls back to the standard
library for Float32. The implementation uses platform libm `log` and `logf`
for both dtypes. The standard dense normalizer suppresses tiny norms with an
epsilon guard. TF-IDF follows the reference CSR normalizer's exact zero check
and retains Float32 rounding of squared values before the Float64 sum.

### Validation

From the Moxie root with the locked Mojo and Python active:

```sh
python shared/assembly/tools/assemble_family.py \
  --consumer families/feature_extraction/algorithms/text \
  --lock DEPENDENCIES.json \
  --output families/feature_extraction/algorithms/text/builds/deps
python families/feature_extraction/algorithms/text/tests/parity.py
```

The oracle executes the local pinned scikit-learn TF-IDF and normalization
bodies. Python tooling uses the locked sklearn wheel's compiled CSR row
normalizers. The tests allow Float32 relative error of 2e-6 and Float64
relative error of 3e-15 for libm versus NumPy rounding and normalization.
Zero, infinity and NaN are checked separately. The family contract test
`tests/test_tfidf.mojo` covers lifecycle, input validation, array ownership,
strided input and `TransformerPipeline` composition.

## Document counts

```mojo
from moxie.feature_extraction.text import CountVectorizer, TfidfTransformer
from moxie.pipeline import TransformerPipeline

def main() raises:
    var documents: List[String] = ["Tea and coffee", "Coffee coffee"]
    var counter = CountVectorizer(stop_words=String("english"))
    var counts = counter.fit_transform(documents)
    var terms = counter.get_feature_names_out()  # ["coffee", "tea"]

    var pipeline = TransformerPipeline(counter^, TfidfTransformer[DType.int64]())
    var weighted = pipeline.fit_transform(documents)
```

`CountVectorizer[dtype, Y]` takes a `List[String]` and returns an owned dense
NuMojo matrix with documents in rows and terms in columns. The output dtype
defaults to Int64. Float32 and Float64 are also available. The optional fit
target is ignored. Its type `Y` defaults to the matching TF-IDF output array
type and can be set to the target type required by a typed pipeline.

With `input="content"` strings are documents. Both vectorizers also accept
encoded content in `fit`, `fit_transform` and `transform`. Pass a
`List[List[UInt8]]`, which converts implicitly to `Span[List[UInt8], _]`.
Each inner list is one document. The vectorizer borrows the bytes and decodes
each document before preprocessing or invoking a custom analyzer.
`build_analyzer()` also accepts a single `Span[UInt8, _]`.
Use separate typed batches for strings and encoded content.

With `input="filename"` strings are paths read by Mojo.
With `input="file"`, pass a `Span[FileHandle, _]` to
the concrete vectorizer's `fit`, `fit_transform` or `transform`. A
`List[FileHandle]` converts to a span implicitly. Import `FileHandle` from
`std.io`.
Both `decode(file)` and `build_analyzer()(file)` also accept a single handle.
Each call reads from the current position to EOF. The caller owns the handles
and can reposition or replace them for another pass. A failed read or decode
can advance the position. Use filename mode to open one document at a time.
The typed composition input remains `List[String]` for content or paths.

Encoded content and file modes support UTF-8 (`"utf-8"` or `"utf8"`),
UTF-8 with a signature (`"utf-8-sig"`), UTF-16 (`"utf-16"` or `"utf16"`),
explicit little-endian UTF-16 (`"utf-16-le"` or `"utf-16le"`),
explicit big-endian UTF-16 (`"utf-16-be"` or `"utf-16be"`),
UTF-32 (`"utf-32"` or `"utf32"`),
explicit little-endian UTF-32 (`"utf-32-le"` or `"utf-32le"`),
explicit big-endian UTF-32 (`"utf-32-be"` or `"utf-32be"`),
ASCII (`"ascii"` or `"us-ascii"`), ISO-8859 parts 1–11 and 13–16,
Windows-1250 through Windows-1258, KOI8-R, KOI8-U, CP437, CP850, CP852, CP858,
CP866, Mac Roman, Shift_JIS, CP932,
EUC-JP, GBK, GB2312, GB18030, Big5, CP950, EUC-KR and CP949.
ISO-8859 names include `"iso8859-7"`, `"iso-8859-7"` and CPython 3.14.7 aliases
such as `"greek"`, `"thai"` and `"latin-1"` for ISO-8859-1. Each Windows code page
accepts three name forms, such as `"cp1250"`, `"windows-1250"` or `"1250"`.
KOI8-R accepts `"cskoi8r"`. The DOS code pages accept their CPython 3.14.7
aliases, including `"437"`, `"ibm850"`, `"cspcp852"`, `"cp00858"` and
`"csibm866"`. CP858 maps byte `0xD5` to the euro sign, where CP850 maps it
to dotless i. Mac Roman accepts `"mac_roman"`, `"macroman"` and
`"macintosh"`. All 256 byte values are defined in these DOS, Macintosh and
KOI8 encodings.
Shift_JIS accepts CPython aliases such as `"sjis"`. Windows CP932 accepts
aliases such as `"ms932"` and `"windows-31j"`, and preserves the Windows-specific
character mappings.
EUC-JP accepts `"eucjp"`, `"ujis"` and `"u-jis"`. It supports half-width
katakana, two-byte JIS X 0208 characters and three-byte JIS X 0212 characters.
GBK accepts aliases such as `"cp936"` and `"ms936"`. GB2312 accepts aliases
such as `"euc-cn"` and `"chinese"`. GB18030 also accepts `"gb18030-2000"`
and decodes four-byte sequences, including supplementary characters, using
the CPython 3.14.7 mappings.
Big5 accepts `"big5-tw"`, `"csbig5"` and `"x-mac-trad-chinese"`. CP950
accepts `"950"` and `"ms950"` and uses the Windows-specific CPython mappings
for byte pairs that differ from Big5.
EUC-KR accepts CPython 3.14.7 aliases such as `"euckr"`, `"korean"` and
`"ks-c-5601"`. It decodes eight-byte Hangul composition sequences.
CP949 accepts `"949"`, `"ms949"` and `"uhc"` and includes the Windows
extension to the shared Korean character map.
These names are case-insensitive and accept underscores in place of hyphens.
UTF-8-SIG strips one leading byte-order mark per document. UTF-16 and UTF-32
use and strip one leading byte-order mark if present. They use native byte
order otherwise. With an explicit byte order, a leading U+FEFF is kept as text.
The error modes are `"strict"`, `"ignore"` and `"replace"`. Every byte is valid
in Latin-1. ISO-8859 mappings follow CPython 3.14.7. The Windows code pages
follow Microsoft's version 2.01 mappings. For each undefined byte,
`"strict"` raises a Mojo error with its zero-based byte offset,
`"ignore"` skips it, and `"replace"` emits U+FFFD.
Windows-1258 combining marks are preserved by decoding. Configured
preprocessing still applies afterward.
For Shift_JIS, CP932, GBK, GB2312, Big5, CP950, EUC-KR and CP949, `"strict"`
reports the first byte's offset for a malformed pair. With `"ignore"` or
`"replace"`, decoding consumes the first byte and retries the second as the
start of the next character.
A truncated final lead byte is also treated as a single invalid byte.
EUC-JP retries from the byte following an illegal sequence's first byte.
If the input ends before the expected sequence width, `"ignore"` skips the
whole suffix and `"replace"` emits one U+FFFD. In both cases, `"strict"`
raises a Mojo error containing the zero-based starting byte offset.
EUC-KR applies the same recovery to a malformed eight-byte sequence.
A suffix of fewer than eight bytes starting with `A4 D4` is consumed together.
`"ignore"` skips it and `"replace"` emits one U+FFFD.
GB18030 consumes the first byte of an illegal sequence before retrying.
If a non-ASCII byte followed by a digit starts a suffix of fewer than four
bytes, `"ignore"` skips the entire suffix and `"replace"` emits one U+FFFD.
In either case `"strict"` raises a Mojo error with the zero-based offset
where decoding failed. CPython exposes a `UnicodeDecodeError` with a byte
range and reason.
[CPython codec sources](https://github.com/python/cpython/tree/v3.14.7/Lib/encodings)
[Microsoft Windows mapping tables](https://www.unicode.org/Public/MAPPINGS/VENDORS/MICSFT/WINDOWS/)
Use `decode(Span(bytes))` to decode a single byte sequence. String content
is already decoded and passes through unchanged.

The default word analyzer uses Unicode 16.0.0 alphanumeric characters and
underscore with at least two code points per token. Lowercasing follows the
same Unicode version, including contextual Greek final sigma. The
`"char"` and `"char_wb"` analyzers operate on Unicode code points. Pass
a typed `String` for the analyzer name and for `stop_words=String("english")`,
or transfer a typed `List[String]` for custom stop words. Custom
`preprocessor`, `tokenizer` and `analyzer` functions take a `String`,
are declared `raises` and have no captured state. Preprocessors return
`String`. Tokenizers and analyzers return `List[String]`. A custom analyzer
receives the decoded document and replaces all other analysis steps.
`build_preprocessor()`, `build_tokenizer()` and `build_analyzer()` return
callable configuration snapshots. `get_stop_words()` returns a set, empty
by default.

Both vectorizers accept word token patterns formed by concatenating literal
Unicode characters, wildcards, character categories, bracket classes, word
boundaries, anchors, and groups as described below. An empty pattern matches
at every code-point boundary, including both ends of a nonempty document.
An assertion-only pattern matches at each position where its assertions hold.
Each zero-length match contributes an empty string token.
A leading `(?u)` or no character-mode flag uses Unicode word characters.
`(?a)` uses ASCII alphanumerics and underscore for word characters and
boundaries. `(?s)` lets the wildcard `.` consume U+000A. Without this
flag, the wildcard consumes any other code point. `(?m)` enables line
anchors. `(?i)` enables case-insensitive literals and character classes.
Flags may share a leading group or occupy consecutive leading
groups, as in `(?usm)` or `(?u)(?sm)`. The `a` and `u` flags are mutually
exclusive. These flags affect tokenization only. Preprocessing still applies
Unicode lowercasing and any configured accent handling.

Use a leading `(?x)` for verbose patterns. Outside bracket classes, it
ignores unescaped ASCII spaces, tabs, line feeds, carriage returns, vertical
tabs and form feeds. It also skips comments starting with an unescaped `#`
and ending at the next unescaped line feed or the end of the pattern.
Enable `i`, `s`, `m`, or `x` for a noncapturing group with `(?ismx:...)`.
Disable any of them after `-`, as in `(?-i:...)` or `(?m-sx:...)`.
Use `(?a:...)` or `(?u:...)` to switch the character categories and word
boundaries within a group. For example, `(?a:\w+)(?u:\d+)` matches
ASCII word characters followed by Unicode decimal digits. Combine a
character mode with the other flags, as in `(?am-x:...)`. Nested groups
inherit the enclosing flags and can override them for their own contents.
An inline comment `(?#...)` works in either verbose mode and ends at
the first unescaped closing parenthesis. Place spaces and
comments between atoms or before a quantifier. Keep the characters of
an escape, group opener, or quantifier together, including a lazy suffix.

Case-insensitive matching uses single-code-point equivalences. In Unicode
mode, `(?i)[a-z]` includes `İ`, `ı`, `ſ` and `K` as well as ASCII
letters. With `(?ai)`, only ASCII letters have case equivalents. A negated
class excludes the case equivalents of its literal and range members.
Categories and word boundaries still follow the selected character mode.
The tokenizer returns slices with the original casing. The analyzer applies
its configured preprocessing before tokenization, so use `lowercase=False`
to preserve the document's casing in the output features.

Use `^` or `\A` to match the start of a document. Use `$`, `\Z`, or `\z` to
match its end. If the document ends in U+000A, `$` also matches immediately
before that newline.
With `(?m)`, `^` also matches immediately after any U+000A, and `$` also
matches immediately before any U+000A. `\A`, `\Z`, and `\z` always
use document boundaries.
`\b` matches a word boundary, and `\B` matches positions without a word boundary,
including the single position in an empty document. Both follow the pattern's
word character mode. These assertions consume no characters and cannot be
quantified. Only the flags described above are accepted.

Quantify a literal, wildcard, category or bracket class with `+`, `?`, `*`,
`{n}`, `{n,}`, `{n,m}`, `{,m}` or `{,}`. Bounds use ASCII digits and range
from zero through 4,294,967,294. Lengths count code points. Append `?` to make a
quantifier lazy. Greedy quantifiers try longer matches first and lazy
quantifiers try shorter ones first. Both can adjust their length to match the
rest of the pattern. With `"\\b(\\w{2,4})"`, the tokenizer extracts `"abcd"`
from `"abcdef"`. A trailing boundary alone selects `"cdef"`. Matches
start at the earliest viable position and never overlap. After an empty
match, the tokenizer can still return a nonempty match at the same position.
For example, `"\\w*?"` produces `["", "a", "", "b", ""]` on `"ab"`.

Braces outside a recognized quantifier are literal. For example, `\w+{}`
matches a word followed by `{}`, and `a{2` matches the literal text
`a{2`. A complete quantifier with reversed or oversized bounds raises
a Mojo `Error`, as does a complete quantifier with no repeatable atom.

Join whole-pattern alternatives with `|`, as in `[a-z]+|[0-9]+`.
At each start position, the first matching branch in written order wins.
A branch may be empty. For example, `"|a"` produces `["", "a", ""]` on
`"a"`. Use `\\|` in a Mojo string or `[|]` to match a literal pipe.

Put alternatives inside a noncapturing group, such as
`(?:st|nd|rd|th)` or `(?:[a-z]+|\d+)`. Branches can contain any
supported atom, assertion or nested group and can be empty, as in
`(?:|a)`. The first branch that allows the rest of the pattern to match
wins. After an empty match, a retry can consume characters through that
branch's suffix or a later branch. The pattern can have one capturing group,
`(...)` or `(?P<name>...)`, which can also contain alternatives. It gives
the token text, while the full match controls where the next search begins.
Named groups accept Python identifiers, including Unicode 16.0 identifiers
under either character mode. The tokenizer returns the captured strings
as a `List[String]`.
A branch that matches without the capture contributes an empty string. For
example, this Mojo string matches ordinals and extracts only the following word.

```mojo
var pattern = "[0-9]{1,3}(?:st|nd|rd|th)\\s\\b(\\w{2,})\\b"
```

Use `(?=...)` to require a match at the current position or `(?!...)`
to require that no match starts there. Neither assertion consumes text.
For example, `[a-z]+(?=:)` extracts words immediately followed by a colon.
A positive lookahead can supply the single capture even when the outer
match is empty. On `"abc"`, `(?=([a-z]{2}))` produces `["ab", "bc"]`.
A successful negative lookahead leaves any capture inside it unmatched,
which gives an empty token.

Use `(?<=...)` to require a match ending at the current position or
`(?<!...)` to require that no such match ends there. These lookbehind
assertions consume no text. Their bodies must have a fixed length in
Unicode code points. Equal-width alternatives and exact repetition work,
as in `(?<=ab|éé)\w+`. A variable-width body such as `(?<=a+)`
raises when building the tokenizer. A positive lookbehind can supply the
single capture. For example, `(?<=(.))` yields `["é", "😀"]`
on `"é😀"`.

Use `(?>...)` to commit to the first match inside an atomic group. If the
rest of the pattern fails, the tokenizer can try alternatives outside the
group. For example, `(?>ab|a)b` matches `"abb"` and skips `"ab"` because
the group commits to `"ab"`. An atomic group can contain the single capture
and can itself take a supported group quantifier.

Use `?`, `{0,1}`, or `{,1}` on a capturing or noncapturing group to make
it optional. A greedy optional group tries its body before skipping it.
Append `?` to try skipping it first. For example, `"(ab)?b"` extracts
`"ab"` from `"abb"` and an empty string from `"b"`. Fixed bounds of zero
or one also work. Use `{n}` or `{n,n}` (with optional lazy suffix) for an
exact count greater than one. If a capture participates more than once, its
last participating match gives the token. A later iteration that skips the
capture preserves the earlier capture. The entire repeated match determines
where tokenization resumes. Variable ranges such as `(?:ab|é){2,4}`,
`(?:ab|é)+`, `(?:ab|é)*?`, and `(?:ab|é){2,}` can also repeat groups
that match empty text. Greedy ranges try an additional iteration first.
Lazy ranges try the rest of the pattern first. After the minimum is met,
an empty iteration proceeds directly to the rest of the pattern. If that
fails, the tokenizer can still try other alternatives in the repeated
group. For example, `(?:|a)*b` matches `"aab"` after retrying the
consuming alternative. A successful empty iteration can update the capture.
On `"aa"`, `(a?)*` returns two empty tokens and `(a?)*?` returns
`["", "a", "", "a", ""]`.

Append `+` to a quantifier to make it possessive, as in `a*+`, `a++`,
`a?+` or `[é😀]{2,4}+`. A possessive atom consumes as much input as
its bounds allow. For a possessive group, each iteration commits to its
first match, including iterations needed to reach the minimum. If that
choice prevents a later required iteration or the rest of the pattern
from matching, the tokenizer can try alternatives outside the
repetition. For example, `(?:a|ab){2}+` has no match on `"aba"`.
A possessive group can match empty text. After its minimum is met, the
first optional iteration that matches empty text ends the repetition.

Use a backslash in the regex to quote a metacharacter such as a period or
parenthesis. Literal escapes also include `\a`, `\f`, `\n`, `\r`, `\t`,
`\v`, and hexadecimal escapes `\xhh`, `\uhhhh`, and `\Uhhhhhhhh`.
They work as atoms, in literal alternatives, and in bracket classes,
including as range endpoints. Octal escapes take up to three digits and
represent values through `\377`. Outside a class, an octal escape starts with
zero or contains exactly three octal digits. Inside a class, `\b` matches a
backspace. For example, the Mojo string `"[\\u00E9-\\u00EB]+"` matches runs
of é, ê, and ë. A named escape matches a Unicode character by its Unicode
16.0 name or formal alias. For example, the Mojo string `"\\\\N{EM DASH}+"`
matches runs of em dashes. Names are case-insensitive.
Named escapes also work inside bracket classes and as range endpoints.
Spaces and hyphens within names are significant. Unknown names, malformed
escapes, and named sequences of multiple code points raise a Mojo `Error`
with a `ValueError` prefix. The name data is compiled into the package.

Use `\1` or `(?P=name)` to match the text of the single capturing group
again. For example, `(?P<word>\w+):(?P=word)` extracts `tea` from
`tea:tea`. The reference must follow the group's closing parenthesis.
A reference to an unmatched group fails to match. A group that captured
an empty string can match again without consuming text. Backreferences
take the flags and quantifiers at the reference site. In Unicode
case-insensitive mode they compare each code point using simple lowercase,
so `(?i)(i)\1` matches `iİ` but skips `iı`. The optional capture still
determines the token text. A reference within a lookbehind must target
a fixed-width group defined before that lookbehind.

Use `(?(1)yes|no)` or `(?(name)yes|no)` to choose a branch based on whether
the single group has a capture at that point. An empty capture counts as
a match. If the group has no capture, the pattern takes the `no` branch,
which defaults to an empty match when omitted. Only the selected branch is
tried. For example, `(?:<(?P<word>\w+)|\[)(?(word)>|\w+\])` extracts
`tea` from `<tea>` and an empty token from `[tea]`. A numeric condition can
refer to the group before its definition. A named condition requires its
definition to appear first. Inside a lookbehind, the group must already be
closed and must have been defined before that lookbehind. A conditional that
contributes to the lookbehind's width needs two branches of equal fixed width.

Patterns with backreferences or capture conditionals track the capture along
each possible match. Ordered alternatives, greedy and lazy repeats, and the
nonempty retry after an empty match can backtrack. Lookarounds, atomic groups, and
possessive quantifiers commit to their selected matches. Ambiguous
patterns can revisit many paths, with exponential worst-case match time.

The default tokenizer scans code points directly. The suffix matcher uses
scratch storage proportional to the document's code-point count at each level
of nesting in alternations,
lookarounds, atomic groups, or quantified groups. Group repetition reuses that
storage for successive passes over the body and stops early if another pass
would leave all matches unchanged.
Variable ranges have at most one pass per document code point. Each pass
evaluates the body over the document, so even a simple group can take quadratic
time with a long run of repetitions.

A bracket class can contain ranges and take a quantifier, as in
`[A-Za-zé]+`, `[β-δ]{2,4}` or `[^0-9]+`. Classes accept literal Unicode characters, ranges in ascending
code-point order, and an initial `^` to negate the class.
Use a backslash in the regex to quote
any of `\`, `[`, `]`, `^` and `-`. An unescaped `[` is a literal class
member or range endpoint. A `]` is also literal as the first class member,
and a `-` can appear at either edge. Possible nested sets and set operators
follow the ordinary class rules silently, omitting Python's `FutureWarning`.
Quantifiers, including lazy quantifiers, and the optional capture apply as above.
With any class, `\\b` tests the adjacent word characters under
`(?u)` or `(?a)`. The flag leaves literal class membership the same. For
example, `(?a)[é]+` matches `é`, and `(?a)\\b[é]+\\b` finds no match in
the standalone word `é`.

The character categories `\d` (decimal digits), `\s` (whitespace), and
`\w` (word characters) work as single atoms or as bracket class members.
The uppercase forms `\D`, `\S`, and `\W` match their complements.
Categories use Unicode 16.0 by default. With `(?a)`, digits are `[0-9]`,
whitespace is space, tab, newline, carriage return, form feed, or vertical
tab, and word characters are ASCII alphanumerics and underscore.
Class membership is the union of its literals, ranges, and categories,
then inverted for an initial `^`. Range endpoints must be literals.
For example, `"(?a)[\\d_]+"` extracts ASCII digits and underscores.
[Python regular expression syntax](https://docs.python.org/3.14/library/re.html#regular-expression-syntax)

Other regex syntax raises when a word tokenizer is built. Use a typed
tokenizer for other matching rules. A custom tokenizer takes precedence
over `token_pattern`. Character analyzers and custom analyzers bypass both.

`strip_accents="ascii"` keeps the ASCII characters after Unicode 16.0 NFKD
decomposition. `strip_accents="unicode"` keeps characters whose canonical
combining class is zero after decomposition. Both modes run after lowercasing
and before tokenization. Both vectorizers also accept
`strip_accents=my_function`, where `my_function` is a capture-free
`def(String) raises -> String`. The callback receives the lowercased
document when `lowercase=True`. Custom preprocessors and custom analyzers
replace the built-in preprocessing, including accent handling.
The `strip_accents` field in the parameter record uses `TextAccentHandling`
and accepts direct assignment of a mode string, typed function or `None`.
The functions `strip_accents_ascii(String)`, `strip_accents_unicode(String)`,
and `strip_tags(String)` are available independently.

`min_df` and `max_df` take `Int` document counts or `Float64` document
proportions. `max_features` enforces the feature limit after document-frequency
pruning. Equal term frequencies are resolved in lexical order for every
vocabulary size. The reference delegates ties to NumPy's default unstable
sort, so tied groups can produce different selections at the cut-off.
With `binary=True`, presence is used for both counts and feature ranking.
A fixed vocabulary can be transferred as a typed `List[String]` in column
order or `Dict[String, Int]` with unique, contiguous zero-based indices.
Fixed vocabularies can transform before fitting. Counts for unknown terms are
ignored. A learned vocabulary uses lexical term order.

`vocabulary_()` and `get_feature_names_out()` return independent snapshots.
`fixed_vocabulary_()` reports the active vocabulary's source.
`inverse_transform()` reads nonzero positions in column order and returns
`List[List[String]]`. It accepts strided dense matrices of any supported real
or Boolean dtype, independently of the estimator dtype. Narrower matrices use
the vocabulary prefix. Extra columns are accepted when all their entries are
zero. A nonzero value beyond the vocabulary raises an `IndexError`-prefixed
Mojo error.
To change configuration, update the `CountVectorizerParams` record from
`get_params()` and pass it to `set_params`. Refitting replaces the vocabulary
after success. Clone copies configuration into an unfitted estimator.

Dense output uses memory proportional to document count times retained
vocabulary size. Use `min_df` or `max_features` to reduce the retained width.
`fit` avoids materializing a dense matrix. `fit_transform` counts each
document once and builds the matrix after pruning. NuMojo supplies the dense
allocation and strided reads. Numax matrix reductions would require a dense
matrix at the full pre-pruning width and cannot consume token strings or
vocabulary lookups.

### Validation

After assembling the text consumer as above, run:

```sh
python families/feature_extraction/algorithms/text/tests/count_parity.py
python families/feature_extraction/algorithms/text/tests/literal_pattern_parity.py
python families/feature_extraction/algorithms/text/tests/named_capture_parity.py
python families/feature_extraction/algorithms/text/tests/backreference_parity.py
python families/feature_extraction/algorithms/text/tests/windows_parity.py
python families/feature_extraction/algorithms/text/tests/iso8859_parity.py
python families/feature_extraction/algorithms/text/tests/legacy_codecs_parity.py
python families/feature_extraction/algorithms/text/tests/shift_jis_parity.py
python families/feature_extraction/algorithms/text/tests/euc_jp_parity.py
python families/feature_extraction/algorithms/text/tests/big5_parity.py
python families/feature_extraction/algorithms/text/tests/korean_parity.py
```

The comparator executes the pinned scikit-learn vectorizer and tokenizer method
bodies and compares dense counts, feature names, analyzer output and inverse
transforms exactly, including Unicode and ASCII word patterns with greedy,
lazy and possessive repetitions, case-insensitive matching, wildcard and line
modes, zero-length matches, stop words and n-grams. It checks both accent
helpers across all Unicode scalar values and mixed combining sequences.
The count comparator also checks all 256 Latin-1 byte values.
The literal pattern comparator checks brace quantifiers, literal braces,
unescaped opening brackets, and invalid repeats through the tokenizer and
compares both vectorizers with those punctuation patterns.
The named capture comparator checks Unicode identifiers, invalid names,
captures in repeated groups and assertions, and both vectorizers with string
and byte content, filenames, and open handles. Regenerate the identifier
ranges with the locked Python and `algorithms/text/tools/generate_unicode.py`.
The backreference comparator checks numbered and named references, Unicode
and scoped case modes, empty and unmatched captures, nested repeats and
assertions, and both vectorizers with bytes, filenames and open handles.
It also checks conditional branches, including omitted and empty branches,
forward numeric references, lookbehind widths, and backtracking across repeats.
Invalid references raise a Mojo `Error` with a `ValueError` prefix.
The Windows comparator checks every byte and all three error modes for each
Windows code page, as well as counts and TF-IDF from bytes, paths and open
handles. The tables can be regenerated with
`algorithms/text/tools/generate_windows_codepages.py` using a directory
containing Microsoft's version 2.01 mapping files `CP1250.TXT` through
`CP1258.TXT`. [Microsoft Windows mapping tables](https://www.unicode.org/Public/MAPPINGS/VENDORS/MICSFT/WINDOWS/)
The ISO-8859 comparator checks every byte and all three error modes for
each part, all supported aliases, and counts and TF-IDF from bytes, paths
and open handles. Regenerate those tables with the locked Python and
`algorithms/text/tools/generate_iso8859.py`.
The legacy codec comparator checks every byte in KOI8-R, KOI8-U, CP437, CP850,
CP852, CP858, CP866 and Mac Roman across all three error modes and CPython
aliases. It also checks both vectorizers with bytes, filenames and open handles.
Regenerate the tables with the locked Python and
`algorithms/text/tools/generate_legacy_codecs.py`, passing the path to
`_legacy_codecs.mojo`.
The Shift_JIS and CP932 comparator checks every single byte and byte pair,
seeded longer sequences, all three error modes, codec aliases, and both
vectorizers with bytes, filenames and open handles. Regenerate the tables with
the locked Python and `algorithms/text/tools/generate_shift_jis.py`.
The EUC-JP comparator additionally checks all three-byte sequences that start
with `8F`. Regenerate the JIS plane tables with
`algorithms/text/tools/generate_euc_jp.py` under the locked Python, passing
the output path as its argument.
Run `algorithms/text/tests/gbk_parity.py` and
`algorithms/text/tests/gb18030_parity.py` after assembly for the same
exhaustive byte and vectorizer checks. The GB18030 comparator also covers
every structurally valid four-byte sequence, all three-byte prefixes with a
digit in the second position, and malformed four-byte sequences.
Regenerate all three Chinese codec tables by running
`algorithms/text/tools/generate_gbk.py` with the output path as its argument
under the locked Python.
The Big5 and CP950 comparator checks every single byte and byte pair, seeded
longer sequences, all three error modes, codec aliases, and both vectorizers
with bytes, filenames and open handles. Regenerate the tables with the locked
Python and `algorithms/text/tools/generate_big5.py`, passing the output path
as its argument.
The EUC-KR and CP949 comparator also checks every Hangul composition
sequence, malformed and truncated sequences, and an open-handle document
with a sequence that spans an internal read boundary. Regenerate the Korean
tables with the locked Python and `algorithms/text/tools/generate_korean.py`,
passing the output path as its argument.
Run `algorithms/text/tests/named_escape_parity.py` with the text child's
`tools` directory on `PYTHONPATH` and the Unicode 16.0.0
`NameAliases.txt` and `DerivedName.txt` paths as positional arguments.
It checks canonical names, formal aliases, derived names, invalid patterns,
and both vectorizers. The same inputs in the same order, followed by the
output path, regenerate `_unicode_names.mojo` with
`algorithms/text/tools/generate_unicode_names.py` using the locked Python.
The files come from the Unicode Character Database.
[Name aliases](https://www.unicode.org/Public/16.0.0/ucd/NameAliases.txt)
[Derived names](https://www.unicode.org/Public/16.0.0/ucd/extracted/DerivedName.txt)
The family contract test `tests/test_count_vectorizer.mojo` checks
refits, typed callbacks, invalid parameters, byte decoding, a strided inverse
transform and native TF-IDF composition.

The generated Unicode tables can be rebuilt with the locked Python from
`algorithms/text/tools/generate_unicode.py`. They derive from [Unicode
16.0.0](https://www.unicode.org/versions/Unicode16.0.0/) as exposed by CPython
3.14.7 and carry the accompanying Unicode license. The regex tables use
CPython's simple lowercase, its extra regex case equivalences, and its
uppercase fallback for ranges that extend beyond the Basic Multilingual Plane.
[CPython regex compiler](https://github.com/python/cpython/blob/v3.14.7/Lib/re/_compiler.py)
Hangul syllables use the
arithmetic decomposition in the [Unicode 16.0 core specification §3.12.2](https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-3/#G24646).

## TF-IDF from documents

```mojo
from moxie.feature_extraction.text import TfidfVectorizer

def main() raises:
    var documents: List[String] = ["Tea and coffee", "Coffee coffee"]
    var vectorizer = TfidfVectorizer(stop_words=String("english"))
    var weighted = vectorizer.fit_transform(documents)
    var vocabulary = vectorizer.get_feature_names_out()  # ["coffee", "tea"]
    var idf = vectorizer.idf_()
```

`TfidfVectorizer[dtype, Y]` combines the analyzer and vocabulary of
`CountVectorizer` with the weighting of `TfidfTransformer`. It accepts the
counting options described above and defaults to L2 normalization with
smoothed IDF. Float64 is the default count and output dtype. Float32 preserves
Float32 weights and IDF. Int64 counts produce Float64 weights and IDF.
The optional fit target is ignored. Set `Y` when a typed pipeline needs a
different target type.

`get_params()` returns a `TfidfVectorizerParams` record with `count` and
`weighting` fields. Edit the fields and pass the record to `set_params()`.
Weighting configuration takes effect on the next fit, which replaces the
vocabulary and weights together on success. Fitted copies own their
vocabulary and weights, and clones copy only configuration. `transform()`
requires successful fit or IDF assignment, including with a fixed vocabulary.
`inverse_transform()` returns the present terms in column order.
`idf_()` returns a copy of the weights when IDF was learned or supplied.
`set_idf_(values)` copies a rank-one array of the output dtype with one weight
per vocabulary term. It requires `use_idf=True` and a learned or fixed
vocabulary. Supplying IDF for a fixed vocabulary enables transform before fit.

The count stage materializes a dense matrix. The weighting stage reads that
matrix and produces a separate result for `fit_transform()` and
`transform()`. The vectorizer reuses the two estimators' NuMojo allocation
and weighting paths. Choose `min_df` or `max_features` for a smaller dense
output.

After assembling the text consumer as above, run:

```sh
python families/feature_extraction/algorithms/text/tests/vectorizer_parity.py
```

The comparator executes pinned sklearn text and normalization bodies. It
checks shapes, dtypes, term order, inverse mappings, IDF, and weights from
both fit entry points and unseen documents. It uses the weighting tolerances
above. `tests/test_tfidf_vectorizer.mojo` covers parameter updates, failed and
successful refits, cloning and fitted copies, strided IDF assignment and
typed pipeline composition.
