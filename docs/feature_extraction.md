# Feature extraction (`moxie.feature_extraction`, mirrors `sklearn.feature_extraction`)

`moxie.feature_extraction` implements dense dictionary vectorization
(`DictVectorizer`), the image helpers in `moxie.feature_extraction.image`
(patch extraction/reconstruction, `PatchExtractor`, dense lattice graphs) and
the text vectorizers in `moxie.feature_extraction.text` (`CountVectorizer`,
`TfidfTransformer`, `TfidfVectorizer` and the accent/tag helpers). All
numerical data is NuMojo `NDArray[dtype]` with a compile-time dtype; outputs
are owned, C-order dense arrays. Every sparse output is unavailable: sparse
defaults raise and the caller must request dense output explicitly. The
hashing estimators are raising declarations.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `DictVectorizer` | partial | Requires `sparse=False` (the `sparse=True` default raises). Output dtype is a type parameter: Float32/64 (default Float64), Bool, signed/unsigned 8–64-bit integers. `fit`, `transform`, `fit_transform`, `inverse_transform`, `restrict`, `get_feature_names_out`. |
| `FeatureHasher` | not implemented | Raising declaration; needs CSR output and MurmurHash. |
| `grid_to_graph` (root) | partial | Alias of `image.grid_to_graph`. |
| `img_to_graph` (root) | partial | Alias of `image.img_to_graph`. |
| `image.grid_to_graph` | partial | Dense 2-D/3-D axial adjacency with optional mask; requires `return_as="dense"`. Output dtype type parameter (default Int64). |
| `image.img_to_graph` | partial | Dense gradient graph; requires `return_as="dense"`. Output dtype defaults to the image dtype. |
| `image.extract_patches_2d` | implemented (adapted) | Real numeric and Boolean arrays, dtype preserved; full enumeration or sampling with replacement via `PatchLimit`. |
| `image.reconstruct_from_patches_2d` | implemented (adapted) | Float64 output; channels must match explicitly. |
| `image.PatchExtractor` | implemented (adapted) | Stateless `fit`/`transform`/`fit_transform`; rank-3/4 input, Float64 image-major output. |
| `text.CountVectorizer` | partial | Dense counts (Int64 default, Float32/Float64). Word/char/char_wb analyzers, n-grams, stop words, df pruning, `max_features`, fixed vocabulary, native callbacks, `inverse_transform`, `build_*`, `decode`, `get_stop_words`. |
| `text.TfidfTransformer` | partial | Dense `fit`/`transform`; `norm` l1/l2/None, `use_idf`, `smooth_idf`, `sublinear_tf`; `idf_()`, `n_features_in_()`. |
| `text.TfidfVectorizer` | partial | Counting + weighting; `idf_()` and `set_idf_()`. Float64 default output. |
| `text.HashingVectorizer` | not implemented | Raising declaration; shares FeatureHasher's sparse/hashing needs. |
| `text.strip_accents_ascii` | implemented | Unicode 16.0 NFKD, then ASCII filter. `String -> String`. |
| `text.strip_accents_unicode` | implemented | Unicode 16.0 NFKD, then drop nonzero combining class. |
| `text.strip_tags` | implemented | Reference `<([^>]+)>` substitution. |
| `text.ENGLISH_STOP_WORDS` | implemented (adapted) | Immutable compile-time tuple of the same 318 terms. |

Native helper exports: `FeatureExtractor` (trait); text parameter records
`CountVectorizerParams`, `TfidfTransformerParams`, `TfidfVectorizerParams`
and configuration types `DocumentFrequency`, `TextAccentHandling`,
`TextAnalysis`, `TextStopWords`, `TextVocabulary`, `DocumentAnalyzer`,
`DocumentPreprocessor`, `DocumentTokenizer`, `TextPreprocessor`,
`TextTokenizer`; image `PatchLimit`, `PatchParams`; dictionary row types
`FeatureBatch`, `FeatureRow`, `FeatureEntry`, `FeatureKey`, `FeatureValue`
(import from `moxie.feature_extraction._dict_vectorizer`).

## Usage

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

```mojo
from moxie.feature_extraction import DictVectorizer

var vectorizer = DictVectorizer(sparse=False)   # rows: FeatureBatch
var matrix = vectorizer.fit_transform(rows)
var names = vectorizer.get_feature_names_out()
```

## Differences from scikit-learn

- Dictionary input is a typed `FeatureBatch` (`List[FeatureRow]` of
  `FeatureEntry(FeatureKey(...), FeatureValue(...))`) instead of Python
  mappings/iterators. Keys are `String` or `Int` (distinct identities; mixed
  keys need `sort=False`). `FeatureValue()` stands for `None`. Nested mappings
  and non-string iterables do not compile. `feature_names_` is
  `List[FeatureKey]`; `vocabulary_.column(key)` returns -1 for unknown keys.
  `inverse_transform` returns typed dictionaries; no custom `dict_type`.
- DictVectorizer `restrict` with repeated indices that would produce an
  out-of-range column raises at transform, where sklearn builds invalid CSR
  metadata.
- Image: `PatchLimit()` is `max_patches=None`, `PatchLimit(1, n)` a count,
  `PatchLimit(2, 0, f)` a fraction. `patch_size=(-1,-1)` and
  `random_state=-1` stand for `None`; sampling with `None` needs an explicit
  mutable `RandomState` (`transform(X, random_state=rng)`), not a global stream.
  Rank-three `img_to_graph` input is a spatial volume, not channels.
- Text input is `List[String]` (content or filenames), `List[List[UInt8]]`
  (encoded bytes) or `Span[FileHandle]` (read from the current position).
  Custom `preprocessor`, `tokenizer`, `analyzer` and `strip_accents` are
  capture-free `def(String) raises -> ...` functions. Pass typed `String`
  values for `stop_words` / analyzer names. `vocabulary_()`,
  `fixed_vocabulary_()`, `idf_()` and `n_features_in_()` are methods returning
  owned snapshots. `get_stop_words()` returns an empty set instead of `None`.
- Text decoding supports a fixed native codec set: UTF-8/8-SIG/16/32 (with
  endian variants), ASCII, ISO-8859-1..11 and 13..16, Windows-1250..1258,
  KOI8-R/U, CP437/850/852/858/866, Mac Roman, Shift_JIS, CP932, EUC-JP, GBK,
  GB2312, GB18030, Big5, CP950, EUC-KR, CP949, with `strict`/`ignore`/`replace`.
- `token_pattern` is handled by a native regex engine covering most of
  Python `re` syntax used for tokenization (classes, categories, flags,
  alternation, lookaround, atomic/possessive, backreferences, conditionals,
  `\N{...}` names) with at most one capture group. Other syntax raises when
  the tokenizer is built; use a typed tokenizer instead.
- A tied `max_features` cutoff uses lexical order; sklearn uses NumPy's
  unstable argsort.
- A standalone `TfidfTransformer` refit with `use_idf=False` clears any
  previous IDF (sklearn keeps it). `copy=False` still returns a new array.
  Integer/Boolean counts produce Float64 weights.
- `fit`/`set_params` return a mutable borrow. Text vectorizers take typed
  parameter records for `set_params`. No `set_output`, metadata routing,
  dataframe output, Python warnings or persistence.

## Known gaps and numerical limits

- No sparse output anywhere (CSR text/dictionary matrices, COO graphs); no
  `FeatureHasher` or `HashingVectorizer`.
- Dense output memory is documents × vocabulary (text), samples × features
  (dictionary) and O(V²) for graphs; use `min_df`/`max_features` to bound text
  width.
- DictVectorizer complex64/128 and longdouble/clongdouble dtypes are not
  supported (no storage contract in NuMojo/DType); Float16 is rejected.
- Encodings outside the native set (e.g. ISO-2022-JP) require pre-decoded
  strings. Python warnings for unused options and inconsistent stop words are
  not emitted.
- Regex patterns with backreferences/conditionals can have exponential
  worst-case match time; repeated groups can be quadratic.
- `DictVectorizer` has no `ColumnTransformer` column representation; text
  string columns do work in `ColumnTransformer`.
- TF-IDF matches sklearn within ~2e-6 relative (Float32) and ~3e-15 (Float64).

## Internal structure

`src/moxie/feature_extraction/` holds the whole family in one package: the
package root and `text.mojo` facade, stop words, shared contracts and raising
declarations; `_dict_vectorizer.mojo`; `image.mojo`; and the counting, TF-IDF,
text analysis/regex, Unicode data and codec table modules. The CPython and
Unicode licences for the codec and Unicode tables are
`LICENSES/feature_extraction-CPython.txt` and
`LICENSES/feature_extraction-Unicode.txt`.

## Notebooks

- [plot_hashing_vs_dict_vectorizer.ipynb](../notebooks/feature_extraction/plot_hashing_vs_dict_vectorizer.ipynb)
- [plot_image_denoising.ipynb](../notebooks/feature_extraction/plot_image_denoising.ipynb)
- [plot_segmentation_toy.ipynb](../notebooks/feature_extraction/plot_segmentation_toy.ipynb)
