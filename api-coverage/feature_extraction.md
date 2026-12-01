# Feature extraction API coverage

Tracker #30 can close as an index of the dense deliveries and the follow-ups
below. The family still requires native input adapters and has explicit sparse
exclusions. The source of truth is the assembled
`moxie.feature_extraction` namespace from the root `DEPENDENCIES.json`.
This audit starts at Moxie `2b4bfb19` and uses local scikit-learn
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` (1.10.dev0).
The reference API files are `sklearn/feature_extraction/{__init__,_dict_vectorizer,_hash,image,text}.py`.
The stop-word oracle is `sklearn/feature_extraction/_stop_words.py`.

Paths in the table are relative to [the family directory](../families/feature_extraction/).
`dict`, `image`, and `text` in the path column abbreviate
`algorithms/dict_hash`, `algorithms/image`, and `algorithms/text`.
`<module>` in those paths is `src/moxie/feature_extraction`.

## Public surface

| Reference public API | Current implementation and coverage | Source and test paths |
| --- | --- | --- |
| Root `image` module | Exports the patch estimator, extraction and reconstruction, and both graph helpers. | `<module>/__init__.mojo`, `image/<module>/image.mojo`, `tests/test_family.mojo`, `image/tests/test_graph.mojo` |
| Root `text` module | Exports the text public surface below and native configuration and callable types. | `<module>/{__init__,text}.mojo`, `tests/test_{count_vectorizer,tfidf,tfidf_vectorizer,deferred}.mojo` |
| `DictVectorizer` | Adapted dense implementation. Defaults are Float64, `separator="="`, `sort=True`, and `sparse=True` (raises when used). `fit`, `fit_transform`, `transform`, `inverse_transform`, `restrict`, `get_feature_names_out`, and typed/named parameter updates are available. `feature_names_` is `List[FeatureKey]`; `vocabulary_` is a native lookup wrapper. The supported output types are Float32/64, Bool and signed/unsigned 8/16/32/64-bit integers. Complex and extended precision need storage work (part 5). | `dict/<module>/_dict_vectorizer.mojo`, `dict/tests/{test_dict.mojo,test_array_api.mojo,test_edges.mojo,parity.py}`, `tests/test_composition.mojo` |
| `FeatureHasher` | Deferred raising declaration. Reference output is CSR and requires a native MurmurHash path and supported sparse storage (parts 2–3). | `<module>/_api.mojo`, `tests/test_deferred.mojo` |
| Root `grid_to_graph` | Alias of `image.grid_to_graph`. Select `return_as="dense"`; the preserved sparse default raises (part 2). | `<module>/__init__.mojo`, `image/<module>/image.mojo`, `image/tests/{test_graph.mojo,parity.py}` |
| Root `img_to_graph` | Alias of `image.img_to_graph`, with the same sparse-default exclusion. | `<module>/__init__.mojo`, `image/<module>/image.mojo`, `image/tests/{test_graph.mojo,parity.py}` |
| `image.grid_to_graph` | Adapted dense 2-D/3-D axial graphs, with optional mask and unit diagonal. Int64 default and compile-time output dtype. COO and alternate sparse containers require the deferred sparse contract (part 2). | `image/<module>/image.mojo::grid_to_graph`, `image/tests/{test_graph.mojo,parity.py}` |
| `image.img_to_graph` | Adapted dense 2-D/3-D graphs. Edges use absolute pixel differences in input dtype, and the diagonal contains pixel values. Accepts optional masks and compile-time output dtype, defaulting to input dtype. COO and other sparse containers are deferred (part 2). | `image/<module>/image.mojo::img_to_graph`, `image/tests/{test_graph.mojo,test_layout.mojo,parity.py}` |
| `image.extract_patches_2d` | Adapted for real numeric and Boolean typed arrays. Preserves input dtype and patch order, drops singleton channel, and supports full enumeration or sampling with replacement. Caller supplies a seed or stream when sampling. | `image/<module>/image.mojo::extract_patches_2d`, `image/tests/{test_patches.mojo,test_layout.mojo,test_edges.mojo,parity.py}` |
| `image.reconstruct_from_patches_2d` | Adapted Float64 reconstruction in grid order, with full-overlap denominators for partial input and excess patches ignored. Native shape validation requires matching channels, so NumPy's incidental mismatched-rank broadcasting is unavailable. Sampled patches carry no coordinates for reconstruction. | `image/<module>/image.mojo::reconstruct_from_patches_2d`, `image/tests/{test_patches.mojo,test_layout.mojo,parity.py}` |
| `image.PatchExtractor` | Adapted stateless `fit`, `transform`, `fit_transform`, parameter updates and clone. Typed rank-3/4 input returns image-major Float64 patches. Default dimensions are H//10 and W//10. Integer seeds reset per batch and caller-owned streams can be borrowed per call. | `image/<module>/image.mojo::PatchExtractor`, `image/tests/{test_lifecycle.mojo,test_edges.mojo,parity.py}` |
| `text.CountVectorizer` | Partial reference coverage. Native dense Int64 (default), Float32 and Float64 counts. Learn or supply vocabulary, with `fit`, `fit_transform`, `transform`, `inverse_transform`, and `get_feature_names_out`. Typed `vocabulary_()` and `fixed_vocabulary_()` accessors, `decode`, `build_preprocessor`, `build_tokenizer`, `build_analyzer`, and `get_stop_words` are available. Supports binary counts, n-grams, word/char/char_wb analyzers, document-frequency pruning, feature limits, and native callbacks. Sparse output, Python's full regex/codec registries, and warning behavior remain open (parts 1–2). | `text/<module>/{_count_vectorizer,_text_analysis}.mojo`, `tests/test_count_vectorizer.mojo`, `text/tests/{count_parity,literal_pattern_parity,named_capture_parity,backreference_parity}.py` |
| `text.HashingVectorizer` | Deferred raising declaration. Shares the sparse output and hashing dependencies of `FeatureHasher` and will also need analyzer integration (parts 2–3). | `<module>/text.mojo`, `tests/test_deferred.mojo` |
| `text.TfidfTransformer` | Partial reference coverage. Dense `fit`, `fit_transform`, `transform`, typed/named updates, `get_feature_names_out`, `n_features_in_()`, and `idf_()`. Supports L1/L2/None, IDF, smoothing and sublinear TF. Float32/64 stay in dtype, integer and Boolean inputs produce Float64. `copy=False` still returns owned dense data. Sparse input/output and dataframe feature names require separate contracts. See the lifecycle discrepancy below. | `text/<module>/_tfidf.mojo`, `tests/test_tfidf.mojo`, `text/tests/parity.py` |
| `text.TfidfVectorizer` | Partial reference coverage. Composes dense counting and weighting, with the CountVectorizer helpers and learned vocabulary accessors, and typed `idf_()` / `set_idf_()`. Float64 default, Float32 preserved, Int64 counts produce Float64. A configured fixed vocabulary and explicit IDF enable transform without fit. Inherits analyzer/codec and sparse limits. | `text/<module>/_tfidf_vectorizer.mojo`, `tests/test_tfidf_vectorizer.mojo`, `text/tests/vectorizer_parity.py` |
| `text.strip_accents_ascii` | Native Unicode 16.0 NFKD followed by ASCII filtering. Takes and returns a Mojo `String`. | `text/<module>/{_text_analysis,_unicode_data}.mojo`, `tests/test_count_vectorizer.mojo`, `text/tests/count_parity.py` |
| `text.strip_accents_unicode` | Native Unicode 16.0 NFKD followed by removal of characters with nonzero combining class. | `text/<module>/{_text_analysis,_unicode_data}.mojo`, `tests/test_count_vectorizer.mojo`, `text/tests/count_parity.py` |
| `text.strip_tags` | Native simple tag substitution for the reference `<([^>]+)>` pattern. Accepts a `String`. | `text/<module>/_text_analysis.mojo::strip_tags`, `tests/test_count_vectorizer.mojo` |
| `text.ENGLISH_STOP_WORDS` | Immutable native tuple. A current source comparison confirmed the same 318 terms as the reference frozenset. The count comparator uses the list via the English stop-word option. | `<module>/_stop_words.mojo`, `text/tests/count_parity.py` |

## Native ergonomics and known issues

- Dictionary rows use `FeatureBatch`, `FeatureRow`, `FeatureEntry`,
  `FeatureKey`, and `FeatureValue` in
  [the dictionary implementation](../families/feature_extraction/algorithms/dict_hash/src/moxie/feature_extraction/_dict_vectorizer.mojo).
  Materialize Python-style iterators as typed batches. Keys support String and
  Int, and mixed keys require `sort=False`. Inverse results use typed native
  dictionaries with no custom `dict_type`. Repeated restriction indices can
  yield invalid column metadata in sklearn. Mojo retains the selection
  semantics and raises before an out-of-range write.
- The image API uses compile-time dtypes, `PatchLimit` for None/count/fraction,
  `(-1,-1)` for the default patch size, and `random_state=-1` for None.
  Sampling with None needs a caller-owned mutable `RandomState`. The rank
  contracts exclude Python array-like coercion and complex arrays.
- Text takes separate `List[String]`, byte batch, or borrowed file-handle
  overloads. File handles are read from their current position. Pipeline input
  is `List[String]` for content or filenames. Callbacks are capture-free typed
  Mojo functions. The finite native codec list and the regex grammar are in
  the [text API](../families/feature_extraction/algorithms/text/docs/api.md).
  String patterns allow a single capture. Alternate tokenization rules can use a
  typed tokenizer. An unsupported encoding such as ISO-2022-JP requires
  decoded strings or a new native codec. Further output dtypes need their own
  conversion contracts and overflow tests. Python warning parity for unused
  options, inconsistent stop words and integer TF-IDF dtype remains open.
  Add fixtures and use native fit warning records where the warning happens at
  fit time. Default `get_stop_words()` returns an empty set instead of None.
- A tied `max_features` cutoff uses lexical order, whereas the pinned code
  delegates to NumPy's unstable `argsort`. To pursue exact parity, first
  specify the locked NumPy tie behavior and test cutoffs across vocabulary sizes.
  The dense document vectorizers accept inverse matrices with any supported
  real or Boolean dtype. Narrower matrices use the vocabulary prefix. Extra
  zero columns are ignored and a nonzero extra column raises with an
  `IndexError` prefix.
- A standalone `TfidfTransformer` refit with `use_idf=False` clears old
  IDF. The pinned implementation retains a previously learned `idf_` and
  `transform` consults its presence. The native reset follows Moxie's
  ordinary-fit state replacement contract. The document vectorizer creates a
  fresh weighting transformer at every fit, as the reference does.
- `fit` and `set_params` return mutable borrows. Clone copies configuration
  and fitted copies own independent buffers. Text document vectorizers take
  typed parameter records for updates. Dynamic Python kwargs, metadata routing,
  `set_output`, dataframe output, and estimator persistence are unavailable.
  Output adapters, requested metadata and per-estimator schema support would
  each need their corresponding native contract and tests.
- The [repository family index](../docs/families.md) still
  lists TF-IDF vectorization and accent stripping as unfinished. Update it
  when the coordinator publishes this coverage map. Both capabilities are
  exported by the current text module.

## Tracker disposition

| Part | Disposition and next action |
| --- | --- |
| 1. Text vectorizers and helpers | Dense implementation delivered in `2072d677`, `9d918e39`, `b8ddbe0a`, and `9ddb31c6`. The family chose native Unicode tokenization and typed callbacks, with additional native regex syntax and codecs through `2276d75e`. `notebooks/feature_extraction/plot_hashing_vs_dict_vectorizer.ipynb` checks dense counts, TF-IDF weights, IDF and term order on an offline corpus. Larger gallery examples depend on sparse document-term data and datasets outside this audit. Extend offline corpus fixtures for the remaining examples, then exercise their full inputs when sparse text output exists. |
| 2. Sparse output | Deferred by the maintainer to the local sparsity backlog `../moxie-sparsity/sources/pr-30.md`. Dictionary and graph defaults fail explicitly. Random projection has its own CSR representation in `src/moxie/_projection/matrix.mojo`. Feature extraction needs an accepted shared sparse contract for CSR text/dictionary and COO graphs, with default-output and interoperability tests. |
| 3. Hashing | Deferred with part 2. Port the pinned `_hashing_fast.pyx`/MurmurHash behavior once CSR can represent the default 2²⁰ columns without a dense allocation. Assert the current raising behavior in `tests/test_deferred.mojo`. |
| 4. Image gallery integration | `d70c5e22` runs dense spectral clustering in `notebooks/feature_extraction/plot_segmentation_toy.ipynb`. `bf698bee` runs native MiniBatchDictionaryLearning and patch reconstruction in `notebooks/feature_extraction/plot_image_denoising.ipynb`. OMP/LARS SparseCoder are implemented by decomposition. Connectivity-constrained agglomeration and sparse graph output still have expected-failure cells in the segmentation notebook and remain in the sparse backlog. Notebook execution was outside this audit. See the [cluster](cluster.md) and [decomposition](decomposition.md) coverage maps. |
| 5. Dictionary dtype extensions | Open. NuMojo complex arrays use separate storage and the pinned DType has no extended-precision scalar. Define supported storage and trait contracts before adding complex64/128, longdouble or clongdouble fixtures. |
| 6. Build | The original Snappy compiler incompatibility was repaired by `662c1dfe2` and related shared commits. The current root manifest consumes the locked codec artifact. Root production acceptance belongs to #20 and is outside this family-scoped audit. |
| 7. Dead graph scaffolds | Resolved in `b783be78`. Both graph import paths resolve to the image implementation. The current `_api.mojo` only declares the deferred hasher. |
| 8. Language adaptations and composition | Dense dictionary and text pipeline composition are covered under `tests/test_{composition,count_vectorizer,tfidf,tfidf_vectorizer}.mojo`. ColumnTransformer supports raw string branches, demonstrated for CountVectorizer in `tests/compose/columns/mixed_text.mojo` and `mixed_text_parity.py` at the repository root. The delivery reports also exercised native filename input with TfidfVectorizer. Those compose comparators were outside this rerun. ColumnTransformer still has no FeatureBatch column representation. Model-selection now has typed CV adapters. Add an integration fixture for FeatureBatch row slicing, scorer integration and grid-search parameter updates under that contract. |

## Validation and PR disposition

Historical evidence includes the earlier 308 dictionary encoder, 43 dictionary
array API and 263 image differential cases, isolated consumers, and the three
original notebooks with expected gaps. Delivery reports `30-001` through
`30-056` describe the text, notebook and cleanup increments. The reports
are outside the repository. The native denoising result is a later delivery.
The comparators execute selected pinned sklearn bodies and use NumPy/SciPy
in the validation environment. Text weighting additionally calls the locked
sklearn wheel's compiled CSR normalizers. This evidence covers fixture behavior
and does not establish full Python dispatcher or binding parity.

No open implementation PRs were supplied for closure. The interrupted checkout
`../moxie-ticket-30` is clean and its HEAD `2276d75e` is already an ancestor
of the audited tree. Its DOS and Mac Roman change is present in
`text/<module>/_legacy_codecs.mojo` and
`text/tests/legacy_codecs_parity.py`. No unique working-tree change was found.

Current revalidation uses the existing locked Mojo 1.0.0/MAX 26.5.0
environment. The assembly manifest expects the Snappy binary inside this
checkout's Pixi environment, so private builds use the same live sources with
a private manifest pointing to a copy of the binary from the existing locked
environment. The numerical and API comparators run through the assembled public
imports.

| Rerun | Outcome |
| --- | --- |
| Before the inverse fix | Package precompile, `tests/test_deferred.mojo`, and `tests/test_composition.mojo` passed. `text/tests/parity.py` passed 78 dense TF-IDF weighting cases. |
| Backreferences and conditionals | `text/tests/backreference_parity.py` passed 6,018 backreference and 4,484 conditional tokenizer comparisons, 18 invalid patterns per suite, and six document cases per vectorizer per suite through content, filenames and handles. |
| Literal pattern punctuation | `text/tests/literal_pattern_parity.py` passed 1,053 tokenizer comparisons, 10 invalid patterns and three document cases per vectorizer through content, filenames and handles. |
| After the inverse fix | Fresh package precompile and `tests/test_{count_vectorizer,tfidf_vectorizer,tfidf}.mojo` passed. `text/tests/vectorizer_parity.py` passed 159 dense TF-IDF document cases and 12 new dense inverse cases split between both estimators. Inverse terms and error prefixes are exact. Weight comparisons use Float32 rtol 2e-6 and atol 2e-7, and Float64 rtol 3e-15 and atol 3e-16 for library rounding. |
| Legacy codecs | `text/tests/legacy_codecs_parity.py` passed 42,240 byte mappings and eight cases per vectorizer across encoded content, filenames and handles. |
| Dictionary and graph contracts | `dict/tests/test_dict.mojo` and `image/tests/test_graph.mojo` passed. The larger dictionary and image differential runs above are historical. |
| Stop-word data | All 318 tuple entries matched the pinned sklearn set in a direct source comparison. |

Some independent comparators are outside the aggregate parity task, including
`literal_pattern_parity.py`, several East Asian codec checks and
`named_escape_parity.py`. The latter needs Unicode 16.0 name files. Use the
[text API validation commands](../families/feature_extraction/algorithms/text/docs/api.md#validation-1)
for the additional coverage. The historical notebooks and consumer runs are
delivery evidence.
