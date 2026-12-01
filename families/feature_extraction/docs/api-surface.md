# Public feature-extraction API

The assembled `moxie.feature_extraction.DictVectorizer` resolves to the native
implementation in `algorithms/dict_hash`, not the former declaration.
The image module resolves to `algorithms/image`. Graph helpers are also exported
from the family root. See the [dictionary API](../algorithms/dict_hash/docs/api.md)
and [image API](../algorithms/image/docs/api.md) for typed parameters, defaults,
learned state, array types and fluent fit/set_params behavior.

`FeatureExtractor` remains the shared optional transformation contract.
`text.CountVectorizer` produces dense counts from documents and
`text.TfidfTransformer` weights dense count matrices. `text.TfidfVectorizer`
combines those operations. `text.strip_accents_ascii` and
`text.strip_accents_unicode` apply NFKD-based accent stripping.
`text.strip_tags` strips simple HTML/XML tags. See the [text API](../algorithms/text/docs/api.md)
for options, dtype rules and native callable signatures.
`FeatureHasher` and `HashingVectorizer` remain explicit raising declarations.
`text.ENGLISH_STOP_WORDS` is an immutable native tuple.

The focused build precompiles the assembled namespace. Native tests verify
implemented behavior and rejected deferred constructors; numerical parity covers
the supported dictionary, image and text modes.

## Composition

`CountVectorizer` composes with `TfidfTransformer` in a
`TransformerPipeline`. Its compile-time target type can also be matched to a
downstream estimator's supervised target.

`DictVectorizer(sparse=False)` is a `Pipeline` transformer in front of
estimators that take `NDArray` input (for example `RidgeClassifier`); nested
`set_params`, refit and `moxie.base.clone` of such pipelines are covered by
`tests/test_composition.mojo` with sklearn-derived expectations. Its typed
`FeatureBatch` input needs a mapping-valued column representation to work in
`moxie.compose.ColumnTransformer`. Its native string columns do support
document vectorization. See the
[mixed text contract](../../../tests/compose/columns/mixed_text.mojo).
Cross-validation and search over dictionary pipelines still need a fixture
for FeatureBatch row slicing and parameter updates through model-selection's
typed adapters. `PatchExtractor` returns rank-3
or rank-4 patches, so like sklearn it is not followed directly by a 2-D
estimator. The raising declarations implement no estimator trait.
