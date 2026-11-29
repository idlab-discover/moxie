# ColumnTransformer, make_column_transformer, make_column_selector

`moxie.compose.ColumnTransformer` applies transformers to column subsets of a
dense `NDArray[float32/float64]` or native `ColumnTable` and concatenates their outputs in declaration
order, with the remainder last. Reference: `sklearn/compose/_column_transformer.py`
at the revision in `../../interfaces.md`.

```mojo
from moxie.compose import ColumnTransformer, ColumnEntry, make_column_transformer

var ct = ColumnTransformer(
    ColumnEntry("num", MyScaler(), [0, 1]),        # list -> (n, 2) input
    ColumnEntry("one", MyScaler(), 4),             # int  -> (n,) input
    ColumnEntry("raw", "passthrough", Slice(2, 4)),
    ColumnEntry("tag", "drop", [True, False, False, False, False, False]),
    remainder="passthrough",                       # or "drop" (default) or an estimator
    transformer_weights=weights,                   # Optional[Dict[String, Float64]]
    verbose_feature_names_out="{feature_name}@{transformer_name}",
)
var Xt = ct.fit_transform(X)        # or ct.fit(X, y); ct.transform(X_new)
var names = ct.get_feature_names_out()            # x0.. or given input names
var labeled = ct.transform_table(X_new)           # ColumnTable with the output names

var auto = make_column_transformer(ColumnEntry(MyScaler(), [0]), ColumnEntry("passthrough", [1]))
# names: "myscaler", "passthrough" (duplicates get -1, -2, ...)
```

The factory uses the public class name for components that declare
`EstimatorClassName`, including aliases such as `PLSRegression`.

## Constructor (sklearn names and defaults)

| Parameter | Default | Notes |
| --- | --- | --- |
| entries | required | 0–8 `ColumnEntry(name, transformer, columns)` arguments (sklearn's `transformers` list) |
| `remainder` | `"drop"` | `"drop"`, `"passthrough"` or an estimator; applied to unselected columns, last |
| `sparse_threshold` | `0.3` | Validated in [0, 1]; outputs are always dense, so `sparse_output_` is False |
| `n_jobs` | `None` | MAX CPU component workers; None/1 serial, positive values capped by task count, negative values relative to logical CPU count; 0 raises |
| `transformer_weights` | `None` | Output of entry `name` (or `"remainder"`) is multiplied by its weight; unknown names are ignored |
| `verbose` | `False` | Prints sklearn's `[ColumnTransformer] ... (i of n) Processing name, total=...` lines |
| `verbose_feature_names_out` | `True` | `True` (`name__feature`), `False` (must be unique), a `{transformer_name}`/`{feature_name}` format string, or `def(String, String) raises -> String` |

`columns` accepts an `Int` (1-D selection), a list of ints (negative allowed,
repeats kept), `Slice(start, stop, step)`, a boolean mask, or a callable
`def(NDArray[dtype]) raises -> ColumnKey` evaluated at fit. Names (`"age"`, `List[String]`, `ColumnKey.name_slice`) and dtype-based
`make_column_selector` work on native `ColumnTable` inputs. They raise on
unnamed arrays as sklearn does. Regex patterns are not yet supported. See
[the native table guide](../named-columns.md). A component is
a copyable `TransformerMixin` with `NDArray[dtype]` target and result.
Its input is `NDArray[dtype]` for numeric selections or
`List[CategoricalColumn[Domain]]` for categorical selections of one supported
domain. Compose can infer those categorical inputs from raw columns of the
matching dtype. A text component receives `List[String]` from a scalar raw
text selection.
ColumnTransformer passes `y` to `FitTransformer.fit_transform` when
available. Otherwise it calls `UnsupervisedEstimator.fit` then `transform`.

## Learned state and methods

`n_features_in_`, optional `feature_names_in_`, `sparse_output_` (False), `output_indices_`
(`Dict[String, OutputSpan]` including absent entries and `"remainder"` as
`(0, 0)`; `None` when no transformer produced output, where sklearn leaves the
attribute unset), `transformers_()` (records `('name', Type|'passthrough'|'drop', columns)`
with kind `estimator`, `unfitted` for empty selections, `passthrough` or `drop`;
the remainder row appears when it has columns, or always for all-mask keys),
`named_transformers_[T](name)` (copy of the fitted — or, for an empty
selection, configured — transformer of type `T`; `drop`/`passthrough` raise
TypeError), `get_feature_names_out(input_features)`, `fit`, `fit_transform`,
`transform`, `fit_transform_table`, `transform_table`, `fit_transform_output`,
`transform_output`, `get_params`, `set_params`,
`set_transformer[T](name, value)`,
`set_transformer_params[T](name, params)`, `set_output(transform=)`,
`__sklearn_clone__`.

## Mojo differences

- The entry list is a static type (`ColumnCons`/`EndColumns`, built by the
  constructor overloads). `set_transformer` replaces an entry with a value of
  its declared type (or `"drop"`/`"passthrough"`); declare
  `ColumnEntry[MyScaler]("a", "drop", cols)` to switch it to an estimator later.
  Entries written with only a mode have the placeholder type `NoTransformer`.
  In dtype-generic code use `ColumnEntry[Component, dtype](name, component, [0])`
  so literal positions convert to `Columns[dtype]`; the default is Float64.
  For a named selection, give the list a type before passing it, for example
  `var names: List[String] = ["count", "age"]` followed by
  `ColumnEntry("num", scaler^, names^)`.
  More than 8 entries need nested `ColumnCons` values passed to the primary
  constructor.
- `named_transformers_` and `__getitem__` are the typed method
  `named_transformers_[T](name)`. `transformers_` is the method
  `transformers_()`; a fitted passthrough is reported as `passthrough` (sklearn
  stores a fitted identity FunctionTransformer).
- Parameters: `get_params()` returns a `ColumnTransformerParams` record holding
  unfitted copies of the entries. Keyword `set_params` updates supplied values;
  `remainder_params=` is sklearn's `remainder__<param>`; nested entry
  parameters use `set_transformer_params`. Record overload resets values to None.
- A failed fit leaves the previous fitted state untouched (sklearn may already
  have replaced `n_features_in_`/`transformers_`); config changes after a fit do
  not alter the fitted state until the next fit, as in sklearn.
- X is a rank-2 array or a named table. Named transform maps fitted
  columns by name, tolerates extra columns and omitted dropped columns, and
  rejects missing required columns. Pandas/polars integration is excluded;
  sparse inputs/outputs remain deferred. Components receive
  numeric arrays or selected typed categorical columns. Array selection
  callables require a numeric-only table and may return positional or named keys.
- Pass `metadata=Dict[String, NDArray[dtype]]` to `fit`, `fit_transform`,
  `fit_transform_table` or `fit_transform_output` to route per-sample weights.
  Configure a compatible component or a step in a
  transformer pipeline with `set_fit_request(sample_weight="scale_weight")`
  and call `ct.fit(X, metadata={"scale_weight": weights})`. The dictionary
  opts into routing for that call. Its keys come from the current
  configuration, including an estimator remainder and estimators with empty
  selections. An empty selection skips fitting the estimator. A request set
  to `True` uses the key `"sample_weight"`. Unexpected keys and unset
  requests raise before any component trains. Each selected component
  receives its requested weights in the original row order. These methods
  accept arrays and tables on `ColumnTransformer` and tables on
  `TableColumnTransformer`.
  When either transformer is a prefix of a supervised or transformer-only
  [Pipeline](../../pipeline/sequential.md#fit-sample-weight-requests), pass the
  aliases to the pipeline's training call. The pipeline validates the combined
  requests from the column branches and the other pipeline steps.
  With either transformer as the final step of an optional-target pipeline,
  pass the same weight aliases to `fit_transform_table` or
  `fit_transform_output`. These methods label or wrap the output of the
  weighted training pass. Pass a separate `copy_metadata` dictionary to
  apply Boolean training requests in that same pass.
- Pass `copy_metadata=Dict[String, Bool]` to `fit`, `fit_transform`,
  `fit_transform_table`, or `fit_transform_output` for training copy requests.
  The `copy_metadata` keyword gives Boolean requests their own type and keeps
  `metadata={}` valid for weights. For example,
  `ct.fit_transform(X, copy_metadata={"branch_copy": False})` routes a request
  to a fit-only component's training transform or through a nested transformer
  pipeline. A component with its own `fit_transform` uses that method's
  training requests. A transform-only request on a direct StandardScaler
  applies during inference. Training validates the current configuration
  before fitting, including an estimator remainder and estimators with empty
  selections. Both Boolean values preserve borrowed inputs. Arrays and
  named tables support the same training calls, including through
  `as_table_transformer()` for named tables. When the column transformer is a
  pipeline prefix, pass the same aliases to the parent in its Boolean
  `metadata` dictionary. For example,
  `pipe.fit(X, metadata={"branch_copy": False})` routes the request to the
  branch that produces training features. The parent can also route aliases
  to other steps in the same call.
- For a direct training call, supply both typed dictionaries to route copy
  flags and sample weights together. For example,
  `ct.fit_transform(X, copy_metadata={"branch_copy": False}, metadata={"branch_weight": weights})`.
  Both requests may reach the same branch, including different steps of a
  nested transformer pipeline. The column transformer validates both
  dictionaries before fitting and replaces its fitted state only on success.
- For named-table training, pass `groups_metadata={"groups": SplitLabels(groups)}`
  to `fit`, `fit_transform`, `fit_transform_table`, or
  `fit_transform_output` on either column transformer. The separate typed
  dictionary carries row groups to direct components that implement
  `FitTransformGroupsRequestProvider`, such as `TargetEncoder(cv=GroupKFold(3))`.
  Supply the groups in input row order and pass the training target as usual.
  Each component receives only its requested group key. The column transformer
  checks the configured branches and remainder, including empty selections,
  and rejects unset or unexpected keys before training. A grouped encoder's
  training output is cross-fitted. Its later inference uses the encodings
  learned from the full training data.
  Supply `metadata` and `copy_metadata` alongside `groups_metadata` to route
  all three types in one call. For example, the numeric branch can receive
  `metadata={"scale_weight": weights}` and `copy_metadata={"branch_copy": False}`
  while a categorical branch receives `groups_metadata={"groups": SplitLabels(groups)}`.
  Each dictionary is validated before fitting. The groups training capability
  only accepts groups, so a branch receiving groups and another training
  metadata value raises before fitting.
- When the column transformer is the prefix of a supervised pipeline, pass
  its table adapter to the pipeline and pass groups to the outer fit.

  ```mojo
  var model = make_pipeline(columns^.as_table_transformer(), Ridge())
  _ = model.fit(X, y, groups_metadata={"groups": SplitLabels(groups)})
  ```

  The pipeline validates keys across its training consumers before fitting.
  With a direct table adapter as the prefix, supervised `fit` also accepts
  `metadata={"scale_weight": weights}` and
  `copy_metadata={"branch_copy": False}` in the same call. Sample weights
  and copy flags are routed by request to the numeric branch, while groups
  reach the categorical encoder. This overload supports copy requests in
  the table adapter's training branches.
  The final estimator trains on the cross-fitted columns. At prediction
  time, the column transformer uses the encodings learned from all training
  rows. See the [mixed-table pipeline comparison](../../../tests/compose/columns/column_group_pipeline_parity.py).
  If the final estimator uses a different target representation, pass
  `as_table_transformer(encode_target=encode)`. The native function borrows the
  final estimator's target and returns an `NDArray` in the column transformer's
  dtype, with the same samples in input row order. Column branches receive the
  converted values during training. The final estimator receives the original
  target. The table adapter retains the function when cloned or when its column
  parameters change. See the [grouped LDA example](../../discriminant_analysis/api.md#grouped-mixed-table-training).
- In a transformer-only pipeline, pass the same `groups_metadata` dictionary
  to the outer `fit`, `fit_transform`, `fit_transform_table`, or
  `fit_transform_output` when the table adapter is a prefix or a final step.
  Earlier steps must produce a `ColumnTable` whose rows still align with the
  groups and target. A later step such as `StandardScaler` trains on the
  adapter's dense cross-fitted values. Its labeled result uses positional
  names such as `x0` for that dense input. The pipeline's
  `get_feature_names_out()` still forwards the original column names
  through the steps. When the table adapter is final, labeled results use
  the column transformer's feature names. The configurable method returns a
  dense array by default and a native table after
  `set_output(transform="table")`. Subsequent inference uses the encodings
  learned from all training rows. The fluent `fit` returns the pipeline,
  running the prefix training transforms before fitting the final step.
  [Mixed-table projection comparison](../../../tests/compose/columns/column_group_projection_pipeline_parity.py)

  When the adapter is the direct prefix and only the prefix supports group
  routing, `fit` also accepts `metadata` for weights and `copy_metadata`
  for training copy flags. The numeric branch and a weighted final fit can
  request distinct weight aliases.
  [Joint transformer fit comparison](../../../tests/compose/columns/column_group_transformer_fit_parity.py)
- Pass `metadata=Dict[String, Bool]` to `transform`, `transform_table`, or
  `transform_output` to route copy requests to component estimators and
  nested transformer pipelines. For example,
  configure a StandardScaler with `set_transform_request(copy="scale_copy")`
  before fit and call `ct.transform(X, metadata={"scale_copy": False})`.
  The explicit dictionary opts into routing for that call. Use `"copy"` for a
  request set to `True`. Unknown keys and unset requests raise before any
  transformer runs. Requests come from the fitted snapshot, including retained
  estimators for empty explicit selections, so configuration updates take
  effect at the next fit. An estimator remainder participates in request
  validation even when it has no columns. An unused remainder is skipped and
  contributes no output. The input is read-only. Use `transform_table`
  for an owned labeled result and `transform_output` to follow the current
  `set_output` setting. All three methods accept native arrays and tables on
  `ColumnTransformer` and tables on `TableColumnTransformer`.
  Pass the aliases to the enclosing pipeline when either type is a pipeline
  step. With a column transformer as the final step, the pipeline can route
  the aliases through `transform_table` and `transform_output`, including
  their `_inplace` variants. For training output, pass the Boolean dictionary
  as `metadata` to `fit_transform_table` or `fit_transform_output`. The pipeline
  validates the keys across its steps before fitting or transforming and
  labels the output from the same training pass. Column selections remain
  independent of the caller's input even when the pipeline receives a mutable
  input or runs branches in parallel.
- Output feature names need components conforming to the compose
  `FeatureNamesOut` trait or `moxie._feature_metadata.FeatureNamesOut`
  (sklearn checks `hasattr`); others raise sklearn's AttributeError text.
  Preprocessing scalers, dense imputers, `SelectPercentile`,
  `MiniBatchKMeans`, `BisectingKMeans`, `Birch` and `FeatureAgglomeration`
  conform. For example, a `FeatureAgglomeration` entry named `pool` generates
  `pool__featureagglomeration0` for its first pooled output under the default naming.
- A `FeatureUnion` with copyable branches can run inside a numeric entry.
  For example, impute numeric columns before running
  `make_union(StandardScaler(), PCA(1))`, alongside a dense `OneHotEncoder`
  on categorical columns. Labeled output preserves both entry and branch
  prefixes, such as `num__standardscaler__age` and `num__pca__pca0`.
- `make_pipeline(SimpleImputer(), StandardScaler())` returns a
  `TransformerPipeline` that can be used as one entry. Its stages must agree
  on the target type and on the intermediate array type.
- Call `fit_transform_table(X, y)` or `transform_table(X)` for native labeled
  output. Both accept an array or a `ColumnTable` and return an owned numeric
  `ColumnTable` with the same float dtype and the names from
  `get_feature_names_out()`. Labeled output requires unique names and one
  output row per input row. Failed labeled fits preserve the previous fitted
  state. Native tables carry column names and row order.
- For runtime selection, use `set_output(transform="table")` or
  `set_output(transform="default")` and call `fit_transform_output` or
  `transform_output`. Both return `Variant[NDArray[dtype], ColumnTable[dtype]]`.
  The initial setting is `"default"`, and `None` keeps the current setting.
  An unfitted clone keeps the output setting. The setting applies to the
  assembled result. Components continue to return dense blocks. The typed
  `fit_transform` and `transform` methods always return dense arrays.
- Use `as_table_transformer()` to move a ColumnTransformer into a
  `TableColumnTransformer` when a generic pipeline expects a native table
  input. Both types implement the shared `LabeledTransformer` trait for their
  associated input type and `ConfigurableTransformOutput` for runtime container
  selection. See [predictive pipelines on mixed tables](../named-columns.md#predictive-pipelines-on-mixed-tables).
- Errors are Mojo `Error`s whose text starts with the sklearn exception type
  and message (`InvalidParameterError: The 'remainder' parameter ...`).

## Evidence

The [mixed compiler probe](compiler-cost.md) compares the cost of reusing a
two-entry ColumnTransformer type with adding a four-entry type for the same
numeric and categorical components.

The [mixed Int64 and Float64 contract](../../../tests/compose/columns/mixed_integer_columns.mojo)
selects native table output at runtime from a numeric median imputer and
scaler alongside a dense one-hot encoder. It routes a sample-weight alias
through explicit labeled and runtime-selected training outputs and a copy
alias during inference on reordered input. The
contract exercises serial and parallel execution and verifies that invalid
weights leave the previous fit usable. Pinned parity
uses pandas output on the scikit-learn side. It checks exact names, spans and
one-hot values and uses a `1e-12` absolute and relative tolerance for scaling.
The [positional routing contract](../../../tests/compose/columns/column_positional_routing.mojo)
builds separately. The training-copy and supervised-metadata contracts each
build one executable per dtype so the compiler handles fewer composition
specializations per build. The
[pinned comparison](../../../tests/compose/columns/mixed_parity.py) checks
the mixed table and each routing dtype against scikit-learn.

`pixi run test` runs `tests/compose/columns/contracts.mojo` (13 groups: composition, remainder
modes, weights, every key form, scalar/empty/slice selections, drop and empty
output, y routing and fit_transform dispatch, validation errors, feature
names, make_column_transformer naming, params/clone/refit, verbose format,
Float32, parallel execution and worker failure) plus named-table contracts and
the example. `pixi run parity` compares 26 scenarios in both
dtypes against the pinned `_column_transformer.py` (outputs, transform,
feature names, `output_indices_`, `transformers_` and error messages); see
`tests/compose/columns/parity.py` for the doubles and tolerances. Regenerate the arity
overloads with `python tools/gen_compose_arity.py`.

The [mixed FeatureUnion contract](../../../tests/compose/columns/mixed_feature_union.mojo)
checks labeled fit and inference, fitted copies, clone/refit, and recovery
after a failed fit. The [pinned comparison](../../../tests/compose/columns/mixed_parity.py)
checks output names, spans, and one-hot values exactly and allows `1e-12`
absolute and relative error for numeric reductions and PCA.

The [mixed Fourier contract](../../../tests/compose/columns/mixed_fourier.mojo)
uses a median imputer followed by a union of `RBFSampler` and
`SkewedChi2Sampler` alongside a dense one-hot branch. The pinned comparison
checks both levels of feature-name prefixes and output spans exactly.

The [mixed additive chi-squared contract](../../../tests/compose/columns/mixed_additive_chi2.mojo)
puts `AdditiveChi2Sampler` after median imputation and uses the `"category"`
selector for a dense one-hot branch. The numeric output retains input-derived
names such as `num__additivechi2sampler_age_cos1`. Pinned parity checks labeled
fit and transform, including reordered inputs and unseen categories, with
exact names and output spans and a `1e-12` absolute and relative tolerance
for the numeric feature map.

The [mixed kernel map contract](../../../tests/compose/columns/mixed_kernel_maps.mojo)
combines median imputation, a union of `Nystroem` and
`PolynomialCountSketch`, and a dense one-hot branch selected by column
kind. The pinned comparison checks labeled Float64 fit and inference with
reordered inputs and missing and unseen categories. Feature names,
`output_indices_`, and one-hot values match exactly. The numeric maps use
`1e-12` absolute and relative tolerance for the well-conditioned fixture.

The [mixed BernoulliRBM contract](../../../tests/compose/columns/mixed_rbm.mojo)
combines median imputation and a seeded `BernoulliRBM` with dense one-hot
encoding. It checks labeled Float64 output and feature names such as
`num__bernoullirbm0` through reordered inference columns. The pinned
comparison checks feature names, output spans and one-hot values exactly
and allows `1e-12` absolute and relative error for hidden probabilities.

The [mixed TruncatedSVD contract](../../../tests/compose/columns/mixed_truncated_svd.mojo)
combines median imputation and seeded `TruncatedSVD` with dense one-hot
encoding. The pinned comparison checks labeled Float64 output, exact feature
names such as `num__truncatedsvd0`, exact spans and one-hot values, and
`1e-12` absolute and relative tolerance for the projected component.

The [mixed IncrementalPCA contract](../../../tests/compose/columns/mixed_incremental_pca.mojo)
selects Int64 and Float64 numeric columns for median imputation and a whitened
`IncrementalPCA` fitted in two batches. A dense `OneHotEncoder` processes
the categorical column. The pinned comparison checks reordered inference,
labeled Float64 output, exact feature names and output spans, exact one-hot
values, and `1e-12` absolute and relative tolerance for the whitened projection.

The [mixed KernelPCA contract](../../../tests/compose/columns/mixed_kernel_pca.mojo)
combines median imputation of Int64 and Float64 columns with a two-component
RBF embedding and dense one-hot encoding of a categorical column. The pinned
comparison checks labeled Float64 output on reordered inference columns,
exact feature names, spans and one-hot values, and a `1e-12` absolute and
relative tolerance for the embedding on this fixture.

The [mixed FastICA contract](../../../tests/compose/columns/mixed_fastica.mojo)
feeds median-imputed Int64 and Float64 columns into a seeded, two-component
`FastICA` and sends the categorical column to a dense `OneHotEncoder`.
The pinned comparison checks labeled Float64 output, reordered inference
columns, exact feature names, spans and one-hot values, and a `1e-12`
absolute and relative tolerance for the sources on this fixture.

The [mixed FactorAnalysis contract](../../../tests/compose/columns/mixed_factor_analysis.mojo)
feeds median-imputed Int64 and Float64 columns into a seeded, one-factor
`FactorAnalysis` alongside a dense `OneHotEncoder` for the category column.
The pinned comparison checks labeled Float64 output on reordered inference
columns, exact feature names, output spans and one-hot values, and a
`1e-12` absolute and relative tolerance for latent values on this fixture.

The [mixed MiniBatchNMF contract](../../../tests/compose/columns/mixed_minibatch_nmf.mojo)
feeds median-imputed Int64 and Float64 columns into a seeded, two-component
`MiniBatchNMF` and encodes categories with dense `OneHotEncoder`. The pinned
comparison checks labeled Float64 output on reordered inference columns,
exact feature names, output spans and one-hot values, and a `1e-9` absolute
and relative tolerance for rounding differences across the mini-batch updates.

The [mixed LatentDirichletAllocation contract](../../../tests/compose/columns/mixed_lda.mojo)
feeds median-imputed Int64 and Float64 counts into a seeded, two-topic online
`LatentDirichletAllocation` and uses dense `OneHotEncoder` for the categorical
column. The pinned comparison checks labeled Float64 output on reordered
inference columns, exact feature names, output spans and one-hot values, and
`1e-7` absolute and relative tolerance for the iterative topic proportions.

The [mixed SparseCoder contract](../../../tests/compose/columns/mixed_sparse_coder.mojo)
feeds median-imputed Int64 and Float64 columns into a three-atom
`SparseCoder` with threshold coding. The categorical branch uses dense
`OneHotEncoder`. The pinned comparison checks labeled Float64 output on
reordered inference columns, with exact feature names, output spans and
values for the binary-exact fixture. The default `split_sign=False` gives one
output column per atom.

Parallel workers borrow immutable input and own disjoint fitted entries and
result slots. They join before state publication; errors are rethrown in
declaration order. Negative `n_jobs` uses logical CPUs, not joblib affinity/quota
or process-backend rules. Custom components must be safe to run concurrently
and must not mutate shared external state. No throughput claim is made.
