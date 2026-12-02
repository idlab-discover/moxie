# Preprocessing (`moxie.preprocessing`, mirrors `sklearn.preprocessing`)

All 29 public names of `sklearn.preprocessing` have native Mojo implementations
for dense input. Numeric transformers are parametrized by a compile-time
floating dtype (`StandardScaler[DType.float32]`; the default is Float64) and
accept rank-2 NuMojo `NDArray[Float32]` or `NDArray[Float64]` with samples in
rows, including any strided view (negative strides and offsets). Integer
feature arrays must be converted explicitly. Category encoders take typed
categorical columns or a native `ColumnTable`; label estimators take typed
label containers. Inputs are borrowed and never modified by copying methods;
results are owned, compact arrays. Learned attributes follow sklearn's dtype
choices. Sparse input and output are not supported.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `StandardScaler` | implemented | `fit`/`partial_fit` with vector or scalar Float64 weights; `n_samples_seen_` is a `SampleCount` record; fit callbacks; weight and copy requests. |
| `MinMaxScaler` | implemented | `feature_range` tuple, `clip`, `partial_fit`, inverse. |
| `MaxAbsScaler` | implemented | `clip`, `partial_fit`, inverse. |
| `RobustScaler` | implemented | Quantile range, optional centering/scaling, `unit_variance`. |
| `scale` | implemented | Both axes (axis 0 only for vectors); always returns an owned result. |
| `minmax_scale` | implemented | Vectors and both matrix axes. |
| `maxabs_scale` | implemented | Vectors and both matrix axes. |
| `robust_scale` | implemented | Vectors and both matrix axes. |
| `Normalizer` | implemented | `l1`, `l2`, `max`; stateless. |
| `Binarizer` | implemented | Strict `> threshold`; stateless. |
| `KernelCenterer` | implemented | Square training kernel, rectangular test kernels; `K_fit_rows_`, `K_fit_all_`. |
| `normalize` | implemented | `normalize[return_norm=True](X)` returns `(array, norms)`; runtime `return_norm=True` raises. |
| `binarize` | implemented | Dense threshold; private `binarize_inplace` for in-place use. |
| `add_dummy_feature` | implemented | Returns Float64 for Float32 input, like sklearn's dense `hstack`. |
| `QuantileTransformer` | implemented | Uniform/normal output, subsampling, inverse; `fit_warnings`. `ignore_implicit_zeros` is a no-op on dense input. |
| `PowerTransformer` | implemented | Yeo-Johnson and Box-Cox, optional standardization, inverse; `lambdas_` in input dtype. |
| `quantile_transform` | implemented | Both axes; no warning channel. |
| `power_transform` | implemented | Both methods; no warning channel. |
| `LabelEncoder` | implemented | String or numeric labels (NaN class for floats); `fit_warnings` for one-column input. |
| `LabelBinarizer` | partial | Binary/multiclass/multilabel-indicator; `sparse_output=True` raises. |
| `MultiLabelBinarizer` | partial | Nested typed label lists; NaN labels rejected; `sparse_output=True` raises. |
| `label_binarize` | partial | Labels and classes must share a type; NaN in `classes` rejected; sparse output raises. |
| `OneHotEncoder` | partial | Dense output only (pass `sparse_output=False`); `feature_name_combiner="concat"` only. |
| `OrdinalEncoder` | implemented | Unknown/missing codes, infrequent grouping, inverse. |
| `TargetEncoder` | partial | Binary, multiclass, continuous targets; cross-fitting with integer `cv` or native splitter objects; no multilabel-indicator targets. |
| `PolynomialFeatures` | implemented | Integer or `(min, max)` degree, C/F order; `powers_()` is a method. |
| `SplineTransformer` | partial | Uniform/quantile/explicit knots, all five extrapolation modes, weights; `sparse_output=True` raises. |
| `FunctionTransformer` | implemented | Typed `ArrayFunction` callables instead of Python callables; `accept_sparse` stored only. |
| `KBinsDiscretizer` | partial | `uniform`, `quantile` (all nine methods), `kmeans`; `encode="ordinal"` or `"onehot-dense"` only (default `"onehot"` raises). |

Native-only exports: the traits `Preprocessor`, `InvertiblePreprocessor`,
`OnlinePreprocessor` and `TargetPreprocessor`, and `TargetEncoderSplits` (a
snapshot of explicit train/test index pairs for `TargetEncoder(cv=...)`).

## Usage

```mojo
from numojo import NDArray, Shape, zeros
from moxie.base import clone
from moxie.preprocessing import StandardScaler

def main() raises:
    var X = zeros[DType.float64](Shape(4, 2))
    for k in range(8):
        X.unsafe_set(k, Float64(k * k))
    var scaler = StandardScaler()           # StandardScaler[DType.float64]
    _ = scaler.fit(X)                       # discard the returned borrow
    var Z = scaler.transform(X)             # new owned array
    scaler.transform_inplace(X)             # copy=False semantics, no allocation
    var fresh = clone(scaler)               # unfitted, same configuration
```

Category encoders take one typed categorical column per feature:

```mojo
from moxie._categorical import categorical_column, CategoricalColumn, StringCategories
from moxie.preprocessing import OneHotEncoder, OrdinalEncoder
from moxie.preprocessing._vocabulary import StringNaNKind

var color: List[Optional[String]] = [Optional[String]("red"), None, Optional[String]("blue")]
var X: List[CategoricalColumn[StringCategories]] = [categorical_column(color)]

var onehot = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
var Z = onehot.fit_transform(X)              # NDArray[float64], 3 x 3
var names = onehot.get_feature_names_out()   # x0_blue, x0_red, x0_None

var ordinal = OrdinalEncoder[StringNaNKind, DType.int64](encoded_missing_value=-1.0)
var codes = ordinal.fit_transform(X)         # [[1], [-1], [0]]
```

## Differences from scikit-learn

- `fit`, `fit_named`, `partial_fit` and `set_params` return a mutable borrow of
  the estimator for chaining. `get_params()` returns a typed `<Estimator>Params`
  record; `set_params` accepts the record or keyword updates. Nullable
  parameters take `Optional[Optional[...]]` in keyword updates (outer `None`
  leaves the value, inner `None` resets it). Some resets to `None`
  (FunctionTransformer `func`/`kw_args`, MultiLabelBinarizer `classes`) need the
  record overload. `clone` returns an unfitted estimator. See
  [interfaces](interfaces.md).
- The `copy=` constructor keyword is stored as `copy_input`. Borrowed inputs are
  never mutated, so `copy=False` is provided by explicit
  `transform_inplace(mut X)` / `inverse_transform_inplace(mut X)` methods
  (scalers, Normalizer, Binarizer, KernelCenterer, Quantile/PowerTransformer)
  and `normalize_inplace` / `binarize_inplace` (import from
  `moxie.preprocessing._simple`).
- Dtype arguments that change static types are struct parameters:
  `OneHotEncoder[K, dtype]`, `OrdinalEncoder[K, dtype]` (sklearn `dtype`),
  `KBinsDiscretizer[dtype, out_dtype]` (sklearn `dtype`). `normalize`'s
  `return_norm` is a compile-time parameter.
- Encoder inputs are `List[CategoricalColumn[...]]` or a `ColumnTable`. A kind
  parameter selects the domain: `StringKind` (missing means sklearn's `None`
  category), `StringNaNKind` (missing means NaN), `NumericKind[dtype]` (bool,
  int64, float32, float64). One encoder handles one domain; mixed-type object
  columns have no equivalent. `categories="auto"` is `None`; explicit categories
  are `List[List[Optional[value]]]`.
- Label estimators take a label kind: `StringLabels` (`List[String]`, default) or
  `NumericLabels[dtype]` (import from `moxie.preprocessing._label`). Encoded
  outputs are Int64. Empty transforms return empty Int64 vectors (sklearn:
  Float64).
- Numeric optional parameters must be written as floats where the type is
  `Optional[Float64]` (`min_frequency=3.0`, `smooth=5.0`): integer literals do
  not convert implicitly.
- `random_state` is `Optional[Int]` (integer reseeds every fit, `None` uses
  Moxie's process stream from `moxie.utils._random`, not NumPy's). A
  caller-owned `RandomState` is a fit overload: `qt.fit(X, rng)`,
  `kbins.fit(X, rng)`, `te.fit_transform(X, y, rng)`.
- TargetEncoder `cv` accepts an integer, `None`, native `moxie.model_selection`
  splitters (KFold, StratifiedKFold, group variants, leave-one/leave-p with
  p=1, PredefinedSplit, repeated splitters with `n_repeats=1`, shuffle splitters
  whose validation sets partition the rows) or `TargetEncoderSplits`. Grouped
  splitters take `groups=SplitLabels(...)`. `smooth="auto"` and the deprecated
  `shuffle`/`random_state` defaults are `None`. `get_target_mean()` returns a
  scalar-or-vector variant; `target_mean_` is always a vector.
- FunctionTransformer `func`/`inverse_func` are values of types implementing
  `ArrayFunction` (`Identity`, `Elementwise[f]`, `ArrayFn[f]`, `KwArrayFn[f]`,
  from `moxie.preprocessing._function_transformer`); `kw_args` is a typed
  record. A names callable (`NamesFn[f]`) receives only `input_features`.
  `inverse_transform` must return the input dtype.
- PolynomialFeatures `degree=(min, max)` is a `Tuple[Int, Int]` overload;
  `powers_()` is a method computed on demand. SplineTransformer knot arrays are
  an overload taking `NDArray[float64]`; `bsplines_` is a list of native
  `BSpline` records (`t`, `k`, `evaluate(x, nu)`, `coefficients()`).
- KBinsDiscretizer `bin_edges_` is `List[NDArray[float64]]`; array-like `n_bins`
  uses the `List[Int]` constructor. `inverse_transform` keeps its argument's
  dtype.
- StandardScaler weights are an `NDArray[dtype]` overload or a scalar `Float64`
  overload; a scalar is never expanded. `partial_fit` raises if `with_mean` /
  `with_std` changed incompatibly since the previous batch.
- Warnings are explicit results: `fit_warnings: List[FitWarning]` on
  QuantileTransformer, KBinsDiscretizer, FunctionTransformer, LabelEncoder,
  MultiLabelBinarizer and TargetEncoder; `transform_with_warning(...)` on
  OneHotEncoder, LabelEncoder and MultiLabelBinarizer. Scaler and
  PowerTransformer numerical warnings are not reported.
- Feature names: arrays carry none. `fit_named(X, names)` records
  `feature_names_in_`; ordinary `fit` clears it; table fits record column order.
  `get_feature_names_out` returns `List[String]`.
- Output containers: `set_output(transform="table")` (the counterpart of
  sklearn's `"pandas"`) makes `fit_transform_output` / `transform_output` return
  a `Variant` of the array and a native `ColumnTable`; `fit_transform_table` /
  `transform_table` return a table statically. Plain `transform` always returns
  an array. Label estimators have no `set_output`. See [compose](compose.md).
- Metadata requests are typed: StandardScaler fit/partial-fit weight and
  transform/inverse copy requests, SplineTransformer and KBinsDiscretizer fit
  weight requests, Normalizer/Binarizer/KernelCenterer transform copy requests,
  TargetEncoder group requests. They are consumed by [Pipeline](pipeline.md)
  and ColumnTransformer. The four scalers implement `get_n_features_in()`.
- StandardScaler `set_callbacks` / `set_lifecycle_callbacks` take non-capturing
  native functions called around each `fit` / `partial_fit`.
- Some sklearn defects are deliberately not reproduced (e.g. LabelEncoder string
  truncation, SplineTransformer linear-extrapolation degree drift, zero-column
  polynomial expansions raising); those cases follow the evidently intended
  behavior.

## Known gaps and numerical limits

- No sparse input or output. Defaults that require sparse output raise at fit:
  `OneHotEncoder(sparse_output=True)` and `KBinsDiscretizer(encode="onehot")`.
- OneHotEncoder: no callable `feature_name_combiner`; inverse of
  `infrequent_sklearn` on numeric columns raises (no numeric marker).
- TargetEncoder: no multilabel-indicator targets; splitters that cannot cover
  every row exactly once (leave-p with p > 1, multiple repeats,
  TimeSeriesSplit) raise in `fit_transform`.
- MultiLabelBinarizer rejects NaN labels; `label_binarize` rejects NaN classes.
- String labels have no missing value; object arrays mixing strings with
  `None`/NaN are unsupported.
- KBinsDiscretizer: weighted quantile/k-means on columns with tied values and
  unequal weights can differ from sklearn (sklearn itself is CPU-dependent
  there). The nested KMeans convergence warning is not reported. The k-means
  strategy runs `moxie.cluster.KMeans`, whose centering sums are sequential
  where NumPy sums a single column pairwise, so k-means edges can differ from
  sklearn by a few ulps; bin assignments are unaffected.
- SplineTransformer and PolynomialFeatures use the fitted basis/expansion: refit
  after changing `degree`, knots, `extrapolation` or `include_bias`. `order` and
  `handle_missing` changes apply immediately.
- PowerTransformer lambdas can differ from SciPy by about 1e-7 relative because
  the log-likelihood is flat near the optimum.
- Reduction order differs from NumPy's pairwise/BLAS loops, so Float32 results
  can differ in the last bits (scalers, Normalizer, KernelCenterer).
- Python reflection, pickling, pandas/polars output and general metadata
  forwarding are unavailable. The family has no model serialization schema.

## Internal structure

- `src/moxie/preprocessing/`: public modules (`_scalers`, `_simple`,
  `_quantiles`, `_label`, `_encoders`, `_target_encoder`, `_polynomial`,
  `_function_transformer`, `_discretization`) plus private numerics
  (`_special_math`, `_optimize`, `_percentiles`) and the category engine
  (`_vocabulary`).
- `families/preprocessing/shared/statistics` (`_moments`) and
  `families/preprocessing/shared/transforms` (`_dense_transforms`): dense moment
  and affine/clip/norm kernels used by the scalers.
- Ported NumPy/SciPy/sklearn code keeps its notices in `families/preprocessing/LICENSES/`.

## Notebooks

- [plot_all_scaling.ipynb](../notebooks/preprocessing/plot_all_scaling.ipynb)
- [plot_discretization_strategies.ipynb](../notebooks/preprocessing/plot_discretization_strategies.ipynb)
- [plot_map_data_to_normal.ipynb](../notebooks/preprocessing/plot_map_data_to_normal.ipynb)
