# Using native univariate selection

Arrays use `numojo.NDArray` with samples in rows. The runnable example is
`examples/feature_selection/univariate.mojo`; compile against the verified `builds/deps` namespace.
These exports are also available from the family root assembly; no separate
univariate installation or second include path is needed.

```mojo
var selector = SelectKBest(BuiltinScorer("f_regression"),
                          k=SelectionParameter(2))
selector.fit(X, y^)
var selected = selector.transform(X)
var restored = selector.inverse_transform(selected)
```

`BuiltinScorer()` defaults to `f_classif`; its names are `f_classif`, `chi2`,
`f_regression` and `r_regression`. Regression configuration supports `center`
and `force_finite`, both true by default. A custom typed callable implements
`ConfiguredScorer`, which extends the family's `UnivariateScorer` and requires
independent `clone_config()` configuration copying and a default constructor.
It declares input `dtype` and result `score_dtype` independently, receives an
optional target and may omit p-values. Existing custom scorers must add an
explicit `score_dtype` declaration (`dtype` for same-dtype results). Missing
p-values raise when requesting a p-value policy's support.

Native adaptations:

- Fit mutates in place. The optional target owns its array: move it with `y^`,
  pass an explicit owned `.copy()`, or construct and reuse an `Optional` target.
- `SelectKBest.k` and generic `param` use `SelectionParameter`, a tagged integer,
  Float64 or String value. `SelectionParameter("all")` is valid for K-best.
  Oversized native integer counts, including `Int.MAX`, retain all features
  and record the original count in the fit warning.
- Learned attributes are owned accessors: `scores_()`, `pvalues_()`,
  `n_features_in_()` and `feature_names_in_()`. They reject unfitted access and
  prevent callers from mutating the estimator through returned buffers.
- `fit_named(X, y, names)` records explicit String feature names. All six
  univariate selectors implement the shared `FeatureNamesOut` trait, so
  `ColumnTransformer` can report the names of the selected columns.
  `get_feature_names_out()` and the optional overload with `None` use learned
  names or generate `x0`, `x1`, and so on. A list wrapped in `Optional` must
  match the fitted width, including when it is empty. The direct
  `List[String]` overload retains the native convention that an empty list
  requests learned or default names. `copy()` preserves independent fitted
  state, including scores and learned names.
- `get_params()` returns typed `SelectorParams`; `set_params(params)` validates
  and updates configuration. Named policy parameter updates are also available.
  `clone(selector)` is unfitted. Policy changes update support from stored scores
  without recomputing the scoring function; changing the scorer needs refitting.
- `f_oneway(groups)` accepts a List of rank-1 or rank-2 arrays and returns
  `ScoreResult` with Float64 rank-1 scores and p-values. Other two-output scorers
  also return `ScoreResult`; `r_regression` returns only an array.
- Classification targets accept Float32, Float64, exact Int64 arrays, and native
  `moxie.utils.multiclass.StringTarget`, independently of feature dtype.

Library execution is pure Mojo. NuMojo owns storage; approved shared reductions
and rank-2 products compute statistics. Scalar probability tails use standard
math functions and continued fractions. Selection delegates all mapping to the
family `SelectionState`; no replacement mask storage or transform kernel exists.

The standalone scores and all six selectors accept Float32 and Float64. Select
Float32 input with `BuiltinScorer[DType.float32]()` (default ANOVA), or specify
a scorer name such as `BuiltinScorer[DType.float32]("f_regression")`.
Built-in scores and p-values remain Float64; transformed and inverse-transformed
arrays preserve the input dtype. Default constructors continue to use Float64.
See [scope](scope.md) for other unfinished validation and sparse deferrals.

### Strided scoring inputs

The built-in scorers accept dense row/column strides and nonzero offsets.
`chi2`, `r_regression`, and `f_regression` gather non-C-contiguous inputs through
`SelectionState` before Float64 conversion. This allocates a temporary with the
logical input shape; it does not copy unused backing storage. C-contiguous inputs
use direct conversion. Inputs remain unmodified, and selector transforms retain
the input dtype. Tests cover positive/negative steps, column-major layouts,
offset views and strided vector/column targets in Float32 and Float64.

### Independent target precision

Standalone `chi2`, `f_classif`, `r_regression` and `f_regression` infer feature
and target dtypes separately. For selectors, specify the target dtype as the
second scorer parameter, for example:

```mojo
var selector = SelectKBest(BuiltinScorer[DType.float32, DType.float64]("chi2"),
                          k=SelectionParameter(2))
selector.fit(X32, y64.copy())
var selected = selector.transform(X32)  # Float32
```

The second parameter defaults to the feature dtype, preserving existing calls.
Class labels are compared at their original precision; regression arithmetic
and all returned statistics remain Float64. Both dtype combinations support
strided vector/column targets; chi-square also accepts binary indicator matrices.

### Native classification labels

`f_classif` and `chi2` accept `NDArray[DType.int64]` and `StringTarget` directly.
Int64 identities, including adjacent values above `2**53`, stay exact. String
comparison uses the shared label engine's UTF-8 lexicographic ordering. Vectors
and single-column targets are accepted; numeric chi-square indicators retain
their existing support. String multioutput targets are rejected.

All six selectors use the same scorer adapter:

```mojo
from moxie.utils.multiclass import StringTarget
from moxie.feature_selection import BuiltinScorer, SelectKBest, SelectionParameter

# X is a Float32 matrix with four rows.
var y = StringTarget(["spam", "ham", "spam", "ham"])
var selector = SelectKBest(
    BuiltinScorer[DType.float32, target_type=StringTarget]("chi2"),
    k=SelectionParameter(1),
)
selector.fit(X, y.copy())
```

For Int64 arrays use `BuiltinScorer[DType.float32, DType.int64]("f_classif")`.
The optional `target_type` parameter defaults to `NDArray[target_dt]`. Both
`BuiltinScorer` and [`MutualInfoScorer`](../mutual-info.md) accept
`StringTarget`, `List[String]`, `List[Int]`, and `List[Scalar[target_dt]]`.
Use the second parameter to match the element dtype of a Float32, Float64, or
Int64 scalar list. The scorers materialize numeric lists as rank-one arrays
and convert native Int to exact Int64. They wrap string lists in a
`StringTarget`. The pipeline passes the original typed list to its final
estimator.

```mojo
from moxie.feature_selection import BuiltinScorer, SelectKBest
from moxie.model_selection import DenseSupervisedAdapter, cross_val_score
from moxie.pipeline import Pipeline, make_pipeline
from moxie.svm import SVC

comptime Labels = List[Float64]
comptime Scorer = BuiltinScorer[target_type=Labels]
comptime Model = Pipeline[SelectKBest[Scorer], SVC[]]
comptime Adapter = DenseSupervisedAdapter[Model, Labels]

# X is a Float64 feature matrix and y is a List[Float64].
var pipe = make_pipeline(SelectKBest(Scorer(), k=1), SVC())
var scores = cross_val_score[Adapter](pipe, X, y, Adapter())
```

String regression scorers raise a clear error. As in sklearn, ANOVA groups finite
fractional numeric labels, while chi-square requires discrete labels.
Column-vector warnings are not emitted.

`pixi run parity` includes `tests/feature_selection/parity_labels.py`: pinned sklearn scorer and
selection-policy bodies check binary/multiclass labels, ordering, column and
strided targets, scores, p-values, masks, clone fitting and Float32/Float64
features. Masks compare exactly; numerical tolerances are 5e-5 relative and
2e-12 absolute to accommodate the documented Float32 accumulation differences.

Exact-mask parity fixtures use separated cutoffs. Equal or nearly equal scores
can select different features after floating-point reduction rounding; sklearn
also leaves selection among tied scores unspecified. This applies to native
labels and numeric labels alike, and is not a promise of bitwise statistics.

With live dependencies assembled and the locked toolchain active, run
`python tests/feature_selection/univariate/parity_names.py` to compare generated,
supplied, and fitted names exactly against the pinned scikit-learn selector
mixin in both feature dtypes. The native `univariate/test_selectors.mojo` test
also checks name propagation through `ColumnTransformer`.

## Configurable output

All six selectors support `set_output(transform="table")`.
`transform_output` and `fit_transform_output` return a variant containing the
owned `ColumnTable` or, in `"default"` mode, an `NDArray`. Use
`transform_table` and `fit_transform_table` for a statically typed table
result. The ordinary array methods always return arrays.

```mojo
from moxie.compose import ColumnTable
from moxie.feature_selection import SelectKBest, SelectionParameter

var selector = SelectKBest(k=SelectionParameter(2))
var selected = selector.set_output(transform="table").fit_transform_output(X, y.copy())
var names = selected[ColumnTable[DType.float64]].schema().names
```

The output methods accept dense arrays and homogeneous matrix-backed tables.
A table fit records input names, and later table transforms validate those names
in order. An array fit generates names such as `x0`. A zero-column result
retains the input row count. Output mode survives cloning and is available
through a transformer-only Pipeline whose last step is one of these selectors.

The native `"table"` option corresponds to scikit-learn's labeled output.
With live dependencies assembled, run
`python tests/feature_selection/univariate/parity_output.py` in the locked
toolchain with the pinned scikit-learn installation and pandas on `PYTHONPATH`.
It checks containers, names, shapes and exact transformed values for both
feature dtypes, including Pipeline output.

## Fit warnings

All six univariate selectors expose `fit_warnings: List[FitWarning]` using the
[shared lifecycle contract](../../interfaces.md#fit-warnings). Read the records
after a successful fit. `SelectKBest` and `GenericUnivariateSelect(mode="k_best")`
record a `UserWarning` when a numeric count exceeds the fitted width and keep
all features. This warning precedes any scorer warnings from the same fit.

The direct `f_oneway` and `f_classif` functions return ANOVA constant-feature
diagnostics in `ScoreResult.warnings`. The warning uses the calculated mean
squares and lists zero-within-group columns when any between-group mean square
is zero. Native index text uses single spaces and lists all indices without
NumPy's padding, wrapping, or summarization. Custom scorers can supply their
own records via the optional `warnings=` argument to `ScoreResult`.

With the locked toolchain and live dependencies assembled, compile
`tests/feature_selection/test_univariate.mojo` and pass its executable to
`python tests/feature_selection/univariate/parity_warnings.py`. The parity
runner executes the pinned scikit-learn estimators and checks warning category,
text, and order in Float32 and Float64.
