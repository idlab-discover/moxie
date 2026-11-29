# Dense regression metrics

Import `mean_absolute_error`, `median_absolute_error`, `mean_squared_error`,
`root_mean_squared_error`, `max_error`, `r2_score`,
`explained_variance_score`, `d2_absolute_error_score`,
`mean_absolute_percentage_error`, `mean_squared_log_error`,
`root_mean_squared_log_error`, `mean_poisson_deviance`, and
`mean_gamma_deviance` from `moxie.metrics`.

Targets are NuMojo vectors `(n_samples,)` or matrices
`(n_samples, n_outputs)`. A vector and a one-column matrix describe the
same output. The inputs can have different dtypes among Float32, Float64,
and integral types. Target values must be finite. Metrics read strided
views in logical row and column order.

Scalar functions return `Float64` and average outputs uniformly by
default. For custom multioutput aggregation, pass `output_weight` as a
rank-1 Float64 NDArray with one weight per output. `r2_score` and
`explained_variance_score` also accept `multioutput="variance_weighted"`.
They average uniformly if all target variances are zero. A custom
`output_weight` and variance weighting are mutually exclusive. Metrics
with multioutput aggregation have `*_raw` entry points for scikit-learn's
`multioutput="raw_values"`. These return rank-1 Float64 NDArrays in input
column order. `max_error`, `mean_poisson_deviance`, and
`mean_gamma_deviance` require a single output.

Metrics other than `max_error` accept `sample_weight` as a rank-1 Float64
NDArray with one finite weight per sample. All-zero sample weights raise.
An average with zero total weight also raises. Weighted median uses the
averaged inverse CDF and skips zero-weight residuals when choosing the
second value at an exact split. Signed weights can yield a nonmonotone CDF.
The implementation uses the same binary search as the reference, with ties
in residual value kept in input order.

R² and explained variance default to `force_finite=True`. For a
zero-variance output this gives 1 for a zero numerator and 0 otherwise.
With `force_finite=False`, IEEE division can produce NaN or infinity.
R² with one sample emits `UndefinedMetricWarning` on stderr and returns
NaN. Its raw form returns one NaN per output even though scikit-learn
returns a scalar NaN in that case. D² absolute error uses a weighted target
median as its baseline. It applies the same finite-score rule and emits a
D² warning for a single sample, returning NaN in each raw output.

Absolute percentage error uses Float64 epsilon as the minimum absolute
denominator, so zero targets can produce large finite errors. Logarithmic
errors require target and prediction values greater than −1. The root
version takes the square root for each output before aggregating. Poisson
deviance accepts nonnegative targets and positive predictions. Gamma
deviance requires positive targets and predictions.

Calculations widen values to Float64 before subtracting. This can differ
from scikit-learn's Float32 steps and avoids integral subtraction overflow
in median and maximum error. Integers beyond Float64's exact
representation may lose precision on conversion. NumPy's reduction order
can also produce different rounding.

## Model selection

Use `get_scorer[E](name)` or `check_scoring(estimator, name)` to select
`r2`, `explained_variance`, `neg_mean_absolute_error`,
`neg_median_absolute_error`, `neg_mean_squared_error`,
`neg_root_mean_squared_error`, `neg_max_error`,
`d2_absolute_error_score`, `neg_mean_absolute_percentage_error`,
`neg_mean_squared_log_error`, `neg_root_mean_squared_log_error`,
`neg_mean_poisson_deviance`, or `neg_mean_gamma_deviance`. These names call
`predict`, use the metrics' default uniform aggregation, and negate losses.
`neg_max_error` accepts one output and raises if score weights are supplied.
The other names accept fold-local sample weights.

Use `NamedScorer[E, weight_dtype]` as the scorer type on a dense CV or
search adapter. It binds the target to the estimator's prediction type.
Named regression scoring expects Float32, Float64 or Int64 NDArrays.
Weight dtype defaults to Float64. Float32 score weights are widened in logical
order before evaluation. Pass the scoring name explicitly for regression.
The original `ClassificationScorer` type is an alias of `NamedScorer`.

```mojo
comptime Adapter = DenseSupervisedAdapter[Model, Dense, S=NamedScorer[Model]]
var scores = cross_val_score[Adapter](
    model, X, y, Adapter(), scoring="neg_root_mean_squared_error",
    fit_metadata=None, score_metadata=weights.view(),
)
```

A `TypedScorer` can pass fold-local sample weights to a metric and return
its scalar result directly. Use a negative sign for a loss so
model_selection can maximize the score.

```mojo
return -root_mean_squared_error(y, estimator.predict(X), sample_weight=metadata)
```

The [weighted scorer example](../../tests/metrics/regression_scorer.mojo)
uses R² and negative RMSE with separate fit and score metadata.

## Implementation and validation

Numax's `average(xs, weights)` takes matching row-major tensors, performs
an elementwise product, and has no per-axis weighted overload.
`sum_axis` takes row-major TileTensor storage and expects the values to
reduce as input. A direct composition would require materializing
residuals, squared errors or weighted products from the original strided
inputs. The native loops perform these operations as they read the
targets. R² and explained variance use two passes to compute centered
sums without a temporary matrix.

Numax's `median` uses a host copy and has no weighted overload. NuMojo's
`median_1d` constructs a sorted array. The preprocessing
`weighted_percentile_column` helper needs a materialized residual matrix
column and separate ordering, sorted weight and cumulative weight buffers.
The metric sorts one residual list per output in place with Mojo's
standard sort. The weighted list keeps both the weight and cumulative sum.
D² absolute error shares the median reducer to compute its baseline.
Other scalar reductions require constant auxiliary storage. The deviance
reductions use Numax's scalar Float64 `log`. Numax's row-major tensor
`log1p` delegates to Mojo's standard `log1p`, whose Float64 precision is
insufficient for these metrics. The logarithmic errors use a corrected
`log(1 + x)` with Numax's scalar `log` and preserve small inputs when
`1 + x` rounds to one.

Use the locked Mojo 1.0.0 / MAX 26.5.0 toolchain and set `SKLEARN_PYTHON`
to the Python built from the pinned local scikit-learn checkout.

```sh
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mkdir -p builds/metrics
mojo build -I builds/deps tests/metrics/regression.mojo -o builds/metrics/regression
mojo build -I builds/deps tests/metrics/regression_scorer.mojo -o builds/metrics/regression_scorer
"$SKLEARN_PYTHON" tests/metrics/parity.py --regression builds/metrics/regression --regression-scorer builds/metrics/regression_scorer
```

To check the named scorers, build and compare the direct, CV and search runner.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/regression_named_scorers.mojo -o builds/metrics/regression_named_scorers
"$SKLEARN_PYTHON" tests/metrics/regression_named_scorers_parity.py builds/metrics/regression_named_scorers
```

The comparison checks the reference source bytes, metrics, error cases,
warning text, raw output shapes and weighted cross-validation scores.
The Float64 comparisons use absolute and relative tolerances of
`1e-14` on bounded values, with `2e-6` for the Float32 and mixed-dtype
cases to account for widening.
