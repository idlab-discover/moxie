# Dense regression metrics

Import `mean_absolute_error`, `median_absolute_error`, `mean_squared_error`,
`root_mean_squared_error`, `max_error`, `r2_score`,
`explained_variance_score`, `d2_absolute_error_score`, `mean_pinball_loss`,
`d2_pinball_score`, `d2_tweedie_score`,
`mean_absolute_percentage_error`, `mean_squared_log_error`,
`root_mean_squared_log_error`, `mean_poisson_deviance`,
`mean_gamma_deviance`, and `mean_tweedie_deviance` from `moxie.metrics`.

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
column order. `max_error` and the Tweedie, Poisson and Gamma metrics
require a single output.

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

Pinball loss weights underprediction by `alpha` and overprediction by
`1 - alpha`. Both pinball metrics accept `alpha` between 0 and 1 inclusive
and default to 0.5. At that default, the loss is half of mean absolute error
and the D² score equals `d2_absolute_error_score`. For each output,
`d2_pinball_score` compares the prediction loss to the loss of a constant
prediction at the target's averaged inverse-CDF quantile. It uses the same
finite-score rule and single-sample warning as D² absolute error.

Absolute percentage error uses Float64 epsilon as the minimum absolute
denominator, so zero targets can produce large finite errors. Logarithmic
errors require target and prediction values greater than −1. The root
version takes the square root for each output before aggregating.

`mean_tweedie_deviance` and `d2_tweedie_score` take a finite `power`
at most 0 or at least 1. The default of 0 gives mean squared error and
the corresponding D² score. Negative powers allow signed targets and
require positive predictions. Powers in `[1, 2)` require nonnegative
targets and positive predictions. Powers of 2 or higher require positive
targets and predictions. `mean_poisson_deviance` and `mean_gamma_deviance`
fix the power at 1 and 2, respectively.

D² Tweedie uses the mean target as the constant baseline, with the
same sample weights as the prediction loss. A zero baseline deviance
raises `ZeroDivisionError`. A single sample emits `UndefinedMetricWarning`
on stderr and returns NaN, following scikit-learn. Supply sample weights
as a rank-1 Float64 NDArray. A uniform scalar weight can be expressed by
omitting weights or passing a constant vector.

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
uses R² and negative RMSE with separate fit and score metadata. This
callback binds the 0.9 quantile for a Float64 regressor type `Model`
that predicts `Dense`.

```mojo
from moxie.metrics import make_scorer, mean_pinball_loss
from numojo import NDArray

comptime Dense = NDArray[DType.float64]

def pinball90(y: Dense, prediction: Dense, weights: Optional[Dense]) raises -> Float64:
    return mean_pinball_loss(y, prediction, sample_weight=weights, alpha=0.9)

var scorer = make_scorer[Model](pinball90, greater_is_better=False)
```

Bind Tweedie power the same way. Pass `greater_is_better=False` for
`mean_tweedie_deviance` or use the default for `d2_tweedie_score`.
The weighted CV example in
[regression_scorer.mojo](../../tests/metrics/regression_scorer.mojo)
uses power 1.5 for both functions.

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
D² pinball and absolute error use the same reducer on the targets to
compute their baselines. Numax's `quantile(xs, q, method)` takes a
`TensorLike`, copies its values to the host, and has no sample-weight
parameter. The shared regression reducer reads the existing strided storage
and uses one list per output, including for weighted quantiles.
Other scalar reductions require constant auxiliary storage. The deviance
reductions use Numax's scalar Float64 `log` and the shared
`pow_float64` primitive. Numax's tensor `power` requires a row-major
input and materializes its output. The fused Tweedie passes read
strided targets and weights directly, using constant auxiliary storage
for both the prediction loss and the baseline. Numax's row-major tensor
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
cases to account for widening. The Tweedie cases within `1e-10` of
powers 1 and 2 use `1e-5` because the general deviance formula subtracts
large terms there, as in scikit-learn's continuity test.

## Prediction error display

`PredictionErrorDisplay` plots held-out predictions on the horizontal axis.
The default `kind="residual_vs_predicted"` plots actual minus predicted
values and draws a zero-residual line. Use `kind="actual_vs_predicted"` to
plot actual values and draw the identity line with equal scales on both axes.

```mojo
from moxie.metrics import PredictionErrorDisplay

var display = PredictionErrorDisplay.from_estimator(
    fitted_regressor, X_test, y_test,
    kind="actual_vs_predicted", subsample=500, random_state=42,
)
display.figure_.value().savefig("prediction-error.svg")
```

`from_predictions(y_true=..., y_pred=...)` takes numeric NuMojo vectors or
one-column matrices, including strided views. `from_estimator` uses a fitted
`RegressorMixin` with dense Float32 or Float64 predictions. Both factories
render immediately. They keep every row when the sample count is at or
below the limit. The default limit is 1,000, an integer sets a count, and
a fraction in `(0, 1)` rounds down to a count. Pass `subsample=None` to
keep all rows. Sampling uses the shared legacy `RandomState` with replacement,
matching scikit-learn. Pass an integer seed for repeatable plots or a mutable
`RandomState` to advance an existing stream.

The display owns Float64 vectors of the plotted rows. To keep all rows and
choose when to render, construct `PredictionErrorDisplay(y_true=..., y_pred=...)`
and call `plot(kind=...)`. Plots require equally sized, nonempty vectors and
finite plotted coordinates. Residual subtraction uses Float64. Each call to
`plot` replaces `figure_` with a native SVG snapshot that offers `to_svg()`
and `savefig("path.svg")`. The native figure uses fixed styling and SVG axes
in place of Matplotlib objects and keyword dictionaries.

After [assembling dependencies](#implementation-and-validation), compile the probe with the
locked toolchain and run the comparison with pinned scikit-learn and
Matplotlib installed. The comparison checks displayed points, order,
reference lines and axis labels. The pixel-coordinate tolerance of
`1e-9` allows for Float64 least-squares roundoff and SVG decimal conversion.
The Float32 estimator comparison uses `2e-4` pixels for single-precision
solver and subtraction differences.

```bash
mkdir -p builds/metrics/prediction-error-display
mojo build -O1 --fp-mode=contract=off -I builds/deps \
    tests/metrics/prediction_error_display.mojo -o builds/metrics/prediction-error-display/display
python tests/metrics/prediction_error_display_parity.py \
    builds/metrics/prediction-error-display/display builds/metrics/prediction-error-display/svg
```
