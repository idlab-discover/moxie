# Dense log loss

`moxie.metrics.log_loss(y_true, y_proba, *, normalize=True, sample_weight=None,
labels=None)` returns a Float64 mean cross-entropy. Use `normalize=False` for the
weighted sum. Probabilities use Float32 or Float64 NuMojo storage. A vector or
one-column matrix supplies the positive-class probability, which is complemented
in the input dtype. A wider matrix supplies one column per class.

Targets accept dense Int32, Int64, Float32 or Float64 vectors and column matrices,
`List[Int]`, `List[String]`, `StringTarget`, and dense numeric indicator
matrices. Use a typed label list to supply the full class domain when a test
fold omits classes. Probability columns follow sorted class order, and unsorted
lists emit a warning. Explicit lists require unique classes. Indicator targets
supply their own column order. The native signature takes `y_proba` directly.

Optional weights use a Float64 vector. All-zero weights raise an error. A signed
total of zero raises when normalizing. Probabilities must be finite and within
[0, 1]. Rows outside the reference sum tolerance emit a warning to stderr and
are scored as supplied. Clipping uses the probability dtype's machine epsilon.
The logarithms and accumulations use Float64.

`TypedScorer` adapters can negate the loss and pass the full fitted class domain.
See [the weighted GaussianNB composition](../../tests/metrics/log_loss_scorer.mojo).

## D² log loss

`d2_log_loss_score(y_true, y_proba, *, sample_weight=None, labels=None)`
returns one minus the ratio of the observed log loss to the loss of a
constant predictor using the test samples' weighted class proportions.
The score is 0 for the constant baseline and can be negative. It shares
the target and probability conventions above. The null probabilities use
Float64 clipping even when the supplied probabilities are Float32.
Fewer than two samples emit `UndefinedMetricWarning:` on stderr and return
NaN. A zero total weight or zero null loss raises `ZeroDivisionError:`.
The native signature takes `y_proba` as a required argument.

## Named probability scorers

`get_scorer[Estimator]("neg_log_loss")` negates log loss.
`get_scorer[Estimator]("d2_log_loss_score")` returns D² directly. Both names
work with `check_scoring` and accept fold-local `score_metadata`. Use a
classifier with the `ProbabilityPredictor` trait and Float32 or Float64 dense
probabilities. Lookup raises `ValueError:` for estimators without that trait.
Binary scorers select the positive-class column. Multiclass probabilities
follow sorted class order, and dense multilabel indicators use one probability
column per output.

Like the pinned scikit-learn registry, named scorers infer labels from the
scored targets. To supply the entire class domain for test folds that omit
classes, use a thin probability callback and pass `labels` in the metric
function supplied to `make_scorer`.

```mojo
from moxie.linear_model import LogisticRegression
from moxie.metrics import d2_log_loss_score, make_scorer
from numojo import NDArray

comptime Estimator = LogisticRegression[]
comptime Dense = NDArray[DType.float64]

def probabilities(estimator: Estimator, X: Dense) raises -> Dense:
    return estimator.predict_proba(X)

def d2(
    y: NDArray[DType.int64], predicted: Dense, weights: Optional[Dense]
) raises -> Float64:
    var classes: List[Int64] = [0, 1]
    return d2_log_loss_score(y, predicted, labels=classes^, sample_weight=weights)

def main() raises:
    var scorer = make_scorer[Estimator](d2, response_method=probabilities)
```

## Validation

Use the locked Mojo 1.0.0 / MAX 26.5.0 toolchain and live assembly inputs.

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -I builds/deps tests/metrics/log_loss.mojo -o builds/metrics/log_loss
mojo build -I builds/deps tests/metrics/log_loss_scorer.mojo -o builds/metrics/log_loss_scorer
python tests/metrics/parity.py --log-loss builds/metrics/log_loss --log-loss-scorer builds/metrics/log_loss_scorer
```

Use the Python environment containing the pinned scikit-learn build. The oracle
checks probability shapes, weights, clipping, strided inputs, error classes,
warnings and weighted cross-validation including a test fold with one class.

The D² probe uses the same assembled sources. The direct comparison allows
`1e-14` absolute tolerance for Float64 reduction order and `2e-7` relative
tolerance for Float32 logarithm rounding. The scorer composition allows
`1e-9` absolute tolerance for probabilities from independently fitted
logistic regressions.

```bash
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/d2_log_loss.mojo -o builds/metrics/d2_log_loss
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/scorer_factory.mojo -o builds/metrics/scorer_factory
python tests/metrics/d2_log_loss_parity.py builds/metrics/d2_log_loss
python tests/metrics/scorer_factory_parity.py builds/metrics/scorer_factory
```

The implementation uses Numax `core.libm.log` for scalar logarithms. Numax
`core.rowwise.sum_axis` operates on a different tensor representation and would
add a separate reduction and dependency on a layout conversion. NuMojo
`NDArray.clip` creates a probability-sized array, and singleton-axis sums have
known failures. The loss scans NuMojo inputs by stride-aware `Item` access and
does not materialize a probability copy or one-hot target matrix.
D² accumulates one weighted target mass per class in that scan. The null
loss reduces those masses directly, avoiding the reference's tiled matrix.
