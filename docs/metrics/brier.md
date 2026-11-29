# Dense Brier scores

`moxie.metrics.brier_score_loss(y_true, y_proba, *, sample_weight=None,
pos_label=None, labels=None, scale_by_half=None)` returns the mean squared
error between the predicted probabilities and the target indicators, summed
over classes and averaged over samples. `scale_by_half` accepts `None` for
automatic scaling, `True` to halve the loss, and `False` for the full sum.
Automatic scaling halves the loss for two classes.

`moxie.metrics.d2_brier_score(y_true, y_proba, *, sample_weight=None,
pos_label=None, labels=None)` returns one minus the ratio of that error to
the error of a constant predictor using the weighted target proportions. A
perfect prediction scores 1 when the baseline error is positive. The constant
baseline scores 0. Fewer than two samples return NaN with a warning on stderr.
A zero baseline follows IEEE division and emits a runtime warning.

Both functions accept Float32 or Float64 NuMojo probabilities. Targets can be
Int32, Int64, Float32, or Float64 vectors or column matrices, `List[Int]`,
`List[String]`, or single-column `StringTarget`. A probability vector or
one-column matrix represents the positive-class probability. Numeric targets
infer the greater observed label
with scikit-learn's conventional handling of singleton 0 and −1 targets.
String targets require an explicit `pos_label` for this probability shape.

Wider probability matrices use lexicographically sorted class columns.
Supply a typed `labels` list when some classes are absent from the sample.
Unsorted lists emit a warning, and duplicates raise. Numeric indicator targets
use implicit column labels and require a matching probability matrix. Out-of-range
or nonfinite probabilities raise. Matrix rows outside the sum tolerance emit a
warning and are scored as supplied.

The signatures return Float64 and accept a Float64 sample-weight vector.
They complement binary probabilities in the input dtype and accumulate in
Float64. Use `y_proba` as the probability argument.

## Named scorers

`get_scorer[Estimator]("neg_brier_score")` returns the negated Brier loss.
`get_scorer[Estimator]("d2_brier_score")` returns the skill score. Both work
with `check_scoring` and model-selection calls that accept a scorer name. They
require dense `predict_proba` support and accept fold-local sample weights.
Binary scoring selects the second probability column and infers the positive
label from the scoring targets, as in the pinned registry. When numeric
targets require an explicit positive label, binary labels are strings, or a
multiclass fold omits classes, use a typed `make_scorer` callback that passes
`pos_label` or `labels` to the metric.

## Validation

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mkdir -p builds/metrics/brier
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/brier.mojo -o builds/metrics/brier/brier
"$SKLEARN_PYTHON" tests/metrics/brier_parity.py builds/metrics/brier/brier
```

The test checks pinned scikit-learn outputs and warning categories, native
input errors, scaling, signed weights, and reversed probability and weight
views. It uses an absolute tolerance of `1e-14` for Float64 and `2e-7` for
Float32 to allow the reference's narrower arithmetic. The registry checks
exercise weighted cross-validation and the binary, multiclass, and indicator
scorer paths. [Registry validation](classification.md#validation)
