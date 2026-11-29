# Dense log loss

`moxie.metrics.log_loss(y_true, y_proba, *, normalize=True, sample_weight=None,
labels=None)` returns a Float64 mean cross-entropy. Use `normalize=False` for the
weighted sum. Probabilities use Float32 or Float64 NuMojo storage. A vector or
one-column matrix supplies the positive-class probability, which is complemented
in the input dtype. A wider matrix supplies one column per class.

Targets accept dense Int64, Float32 or Float64 vectors and column matrices,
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

The implementation uses Numax `core.libm.log` for scalar logarithms. Numax
`core.rowwise.sum_axis` operates on a different tensor representation and would
add a separate reduction and dependency on a layout conversion. NuMojo
`NDArray.clip` creates a probability-sized array, and singleton-axis sums have
known failures. The loss scans NuMojo inputs by stride-aware `Item` access and
does not materialize a probability copy or one-hot target matrix.
