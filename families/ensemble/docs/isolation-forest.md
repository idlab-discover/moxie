# Dense IsolationForest

`moxie.ensemble.IsolationForest` fits random extra trees to uniform targets,
then scores each row by its average isolation depth with the correction for
multi-sample leaves. It accepts nonempty rank-two Float64 NuMojo arrays by
default and Float32 arrays with `IsolationForest[DType.float32]`. Numeric
`ColumnTable` input records `feature_names_in_` and checks column order on
named inference. The shared tree encoder narrows features to Float32, routes
NaNs through the native tree engine, and rejects infinite features.

```mojo
from moxie.ensemble import IsolationForest
from numojo import NDArray

def detect(X: NDArray[DType.float64]) raises -> NDArray[DType.int64]:
    var model = IsolationForest(n_estimators=64, contamination=0.05, random_state=42)
    return model.fit_predict(X)
```

- `score_samples` returns a Float64 vector with lower scores for more anomalous
  rows. `decision_function` subtracts `offset_`, which is −0.5 for
  `contamination="auto"` and the linear training-score percentile otherwise.
  `predict` returns Int64 −1 below zero and +1 at or above zero.
- `max_samples="auto"` caps the sample size at 256. Integer counts above the
  row count clip with a warning. A fractional count truncates relative to the
  row count. `sample_weight` changes the row sampling probabilities. Bootstrap
  duplicates change the tree weights, and the leaf correction uses the unique
  rows in the leaf.
- `fit` and `set_params` return a mutable borrow. `fit` accepts an ignored
  optional Float64 target. The native weighted fit uses keyword
  `sample_weight`. Use `fit_with_random_state` to borrow and advance a shared
  RandomState. Integer seeds restart on each fit and ordinary fit replaces
  learned state. `clone` copies configuration into an unfitted estimator.
- `get_params` returns `IsolationForestParams`. Keyword updates of the variant
  options take the corresponding typed value, for example
  `set_params(max_samples=IsolationMaxSamples(128))`. Index members with
  `model[i]` or iterate `model.estimators_`. Members use Float32 input.
  `estimators_samples_()` replays the latest seed block, as in scikit-learn.
  Warm starts require the fitted feature count and order.
- Fit and score run serially for nonzero `n_jobs`. `verbose > 1` reports each
  member build. Sparse input and Python metadata routing are outside this API.

Run `python families/ensemble/tools/check.py isolation-forest` from the root
with the locked toolchain and pinned ensemble oracle. The fixtures compare
feature and row draws, member seeds and depths, labels, offsets and scores.
The floating-point tolerance of 1e-12 allows for Float64 logarithm, power and
percentile rounding.

The path correction uses Numax scalar `log` and the shared Float64 power
primitive. Numax `stats.quantiles.percentile` requires the MAX
`layout.tile_tensor.DefaultEngine` API, which the locked toolchain lacks.
The native fallback sorts the temporary contiguous score buffer in place
with the Mojo standard library and interpolates the two adjacent values.
