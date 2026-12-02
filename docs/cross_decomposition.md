# Cross decomposition (`moxie.cross_decomposition`, mirrors `sklearn.cross_decomposition`)

`PLSRegression`, `PLSCanonical` (NIPALS and SVD), `CCA` and `PLSSVD` are
implemented for dense input. X is a NuMojo `NDArray[dtype]` of shape
`(n, p)` or a numeric `ColumnTable`; `dtype` is a compile-time
`DType.float32` or `DType.float64` (default). y is `(n,)` or `(n, q)` and may
independently be Float32 or Float64 in direct calls. All computation and
learned arrays are Float64; predictions keep the fitted target rank. The three
PLS names specialize one implementation (`_PLS[flavor, dtype]`) sharing
`PLSEngine` with PLSSVD.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `PLSRegression` | implemented (dense) | `n_components=2`, `scale=True`, `max_iter=500`, `tol=1e-6`, `copy=True`. Mode A, regression deflation. |
| `PLSCanonical` | implemented (dense) | Same plus `algorithm="nipals"` or `"svd"`. Mode A, canonical deflation. |
| `CCA` | implemented (dense) | Same as PLSRegression. Mode B, canonical deflation. |
| `PLSSVD` | implemented (dense) | `n_components=2`, `scale=True`, `copy=True`. No `predict`, `score` or `inverse_transform` (as in sklearn). |

Methods: `fit`, `transform`, `fit_transform`, `get_feature_names_out`,
`get_params`, `set_params`, `set_output`, `copy`, `get_n_features_in`; PLS
variants add `predict`, `score`, `inverse_transform`, `set_score_request`,
`set_transform_request`, `set_predict_request`, `get_metadata_routing`.
Native extras: `fit_inplace`, `fit_transform_inplace`,
`fit_transform_x_inplace`, `transform_table`, `fit_transform_table`,
`transform_output`, `fit_transform_output`, `as_table_transformer()`.

Learned (all): `x_weights_`, `y_weights_`, `n_features_in_`,
`feature_names_in_` (Optional). PLS variants add `x_loadings_`,
`y_loadings_`, `x_rotations_`, `y_rotations_`, `x_scores_`, `y_scores_`
(public on all three, private in sklearn for PLSCanonical/CCA), `coef_`
`(q, p)`, `intercept_` `(q,)`, `n_iter_`, `fit_warnings`.

Native additions: `PLSParams`, `PLSSVDParams`, `PLSMetadataRequest`,
`PLSEngine`, `CrossDecompositionTransformer`, `PLSPredictor`,
`TableProjection`, `PairedTableScores`.

## Usage

```mojo
from moxie.cross_decomposition import PLSRegression, PLSCanonical, CCA, PLSSVD

var pls = PLSRegression(n_components=2)
var y_hat = pls.fit(X, y).predict(X)   # (n,) after a 1-D y fit, else (n, q)
var scores = pls.transform(X, y)       # PairedScores(x_scores, y_scores)
var r2 = pls.score(X, y)
var can = PLSCanonical(2, algorithm="svd")
var cca = CCA(1)
var svd = PLSSVD(n_components=2)
```

## Differences from scikit-learn

- `copy` is a constructor/`set_params` keyword but is stored as `copy_input`
  (`copy()` is the fitted-copy operation). `fit` never mutates its inputs; use
  `fit_inplace(mut X, mut y)` (or `fit_transform_inplace`) to honor
  `copy=False` on writable Float64 blocks. Float32 blocks are converted and
  stay unchanged.
- `transform(X, y, copy=...)` and `predict(X, copy=...)` take mutable inputs;
  `copy=False` normalizes (or centers) them in place. Omit `copy` to borrow.
- Paired `transform` / `inverse_transform` / `fit_transform` return a
  `PairedScores` record instead of a tuple; X-only transform returns a Float64
  matrix. `fit_transform(X, Optional(y))` returns only X scores for
  composition.
- Inference normalizes each block in its input dtype (like NumPy in-place
  ops); outputs are Float64. In paired transforms each block keeps its own row
  count, and singleton target columns broadcast.
- `get_params` returns `PLSParams` / `PLSSVDParams`; PLSRegression and CCA
  reject non-`"nipals"` algorithms.
- Warnings (`ConvergenceWarning` at the iteration cap, `UserWarning` for a
  constant y residual) are `FitWarning` records in `fit_warnings`.
- Typed requests: `set_score_request(sample_weight=...)` and
  `set_transform_request(copy=...)` / `set_predict_request(copy=...)` with
  `get_transform_request()` / `get_predict_request()` snapshots and
  `route(metadata)`. Supervised Pipeline, ColumnTransformer and
  FrozenEstimator forward them.
- `score` takes Float32 or Float64 weight arrays (widened to Float64); generic
  and routed weights are Float64. One sample returns NaN without a warning.
- `set_output` supports `"default"` and native `"table"`; paired table output
  labels X only. Pandas/Polars are not available.
- Named `ColumnTable` input stores `feature_names_in_` and checks order at
  inference; the name-presence mismatch warning is omitted.
- Pipeline factories use sklearn step names (`plsregression`, ...).

## Known gaps and numerical limits

- No sparse input (sklearn has none either), Python array-like coercion,
  pickle, `__sklearn_tags__` / `get_tags`, or score-time warnings.
- The optional-target X-only methods use the estimator's declared target
  dtype; for mixed-dtype X-only training use `fit(X, y).transform(X)`.
- NIPALS follows sklearn: CCA's mode B uses the legacy `pinv2` cutoff
  `max(s) * 1e6 * eps`; rotations use `max(shape) * eps * max(s)`. A NaN
  reaching the SVD after a zero deflation denominator raises `LinAlgError`.
- Signs of degenerate or perturbation-sensitive directions (sign ties,
  degenerate canonical correlations, rank below `k`) can differ from sklearn;
  PLSSVD components beyond the rank of `X.T @ y` are an arbitrary orthonormal
  completion.
- Mutable paired inputs must not overlap in storage.
- SVD comes from `moxie._linalg` (see [linalg](linalg.md)).

## Persistence

`PLSRegressionSchema[dtype]`, `PLSCanonicalSchema[dtype]`, `CCASchema[dtype]`
and `PLSSVDSchema[dtype]` (exported from `moxie.cross_decomposition`), used
with `save_model` / `load_model` (see [serialization](serialization.md)).
Fitted and unfitted state round-trip, including post-fit configuration
changes, fitted names, requests, output mode and fit warnings. Older schema
versions still load.

## Notebooks

- [plot_compare_cross_decomposition.ipynb](../notebooks/cross_decomposition/plot_compare_cross_decomposition.ipynb)
- [plot_multilabel.ipynb](../notebooks/cross_decomposition/plot_multilabel.ipynb)
- [plot_pcr_vs_pls.ipynb](../notebooks/cross_decomposition/plot_pcr_vs_pls.ipynb)
