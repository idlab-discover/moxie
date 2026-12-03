"""UNIMPLEMENTED parity test: forward, inverse, weighted and copy-routed projections of transforming pipelines.

Intent: compare Moxie transformer-only pipelines with sklearn `make_pipeline` over `StandardScaler`,
`MinMaxScaler`, `PolynomialFeatures`, `SplineTransformer`, `KBinsDiscretizer`, `Normalizer`, `Binarizer`,
`KernelCenterer`, `FrozenEstimator` and `ColumnTransformer`. Checks transform / fit_transform /
inverse_transform values and dtype preservation, `n_features_in_` lifecycle, feature names, routed fit
`sample_weight` aliases, routed transform / inverse_transform `copy` aliases, and that inputs are not
mutated. Moxie "labeled" / "table" / "selected" / "dense" output variants all compare to the same ndarray.

Scenarios (dtypes Float32 and Float64; X = `[[2,3],[4,9],[6,3]]` unless noted):
- base `make_pipeline(StandardScaler(), MinMaxScaler())`: no `n_features_in_` before fit; width after fitting
  only the prefix step; fit_transform + inverse_transform round trip; inverse of `zeros((2,2))`;
  clone with `minmaxscaler__feature_range=(-1,1)`; original unchanged; refit on `zeros((3,4))` width 4
- selected projection: `StandardScaler -> Pipeline(MinMaxScaler -> PolynomialFeatures())`, query
  `[[0,5],[7,0]]`; names `1, x0, x1, x0^2, x0 x1, x1^2`; routed `copy="scale_copy"` False; fit_transform with
  y passed; refit on the query
- training copy: `FrozenEstimator(StandardScaler fitted, copy="first_copy") -> Pipeline(FrozenEstimator(
  StandardScaler(with_mean=False), copy="inner_copy") -> PolynomialFeatures)` fit_transform with
  `{first_copy: False, inner_copy: True}`, with y, swapped flags, none
- weighted: `Pipeline(Pipeline(StandardScaler "first_weight", passthrough), Pipeline(passthrough,
  StandardScaler "last_weight"))`, weights `[1,2,3]` / `[3,2,1]`: fit+transform and fit_transform with both,
  last only, none; prefix-only `make_pipeline(StandardScaler(sample_weight=True), PolynomialFeatures())`
- joint: scaler `scale_weight` + `FrozenEstimator(StandardScaler(with_mean=False))` `copy="inner_copy"` +
  PolynomialFeatures: both, with y, weights only, copy only; terminal weighted scaler (`last_weight` reversed)
- spline: `SplineTransformer(n_knots=3, degree=1)` weights `[0,1,1]` via `knot_weight` as prefix with
  passthrough (weighted != unweighted), refit, as terminal (`sample_weight=True`), inside
  `ColumnTransformer([("spline", spline, [0])])` (names `spline__x0_sp_{0,1,2}`)
- bins: `KBinsDiscretizer(3, encode="ordinal", strategy="uniform")` weights `[0,1,1]` via `bin_weight`,
  same prefix / refit / ColumnTransformer (`bins__x0`) / terminal cases
- terminal copy: `MinMaxScaler -> Pipeline(StandardScaler "prefix_copy" -> StandardScaler "terminal_copy")`;
  alias subsets and shared `copy=False`; names `x0, x1`
- simple copy (X = `[[0,2],[3,0]]`): `Normalizer "norm_copy" -> Pipeline(Binarizer(threshold=0.5)
  "binary_copy" -> KernelCenterer "kernel_copy")`; names `kernelcenterer0, kernelcenterer1`
- forward aliases: `Pipeline(Pipeline(StandardScaler "first_copy", MinMaxScaler), StandardScaler "last_copy")`
  with both, terminal only, shared `copy=False`
- inverse aliases: `set_inverse_transform_request(copy="outer_copy"/"inner_copy")` on
  `StandardScaler -> Pipeline(MinMaxScaler -> StandardScaler)`; both, inner only, shared

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- feature counts and names: exact
- values: Float32 rtol=atol=2e-6, Float64 rtol=atol=1e-12

Native side: tests/pipeline/test_transforming_pipeline.mojo (sections `float32`, `float64`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/transforming_parity.py`.
"""
