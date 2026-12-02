# Kernel ridge regression (`moxie.kernel_ridge`, mirrors `sklearn.kernel_ridge`)

`KernelRidge` is implemented for dense NuMojo arrays with every named kernel,
precomputed Gram matrices, typed native callables and Gaussian-process kernel
objects. X, y and prediction inputs independently accept Float32, Float64,
Int32 or Int64 (any strides); y is `(n,)` or `(n, targets)` and target rank is
preserved. `KernelRidge[dtype, Metric]` takes a compile-time `dtype` (Float64
default) that only fixes the trait-associated Input/Target types for generic
code, and a `Metric` type for native callable kernels. Result dtypes follow
sklearn's runtime promotion rules (see below).

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `KernelRidge` | implemented (dense) | `alpha=1.0`, `kernel="linear"`, `gamma=None`, `degree=3.0`, `coef0=1.0`, `kernel_params=None`, plus native `native_kernel=None`. No CSR/CSC input. |

Kernels: `linear`, `poly`/`polynomial`, `rbf`, `laplacian`, `sigmoid`,
`cosine`, `additive_chi2`, `chi2`, `precomputed`. Learned: `dual_coef_`,
`X_fit_`, `n_features_in_` (training sample count in precomputed mode),
optional `feature_names_in_`, `fit_warnings`. Methods: `fit`, `predict`,
`score`, `get_params`, `set_params`, `get_params_record`, `copy`,
`set_fit_request`, `set_score_request`, `get_metadata_routing`.

Native additions: `KernelRidgeParams`, `KernelRidgeRegressor`,
`ScalarOrVector` (Float64 or `List[Float64]`), `FloatingArray`,
`FittedArray`, `RowKernel`, `MatrixKernel`, `GaussianProcessKernel`,
`TypedGaussianProcessKernel`, `KernelParameters`, `KernelParameterValue`,
`WeightRequest`, `KernelRidgeMethodRequest`, `KernelRidgeMetadataRequest`.

## Usage

```mojo
import numojo as nm
from moxie.kernel_ridge import KernelRidge

var X = nm.arange[DType.float32](4).reshape(nm.Shape(4, 1))
var y = nm.arange[DType.float64](4)
var model = KernelRidge(alpha=0.1, kernel="rbf", gamma=0.5)
_ = model.fit(X, y)
var query = nm.arange[DType.int64](4).reshape(nm.Shape(4, 1))
var prediction = model.predict(query)
print(prediction[nm.NDArray[DType.float64]], model.score(X, y))
```

GP kernel as the kernel (Float64 arithmetic):

```mojo
from moxie.gaussian_process.kernels import ExpSineSquared
from moxie.kernel_ridge import GaussianProcessKernel, KernelRidge

var model = KernelRidge[DType.float64, GaussianProcessKernel](
    kernel=GaussianProcessKernel(ExpSineSquared())
)
```

## Differences from scikit-learn

- `dual_coef_` and predictions are `FloatingArray`
  (`Variant[NDArray[float32], NDArray[float64]]`); `X_fit_` is `FittedArray`
  (Float32/Float64/Int32/Int64 arms). Check `.isa[nm.NDArray[DType.float64]]()`
  and subscript the arm. Promotion matches sklearn: named kernels give Float32
  only if both feature arrays are Float32 (laplacian is always Float64);
  Float32 targets stay Float32 unless non-unit weights promote them; unequal
  per-target alpha stores solutions in the kernel dtype.
- `alpha` is `ScalarOrVector`: a scalar, length one, or one finite nonnegative
  value per target. Malformed lengths raise (sklearn can silently misbehave).
- Fit weights are Float64 scalars or lists (no Float32 weight arrays). All-zero
  weight lists are accepted and follow the scalar-zero solution; sklearn
  rejects all-zero arrays.
- `chi2` requires an explicit `gamma` (the pinned estimator forwards `None`).
  Fit validates `gamma`, `degree` and `coef0` even when the kernel ignores
  them; prediction uses only active settings and current configuration.
- Callable kernels are typed Mojo structs: `RowKernel` (per-pair `evaluate`, or
  `evaluate_with_params` to read `kernel_params`) or `MatrixKernel` (whole
  matrix). `kernel_params` is `KernelParameters`, a dict of Float64 / Int /
  Bool / String values. Python functions are not supported. Same-data fit
  evaluates the upper triangle and mirrors it, as sklearn does.
- GP kernels use `GaussianProcessKernel` (built-in leaves or composed
  `Kernel`) or `TypedGaussianProcessKernel[K]` for a custom Float64
  `KernelContract`; `kernel_params` must be empty. `WhiteKernel` contributes
  zero, as in sklearn's pairwise dispatch.
- `get_params` returns a typed `KernelRidge.ParameterMap`; `set_params`
  accepts a map, a `KernelRidgeParams` record or named updates. Explicit
  `gamma=None`, `kernel_params=None` and `native_kernel=None` reset; omitted
  keywords keep values. `native_kernel` takes precedence over `kernel` in a map.
  No nested `kernel__*` keys; tune GP kernels through a typed search adapter.
- Feature names come from an explicit `feature_names=` list on
  fit/predict/score. Order is checked exactly; one-sided names are accepted
  without a warning.
- Metadata requests are family-owned (`KernelRidgeMetadataRequest`, with
  `routing.fit.route(metadata)`), not the shared
  `FitScoreMetadataRequestProvider`.
- Least-squares fallback records sklearn's `UserWarning` in `fit_warnings`.
- Precomputed CV: `moxie.multiclass.pairwise_input(model)` reports precomputed
  mode; adapters select train columns with `select_rows(X, rows, columns=train)`.
  `get_tags` reports 2D input and single/multi-output regression.

## Known gaps and numerical limits

- No sparse (CSR/CSC) X; no sparse targets or output.
- GP kernels always evaluate in Float64, where sklearn's `DotProduct` can stay
  Float32.
- No warning for singleton `score` (returns NaN) or one-sided feature names.
- Integer inputs other than Int32/Int64, Float16, complex and Bool are not
  accepted. Native callables see rows already converted to the common float
  dtype.
- Solver: Cholesky (upper triangle) for a shared alpha, falling back to
  minimum-norm Jacobi SVD (cutoff `eps(dtype) * largest singular value`);
  unequal per-target alpha has no fallback, as in sklearn. Storage
  O(n² + n·d + n·t), factorization O(n³).
- RBF keeps sklearn's staged distance arithmetic and its cancellation for
  large nearby values; Float32 RBF distances accumulate in Float64.
- `score` accumulates R² in Float64 even for Float32 inputs.

## Persistence

`KernelRidgeSchema[dtype, Metric, Adapter]` in
`moxie.kernel_ridge_serialization`, used with `save_model` / `load_model`
(see [serialization](serialization.md)). Schema 3 stores configuration,
`kernel_params`, feature names, both requests, `X_fit_` and `dual_coef_` in
their own dtypes; schemas 1 and 2 still load. Named and precomputed kernels
need no adapter. A native callable needs an application-supplied
`NativeKernelAdapter` (identifier, state version, `encode`, `decode`). No GP
kernel adapter is provided. `fit_warnings` are not stored.

## Notebooks

- [plot_kernel_ridge_regression.ipynb](../notebooks/kernel_ridge/plot_kernel_ridge_regression.ipynb)
- [plot_compare_gpr_krr.ipynb](../notebooks/kernel_ridge/plot_compare_gpr_krr.ipynb)
