# Kernel approximation (`moxie.kernel_approximation`, mirrors `sklearn.kernel_approximation`)

All five sklearn feature maps are implemented for dense input: `RBFSampler`,
`SkewedChi2Sampler`, `AdditiveChi2Sampler`, `PolynomialCountSketch` and
`Nystroem`. Input is a nonempty, finite NuMojo `NDArray[dtype]` of shape
`(n, p)` (valid strided views accepted) with a compile-time `dtype` of
`DType.float32` or `DType.float64` (default). Outputs and fitted arrays own
their storage. All five implement `FeatureNamesOut` and `InputFeatureCount`,
so they work as Pipeline prefixes, FeatureUnion branches and
ColumnTransformer entries, and can be tuned with `GridSearchCV` through
`DenseSupervisedAdapter`.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `RBFSampler` | implemented (dense) | `gamma=1.0` (or `String("scale")`), `n_components=100`, `random_state=None`. Output keeps `dtype`. |
| `SkewedChi2Sampler` | implemented | `skewedness=1.0`, `n_components=100`, `random_state=None`. Transform requires `X > -skewedness`. |
| `AdditiveChi2Sampler` | implemented (dense) | `sample_steps=2`, `sample_interval=None` (defaults 0.8/0.5/0.4 for 1/2/3 steps; explicit for more). Stateless transform. |
| `PolynomialCountSketch` | implemented (dense) | `gamma=1.0`, `degree=2`, `coef0=0.0`, `n_components=100`, `random_state=None`. Float64 output by default. |
| `Nystroem` | implemented (dense) | `kernel="rbf"`, `gamma`, `coef0`, `degree`, `kernel_params`, `n_components=100`, `random_state=None`, `n_jobs=None`. All nine named kernels, `precomputed`, typed callables. |

Learned attributes follow sklearn: `random_weights_` / `random_offset_` (RBF,
Skewed; RBF also stores `_gamma`), `indexHash_` / `bitHash_` (Int64,
Polynomial), `components_`, `component_indices_` (Int64),
`normalization_` (Nystroem), and `n_features_in_` on all. Methods: `fit`,
`transform`, `fit_transform`, `get_feature_names_out`, `get_params`,
`set_params`, `copy`, `get_n_features_in`, and on the randomized maps
`fit_with_rng` / `fit_transform_with_rng`. Native additions:
`KernelFeatureMap` (trait), `NystroemKernelParams`, `NoCallableKernel`.

## Usage

```mojo
from numojo import Shape, zeros
from moxie.kernel_approximation import (
    RBFSampler, SkewedChi2Sampler, AdditiveChi2Sampler, PolynomialCountSketch, Nystroem,
)

var x = zeros[DType.float64](Shape(4, 2))
for i in range(x.size):
    x.unsafe_set(i, Float64(i + 1) / 8)
var rbf = RBFSampler(random_state=42, n_components=8)
var nystroem = Nystroem(random_state=42, n_components=3)
print(rbf.fit_transform(x))
print(AdditiveChi2Sampler().fit_transform(x))
print(PolynomialCountSketch(random_state=42, n_components=8).fit_transform(x))
print(nystroem.fit_transform(x))
```

## Differences from scikit-learn

- `random_state`: integer seeds restart a legacy-NumPy-compatible stream at each
  fit; `None` advances Moxie's process-wide stream (exclusive lease, overlap
  raises), including inside pipelines. `fit_with_rng` /
  `fit_transform_with_rng` use a caller-owned mutable `RandomState`. Draw
  order matches sklearn.
- `PolynomialCountSketch[dtype, output_dtype]`: output defaults to Float64 for
  both input dtypes (as in sklearn). Set `output_dtype=DType.float32` for a
  Float32 successor or union; values are computed in Float64 and rounded on
  store. Negative `coef0` raises at transform (sklearn returns NaNs). A post-fit
  `degree` increase beyond the fitted hash tables raises `ValueError` (sklearn:
  `IndexError`); degree below 1 raises; a decrease uses the existing prefix.
- `Nystroem[dtype, Kernel, output_dtype]`: `kernel_params` is a typed
  `NystroemKernelParams(gamma, coef0, degree)`; explicit constructor values
  win. Callable kernels are `RowKernel` structs from `moxie.kernel_ridge`
  passed to a constructor overload. Sequential Float32 Laplacian requires
  `output_dtype=DType.float64`; every other case requires the default
  `output_dtype=dtype`. The `n_components > n_samples` warning is stored as a
  string in `fit_warnings`. Nonfinite kernel values raise.
- Nystroem `n_jobs`: `None`/`1` is sequential; positive values cap MAX CPU
  workers; negative values use `max(1, logical_cores + 1 + n_jobs)`; zero
  raises except for `precomputed`, which ignores scheduling. No joblib
  contexts. Callables must be thread-safe when parallelized.
- `AdditiveChi2Sampler.transform` works before fit but always revalidates
  parameters; after fit it also checks feature width.
  `get_feature_names_out` requires fit.
- RBF and Skewed transform with the fitted basis but the current width (and
  skewedness), as sklearn does; nonpositive widths raise before arithmetic.
- `get_params` returns a typed `Params` record; named `set_params` treats
  `None` as "omitted", so reset optional fields through the record.
- `get_feature_names_out` returns `List[String]`;
  `get_n_features_in()` raises an `AttributeError`-prefixed error before fit.
- `y` is an ignored typed optional; a kernel map followed by a classifier with a
  different target type fits with `y=None`.

## Known gaps and numerical limits

- No sparse input or output (sklearn accepts CSR for most maps, CSC for
  Polynomial, and keeps sparse Additive output). No implicit densification.
- No `feature_names_in_`, `set_output`, metadata routing, `__sklearn_tags__`,
  Array API dispatch or persistence (no family `ModelSchema`).
- Nystroem normalization uses `moxie._linalg` symmetric eigendecomposition for
  well-conditioned exactly symmetric RBF bases and one-sided Jacobi SVD
  otherwise, with the `1e-12` singular-value floor. Severely ill-conditioned
  Float32 bases can differ entrywise from LAPACK after clipping; rank-deficient
  bases can give different `normalization_` with the same feature Gram.
- Fourier maps: large phases amplify rounding. A Float32 case with coordinates
  near `1e8` differs by about 0.4 per feature; use Float64 for such inputs.
- Polynomial uses `moxie._linalg` FFT (radix-2 or Bluestein); the per-row loop
  is single-threaded. Cost O(n · degree · (p + M log M)).
- Float64 `log`/`cosh` use LLVM intrinsics for libm-level accuracy.

## Notebooks

- [plot_kernel_approximation.ipynb](../notebooks/kernel_approximation/plot_kernel_approximation.ipynb)
- [plot_scalable_poly_kernels.ipynb](../notebooks/kernel_approximation/plot_scalable_poly_kernels.ipynb)
