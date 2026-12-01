# Dense pairwise distances and kernels

```mojo
from moxie.metrics import euclidean_distances, pairwise_distances
from numojo import Shape, zeros

def main() raises:
    var X = zeros[DType.float32](Shape(3, 2))
    var Y = zeros[DType.float64](Shape(4, 2))
    print(pairwise_distances(X, Y, metric="minkowski", p=3.5))
    print(euclidean_distances(X, squared=True))
```

Pass nonempty rank-two NuMojo arrays with one sample per row and matching
feature counts. The result has shape `(X.shape[0], Y.shape[0])`. Omit `Y`
for a square self-comparison. Float32, Float64, integer arrays, mixed dtypes,
and strided views are supported. All results own their storage.

| Distance | `metric` in `pairwise_distances` | Options |
| --- | --- | --- |
| Euclidean | `euclidean` (default), `l2`, `sqeuclidean` | `squared=True` for `euclidean` and `l2` |
| Manhattan | `manhattan`, `l1`, `cityblock` | |
| Cosine | `cosine` | Self-comparison sets the diagonal to zero, including zero rows |
| Haversine | `haversine` | Two columns for latitude and longitude in radians |
| Minkowski | `minkowski` | Positive `p` (default 2), including infinity |
| Chebyshev | `chebyshev` | |
| Missing-aware Euclidean | `nan_euclidean` | `squared=True` and `missing_values` (default NaN) |
| Precomputed | `precomputed` | Finite nonnegative `X` with one column per row of `Y`, or square `X` if `Y` is omitted |

`pairwise_distances` is available from both `moxie.metrics` and
`moxie.metrics.pairwise`. Its runtime metric selection always returns
Float64. The named functions `euclidean_distances`, `cosine_distances`,
and `nan_euclidean_distances` preserve Float32 when both operands are
Float32, including self-comparisons. They return Float64 for other inputs.
`manhattan_distances` and `haversine_distances` always return Float64.
The named functions live in `moxie.metrics.pairwise`.
`euclidean_distances` and `nan_euclidean_distances` are also available from
`moxie.metrics`.

Missing-aware distances rescale by the ratio of all features to the
features present in both rows. They return NaN for pairs with no shared
features, including a wholly missing row compared with itself. All other
distance functions require finite data. `nan_euclidean_distances` borrows
its input throughout, and `euclidean_distances` computes directly from
row differences. The named APIs take no copy flag or cached row norms.

The calculation runs serially. Cross-comparisons preserve row order and
self-comparisons compute one triangle. The distance loops use the
neighbor engine's stride-aware row kernels. Cosine uses kernel ridge's
normalized dot product, including scikit-learn's small-norm threshold.
Numax's `linalg.blas.dot` takes rank-one tensors with static sizes.
NuMojo's rank-two matrix multiply would require a Gram-based distance
calculation. The row kernels evaluate feature differences directly
without allocating a feature-sized temporary for each pair. Mixed input
dtypes are promoted to Float64 and materialize the operands that need
conversion.

### Custom distances

Pass a native function or closure as `metric` to `pairwise_distances`.
The callback borrows the original rank-two arrays and receives the row
index in each array. It returns one Float64 distance. Use captures for
extra parameters. Each input must be finite and nonempty. The callback
can define how to compare rows with different feature counts.

```mojo
from moxie.metrics import pairwise_distances
from numojo import Item, NDArray

def first_feature_distance(
    X: NDArray[DType.float64], Y: NDArray[DType.float64], i: Int, j: Int,
) raises -> Float64:
    return abs(X[Item(i, 0)] - Y[Item(j, 0)])

def distances(X: NDArray[DType.float64]) raises -> NDArray[DType.float64]:
    return pairwise_distances(X, metric=first_feature_distance)
```

For a self-comparison (omitted `Y` or the same array passed twice), the
result mirrors the computed upper triangle and uses the callback's own
diagonal values. Distinct arrays evaluate the full rectangular product.
Callback errors propagate. Results are owned Float64 arrays even when
scikit-learn would choose Float32 from the input dtype.

## Matching-row distances

`paired_distances(X, Y, metric="euclidean")` returns an owned rank-one
array with one distance for each pair of corresponding rows. Both inputs
must have the same nonempty rank-two shape and contain finite values.
The dispatcher accepts `euclidean` (`l2`), `manhattan` (`l1`,
`cityblock`), and `cosine`. Call `paired_euclidean_distances`,
`paired_manhattan_distances`, or `paired_cosine_distances` directly
from the same `moxie.metrics.pairwise` module. Named and dispatched
built-ins return Float32 when both inputs are Float32 and Float64 otherwise.

Paired cosine is half the squared Euclidean distance between the
normalized rows. A zero row paired with a unit row gives `0.5`. Two
zero rows give `0`. Norms below ten times machine epsilon use a divisor
of one, matching scikit-learn's normalization.

For a custom metric, supply a Mojo function or closure. The callback
borrows both input matrices in their original dtypes and receives their
shared row index. Capture additional parameters in the closure. Results
from callbacks are Float64.

```mojo
from moxie.metrics.pairwise import paired_distances
from numojo import Item, NDArray

def first_feature(
    X: NDArray[DType.float64], Y: NDArray[DType.float64], row: Int,
) raises -> Float64:
    return abs(X[Item(row, 0)] - Y[Item(row, 0)])

def distances(
    X: NDArray[DType.float64], Y: NDArray[DType.float64],
) raises -> NDArray[DType.float64]:
    return paired_distances(X, Y, metric=first_feature)
```

The paired built-ins work directly on strided rows and allocate only
the result vector. Numax BLAS `dot`, `nrm2`, and `asum` take
statically sized vectors. The neighbor distance engine widens row
reductions to Float64 and expects a common input dtype. The paired loops
preserve the reference's Float32 arithmetic and handle mixed dtypes
without materializing input conversions, row differences, or normalized
matrices.

## Kernel matrices

`pairwise_kernels(X, Y, metric="linear")` returns an owned Float64
matrix of shape `(X.shape[0], Y.shape[0])`. Omit `Y` for a square
self-comparison. Import the dispatcher from `moxie.metrics` or
`moxie.metrics.pairwise`. The named functions live in
`moxie.metrics.pairwise`.

| Metric | Named function | Parameters |
| --- | --- | --- |
| `linear` | `linear_kernel` | |
| `poly`, `polynomial` | `polynomial_kernel` | `degree=3`, `gamma=None`, `coef0=1` |
| `sigmoid` | `sigmoid_kernel` | `gamma=None`, `coef0=1` |
| `rbf` | `rbf_kernel` | `gamma=None` |
| `laplacian` | `laplacian_kernel` | `gamma=None` |
| `cosine` | `cosine_similarity` | |
| `additive_chi2` | `additive_chi2_kernel` | |
| `chi2` | `chi2_kernel` | `gamma=1` |
| `precomputed` | | |

For `gamma=None`, the scale is the reciprocal of the feature count.
Pass finite scalar parameters as keywords. `gamma` must be positive
for Laplacian and exponential chi-squared kernels, and nonnegative
for other kernels that accept it. Both chi-squared kernels require
nonnegative features. The dispatcher accepts `gamma`, `degree`, and
`coef0`. An irrelevant parameter raises `TypeError` unless
`filter_params=True`. Precomputed matrices ignore these parameters
and accept signed values. Their columns must match the number of rows
of `Y`, or the matrix must be square if `Y` is omitted.

The named functions preserve Float32 for two Float32 operands except
`laplacian_kernel`, which always returns Float64. Other input dtypes
and mixed inputs promote to Float64. The dispatcher widens Float32
results to Float64 after evaluation, which provides a fixed return
type for runtime kernel names. The input contract is finite, nonempty
rank-two NuMojo arrays with matching feature counts for named kernels.
Strided inputs are supported and precomputed results are independent
copies. Arithmetic can produce NaN or infinity, for example when a
fractional polynomial degree is applied to a negative base.

A native callable or closure can also serve as `metric`. It borrows
the two rank-two arrays in their original dtypes and receives the row
index for each array. Use captures for extra parameters. A
self-comparison evaluates the upper triangle, mirrors it, then
evaluates each diagonal entry. The API returns dense arrays and has
no `dense_output` or `n_jobs` switches.

The named kernels and string dispatcher use KernelRidge's existing
implementation. It uses approved NuMojo matrix products for larger
dot-product kernels and stride-aware row loops for small products
and other kernels. Numax BLAS `dot` requires statically sized vectors.
Reusing the owner also preserves its Float32 reduction and cosine
normalization behavior.

## Validation

Run from the repository root with the locked Mojo 1.0.0 / MAX 26.5.0
toolchain and a Python environment with the pinned scikit-learn build.

```bash
mkdir -p builds/metrics/pairwise
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/pairwise_distances.mojo -o builds/metrics/pairwise/pairwise_distances
python tests/metrics/pairwise_distances_parity.py builds/metrics/pairwise/pairwise_distances
```

The comparator verifies the oracle at revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. It checks shape, dtype,
rectangular and self-comparisons, reversed strides, mixed dtypes, missing
values, and invalid inputs. Custom distance cases cover captured parameters,
different feature counts, diagonal values, and callback error propagation.
The paired cases additionally cover matching
rows, dtype promotion, callback capture and self-comparisons, and cosine
with zero and near-zero rows. Float32 comparisons allow absolute and
relative error of `2e-6` for intermediate rounding. The Float64 cases use
`1e-13` for reduction and transcendental differences. A separate native
assertion verifies exact squared distance between nearly equal rows at a
large offset, where the reference's dot-product formula can cancel.

Kernel validation uses the same assembled sources and oracle:

```bash
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/pairwise_kernels.mojo -o builds/metrics/pairwise/pairwise_kernels
python tests/metrics/pairwise_kernels_parity.py builds/metrics/pairwise/pairwise_kernels
```

It checks all kernel names and aliases, callable kernels, dtype,
strided inputs, the matrix-product path, precomputed ownership, and
invalid arguments. It uses relative and absolute tolerances of
`2e-6` for Float32 reference results and `1e-13` for Float64 to allow
rounding differences in reductions and transcendental functions.
