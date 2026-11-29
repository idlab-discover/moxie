# Dense pairwise distances

```mojo
from moxie.metrics import pairwise_distances
from moxie.metrics.pairwise import euclidean_distances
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
values, and invalid inputs. The paired cases additionally cover matching
rows, dtype promotion, callback capture and self-comparisons, and cosine
with zero and near-zero rows. Float32 comparisons allow absolute and
relative error of `2e-6` for intermediate rounding. The Float64 cases use
`1e-13` for reduction and transcendental differences. A separate native
assertion verifies exact squared distance between nearly equal rows at a
large offset, where the reference's dot-product formula can cancel.
