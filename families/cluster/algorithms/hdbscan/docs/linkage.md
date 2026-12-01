# Dense HDBSCAN hierarchies

## Precomputed distances

The private `dense_brute_hierarchy(distances, min_samples, alpha=1)` builds
the merge tree for the dense precomputed brute path. It borrows a square
Float32 or Float64 NuMojo array with at least two samples, including
strided views. It widens to Float64 for arithmetic, matching sklearn's
estimator input promotion, and returns an owned `MergeTree` with ordered
Int64 children and Float64 merge heights. The caller's matrix stays intact
regardless of representation. Scikit-learn can instead mutate its
precomputed distance matrix when copying is disabled.

The kernel scales distances by `alpha` before selecting each row's
`min_samples`-th value, counting the diagonal. It uses the dense reference's
Prim traversal and edge orientation. Equal-distance merge ordering follows
the cluster family's existing NumPy 2.5.3 AVX2 argsort implementation. NaN
distances raise. Symmetric infinite distances represent missing edges, so a
returned merge height can be infinite.

The kernel uses linear scratch. Core distances use the standard library's
`sort` on a reused host row. Numax `partition` also performs a full sort and
copies through tensor storage, and NuMojo `sort_inplace` uses an unstable
quicksort. The standard library sort bounds the row work by O(n log n) without
packing the matrix or allocating a sorted matrix. The Prim scan takes O(n²)
time and agglomerative union-find assigns the merge IDs.

## Finite feature inputs

The private `dense_feature_hierarchy(X, min_samples, metric, *, alpha=1,
algorithm="auto", leaf_size=40, n_jobs=1, correlation_centered=True,
pairwise_euclidean=True)` takes
the neighbors family's typed `Metric[DType.float64]` and a finite Float32 or
Float64 NuMojo feature matrix.
The kernel borrows contiguous Float64 data when the metric can use it directly,
and otherwise packs rows into a contiguous Float64 buffer. It returns an owned
`MergeTree`.
NaN and infinite feature rows raise at this kernel boundary. The [estimator](api.md) handles filtering and remapping around this call.

- `brute` computes pairwise distances on demand. Both the core distances and
  pair distances use the same alpha scaling. By default the diagonal contributes
  zero to each row's neighborhood. Nan-Euclidean preserves an undefined
  diagonal for entirely missing rows.
  Cosine, nan-Euclidean, Bray–Curtis, Dice, Sokal–Sneath, correlation,
  standardized Euclidean, and the other weighted Boolean metrics use the
  computed self-distance when the effective job count exceeds one. Unweighted
  Dice and Sokal–Sneath reuse the neighbors metric. For Bray–Curtis, Dice,
  Sokal–Sneath, correlation, standardized Euclidean, Mahalanobis, and
  weighted Minkowski, the core pass skips undefined pairs.
  The pass uses the existing row scratch and raises if too few distances
  are defined. Prim uses the larger core distance for an undefined pair
  and follows the precomputed brute path's edge convention.
- `kd_tree` and `ball_tree` query explicit training rows through
  `NearestNeighbors.kneighbors`, so the queries include the sample itself.
  Core distances stay in the original metric and Prim scales the pair
  distances by alpha. Each Prim candidate retains the source that set its
  best reachability. The tree path raises on nonfinite distances.
- `auto` chooses KDTree for eligible metrics, then BallTree, then brute
  using the neighbors family's eligibility rules.

The brute path evaluates shared neighbor metrics in a row sort pass and in
Prim, avoiding an n-by-n pairwise matrix. For cosine, the neighbors
family's `NormalizedCosine` prepares an owned Float64 feature buffer once,
leaving rows with norm below ten Float64 epsilons unscaled, and clamps the
resulting distances to [0, 2]. The same preparation serves medoid selection,
which returns a row from the original features.

Bray–Curtis uses the two distance
formulas from the pinned brute and tree backends. The brute denominator sums
`abs(x + y)` as SciPy does, while the BallTree metric sums
`abs(x) + abs(y)`. Tree queries use batches of up to 16 rows to bound the
returned top-k storage even when `min_samples=n_samples`.

The brute Bray–Curtis calculation applies feature weights to both sums.
Weighted Canberra and squared Euclidean each accumulate one scalar per
pair without materializing weighted rows. Numax does not provide these
weighted pair distances, and elementwise NuMojo operations would allocate
per pair. Weighted Chebyshev reuses the neighbor metric's weighted Minkowski
distance at infinite order. See the SciPy 1.18.1
[pairwise formulas](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/spatial/src/distance_metrics.h).

Brute weighted Minkowski uses those same pairwise formulas for linkage and
medoids. At finite order, it applies each weight to the powered difference
and uses the shared Float64 power for general exponents. This preserves
undefined distances when an overflowing difference or power is multiplied by
zero. The shared neighbor metric skips zero-weight coordinates before taking
the power, which serves the tree backend. Numax has no weighted Minkowski
operation, and composing NuMojo elementwise operations would materialize
feature buffers for each pair. The brute path uses a scalar reduction.
Infinite-order Minkowski uses the neighbor metric to select the maximum
difference among positive-weight features.

Brute Mahalanobis linkage and medoid selection reuse the neighbor metric's
precision validation and inference. Each projected feature is summed in
feature order before contributing to the final dot product, following
[SciPy's kernel](https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/spatial/src/distance_impl.h).
Expanding the quadratic form into one reduction can lose small distances or
overflow even when the projected distance is finite. Numax's tensor dot
reassociates the sum, and its BLAS matrix-vector and array dot operations
require static extents. The two scalar reductions preserve the reference
order at runtime feature counts without allocating temporary vectors per pair.

Brute Euclidean (`"euclidean"` and `"l2"`) and nan-Euclidean with the default
missing marker use the reference's squared norm and dot product formula.
HDBSCAN has already excluded nonfinite rows, so every coordinate participates
in the default nan-Euclidean distance. With a numeric marker, the same
formula uses masked row norms and a dot product over shared coordinates.
The pair calculation subtracts each row's squared features where the other
row has the marker, then clips and rescales in the reference's order. It
accumulates the two corrections and counts shared features while scanning
the rows. A pair with no shared features has an undefined distance, including
the diagonal of an entirely missing row. As with unweighted Dice and
Sokal–Sneath, core selection skips undefined distances and Prim uses the
larger core distance for an undefined pair.

Brute linkage and medoid selection store one Float64 squared norm per row
and evaluate dots on demand with
explicit fused multiply-adds. The norms follow the two-lane reduction used
by the locked NumPy baseline. The shared `row_squared_norms` uses a scalar
accumulator, and NuMojo matrix multiplication rounds multiplication and
addition separately under the cluster compiler flags. BLAS reduction order
can vary with the NumPy build and matrix shape, which can affect near-ties
and distances between large, nearly equal vectors.
The estimator passes `pairwise_euclidean=False`
for a declared Minkowski metric because canonicalizing unweighted
`p=2` to Euclidean still selects the direct-distance SciPy path in sklearn.

Unweighted correlation caches the rounded mean and centered norm of each row.
The mean follows NumPy's contiguous Float64 reduction order. It accumulates
blocks of up to 128 features in eight lanes, combines those lanes in a fixed
tree, and adds the tail in feature order. Larger rows split recursively at a
multiple of eight. Shared `sum_axis2d` accumulates in feature order, and
Numax's `sum_axis` reassociates additions on MAX tensors. Those orders can
change the rounded mean and the resulting distances for large-offset inputs.
The correlation path loads lanes from the prepared NuMojo rows and computes
centered products on demand, holding two scalars per row. If a centered row
has zero norm, core selection skips its undefined distances under the same
rules as for the other brute metrics above.

Weighted correlation prepares a contiguous Float64 weight vector and
normalizes it using the same pairwise sum as NumPy. It computes each weighted
mean in the original coordinates before subtracting it, matching SciPy's
centering formula. Uncentered correlation uses a zero mean. Preparation
caches one mean and one squared norm per sample, and each pair accumulates
the weighted cross product in feature order. Sliced linkage evaluates each
ordered pair by multiplying the second row by the weights before the dot
product. Single-job linkage and medoid selection use the upper-triangle
orientation for both directions. BLAS dot reduction order can vary with
the NumPy build and feature count, which can change the mean at the
rounding boundary.
Numax's `linalg.blas.dot` requires static vector extents and MAX tensors,
and its `linalg.array.blas.dot` requires fixed-size arrays. NuMojo's vector
`dot` returns elementwise products. The scalar loops accept runtime feature
counts and keep scratch proportional to samples plus features.

Callable feature distances use the same bounded-memory brute core-distance
and Prim scans. The callback receives ordered pairs when the effective job
count exceeds one and sorted row indices otherwise.
Kernel ridge's `pairwise_callable` would materialize an n-by-n matrix and
reject positive infinity, which HDBSCAN treats as a missing edge. Reusing the
row and Prim scans keeps distance scratch linear in sample count. The
estimator packs a Float64 feature matrix for the callback, so its layout is
independent of the caller's dtype and strides.

## Focused validation

From the repository root, with locked Mojo 1.0.0 / MAX 26.5.0 active:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -c 'import sys; sys.path.insert(0, "families/cluster/tools"); import check; check.assemble(check.ROOT, check.ROOT / "DEPENDENCIES.json"); check.check_integration(); [check.compile_one(check.ROOT, check.ROOT / f"algorithms/hdbscan/tests/{kind}_driver.mojo", f"hdbscan_{kind}_driver") for kind in ("feature", "hierarchy", "tree")]'
python -B families/cluster/algorithms/hdbscan/tests/feature_parity.py
python -B families/cluster/algorithms/hdbscan/tests/hierarchy_parity.py
python -B families/cluster/algorithms/hdbscan/tests/tree_parity.py
```

The oracle compiles the pinned sklearn reachability and linkage Cython sources
using the locked sklearn installation for the supporting extension ABI. The
local `_hdbscan_brute` orchestration calls those kernels directly. Comparisons
require exact merge children and order and a relative tolerance of 2e-12 for
the heights read from the native driver's decimal output. Tests cover both
dtypes, strided input, ties, coincident samples, infinite distances, and invalid
shape and parameters. The case list and source hashes are recorded in
`families/cluster/builds/hdbscan-hierarchy-parity.json`.

Feature parity runs the original `_hdbscan_brute`, `_hdbscan_prims` and
`pairwise_distances` from the pinned checkout with the locked sklearn
neighbor and metric extensions. The feature driver also passes the hierarchy
through EOM or leaf extraction and compares labels and probabilities with
the pinned Cython tree oracle. Comparisons check exact merge children,
merge order, and labels. Heights and probabilities use 2e-12 relative
tolerance. Cosine additionally allows 2e-15 absolute error in heights and
1e-10 relative error in probabilities because subtracting the similarity
from one amplifies roundoff at small merge heights. See
`families/cluster/builds/hdbscan-feature-parity.json` for fixtures,
source hashes, and versions.
