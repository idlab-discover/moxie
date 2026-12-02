# Dense t-SNE

```mojo
from moxie.manifold import TSNE

var model = TSNE[DType.float64](perplexity=20, random_state=7)
var embedding = model.fit_transform(X)
print(model.kl_divergence_, model.n_iter_)
```

Pass a finite rank-two NuMojo `NDArray` with samples in rows, including
valid strided views. `TSNE` defaults to Float64 input. Both Float32 and
Float64 inputs produce Float32 coordinates by default, matching sklearn's
built-in initializers. Specify `TSNE[input_dtype, DType.float64]` with a
Float64 `init` array to keep its precision. Supply a named array with
`init=coordinates.copy()` to retain it, or move it with `init=coordinates^`.
Construction, cloning and parameter updates snapshot array configuration.
`fit_transform` returns coordinates independently owned from `embedding_`.

The default `method="barnes_hut"` supports one to three output dimensions.
Its `angle` parameter sets the tree opening threshold. At zero, the tree
walk visits every leaf and the input probabilities still use the fixed-k
neighborhood. `method="exact"` uses all input pairs and supports more than
three output dimensions. `perplexity` must be positive and smaller than
the sample count. `init="pca"` uses the decomposition family's PCA
with automatic solver selection, then
rescales the Float32 scores to a first-component population standard
deviation of `1e-4`. Zero first-component variance raises. `init="random"`
uses the shared MT19937 normal stream and converts each draw to Float32
before scaling it by `1e-4`. An integer seed resets the stream at each fit.
`None` borrows the native global stream for random initialization. The
optional seed is an integer, and NumPy's mutable `RandomState` is a Python
binding type. The Float64 embedding option widens the built-in
initializations after Float32 scaling.

The neighbors engine supplies `euclidean`, `l2`, `sqeuclidean`,
`manhattan`, `cityblock`, `l1`, `cosine`, `chebyshev`, `minkowski`,
`canberra`, `correlation`, `hamming`, `jaccard`, `dice`,
`rogerstanimoto`, `russellrao`, `sokalsneath`, `yule`, `seuclidean`,
`mahalanobis`, `nan_euclidean` and `haversine`. Use `TSNEMetricParams[dtype]`
for Minkowski `p` and `w`, standardized Euclidean `V`, Mahalanobis `VI`,
or `nan_euclidean`'s finite missing-value sentinel. TSNE validates finite
input before metric evaluation. When `metric="precomputed"`, pass
a square nonnegative distance matrix. Both methods square the retained distances
and use both input triangles when building the conditional distributions.
Exact t-SNE skips the diagonal. Barnes–Hut selects one extra candidate per
row and removes the diagonal entry if selected. If the diagonal is outside
the candidate set, it removes the nearest candidate, following sklearn's
self-query rule. The input is borrowed and remains intact. Precomputed
distances require random or explicit array initialization. Configuring
`metric="precomputed"` exposes the shared pairwise-input capability before and
after fit. Unsupported metric names raise `ValueError`.

With `method="exact"` and `metric="seuclidean"`, Float32 inputs infer
sample variances using Float32 means and squared deviations, following
sklearn's pairwise adapter. The distance kernel evaluates squared differences
and divides by those variances in Float64. An explicit `V` in
`TSNEMetricParams[dtype]` bypasses inference. The native variance calculation
reads each feature in logical sample order and uses feature-sized scratch
space. NumPy can use a different reduction order depending on input layout.

With `method="barnes_hut"` and an explicit `V`, standardized Euclidean
distance ranks the sum of squared coordinate differences divided by their
feature variances before taking the square root. For Float32 input Moxie
uses Float64 throughout when sklearn's auto policy selects BallTree. For
the optimized brute-force path it subtracts in Float32, accumulates in
Float64, and rounds both the reduced sum and the rooted distance to
Float32. This precision policy applies to packed and strided rows. Sklearn
can select its pairwise fallback based on layout or runtime configuration.
Barnes–Hut requires an explicit `V` on packed and strided inputs, following
sklearn's tree and optimized brute-force backends. Moxie reports a
`ValueError` naming `V`. Sklearn can infer variances through its pairwise
fallback when the optimized backend is unavailable.

With `method="barnes_hut"` and `metric="mahalanobis"`, pass the inverse
covariance as `TSNEMetricParams[dtype](VI=...)`. Moxie uses Float64
distances when sklearn's auto policy selects BallTree or the single-worker
brute-force fallback. For parallel brute force on Float32 input, Moxie
rounds distances to Float32 before ranking and squaring. Both paths use
the same policy for packed and strided inputs and break cutoff ties by
sample index.

In the BallTree selection case, `V` also accepts a finite, symmetric
positive-definite covariance matrix. Moxie uses the shared Cholesky
solver and rounds the inverse to the metric parameter dtype. Sklearn
uses NumPy's general inverse, which can give different rounding or
accept matrices outside that covariance contract. An explicit `VI`
takes precedence over `V`. The BallTree selection case requires one
of these arguments. The brute-force Mahalanobis self-query can infer
covariance when both are omitted, as in sklearn's pairwise fallback.

Barnes–Hut `metric="haversine"` takes latitude and longitude in radians.
It ranks candidates by the reduced Haversine distance and converts only
the selected distances to central angles. When sklearn's auto policy selects
BallTree, Moxie uses Float64 throughout. For optimized brute force on Float32
inputs, Moxie subtracts coordinates in Float32, evaluates the trigonometric
formula in Float64, and rounds both the reduced distance and the angle to
Float32 before squaring the angle in Float64. Packed and strided inputs use
the same precision policy. Moxie clamps the reduced distance to `[0, 1]` at
the endpoints and breaks cutoff ties by sample index. Sklearn can select a
pairwise fallback based on layout or runtime configuration.

With `metric="cosine"`, both methods normalize each input row once in its
input dtype. Rows with L2 norm below ten machine epsilons keep
their original values, following sklearn's cosine pairwise path. The
normalized rows are packed in a temporary matrix, including for strided
input. Norm and dot-product accumulations can round differently from
sklearn's NumPy and BLAS reductions. The Barnes–Hut neighbor query snapshots
the normalized rows and breaks ties by sample index. A parallel cross-query
can give a tiny row a nonzero self-distance. If the row would rank outside the
first `k + 1` candidates, the query drops the nearest candidate, following
sklearn's self-query rule. Otherwise it keeps the nearest `k` distinct rows.
The parallel search keeps at most one extra candidate per row. Serial search
uses sklearn's unchunked convention of a zero diagonal. Sklearn's partial
sort can select other tied neighbors at the cutoff.

Exact `euclidean` and `l2` compute squared distances from Float64 row norms
and dot products, following sklearn's dense pairwise path. They clamp
negative roundoff to zero and round squared distances to the input dtype
before any square root. Large shared coordinates can cause cancellation,
and native reductions can round differently from NumPy and BLAS. The norm
calculation uses sample-sized scratch space and reads strided input directly.

Barnes–Hut `euclidean` and `l2` use direct coordinate differences when
sklearn's auto policy selects KDTree, with at most 15 features and fewer
than `n_samples // 2` requested neighbors. Moxie packs logical Float32 rows
in Float64 and uses its dense brute-force query for that case.

For other Barnes–Hut `euclidean` inputs and all `sqeuclidean` inputs,
Moxie follows sklearn's optimized dense brute-force formula. It ranks
candidates using squared distances from Float64 row norms and dot
products, clamping negative roundoff to zero. For `euclidean`, it takes
the square root of selected distances in the input dtype and squares
the result in Float64. For `sqeuclidean`, it squares the selected
distances directly in Float64. Float32 input rows are packed in Float64
for the query. The scan uses the same formula on strided and contiguous
inputs. Sklearn can select a different kernel based on array layout and
runtime configuration. Reduction order and ties at the cutoff can affect
the probabilities. Brute-force `l2` uses direct coordinate differences.
With Float32 inputs, it subtracts in Float32, sums the squared differences
in Float64, and ranks candidates by the sum rounded to Float32. It takes
the square root in Float32 and squares the selected distances in Float64
before passing Float32 squared distances to the perplexity search.
The public input and embedding dtypes are preserved.
Barnes–Hut applies the same Euclidean dispatch to `metric="minkowski"`
when `p=2` and no weights are supplied. This includes the default `p`.
Supplying feature weights keeps the Minkowski distance calculation.

For the finite-order Minkowski kernel, Barnes–Hut ranks neighbors by the
powered sum before taking the root. For Float32 data it uses Float64
arithmetic when sklearn's auto policy selects KDTree or weighted BallTree.
Otherwise it subtracts in Float32, accumulates powers in Float64, and
rounds both the sum and the rooted distance to Float32. Orders below one
always use the brute-force precision. Moxie applies this precision policy to
packed and strided inputs and breaks cutoff ties by sample index.
Sklearn can select a pairwise fallback based on input layout or runtime
configuration.

Barnes–Hut records a `SyntaxWarning` in `fit_warnings` when
`TSNEMetricParams(p=...)` overrides the neighbor search's default Minkowski
order. For `0 < p < 1`, it then records a `UserWarning` about using brute
force for a distance that lacks the triangle inequality. Exact t-SNE uses
its pairwise metric path without these warnings. Read the ordered records
on the fitted estimator.

For Float32 `manhattan`, `cityblock`, `l1` and unweighted Minkowski with
`p=1`, Barnes–Hut uses Float64 distances when sklearn's auto policy selects
KDTree. Otherwise it follows sklearn's optimized brute-force kernel. It
subtracts coordinates in Float32, accumulates absolute differences in Float64,
and ranks the distances rounded to Float32. Moxie uses the same rounding on
strided and packed inputs. Sklearn can fall back to its pairwise kernel
depending on array layout and runtime configuration.

Float32 `chebyshev` and unweighted Minkowski with `p=inf` use the same
KDTree and brute-force dispatch. The tree path takes the maximum absolute
coordinate difference in Float64. The optimized brute-force path takes
the maximum in Float32 before ranking. Moxie applies the same rounding to
packed and strided rows.

Unweighted Minkowski with `p=inf` is equivalent to Chebyshev. With explicit
weights and `p=inf`, exact t-SNE takes the largest absolute difference among
features with positive weights. Barnes–Hut raises `ValueError` for this
configuration, matching sklearn's dense neighbor backends for packed input.

For Float32 `canberra` and `braycurtis`, Barnes–Hut uses Float64
distances when sklearn's auto policy selects BallTree. In the optimized
brute-force case it subtracts coordinates in Float32, computes the ratios
and sums in Float64, and rounds the final distances to Float32 before
ranking. Moxie applies these dispatch rules to both packed and strided
inputs. Sklearn can select its pairwise fallback based on array layout or
runtime configuration.

With `method="exact"` and `metric="l2"`, use
`TSNEMetricParams[dtype](squared=True)` to compute squared Euclidean distances
before t-SNE applies its own square. This passes fourth powers of Euclidean
distances to the perplexity search, matching sklearn's `l2` alias. Passing
`False` gives the default `l2` behavior. Exact `metric="euclidean"` always uses
its built-in single-square path, regardless of the flag.

Exact `metric="l2"` also accepts `X_norm_squared` and `Y_norm_squared`
in `TSNEMetricParams[dtype]`, independently or together with `squared`.
Each cache is a Float64 vector of finite nonnegative squared row norms with
one entry per sample. This gives one native shape and precision for both
input dtypes. Sklearn also accepts row and column shapes and ignores Float32
norm caches. A serial self-query uses the X norms on both sides. Parallel
queries use the two vectors independently and compute missing norms from
the input. The dot-product formula can round differently from sklearn's BLAS
calculation. Barnes–Hut and MDS reject these options.

Both methods with `metric="nan_euclidean"` interpret a finite `missing_values`
marker in the input dtype. They compute squared distances as if missing entries
were zero, subtract both missing-feature corrections in the input dtype,
clamp negative roundoff to zero and rescale by the ratio of total features to
common features. The corrections can round differently in opposite directions,
so both methods compute ordered distances. By default the metric takes the
square root before t-SNE's outer square. With
`TSNEMetricParams[dtype](squared=True)`, both methods skip the square root.
The perplexity search then receives the square of the rescaled squared
distance. Exact t-SNE requires every pair to share a present feature.
Barnes–Hut ranks undefined distances after defined ones and raises if any row
has too few defined neighbors for its fixed-k query. This matches the reference's
selection of finite candidates and reports insufficient overlap as a native
`ValueError`. The input is borrowed,
and the calculation uses one Float64 norm per row plus constant scratch
space per pair. Numax's `linalg.blas.dot`
requires a static feature length. Its `linalg.blas.matmul` would require
packing the zero-filled values and masks and allocating pairwise products.
The fused pair reduction works with strided input and can round differently
from sklearn's NumPy and BLAS reductions. MDS raises if the
`squared` flag is supplied.

Exact t-SNE also accepts `metric="matching"`, SciPy's alias for numeric
Hamming distance. This metric compares feature values for equality, including
distinct nonzero values. Barnes–Hut rejects the alias, as sklearn's
`NearestNeighbors` does. Use `metric="hamming"` with either method.

Both methods accept a feature-weight vector for Hamming distance through
`TSNEMetricParams[dtype](w=weights)`. Exact t-SNE accepts the same vector
with its `matching` alias. The vector uses the input dtype and must have one
finite, nonnegative weight per feature and a finite positive sum. Both methods
normalize the weights once and sum the weights of unequal values in Float64.
Exact t-SNE squares the distances before casting to Float32. Barnes–Hut
also ranks and squares Hamming distances in Float64, except when the
reference uses the parallel brute-force path. In that case the native
query rounds each distance to the input dtype before ranking and squaring.
This applies to unweighted and weighted Hamming. Unweighted Hamming
uses Float64 when sklearn's auto policy selects BallTree. Sklearn's
BallTree rejects feature weights, and Moxie supports them through its
brute-force path at every input width.

Both methods accept `metric="braycurtis"`. Exact t-SNE follows SciPy and
divides the sum of absolute differences by `sum(abs(x + y))`. An undefined
distance between distinct rows raises `ValueError`. Barnes–Hut uses
`sum(abs(x) + abs(y))` and gives two zero rows distance zero, as in sklearn's
BallTree and optimized brute-force neighbor kernels. Native Barnes–Hut keeps
this convention for every input layout. Sklearn can use the SciPy formula
when its optimized neighbor backends are unavailable.

Exact t-SNE accepts a feature-weight vector for Canberra and Bray–Curtis
through `TSNEMetricParams[dtype](w=weights)`. Pass one finite, nonnegative
weight per feature. Canberra scales each feature's ratio by its weight and
counts a shared zero as zero. Bray–Curtis applies the weights to both sums
in the SciPy formula. An all-zero vector gives Canberra distance zero and
an undefined Bray–Curtis distance. Both calculations accumulate in Float64
with feature-sized scratch storage. The Numax operations available to this
build do not supply these weighted distances, and the neighbors kernel
accepts feature weights only for Minkowski. Barnes–Hut rejects weights for
these two metrics, as sklearn's native neighbor distance kernels do.

Exact t-SNE also accepts `TSNEMetricParams[dtype](w=weights)` for
`metric="chebyshev"` and `metric="sqeuclidean"`. Pass one finite,
nonnegative weight per feature. Chebyshev takes the largest absolute
difference among features with positive weights. It uses the neighbors
engine's weighted Minkowski kernel at `p=inf`. Squared Euclidean sums
`w[i] * (x[i] - y[i])**2` in Float64, and t-SNE squares this sum again
before casting to Float32 for its perplexity search. Numax's
`linalg.blas.dot` takes statically sized tensors, and
`core.rowwise.sum_axis` takes row-major tensors with the MAX engine
unavailable in the locked layout. A separate elementwise calculation
would materialize the weighted differences for each pair. The native
reduction packs the weights once and uses constant scratch space per
pair. Both metrics yield zero distances with all-zero weights.
Barnes–Hut rejects Chebyshev weights. For squared Euclidean distances,
Barnes–Hut accepts the weight option and uses the unweighted neighbor search,
matching sklearn's optimized search. After a successful fit, Moxie records a
`UserWarning` in `fit_warnings` with a native message naming the ignored
option. Each successful fit replaces the warning list. Failed fits preserve
the previous list, and clones start with an empty list. Exact t-SNE continues
to apply the weights.
The Barnes–Hut oracle test compares joint probabilities, fitted coordinates,
KL divergence, and fit metadata with scikit-learn in both input dtypes and
with one and two workers.

Both methods center correlation rows in Float64 relative to the first
contributing feature. This keeps constant rows at zero variance even when
averaging their common value would round. Such rows raise `ValueError`.
The shifted calculation can round differently from SciPy's direct centering.
Omit weights for uniform weighting or pass
`TSNEMetricParams[dtype](w=weights)`. Pass one finite, nonnegative weight
per feature with a finite positive sum. The distance uses weighted row
means, covariance and norms in Float64. Zero-weight features are ignored.
The family kernel normalizes the weights once and uses constant scratch
space per pair. With one worker, Barnes–Hut ranks and squares correlation
distances in Float64, then converts to Float32 for the perplexity search.
With multiple workers, it first rounds the distances to the input dtype,
matching sklearn's parallel pairwise distance buffer. The same policy
applies to packed and strided rows and breaks cutoff ties by sample index.
The neighbors metric accepts weights only for Minkowski.
Numax's `stats.correlation.cov` uses statically sized unweighted inputs, and
its `linalg.blas.dot` requires static vector lengths.

Use `TSNEMetricParams[dtype](w=weights, centered=False)` to skip centering
and compute weighted cosine distance through `metric="correlation"`.
Omit `centered` or pass `True` for weighted mean removal. An uncentered row
must have a nonzero norm on the positively weighted features. The typed
`centered` option requires correlation and explicit weights, matching the
weighted SciPy path used by both sklearn methods. Its unweighted optimized
correlation kernels reject the keyword.

Both methods accept feature weights for `jaccard`, `dice`, `rogerstanimoto`,
`russellrao`, `sokalsneath`, and `yule` through
`TSNEMetricParams[dtype](w=weights)`. Pass one finite, nonnegative weight per
feature. These metrics treat every nonzero value as true, including negative
values. Weight zero excludes a feature. Jaccard gives distance zero for a
pair with no positively weighted true feature. Yule gives distance zero
when either direction of disagreement has zero weight. Undefined distances
between distinct rows raise `ValueError`. All-zero weights therefore give
zero distances for Jaccard and Yule and raise for the other four.

The native kernel accumulates weighted boolean counts in Float64 in one pass
with constant scratch space per pair. Numax's `stats.histograms.histogram2d`
requires statically sized inputs and supplies unweighted bins.
Barnes–Hut uses the same weighted formulas as exact t-SNE. For weighted
and unweighted boolean metrics it ranks and squares distances in Float64
with any worker count, matching sklearn's BallTree and SciPy fallback
precision. The SciPy fallback converts input rows to booleans before the
parallel distance calculation, whose output is Float64. Sklearn always uses
brute force for Yule and can select BallTree for the other five metrics
on narrow inputs. BallTree rejects their weights. Native Barnes–Hut uses
the dense brute-force query at every input width. Hamming and the boolean
metrics apply the same precision to packed and strided rows, and break
cutoff ties by sample index.

Both methods accept a native metric through
`metric="callable", metric_params=TSNEMetricParams[dtype](distance=my_distance)`.
The callback type is
`def(NDArray[dtype], Int, NDArray[dtype], Int) thin raises -> Float64`.
The two integers select rows in the corresponding borrowed arrays. The
callback can use their strides to read features without making row copies.
Supply a pure callback that returns finite nonnegative values. Exact t-SNE
evaluates the diagonal. With one worker it mirrors the upper triangle.
With multiple workers it evaluates both directions, matching sklearn's
parallel cross-queries. Use a symmetric distance for results independent of
the worker count. Barnes–Hut expects a symmetric distance and queries only
distinct rows through the bounded neighbor search. Use a zero self-distance.
When sklearn's auto policy selects BallTree (at most 15 features and fewer than
`n_samples // 2` neighbors), Moxie ranks and squares the callback's Float64
distance. For Float32 input it reevaluates the selected neighbors to retain
that precision through squaring. Otherwise it rounds to the input dtype
first, following sklearn's brute-force pairwise adapter. Both paths apply
the same precision policy on packed and strided input and break cutoff ties
by sample index.
The callback receives arrays in their original dtype for both paths. Sklearn
passes Float64 rows to BallTree callables, so a callback that performs
input-dtype arithmetic can give different results. Native callbacks have a
fixed signature and use the typed parameter record in place of Python
callables and keyword dictionaries.

Fitting records `embedding_`, `kl_divergence_`, `n_iter_`,
`learning_rate_` and `n_features_in_` after success. `n_iter_` is the
reference optimizer's last iteration index. If all 250 exploration
iterations ran and `max_iter=250`, sklearn starts an empty second phase
and exposes its maximum-Float64 loss sentinel and index 250. A successful
refit replaces the learned attributes. `get_params` returns a typed
`TSNEParams` record, `set_params` accepts the record or keyword updates,
and `clone` returns an unfitted estimator. Use the record to reset optional
parameters. `fit` and `set_params` return a mutable borrow. An NDArray
carries no input column names. `get_feature_names_out` produces
`tsne0`, `tsne1` and so on after fitting. Output uses native arrays.

Exact t-SNE uses `n_jobs` for its pairwise distance calculation. `None` and
`1` select one worker. Negative values count from the native logical CPU
count (`-1` uses all available logical cores), and the number of workers
is capped at the number of samples. Zero raises for computed metrics
other than `euclidean`. As in sklearn, exact `euclidean` and `precomputed`
skip worker selection. Exact `euclidean` and `l2` evaluate ordered pairs
because the norm additions can round differently in each direction. Parallel
native metric callbacks must be safe to call concurrently. The distance stage
rounds to the input dtype before squaring, as sklearn does with its parallel
pairwise matrix, except that SciPy's boolean metrics use Float64.

Barnes–Hut uses `n_jobs` for computed dense neighbor search, including
Euclidean. Its workers own disjoint query rows. Correlation and the
Mahalanobis brute-force fallback follow the worker-dependent rounding
described above. Callable metrics must support concurrent calls.
As in sklearn, Barnes–Hut rejects `n_jobs=0` for precomputed input. Valid
worker counts leave its precomputed distance selection serial. The native
perplexity search and both optimizers run serially.

Both methods use a Gaussian perplexity search, symmetrized pair probabilities
and a Student t KL objective. Distances enter the perplexity search as Float32
values, with Float64 probability arithmetic. `moxie.utils._libm.exp` and `std.math.log`
supply the Float64 elementary functions.

Exact t-SNE uses quadratic memory, reuses condensed Student t weights and
accumulates both endpoint gradients in one pass over pairs. Barnes–Hut uses
the neighbors owner's dense `BruteForce.kneighbors`, with
`k = min(n_samples - 1, floor(3 * perplexity + 1))`. Its owned `TopKResult`
carries the same fixed-k arrays as `DenseNeighborhood` and avoids a second
snapshot of the result. The query snapshots the input for the duration of the
probability calculation and resolves distance ties by sample index.
Sklearn can select different candidates when equal distances span the cutoff.
Symmetrization merges unordered pair weights in a private list of at most
`n_samples * k` entries. The tree traverses one to three dimensions for
repulsive forces and uses Float32 coordinates and forces, even when the
optimizer's output dtype is Float64. As in sklearn, the tree groups positions
within `1e-6` per coordinate and excludes matching leaves from repulsion.

Numax pairwise tensor operations would materialize all coordinate differences.
The neighbors query, private pair list, and tree avoid that allocation.
The input neighbor scan still examines all candidate pairs.

The locked MAX layout lacks `DefaultEngine`, which
`numax.stats.statistics.stddev` requires. PCA normalization uses
two passes over the first coordinate column with Float32 accumulation and
constant scratch space. The shared numerical policy excludes NuMojo variance.
[Shared numerical policy](../../../docs/utils/numerics.md)

Run the scoped contracts and parity from the Moxie root with the locked environment.
The parity command requires Cython, setuptools and a C compiler to build
the pinned perplexity, quad-tree and Barnes–Hut extensions under the ignored
family `builds/`. The harness specializes the pinned sklearn allocator for
tree cells to isolate it from allocator ABI differences in the installed wheel.

```sh
python families/manifold/tools/check.py tsne
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python families/manifold/tools/tsne_parity.py
```

Parity checks the probabilities, KL and gradient separately before comparing
complete fits. Float64 explicit-initialization fixtures use coordinate
tolerances of `3e-9` to account for the amplification of reduction-order
roundoff across iterations. Float32 tolerances account for the state and
gradient rounding in every update. The random initializer is checked
bit for bit, and seeded fits compare KL and neighborhood preservation
across seeds. Barnes–Hut comparisons cover fixed-k probabilities, KL, and
forces for one, two and three dimensions, angles from zero to 0.85, and
coincident points. Barnes–Hut's Float32 summation order differs from sklearn's
CSR row reductions. Explicit-initialization fit tolerances account for that
rounding across iterations. Haversine checks cover BallTree and optimized
brute-force selection, both input dtypes, and one and two workers. They
compare fixed-k probabilities and angle-zero fits. Callable and Bray–Curtis
comparisons cover both input dtypes and both optimization methods. The signed
Bray–Curtis fixtures exercise sklearn's BallTree and optimized brute-force
neighbor paths and allow `5e-6` absolute error in KL and `2e-5` in coordinates
for accumulated rounding.
Weighted Hamming and matching fixtures compare Float32 squared distance
matrices exactly for both input dtypes, with the same exact-fit tolerances for
accumulated optimizer rounding. Weighted Hamming Barnes–Hut checks compare
fixed-k probabilities after rounding the selected reference distances to
the input dtype. Fits use angle zero to isolate the effect of the metric and
allow `5e-6` absolute KL error and `5e-5` absolute coordinate error.
Weighted Canberra and Bray–Curtis use the same checks on signed inputs
with zero and fractional weights, and verify the Barnes–Hut rejections.
Weighted Chebyshev and squared Euclidean use the same distance and fit
checks and verify the reference's Barnes–Hut handling.
Weighted correlation checks the squared distance matrices exactly and compares
both methods' fitted coordinates and KL divergence at the same tolerances for
default centering, explicit centering, and uncentered inputs.
Weighted boolean metrics compare squared distance matrices exactly on signed,
nonbinary inputs with zero and fractional feature weights. The Barnes–Hut
probability check rounds sklearn's selected distances to the input dtype
before squaring. Weighted Barnes–Hut fits use angle zero to remove tree
opening decisions from the metric comparison. All weighted boolean fits allow
`1e-6` absolute KL error and `2e-5` absolute coordinate error, with `5e-5`
for Float32 Barnes–Hut to account for neighbor distance and optimizer rounding.
The tests also exercise sklearn's BallTree rejection on narrow inputs.

Exact worker checks compare both input dtypes against pinned sklearn's
pairwise calculation and fitted model, including a bit-for-bit Float32
Canberra fixture that changes rounding when multiple jobs are requested.
Exact callable checks compare squared distance matrices bit for bit for
an asymmetric callback with a nonzero diagonal, for both dtypes and one
or two workers. Fits allow absolute errors of `1e-6` in KL and `2e-5` in
coordinates for optimizer rounding.
Barnes–Hut callable checks compare fixed-k probabilities and angle-zero fits
for both dtypes and one or two workers. They cover BallTree selection and
both brute-force triggers. Probability tolerances are `5e-12` absolute and
`5e-10` relative. Fits allow absolute errors of `5e-6` in KL and `5e-5` in
coordinates for optimizer rounding. Native contracts compare a negative
row stride, a non-unit feature stride and a nonzero offset with packed rows.
Barnes–Hut cosine checks compare neighbor probabilities and fits on rows
around the normalization cutoff, zero rows, and ordinary inputs with a
bounded neighborhood. They cover both dtypes and one or two workers.
The tiny-row fixture tests selection with the query sample outside the
parallel cutoff in both sample orders. The native contract also uses a
negative row stride, a non-unit feature stride and a nonzero offset.
Probability tolerances are `2e-8` absolute and `2e-5` relative.
The fits allow absolute errors of `5e-6` in KL divergence and `5e-5` in
coordinates for Float32 tree and optimizer rounding.
Barnes–Hut Euclidean-family checks use Float32 inputs with three or sixteen
features and one or two workers. The probability tolerances are
`5e-12` absolute and `5e-10` relative. Brute-force checks also cover
data with a large shared coordinate in both input dtypes. On these inputs,
`euclidean`, `sqeuclidean` and default `minkowski` show cancellation.
The `l2` calculation retains the coordinate differences.
Fits use the same tolerances as the cosine fits. The native contract checks
negative sample strides against packed rows.

Barnes–Hut Manhattan-family comparisons use Float32 inputs and exercise
KDTree and both brute-force triggers (feature count and neighbor count).
They use the Euclidean-family probability and fit tolerances and check
one and two workers. The native contract compares negative sample strides
with packed rows for both dispatch paths.
Float32 Chebyshev and unweighted Minkowski with `p=inf` use the same
dispatch fixtures, worker counts, tolerances and negative-stride contract.
Finite-order Minkowski checks use both input dtypes and the same tolerances
and workers. They compare warning categories, messages and order across
KDTree, weighted BallTree, both brute-force triggers, and an order below one.
The native contract covers warning records on refits, failed fits and clones,
negative sample and weight strides, and a cutoff where taking the root
before ranking ties two distinct powered sums.
Float32 Canberra and Bray–Curtis comparisons use signed inputs with zero
coordinates, exercise BallTree and both brute-force triggers, and check
the same probability, fit, worker and negative-stride contracts.
Standardized Euclidean checks exercise BallTree and both brute-force
triggers for explicit variances in both dtypes. They use the same
probability and fit tolerances and cover negative sample and variance strides.

Exact cosine checks compare off-diagonal distances bit for bit on axis-aligned
rows around the normalization cutoff, with zero and opposite rows, and
compare fits in both input dtypes with one or two workers.
Exact `euclidean` and `l2` checks compare Float32 distance matrices bit for
bit on inputs with large shared coordinates, including cancellation and
negative roundoff. The corresponding fits allow absolute errors of `1e-6`
in KL and `2e-5` in coordinates for optimizer rounding.
Exact standardized Euclidean checks use both input dtypes and one or two
workers on a large-offset fixture. They compare the distance matrices bit
for bit and use the same fit tolerances.
Unweighted correlation checks cover both dtypes and one or two workers.
They compare exact distance matrices bit for bit on offset rows and
compare both methods' fits within `5e-6` for KL and `2e-5` for coordinates.
Both methods reject constant rows with a native `ValueError`, including
when the input is a negative-stride view.
Exact `l2` tests compare squared distance matrices bit for bit for both flag
values and one or two workers. The cache tests also cover X and Y norms
independently and exercise asymmetric distances with parallel workers.
Exact `nan_euclidean` tests compare distance matrices bit for bit for both
squaring options and input dtypes, with and without a finite missing-value
marker. The unsquared case includes a marker that rounds in Float32.
The cancellation fixture produces different distances in opposite directions
and checks both triangles with one or two workers.
The corresponding fits allow absolute errors of
`1e-6` in KL and `2e-5` in coordinates for optimizer rounding.
Barnes–Hut `nan_euclidean` tests compare probabilities and fitted coordinates
for both dtypes and worker counts, including asymmetric cancellation,
a rounded Float32 marker, and a pair with no shared feature that falls
outside the selected neighbors. They cover the default and both explicit
values of `squared`. The fits allow absolute errors of `5e-6`
in KL and `5e-5` in coordinates for Float32 tree and optimizer rounding.

Barnes–Hut precomputed tests compare probabilities and fits on asymmetric
matrices with nonzero diagonals, using both input dtypes and one or two
requested workers. The fixtures cover a diagonal below and above the
fixed-k candidate cutoff and all-neighbor selection. The fits allow absolute
errors of `5e-6` in KL and `5e-5` in coordinates for Float32 optimizer rounding.

The native contracts exercise strided inputs and failed worker calls.
SciPy, NumPy and scikit-learn are used in validation only.
The estimator and perplexity oracle sources come from sklearn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
