# Dense HDBSCAN

Import `HDBSCAN` from `moxie.cluster`. It accepts two-dimensional Float64
(default) or Float32 (`HDBSCAN[DType.float32]`) NuMojo arrays, including
strided views. The default constructor uses `min_cluster_size=5`,
`min_samples=None` (use `min_cluster_size`), `metric="euclidean"`,
`algorithm="auto"` and `cluster_selection_method="eom"`. The estimator
supports dense feature and precomputed input, `alpha`, selection epsilon,
EOM maximum cluster size, leaf selection and single-cluster mode. See
[linkage](linkage.md) for distance and backend behavior.

```mojo
from moxie.cluster import HDBSCAN

# With X a rank-2 Float64 NDArray:
var model = HDBSCAN(min_cluster_size=5, store_centers="both", copy=True)
var labels = model.fit_predict(X)
var cut_labels = model.dbscan_clustering(0.5, min_cluster_size=5)
```

- `fit(X, y=None)` returns a borrow of the fitted estimator. `fit_predict`
  returns independent labels. Both ignore the optional target. Clone copies
  configuration into an unfitted estimator. A successful refit replaces the
  hierarchy, learned arrays and warning records. A failed fit preserves them.
- `labels_` uses the clustering family's Int64 storage. The pinned reference
  uses platform integers for finite input and Int32 after nonfinite remapping.
  `probabilities_` stores Float64 strengths. Noise is −1 with strength 0.
  Positive or negative infinity alone yields −2 with strength 0. NaN and rows
  containing both signs of infinity yield −3 with NaN strength. The native
  scan classifies elements directly, so finite elements whose sum overflows
  stay eligible for clustering.
- `n_features_in_` records the original column count. `centroids_` and
  `medoids_` are optional Float64 arrays of shape
  `(n_clusters, n_features)`. Centroids average rows weighted by membership,
  and medoids minimize membership-weighted distance to the cluster. Centroid
  calculation uses NumPy's Float64 pairwise order for the weight sum and for
  the weighted values of a single feature. For multiple features it sums each
  column in sample order, matching the reference's strided column reductions.
  Center calculations share one Float64 scratch vector per cluster. Medoid
  search fills it with the brute feature distances weighted by membership
  strength. It sums the vector in NumPy's contiguous Float64 pairwise
  order so that nearly equal sums select the same sample for the same input
  distances. If the sums are equal, the first sample wins.
  Centers require feature input. The pinned reference indexes a filtered array
  with a raw-row mask when a center is requested after excluding feature rows.
  Where that reference raises `IndexError`, the native estimator raises a
  descriptive Mojo error with the same prefix.
- `dbscan_clustering` requires a fitted model and takes a strict cut
  (`merge_distance < cut_distance`). It labels components by ascending
  union-find root ID and preserves −2 and −3 labels. The default minimum size
  is 5. Its Int64 result is independent of `labels_`.
- `get_params` returns `HDBSCANParams`. Supply that record or use named
  updates to `set_params`. To clear a nullable value, supply the inner
  empty optional, for example `set_params(min_samples=Optional[Int]())`.
  `metric_params` holds a Float64 neighbors `Metric` with a name matching
  the declared metric after canonicalization. The typed Minkowski metric
  supplies a default power of 2. For feature-weighted Minkowski, use
  `metric="minkowski"` and
  `metric_params=Metric[DType.float64]("minkowski", p=3, w=weights)`.
  This configuration supports `algorithm="brute"` or `"ball_tree"`.
  Brute linkage and medoid selection apply the weight after taking the
  power for finite `p`. At extreme magnitudes, a zero weight times an
  overflowing powered difference yields an undefined pair distance, as
  in SciPy. Core selection skips undefined pairs and raises `ValueError`
  if any row has fewer than `min_samples` defined distances. For
  `p=inf`, the distance is the maximum over positive-weight features.
  All HDBSCAN backends reject the legacy name `"wminkowski"`,
  matching the pinned reference.
- `metric="matching"` counts the fraction of unequal feature values. It
  reuses the neighbors Hamming distance for brute linkage and medoid selection.
  Both `"auto"` and `"brute"` use brute linkage for this alias.
- Weighted Hamming uses `metric_params=Metric[DType.float64]("hamming", w=weights)`
  with either `metric="hamming", algorithm="brute"` or `metric="matching"`
  with `"auto"` or `"brute"`. Import `Metric` from `moxie.neighbors._distance`.
  The Float64 vector has one finite, nonnegative weight per feature and
  a finite positive sum. Linkage and medoid selection divide the weight
  of unequal feature values by the total weight. HDBSCAN raises for weights
  that would make the distance undefined. The reference's BallTree
  Hamming path, including `"auto"` with `metric="hamming"`, rejects weights.
- Weighted `"braycurtis"`, `"canberra"`, `"chebyshev"`, and
  `"sqeuclidean"` take the same typed Float64 weight vector with a matching
  metric name. Use `algorithm="brute"`. For `"sqeuclidean"`, `"auto"`
  also selects brute. For the other three metrics, `"auto"` selects a tree
  and the tree rejects weights, as in the pinned reference. The vector has
  one finite, nonnegative entry per feature. For Chebyshev, a positive
  weight includes that coordinate in the maximum and a zero weight excludes
  it. Brute linkage and medoid selection both use the supplied weights.
- Unweighted `metric="correlation"` uses brute linkage with either
  `algorithm="auto"` or `"brute"`. Linkage and medoid selection subtract
  the rounded Float64 row mean before computing cosine distance. The row
  reduction follows the pinned NumPy pairwise order used by SciPy, including
  for wide rows whose feature values differ by only a few ulps.
  A row whose centered values all vanish has an undefined distance to
  other rows. One effective job supplies a zero diagonal, so such a row
  can have a defined core when `min_samples=1`. Sliced pairwise calls also
  evaluate the diagonal. As with other undefined pairs, the native fit
  raises `ValueError` when any core distance is undefined.
- For weighted correlation, use `metric="correlation"` with
  `metric_params=Metric[DType.float64]("correlation", w=weights)`.
  Both `"auto"` and `"brute"` use the same weighted distance for linkage and
  medoid selection. The weight vector has one finite, nonnegative entry
  per feature and a finite positive sum. Zero weights exclude coordinates
  from centering and distance. Centered distances subtract the rounded
  Float64 weighted mean in the original coordinates, as SciPy does. This
  affects membership probabilities when rows share a large offset and differ
  by only a few ulps. Pass the HDBSCAN keyword
  `correlation_centered=False` to match sklearn's
  `metric_params={"w": weights, "centered": False}`. The keyword defaults
  to `True` and is available in `get_params` and `set_params`. As in the
  pinned pairwise backend, uncentered correlation requires explicit weights.
  Zero weighted variance in centered mode or a zero weighted norm in
  uncentered mode makes an off-diagonal distance undefined. With one
  effective job the zero diagonal still supplies a defined core for
  `min_samples=1`. Prim uses the larger of the two core distances for
  undefined pairs. The fit raises `ValueError` if a row has fewer than
  `min_samples` defined distances. Linkage with more than one
  effective job evaluates both pair orientations, matching SciPy's sliced
  queries. The second operand receives the weights in each orientation,
  which can change DBSCAN* cluster IDs at reachability ties. Single-job
  linkage and medoid selection mirror the upper triangle. Sliced linkage
  evaluates self-distances, so rows with zero weighted norm also have an
  undefined diagonal.
- For weighted `"dice"`, `"jaccard"`, `"rogerstanimoto"`, `"russellrao"`,
  `"sokalsneath"`, and `"yule"`, pass
  `metric_params=Metric[DType.float64](name, w=weights)` with the matching metric
  name and one finite, nonnegative weight per feature. Use `algorithm="brute"`.
  For `"yule"`, `"auto"` also selects brute. For the other five metrics,
  `"auto"` selects BallTree, which rejects weights in the pinned reference.
  A coordinate is true when its value is nonzero. The native implementation
  checks that predicate as it accumulates distances, so it emits no
  `DataConversionWarning`. Centroids and medoid rows keep their original
  feature values. All-zero weights give zero distance for Jaccard and Yule.
- Brute `"braycurtis"`, `"dice"` and `"sokalsneath"` accept all-zero
  feature rows, including rows whose nonzero values have zero weight, when
  every row has at least `min_samples` defined distances. Core selection
  skips undefined pair distances. Reachability for those pairs uses the
  larger of their two core distances. One effective job supplies a zero
  diagonal, while sliced pairwise calls evaluate each row against itself.
  The native fit raises `ValueError` if a core would be undefined.
  Scikit-learn can produce a hierarchy containing NaN in that case.
- For a numeric missing marker, use `metric="nan_euclidean"` and
  `metric_params=Metric[DType.float64]("nan_euclidean", missing_values=-99)`.
  `"auto"` and `"brute"` both use the marker for linkage and medoid distances.
  Each pair uses its shared observed coordinates and scales the squared
  distance by the ratio of total features to shared features. Centroids and
  medoids retain the original feature values. Feature rows containing NaN
  or infinity still follow HDBSCAN's nonfinite row rules.
  Pairs without a shared feature have undefined distances. The fit requires
  at least `min_samples` defined distances per row and raises `ValueError`
  when this condition fails. The pinned reference can return a hierarchy
  containing NaN in that case.
- In the pinned sklearn and SciPy environment, `"p"` and `"infinity"` are tree
  aliases for `"minkowski"` and `"chebyshev"`. Use the canonical names
  for brute fits and medoids. `"sokalmichener"` uses BallTree linkage and
  supports centroid storage.
- For a custom distance, use `metric="callable", metric_function=distance`.
  The native signature is
  `def(NDArray[DType.float64], Int, Int) thin raises -> Float64`.
  The two integers identify rows in the same borrowed Float64 matrix.
  During linkage the matrix contains only finite training rows in input
  order. During medoid selection it contains the rows of one cluster.
  Use a function without captures and configure it independently of the
  named neighbor metrics' `metric_params`. To switch back to a named metric,
  clear `metric_function` in the configuration record or pass
  `metric_function=Optional[HDBSCANDistance]()` to `set_params`. The callable
  type is available from `moxie.cluster._hdbscan`.
- Callable distances use `auto` or `brute`. The estimator evaluates the
  diagonal. For linkage with an effective job count above one, it evaluates
  each ordered pair, matching scikit-learn's sliced pairwise inputs. One job
  mirrors the upper triangle. Medoid selection uses the same mirroring as
  the reference's separate pairwise call.
  Return a deterministic nonnegative distance. Positive infinity represents
  a missing edge. A NaN, a negative distance, or an error raised by the
  callback fails the fit and preserves previously learned state. The
  linkage scan and medoid search can revisit a pair to avoid materializing
  a quadratic distance matrix.
- For Mahalanobis, `auto` and `ball_tree` accept a symmetric positive-definite
  covariance matrix `V`. The tree and Prim scan reuse its precision matrix
  from the shared covariance solver. Brute linkage and medoid calculation
  infer precision when no matrix is supplied and accept explicit `VI`. The
  reference's SciPy pairwise path rejects a covariance argument, and Moxie
  reports that restriction as a `ValueError`. Brute linkage and medoid
  distances use SciPy's two-stage Float64 quadratic form, first projecting
  the feature differences through `VI` and then taking their dot product
  with the projection. A finite indefinite `VI` can
  give a negative quadratic form and an undefined distance. Brute linkage
  skips these pairs during core selection and uses the larger core distance
  for their reachability. The fit raises `ValueError` if any row has fewer
  than `min_samples` defined distances.
- Brute standardized Euclidean distance (`metric="seuclidean"`) uses inferred
  sample variances or a supplied Float64 `Metric("seuclidean", V=variances)`.
  With a zero variance, equal coordinates yield an undefined pair and unequal
  coordinates can yield infinite distance. The fit skips undefined pairs when
  selecting core distances and raises if a row has fewer than `min_samples`
  defined distances. One effective job supplies a zero diagonal, so a constant
  feature can still give a defined core when `min_samples=1`. Sliced calls
  evaluate the diagonal with the supplied or inferred variances.
- `copy` accepts a boolean or the pinned default `"warn"`. The native input
  is borrowed for all values, including `copy=False` on precomputed input.
  The configuration record calls this field `copy_input` to keep its Mojo
  `copy()` method available. The named mutation accepts a typed
  `HDBSCANCopy` from `moxie.cluster._hdbscan`. Default-copy and disconnected
  minimum spanning tree warnings are available in `fit_warnings`.
- `n_jobs` is retained as configuration. The linkage and center kernels run
  serially. `None` resolves to one job. Negative values resolve to
  `max(1, logical_cores + 1 + n_jobs)` using the logical CPUs visible to the
  Mojo runtime. Python Joblib settings can give the reference a different CPU
  count. Brute linkage uses computed self-distances when the effective count
  exceeds one for cosine, nan-Euclidean, Bray–Curtis, correlation, Dice,
  Sokal–Sneath, and the other weighted Boolean metrics.
  With one effective job these metrics use a zero diagonal,
  except for nan-Euclidean rows whose features are all missing. The estimator
  raises on zero for feature input.
  This native API uses the shared dense metrics and Mojo estimator traits.
  Python dictionaries, arbitrary Python callables, automatic feature name
  extraction and metadata routing are outside the native interface.

## Focused validation

With the locked Mojo 1.0.0 and MAX 26.5.0 environment active, run from the
repository root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -c 'import sys; sys.path.insert(0, "families/cluster/tools"); import check; check.assemble(check.ROOT, check.ROOT / "DEPENDENCIES.json"); check.check_integration(); check.compile_one(check.ROOT, check.ROOT / "algorithms/hdbscan/tests/estimator_driver.mojo", "hdbscan_estimator_driver")'
families/cluster/builds/hdbscan_estimator_driver contracts
python -B families/cluster/algorithms/hdbscan/tests/estimator_parity.py
```

The differential test runs the pinned sklearn HDBSCAN class and Cython
linkage and tree sources. It checks exact labels, medoid rows, warning
categories and result shapes. Cut labels are compared exactly, including
cluster ID order for sliced weighted correlation. Center and probability
comparisons allow 2e-12 relative error
for differences in strengths and decimal output. Centroids
allow 2e-15 absolute error near zero. Cosine and correlation probabilities
allow 1e-10 relative error because both distances subtract the similarity
from one. See [tree extraction](tree.md) for the oracle's NumPy compatibility
adjustments.
Callable cases cover both dtypes, signed strides, alpha scaling, nonzero
diagonals, asymmetric callbacks with upper-triangle mirroring and ordered
pairs, negative job counts that resolve to serial and sliced pairwise
evaluation, filtered nonfinite rows, both selection methods, and learned
centers and cuts.
Named metric cases check matching on distinct nonzero coordinates and the
tree, brute and medoid availability of the metric aliases. Weighted Hamming
and matching cases cover zero feature weights, invalid weight vectors, both
serial and sliced reference pairwise calls, and weights that change
membership strengths and medoid selection.
The four other weighted metrics cover signed features, zero-weight
coordinates, serial and sliced pairwise calls, invalid weight vectors,
and the tree dispatch restrictions.
Cosine cases cover zero and near-zero rows, core distances for `n_jobs=1`
and `n_jobs=2`, and medoids returned in their original feature units.
Large-offset cases cover brute Euclidean, `"l2"`, nan-Euclidean, and
unweighted Minkowski with `p=2` across both input dtypes and layouts.
Numeric missing marker cases cover masking, undefined pairs and cores,
and centers with the original feature values.
Brute Mahalanobis cases cover an indefinite precision matrix with defined and
undefined cores in both dtypes and layouts, using one and two effective jobs.
Rank-one precision cases also cover overflow from expanded products in both
dtypes and loss of small separations in Float64. The reference checks labels,
strengths, centers and strict DBSCAN* cuts on those fixtures.
Unweighted correlation cases cover high offsets, widths around the pairwise
reduction's lane and block boundaries, both input layouts, serial and sliced
pairwise calls, and defined and undefined cores for constant rows.
Manhattan medoid cases cover nearly equal row sums, cluster sizes around
the reduction's lane and block boundaries, both dtypes, and both layouts.
Hamming centroid cases exercise cancellation in single- and multi-feature
inputs at the same reduction boundaries, in both dtypes and layouts.
Weighted correlation cases cover excluded coordinates, signed-stride weight
views, centered and uncentered distances, both selection methods, serial and
sliced pairwise calls, nonfinite row filtering, and zero weighted variance or
norm. Large-offset weighted cases check centers and membership strengths
across both input dtypes, layouts, and brute dispatch paths. Lifecycle tests
change the centering option, clone it, and verify that a failed refit
preserves learned labels.
Degenerate weighted correlation cases verify serial fitting with a defined
core, including labels, centers, strengths and exact DBSCAN* cuts. They also
check rejection when serial or sliced evaluation leaves a core undefined.
Weighted Boolean cases cover signed features, zero and reversed-stride
weights, medoids, serial and sliced pairwise calls, and invalid weights
and backend selections.
Bray–Curtis, Dice and Sokal–Sneath cases check zero rows and rows made empty
by weights, serial and sliced pairwise calls, learned centers, and rejection
when a row has too few defined distances for its core.

The [HDBSCAN notebook](../../../../../notebooks/cluster/plot_hdbscan.ipynb)
replays the two upstream blob datasets, including rescaling, minimum cluster
size and sample-count sweeps, and three DBSCAN* cuts. Run it with
`pixi run -e notebooks notebooks notebooks/cluster/plot_hdbscan.ipynb`.
