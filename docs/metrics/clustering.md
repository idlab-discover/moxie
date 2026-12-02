# Dense clustering metrics

```mojo
from moxie.metrics import adjusted_rand_score, pair_confusion_matrix
from moxie.metrics.cluster import contingency_matrix

def main() raises:
    var truth: List[String] = ["a", "a", "b", "c"]
    var clusters: List[Int] = [0, 0, 1, 1]
    print(contingency_matrix(truth, clusters))     # [[2, 0], [0, 1], [0, 1]]
    print(pair_confusion_matrix(truth, clusters))  # [[8, 2], [0, 2]]
    print(adjusted_rand_score(truth, clusters))    # 4/7
```

Each partition is a rank-one NuMojo `NDArray` of Int32, Int64, Float32, or Float64,
a rank-one `moxie.utils.multiclass.StringTarget`, a `List[Int]`, or a `List[String]`.
The two partitions may use different representations and must have equal
length. Strided numeric inputs are supported. Finite floating-point labels
are grouped by exact equality, including signed zeros. Grouping fractional
labels produces the same values as scikit-learn, without its Python warning.
Nonfinite numeric labels and higher-rank inputs raise `ValueError:`, including
when passed to `contingency_matrix`.

`contingency_matrix` sorts true labels and predicted labels independently.
Its rectangular `NDArray[DType.int64]` has one row per true class and one
column per predicted cluster. Pass `eps` to add it to every entry and select
Float64 output. Omit `eps` for integer counts. Empty partitions yield a
`(0, 0)` matrix.

`pair_confusion_matrix` counts ordered pairs of distinct samples and returns
a `(2, 2)` Int64 array, with rows for different/same true classes and columns
for different/same predicted clusters. Its entries are
`[[true_negative, false_positive], [false_negative, true_positive]]`.
The three pair scores return Float64. Import `rand_score`,
`adjusted_rand_score`, and `fowlkes_mallows_score` from either
`moxie.metrics` or `moxie.metrics.cluster`. Rand and adjusted Rand return
one when every pair decision agrees, including empty and singleton inputs.
Fowlkes–Mallows returns zero when no pair is joined in both partitions.
Pair counts and scores track observed joints using memory linear in sample
count, even when both partitions have a separate group for every sample.

## Information scores

Import `mutual_info_score`, `normalized_mutual_info_score`,
`adjusted_mutual_info_score`, `homogeneity_score`, `completeness_score`,
`v_measure_score`, and `homogeneity_completeness_v_measure` from either
`moxie.metrics` or `moxie.metrics.cluster`. The combined function returns a
`Tuple[Float64, Float64, Float64]` in that order. The normalized and adjusted
scores accept `average_method="min"`, `"geometric"`, `"arithmetic"` (default),
or `"max"`. V-measure accepts a finite nonnegative `beta` and defaults to
`1.0`. Greater beta puts more weight on completeness. At beta zero, a
positive homogeneity with zero completeness raises `ZeroDivisionError:`
as in scikit-learn.

```mojo
from moxie.metrics import adjusted_mutual_info_score, mutual_info_score
from moxie.metrics.cluster import contingency_matrix, expected_mutual_information

def main() raises:
    var truth: List[Int] = [0, 0, 1, 2]
    var clusters: List[String] = ["red", "red", "blue", "blue"]
    var counts = contingency_matrix(truth, clusters)
    print(mutual_info_score(contingency=counts))
    print(expected_mutual_information(counts, len(truth)))
    print(adjusted_mutual_info_score(truth, clusters))
```

The label-based scores accept the same partition types as the pair scores.
Mutual information and `moxie.metrics.cluster.entropy` return nats. Entropy
preserves the pinned empty-input value of one and emits no Python deprecation
warning. For two empty partitions, standalone mutual information raises
`ValueError:` while the normalized scores and the homogeneity, completeness,
and V-measure tuple return ones.

With precomputed data, call `mutual_info_score(contingency=counts)` without
label arguments. The contingency overload and `expected_mutual_information`
accept nonempty rank-two Int64 arrays, including strided views. They require
nonnegative counts with an Int64 total. The latter also requires `n_samples`
to equal the total.

The label path visits only observed joint assignments. Expected mutual
information groups repeated marginal sizes and sums normalized hypergeometric
mass ratios starting at the mode. This avoids the reference implementation's
subtraction of log factorials. For adjusted mutual information, a partition
of all singleton clusters fixes the overlap with the other partition. If
the other partition has more than one cluster, `average_method="min"`
returns one at the resulting zero denominator. Other normalizers return zero
when they have a positive denominator. This makes the degenerate case
deterministic where the pinned reference can vary with rounding.
See [Vinh, Epps and Bailey (2010)](https://jmlr.org/papers/v11/vinh10a.html).

## Centroid-based scores

Import `calinski_harabasz_score(X, labels)` and
`davies_bouldin_score(X, labels)` from `moxie.metrics` or
`moxie.metrics.cluster`. Both return Float64. Use a finite, rank-two NuMojo
feature matrix of Float32, Float64, or integer values and one rank-one cluster
label per row. The label types are the same as for the agreement scores.
The native API requires rank-one labels and raises `ValueError:` for
column-shaped labels. Strided feature and label arrays
are read in logical order, including reversed axes. At least one feature and
between two and `n_samples - 1` distinct labels are required.

Calinski–Harabasz compares between-cluster and within-cluster squared
dispersion and returns one when within-cluster dispersion is zero.
Davies–Bouldin averages the worst ratio of within-cluster scatter to
centroid separation for each cluster. It returns zero when all scatters or
all centroid separations are within `1e-8` of zero. Coincident centroid
pairs contribute zero for finite scatter. The implementation accumulates
centroids and distances in Float64. Direct row differences avoid the
cancellation possible in the reference's Gram-based distances. Each
centroid pair is visited once, with no cluster-by-cluster distance matrix.

## Bicluster consensus

Import `consensus_score` from `moxie.metrics` or `moxie.metrics.cluster`.
Each argument is a tuple of two nonempty rank-two NuMojo arrays. Row `i`
in the first array marks the rows of bicluster `i` and row `i` in the second
marks its columns. The Boolean output from `SpectralBiclustering.biclusters_()`
or `SpectralCoclustering.biclusters_()` can be passed directly.

```mojo
var agreement = consensus_score(first.biclusters_(), second.biclusters_())
```

The default `similarity="jaccard"` compares the Cartesian products of the
row and column memberships. The two sets must describe the same grid and
may have different numbers of biclusters. Membership arrays can use
different Boolean or real numeric dtypes and can be strided. Numeric
memberships use the reference's sums and products, accumulated in Float64.
Matching is one-to-one and maximizes the sum of pair similarities. The
score divides this sum by the size of the larger set. A zero-union pair
raises `ValueError:`. The assignment uses a rectangular implementation of
[the Hungarian method](https://doi.org/10.1002/nav.3800020109).

For custom similarity, pass a Mojo function returning Float64. It receives
the four borrowed membership matrices in the order `a_rows, a_columns,
b_rows, b_columns` and the two bicluster indices `i, j`. The caller can read
rows by logical index, which also supports strided matrices without
allocating temporary indicator vectors. A callback may compare different
grid sizes. NaN and positive infinity raise `ValueError:`. Negative infinity
excludes that pair and raises `ValueError:` if there is no complete matching
of the smaller set.

To check consensus scores and the fitted coclustering composition, assemble
the current sources with the locked toolchain and run the pinned oracle.

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/consensus_score.mojo -o builds/metrics/consensus_score
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tests/metrics/consensus_score_parity.py builds/metrics/consensus_score
```

## Validation

Use the locked Mojo 1.0.0 / MAX 26.5.0 toolchain and a Python environment
with the pinned scikit-learn build.

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -I builds/deps tests/metrics/clustering.mojo -o builds/metrics/clustering
mojo build -I builds/deps tests/metrics/clustering_information.mojo -o builds/metrics/clustering_information
mojo build -I builds/deps tests/metrics/clustering_centroids.mojo -o builds/metrics/clustering_centroids
mojo build -I builds/deps tests/metrics/scorer.mojo -o builds/metrics/scorer
python tests/metrics/clustering_parity.py builds/metrics/clustering builds/metrics/scorer
python tests/metrics/clustering_information_parity.py builds/metrics/clustering_information builds/metrics/scorer
python tests/metrics/clustering_centroids_parity.py builds/metrics/clustering_centroids
```

The comparator verifies the installed oracle source against the pinned
scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Counts and
shapes are compared exactly. The Float64 comparison uses absolute tolerance
`1e-14` for rounding in division and square roots. Cases include label
reordering, split and merged clusters, rectangular outputs, epsilon,
strides, invalid inputs, and 100,000-sample cases for integer overflow and
high cluster cardinality. Three GaussianNB cross-validation folds exercise
adjusted Rand through `model_selection.TypedScorer`. See the [reference source](https://github.com/scikit-learn/scikit-learn/blob/4358542a1bd39af2e7e1cbace8b9fed067473c5b/sklearn/metrics/cluster/_supervised.py).

The information-score comparator uses absolute tolerance `1e-13`, relaxed
to `5e-12` for the repeated 1,870-sample fixture to account for cancellation
in the reference's log-factorial calculation. It covers all four
normalizers, empty and constant partitions, independence, reversed and
strided inputs, precomputed counts with a zero margin, and 100,000 distinct
labels. Three GaussianNB cross-validation folds exercise adjusted mutual
information through `model_selection.TypedScorer`.

The centroid comparator uses absolute tolerance `1e-14` and relative
tolerance `1e-13` for Float64 reduction order. It uses relative tolerance
`2e-6` for Float32 inputs because the native path widens the full calculation.
Cases cover singleton clusters, coincident centroids, near-zero scatter
and separation, integer features, string and fractional labels, reversed
views, and invalid inputs. See the [reference source](https://github.com/scikit-learn/scikit-learn/blob/4358542a1bd39af2e7e1cbace8b9fed067473c5b/sklearn/metrics/cluster/_unsupervised.py).

## Named partition scorers

Use `moxie.metrics.get_scorer[Estimator]("adjusted_rand_score")` or
`check_scoring(estimator, scoring="adjusted_rand_score")` to compare reference
labels with a fitted estimator's `predict(X)` assignments. The registry also
includes `rand_score`, `fowlkes_mallows_score`, `homogeneity_score`,
`completeness_score`, `v_measure_score`, `mutual_info_score`,
`adjusted_mutual_info_score`, and `normalized_mutual_info_score`.
These names use the default metric options and raise `TypeError:` when
score metadata supplies sample weights, matching scikit-learn.

The typed scorer takes reference labels in the estimator's prediction type.
It accepts the rank-one representations above and also accepts lists of
Int32, Int64, Float32 or Float64 by converting them to rank-one arrays. Use an
adapter specialized on `ClassificationScorer[Estimator]` with the matching
target type to pass a name to `cross_val_score` or a list of names to
`cross_validate`. For a predictor fitted without reference labels, use a
typed fit adapter that ignores the training labels and retains the held-out
labels for scoring. See the [scorer registry checks](classification.md#validation).

## Silhouette coefficients

Use `silhouette_samples(X, labels)` for one coefficient per row and
`silhouette_score(X, labels)` for the mean. Both imports are available from
`moxie.metrics` and `moxie.metrics.cluster`. The score uses two or more
clusters, with fewer clusters than evaluated rows. Singleton clusters and
rows with zero mean distance to both their own and nearest other cluster
receive zero.

The dense inputs are finite rank-two Float32, Float64, or integer feature
arrays and the same rank-one label types supported by the other clustering
metrics. The string `metric` accepts `"euclidean"` (default), `"l2"`,
`"sqeuclidean"`, `"manhattan"`, `"l1"`, `"cityblock"`, `"cosine"`,
`"chebyshev"`, and `"minkowski"`. Minkowski accepts a positive keyword-only `p`
(default 2). For `metric="precomputed"`, provide a square distance matrix
with nonnegative entries and a zero diagonal. Floating diagonals allow
100 machine epsilons, as in scikit-learn. Other metric names raise an error.

Both functions also accept the [native pairwise callback](pairwise.md#custom-distances)
as `metric`. The callback receives the feature array as both operands and
original row indices even when scoring a random subset. It should compute a
finite, nonnegative, symmetric distance. Its diagonal values contribute to the
within-cluster sum, as in scikit-learn. Callbacks should be deterministic and
side-effect-free because the reducer evaluates each row independently.

`silhouette_score` supports optional `sample_size` and `random_state`.
Sampling selects a seeded permutation prefix and uses the selected rows and
labels, plus the corresponding columns for precomputed distances. The seed
can be an integer, a borrowed mutable `moxie.utils._random.RandomState`, or omitted
to use the shared process stream. The stream advances only when sampling.
The per-row results use `NDArray[DType.float64]` for all input dtypes so the
return type stays fixed when the metric is chosen at runtime.

The reducer uses one row of per-cluster sums for named and custom metrics.
Numax and NuMojo expose no row-pair metric suitable for this traversal.
Named metrics borrow the neighbor engine's stride-aware `Metric.distance`.
The reducer avoids allocating a full pairwise distance matrix. The parity runner
`tests/metrics/silhouette_parity.py` checks seeded subsets, precomputed
matrices, strided views, callback diagonals and failures, and typed
cross-validation scoring. It allows
`2e-6` absolute and relative error where scikit-learn rounds intermediate
results to Float32 and `1e-13` for the tested Float64 paths.

After assembling the current sources, run with locked Mojo and the pinned
scikit-learn Python environment. [Assembly command](pairwise.md#validation)

```bash
mkdir -p builds/metrics/silhouette-check
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/silhouette.mojo -o builds/metrics/silhouette-check/silhouette
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/metrics/scorer.mojo -o builds/metrics/silhouette-check/scorer
python tests/metrics/silhouette_parity.py builds/metrics/silhouette-check/silhouette builds/metrics/silhouette-check/scorer
```
