# Dense clustering agreement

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

Each partition is a rank-one NuMojo `NDArray` of Int64, Float32, or Float64,
a rank-one `moxie._labels.StringTarget`, a `List[Int]`, or a `List[String]`.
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

## Validation

Use the locked Mojo 1.0.0 / MAX 26.5.0 toolchain and a Python environment
with the pinned scikit-learn build.

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -I builds/deps tests/metrics/clustering.mojo -o builds/metrics/clustering
mojo build -I builds/deps tests/metrics/scorer.mojo -o builds/metrics/scorer
python tests/metrics/clustering_parity.py builds/metrics/clustering builds/metrics/scorer
```

The comparator verifies the installed oracle source against the pinned
scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Counts and
shapes are compared exactly. The Float64 comparison uses absolute tolerance
`1e-14` for rounding in division and square roots. Cases include label
reordering, split and merged clusters, rectangular outputs, epsilon,
strides, invalid inputs, and 100,000-sample cases for integer overflow and
high cluster cardinality. Three GaussianNB cross-validation folds exercise
adjusted Rand through `model_selection.TypedScorer`. See the [reference source](https://github.com/scikit-learn/scikit-learn/blob/4358542a1bd39af2e7e1cbace8b9fed067473c5b/sklearn/metrics/cluster/_supervised.py).
