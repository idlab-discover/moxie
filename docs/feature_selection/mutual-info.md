# Mutual-information feature scores

`mutual_info_classif` and `mutual_info_regression` return an owned Float64
vector with one nonnegative score per feature, in input column order. Scores
are measured in nats. Each feature is scored independently; these functions do
not evaluate a combined subset or supply p-values.

```mojo
from moxie.feature_selection import mutual_info_classif, DiscreteFeatures
from moxie.feature_selection import MutualInfoScorer, SelectKBest

# X: mutable NuMojo Float32/Float64 matrix; y: numeric target vector.
var scores = mutual_info_classif(X, y, random_state=42)
var selector = SelectKBest(
    MutualInfoScorer[DType.float64](random_state=42), k=2
)
selector.fit(X, y.copy())
var selected = selector.transform(X)
```

Use `MutualInfoScorer(classification=False, ...)` for regression. It also works
with SelectPercentile and GenericUnivariateSelect's count/percentile modes.
P-value policies reject its absent p-values. Scorer configuration is copied on
clone; ordinary selector fitting replaces learned scores and selection state.
Transform and inverse_transform use the existing SelectionState implementation.

Both functions have these keyword defaults:

| Parameter | Default and behavior |
| --- | --- |
| `discrete_features` | `DiscreteFeatures(String("auto"))`, all continuous for dense X; accepts tagged Bool, List[Bool] mask or List[Int] column indices, including negative indices |
| `n_neighbors` | 3; positive integer, bounded by available samples for continuous/continuous estimation; mixed estimation caps it within each repeated label |
| `copy` | True; False overwrites continuous Float64 columns with scaled, jittered values; Float32 features are widened into independent Float64 storage |
| `random_state` | None, the shared process RandomState stream; an integer repeats the legacy NumPy sequence, or pass a mutable shared RandomState to advance it |
| `n_jobs` | None or 1 runs serially. Positive integers cap worker count. Negative integers count back from the logical CPU count, with -1 using all logical CPUs. Workers are bounded by the number of feature columns and at least one is used. Zero raises. |

`MutualInfoScorer` exposes these options except `copy`: it always preserves its
borrowed input. Its `classification` parameter defaults to True and its
`random_state` is an optional integer. Mutable-stream configuration for the
scorer is unavailable; the standalone functions accept mutable streams.

The standalone functions require `mut X` because `copy=False` can modify it.
Targets are borrowed and preserved. Features use Float32 or Float64. Regression targets use Float32 or Float64;
classification targets also accept exact Int64 arrays and native
`moxie.utils.multiclass.StringTarget`. Numeric classification labels must be integral.
Standalone functions and `MutualInfoScorer` parameterize feature and target
dtypes independently. Python objects and implicit coercion are unavailable.
Targets may be rank one or a single-column matrix. Both dtypes support strided
input and target arrays; no borrowed aliases escape. Empty arrays, nonfinite
values, incompatible shapes and invalid settings raise descriptive Mojo Errors.
Python warning transport is unavailable, including warnings for continuous
values deliberately marked discrete and single-column targets.

The implementation follows the reference's contingency formula for two discrete
variables, Kraskov estimator for continuous pairs, and Ross estimator for mixed
pairs. Mixed estimation excludes singleton labels; if none remain, it raises.
Continuous variables are scaled without centering and receive small Gaussian
noise in the reference's traversal order before feature scores are evaluated.
Parallel feature evaluation uses native MAX CPU threads. With the same seed and
input it preserves column order, scores, random-state advancement and
`copy=False` updates. If several columns fail, the first failing column in
input order determines the reported error. Integer digamma terms are evaluated
using harmonic numbers because Euler's constant cancels from the MI formulas.
Scaling reuses the preprocessing family's NumPy-order pairwise sum in the
feature or target working dtype. Neighbor counts change discontinuously at
ties, so the tested agreement does not establish parity on all extreme inputs.

Nearest/radius queries use the neighbors family's native spatial-tree and
brute-force engines. For a mixed continuous/discrete score, the reference's
Euclidean self-query switches to brute force when the local neighbor count
reaches half the label count rounded down. Moxie supplies that branch with a
one-dimensional metric that evaluates the reference's squared-distance
expression in the same order. The ordinary Euclidean metric and Numax dot
product do not specify that order. Its rounding matters because the radius is
moved one representable step toward zero before counting marginal neighbors.
For Float32 regression targets, the brute-force query ranks squared distances
in Float64 and computes their square roots in Float32 before the radius step.
The metric reuses the streaming top-k query and avoids a pairwise distance
matrix. The measured scores can therefore depend on the reference build's
floating-point behavior at the neighbor boundary. This implementation targets
moderate data sizes. Sparse inputs remain explicitly deferred.

The MI parity harness checks exact serial and parallel agreement, then calls
the public estimators from an installed build of scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. It verifies the installed Python
sources for mutual information, nearest neighbors and scaling against the
pinned checkout. Run the check from the repository root with the locked Mojo
environment after assembling the live dependencies. The existing
`ensemble-prepare-oracle` task builds the pinned scikit-learn wheel.

```sh
oracle_site="$(families/ensemble/builds/oracle-env/bin/python -c 'import site; print(site.getsitepackages()[0])')"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$oracle_site" \
  python -u tests/feature_selection/parity_mutual_info.py
```

It compares classification/regression, all three estimator paths, neighbor
counts, Float32/Float64, ties, constants, singleton labels, mixed masks, negative
strides, independently typed targets and `copy=False` buffers. Bounded-fixture
tolerance is rtol=1e-11, atol=2e-12; this accommodates summation order, not general
statistical estimation error. Native contracts separately test validation, RNG
streams, ownership, repeat fitting, cloning and selector composition.

References: [Kraskov et al.](https://arxiv.org/abs/cond-mat/0305641),
[Ross](https://doi.org/10.1371/journal.pone.0087357), and the local
`sklearn/feature_selection/_mutual_info.py` and its tests.

Native label examples for selector adapters:

```mojo
# Float32 features with Float64 targets (classification or regression).
var numeric = MutualInfoScorer[DType.float32, DType.float64](random_state=7)
# Exact integer class identities, even above 2**53.
var integers = MutualInfoScorer[DType.float32, DType.int64](random_state=7)
# Import StringTarget from moxie.utils.multiclass.
var strings = MutualInfoScorer[DType.float32, target_type=StringTarget](random_state=7)
# Native list labels shared with a classifier in a Pipeline.
var string_list = MutualInfoScorer[target_type=List[String]](random_state=7)
```

The shared label engine encodes classes before MI converts class IDs to Float64.
Both standalone random-state overloads accept native array and StringTarget
labels. In the scorer adapter, set `target_type` to `List[String]`,
`List[Int]`, or `List[Scalar[target_dt]]` to share a typed list with a
pipeline estimator. The scorer materializes the list in rank-one storage
without changing its class identities. Regression requires Float32 or Float64
targets, including lists of those scalars.
SelectKBest, SelectPercentile and GenericUnivariateSelect ranking modes work
with these scorers. SelectFpr, SelectFdr, SelectFwe and GenericUnivariateSelect's
p-value modes raise when support or a transform is requested, because MI does
not supply p-values. Fitting still records the MI scores.

`tests/feature_selection/parity_labels.py` adds native string/Int64 comparisons against the pinned
reference, including native lists, continuous and discrete feature estimators,
both seeded random-state overloads, exact masks and clone fitting.
Pass `--list-targets-only` to run the list classification cases by themselves.
`tests/feature_selection/parity_mutual_info.py` also compares scores for
floating-point regression lists. Native contracts cover invalid targets,
refitting, and a SelectKBest pipeline with a string-label LinearSVC.
