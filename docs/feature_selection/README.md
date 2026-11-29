# Feature selection

Moxie owns all 19 reference exports under `moxie.feature_selection`, along with
native scorer, parameter, result and adapter types. See [API coverage](api-surface.md),
[usage and limits](scope.md), and [extension contracts](plumbing.md).

Sources live in `src/moxie/feature_selection`, tests in `tests/feature_selection`,
and examples in `examples/feature_selection.mojo` and `examples/feature_selection/`.
The previous family checkout is retired; consumers must remove its module and
export contributions and use Moxie's current dependency manifests.

The [Titanic release-highlight notebook](../../notebooks/release_highlights/plot_release_highlights_1_1_0.ipynb)
checks the feature names emitted by a mixed-column preprocessor and
`SelectKBest` in the order used by the fitted logistic regression coefficients.
The [SVM–ANOVA notebook](../../notebooks/svm/plot_svm_anova.ipynb) checks
stratified cross-validation and grid search over a pipeline with
`SelectPercentile`, `StandardScaler`, and `SVC`.
The [Pipeline ANOVA SVM notebook](../../notebooks/feature_selection/plot_feature_selection_pipeline.ipynb)
checks held-out predictions and classification reports from
`make_pipeline(SelectKBest(...), LinearSVC[Int]())`. It reads the fitted
coefficients through `step[-1]()` and uses `step[0]().inverse_transform(...)`
to place them in the original feature space.
The [Iris FeatureUnion notebook](../../notebooks/pipeline/plot_feature_union.ipynb)
uses a list-target `SelectKBest` alongside PCA in a FeatureUnion that feeds
SVC, and compares the stratified grid search with scikit-learn.
The [digits reduction notebook](../../notebooks/compose/plot_compare_reduction.ipynb)
compares stratified grid searches over PCA, NMF and mutual-information
`SelectKBest` pipelines with `MinMaxScaler` and `LinearSVC`.

Run from Moxie:

```sh
pixi run feature-selection-build
pixi run feature-selection-test
pixi run feature-selection-parity
```

Moxie's root commands also include these checks. Compilation uses a shared lock,
a hard 8 GiB per-process address-space limit and a ten-minute timeout. The
resource-limit and namespace-collision checks are part of the native test command.

## External sources

Trees come from `src/moxie/tree`. Linear models remain in `../moxie-linear_model`,
including its coordinate engine. PCA, IncrementalPCA and the SVD engine are owned by
`families/decomposition` in Moxie. CV and splitters remain in `../moxie-model_selection`.
Nearest-neighbor queries and their transitive spatial trees remain in
`../moxie-neighbors`. Shared dense arrays, labels, random state and linear algebra
retain their current owners. The root assembly uses Moxie's existing
`../.worktrees/mojo-linalg-covariance`; isolated consumers retain `../mojo-linalg`.
Paths in each `DEPENDENCIES.json` are authoritative and consume live sources.

## Reference and limits

The reference is scikit-learn commit
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. License notices are in
`LICENSES/feature-selection-scikit-learn.txt`. Each parity runner retains its
original extraction/loading method, exact comparisons and numerical tolerances.
Variance and univariate checks execute extracted reference bodies with independent
validation helpers; they do not exercise the full sklearn validation pipeline.
SelectFromModel and RFE checks combine extracted reference logic with independent
helpers, including analytic orthogonal Lasso/ElasticNet solutions. Incremental,
CV and classifier runners load recorded reference classes in version-checked
Python environments. Each runner records its precise comparison scope.

SelectFromModel and RFE support typed sample-weight requests from compatible
adapters. Selectors offer native table output and supported fit warnings are
recorded on the estimator. Sparse inputs remain deferred. Python reflection
and process-wide warning emission are outside the native API. Numerical stress
cases and broader custom adapter compatibility remain incomplete. Mutual
information can evaluate feature columns in parallel while preserving random
traversal and input ownership.
