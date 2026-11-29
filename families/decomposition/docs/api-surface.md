# Public API surface

The reference is local scikit-learn
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Public imports come from the single
namespace assembled by Moxie's root `DEPENDENCIES.json` and `tools/family.py`.
The family and engine export manifests name each module's owner.

| Public API | Implemented modes and native adaptations |
| --- | --- |
| PCA | [Dense solvers, whitening, covariance and scores](pca.md) |
| IncrementalPCA | [Dense fit/partial_fit and inference](incremental_pca.md) |
| TruncatedSVD | [Randomized and dense-exact arpack](truncated_svd.md) |
| FactorAnalysis | [EM, rotations and scores](factor_analysis.md) |
| FastICA, fastica | [Whitening and parallel/deflation ICA](fastica.md) |
| NMF, MiniBatchNMF, non_negative_factorization | [Dense CD/MU and online updates](nmf.md) |
| LatentDirichletAllocation | [Batch/online variational Bayes and scores](lda.md) |
| KernelPCA | [Named/precomputed kernels and learned inverse maps](kernel_pca.md) |
| SparseCoder, sparse_encode | [Threshold, Lasso CD, OMP, LARS and Lasso LARS coding](sparse_coding.md) |
| DictionaryLearning, dict_learning | [Batch dense dictionary factorization](dictionary.md) |
| MiniBatchDictionaryLearning, dict_learning_online | [Online dense dictionary factorization and partial fit](online_dictionary.md) |
| SparsePCA, MiniBatchSparsePCA | [Dense sparse loadings, ridge projection and reconstruction](sparse_pca.md) |

The family also exports randomized_svd from its shared SVD engine and typed
parameter/result records for implemented estimators. Capability traits remain
in `_base`; numerical storage and generic estimator contracts remain external
foundation-owned dependencies.

Estimators use typed NuMojo inputs and parameter records. Fit and set_params
mutate in place. Estimators own their learned array fields. See each guide for
exact dtypes, defaults, validation, clone and unsupported settings. Python
reflection, metadata routing and pandas output are not implemented.

Every implemented estimator declares the shared `FeatureNamesOut` and
`InputFeatureCount` traits (`moxie._feature_metadata`), so it works as a
`moxie.pipeline` `Pipeline` transformer and as a `FeatureUnion`/`make_union`
branch, with sklearn's `<step>__<name>` output names and `n_features_in_()`
delegation; `get_n_features_in()` raises before fit. Call
`moxie.model_selection.cross_val_score(estimator, X)` to use the default score
on PCA, FactorAnalysis or LatentDirichletAllocation. For PCA grid search,
pass a `DenseUnsupervisedSearchAdapter[PCA[dtype], dtype, Int]` to
`GridSearchCV`. Its typed parameter function applies each candidate's
`n_components` and rejects unknown keys. Call `search.fit(X, None)` to
fit without targets. The adapter defaults to the estimator's own `score(X)`
and five unshuffled folds.

Pass a configured splitter directly to targetless scoring. For example,
`cross_val_score(fa, X, cv=GroupKFold(3), groups=group_ids.copy())` scores
FactorAnalysis on held-out groups. Import `GroupKFold` from
`moxie.model_selection` and pass group IDs as a rank-one Int64 NuMojo array.
To stratify folds while keeping PCA fitting targetless, pass
`cv=StratifiedKFold(3), split_target=labels.copy()` with Int64 labels.

`tests/test_composition.mojo` covers PCA regression/classification
pipelines, a PCA + TruncatedSVD union, clone with nested `set_params`, and the
PCA/FactorAnalysis log-likelihood `cross_val_score` from
`plot_pca_vs_fa_model_selection.py`. It also covers a transformer-only
`make_pipeline(StandardScaler(), PCA())` and three-step principal-component
regression with `make_pipeline(StandardScaler(), PCA(n_components=2), LinearRegression())`.
The [three-argument factory](../../../docs/pipeline/sequential.md#factories)
stores PCA and LinearRegression in a typed tail pipeline.

For a three-step unsupervised pipeline ending in PCA, pass the pipeline
directly to `cross_val_score(pipeline, X)` to score the PCA on the transformed
test folds. Use the pipeline type as the estimator parameter of
`DenseUnsupervisedSearchAdapter` for grid search. Its parameter function can
map `pca__n_components` to the flat step named `pca` using
`get_flat_step_params` and `set_flat_step_params`. See the
[targetless CV driver](../tests/unsupervised_cv/driver.mojo) for the typed
parameter function and the `GridSearchCV` call.

From the repository root, run
`pixi run python families/decomposition/tools/family.py unsupervised-cv-check`
to compile the composition contracts and compare targetless CV and grid
search for standalone PCA and the three-step PCA pipeline against pinned
scikit-learn. The checks cover default, integer and explicit folds,
configured shuffled, grouped and stratified splitters,
candidate order and ranking, fitted-state isolation and refitting the best
PCA rank on all rows. Score and transform comparisons
allow relative and absolute differences of `3e-4` for Float32 and `2e-8`
for Float64 because the SVD and reductions use different kernels.

The historical scaffold locks and the original LDA diagnostic child are under
`provenance/`. The current LDA implementation lives in the family module `_lda.mojo`.

Use `pixi run test` for package compilation, native contracts, examples and two
isolated consumers. Use `pixi run parity` for differential checks. Current tested
scope and sparse exclusions are in [scope.md](scope.md).
