# Cross-cutting public API

scikit-learn users import several modules outside the estimator families:
`sklearn.base`, `sklearn.metrics`, `sklearn.utils`, `sklearn.datasets`,
`sklearn.inspection` and `sklearn.exceptions`. This page describes the native
entry points. The [coverage map](../api-coverage/shared_surface.md) records
individual APIs and remaining gaps against the reference revision in
[interfaces](interfaces.md). Estimator families document their own modules.

## `sklearn.base`

| Reference | Moxie | Status |
| --- | --- | --- |
| `clone(estimator, *, safe=True)` | `moxie.base.clone[E: BaseEstimator](estimator)` | Adapted: typed; there is no `safe=False` deep-copy fallback for non-estimators |
| `BaseEstimator` | `moxie.base.BaseEstimator` trait | Adapted: typed `Params` for `get_params`/`set_params` (see [interfaces](interfaces.md)); no repr, HTML repr, `_get_param_names` or metadata routing |
| `ClassifierMixin`, `RegressorMixin` | traits of the same names | Adapted: `score` is accuracy / R² and takes optional typed weights |
| `ClusterMixin`, `DensityMixin`, `OutlierMixin`, `TransformerMixin` | traits of the same names | Adapted: `fit_transform` is the separate `FitTransformer` trait; `OutlierMixin` has no default `fit_predict`; no `set_output` |
| `OneToOneFeatureMixin`, `ClassNamePrefixFeaturesOutMixin` | family `get_feature_names_out` methods, `moxie._feature_metadata.FeatureNamesOut` | Adapted: each estimator implements the naming rule itself |
| `MetaEstimatorMixin`, `MultiOutputMixin` | none | Deferred: they only set Python tags, which are outside the scaffold |
| `BiclusterMixin` | none | Deferred with the cluster family's biclustering estimators |
| `is_clusterer` | `moxie.base.is_clusterer` | Uses `ClusterIdentity`, including frozen clusterers and unsupervised pipelines with a clusterer as the final step |
| `is_classifier`, `is_regressor`, `is_outlier_detector` | Functions of the same names in `moxie.base` | Accept a native `BaseEstimator` instance and query its compile-time mixin conformance. Supervised Pipeline follows its final estimator for classifier and regressor mixins, including through nesting. |

## `sklearn.utils` and `sklearn.utils.validation`

| Reference | Moxie | Status |
| --- | --- | --- |
| `check_random_state` | `moxie.utils.check_random_state` in the assembled package | Accepts None, Int, Optional[Int] or a mutable `moxie._random.RandomState`. The handle owns a seeded stream, borrows a supplied stream or leases the process stream. See [random](../shared/random/docs/random.md). |
| `check_is_fitted(estimator, attributes=None, *, msg=None, all_or_any=all)` | `moxie.utils.check_is_fitted(estimator, msg=None)` | Calls `__sklearn_is_fitted__`. The message begins with `NotFittedError:`. Pass `msg=String("Fit %(name)s first.")` for a custom message. |
| `shuffle`, `resample` | none; `RandomState.permutation`/`shuffle` give the same index stream for one array | Deferred |
| `compute_class_weight`, `compute_sample_weight` | family-private helpers (ensemble, linear_model) | Deferred as public functions |
| `check_array`, `check_X_y`, `column_or_1d`, `check_consistent_length`, `type_of_target`, `unique_labels` | family validation helpers; `moxie._labels.type_of_target` | Deferred as public functions; each estimator validates its typed inputs |
| tags, `metadata_routing` | `moxie.base.get_tags`, `moxie.metadata_routing` | Optional typed tag and per-method request contracts in [interfaces](interfaces.md). |
| `Bunch`, `all_estimators`, `estimator_html_repr`, `murmurhash3_32`, `gen_batches`, `gen_even_slices` | none | Deferred |

Fitted-state checks use the estimator's explicit hook. The native API has no
dynamic `attributes` lookup or `all_or_any` argument. Default and custom
messages use the reflected native struct name without type parameters.
Custom messages substitute every literal `%(name)s` and leave other text
unchanged. Estimator-specific inference methods define their own errors.

## `sklearn.metrics`

[Dense classification metrics](metrics/classification.md) are available from
`moxie.metrics`. The module exports agreement scores, confusion matrices,
balanced accuracy, Matthews correlation, class likelihood ratios, precision,
recall, F1, F-beta, Jaccard similarity, hinge loss, per-label precision/recall/F-score/support,
and text and typed classification reports.
These functions support sample weights. [Dense regression metrics](metrics/regression.md)
include R², explained variance, mean and median absolute error, mean squared
error, root mean squared error, and maximum error. Scalar metrics can be called
from a `moxie.model_selection.TypedScorer`.

Estimator `score` methods provide accuracy for `ClassifierMixin`, R² for
`RegressorMixin`, and estimator-specific scores for other families.
[Model selection](../families/model_selection/docs/plumbing.md) uses typed
scorer structs. `get_scorer` and `get_scorer_names` expose the
dense scorer registry, which includes [classification scores](metrics/classification.md#named-classification-scorers),
[regression scores](metrics/regression.md#model-selection), and
[clustering agreement scores](metrics/clustering.md#named-partition-scorers).
The returned `NamedScorer` implements `TypedScorer`.
[Custom scorers and scoring checks](metrics/classification.md#custom-scorers-and-scoring-checks)
are available through `make_scorer` and `check_scoring`, with typed
multimetric groups for cross-validation and search. Families also retain their
private metric helpers. `moxie.calibration.calibration_curve` remains in the
calibration module.

[Dense log loss](metrics/log_loss.md), [Brier scores](metrics/brier.md), and
[dense ranking metrics](metrics/ranking.md)
are also available, including confusion counts at score thresholds, ROC AUC
and average precision for multiclass and multilabel targets, multilabel
coverage error, label ranking average precision, label ranking loss, and
discounted and normalized discounted cumulative gain.
[Dense clustering metrics](metrics/clustering.md) covers
contingency and pair confusion matrices, Rand and adjusted Rand scores, and
Fowlkes–Mallows, mutual information and its normalized and adjusted variants,
homogeneity, completeness, V-measure, Calinski–Harabasz, Davies–Bouldin,
and silhouette coefficients. [Dense pairwise distances](metrics/pairwise.md)
include Euclidean, Manhattan, cosine, haversine and missing-aware Euclidean,
plus matching-row Euclidean, Manhattan and cosine distances.
[Dense pairwise kernels](metrics/pairwise.md#kernel-matrices) include the eight
named kernels, string dispatch, precomputed matrices, and native callbacks.
[Bicluster consensus](metrics/clustering.md#bicluster-consensus) uses Jaccard
similarity or a typed callback. The [confusion matrix display](metrics/classification.md#confusion-matrix-display)
and the binary [ROC](metrics/ranking.md#roc-curve-display),
[precision-recall](metrics/ranking.md#precision-recall-display), and
[DET](metrics/ranking.md#det-curve-display) displays render native SVG from
predictions or a fitted classifier. The [prediction error display](metrics/regression.md#prediction-error-display)
plots residuals or actual values against predictions for a single regression
output. Remaining work includes additional pairwise distances and silhouette
options, plus multi-curve and cross-validation displays.

## `sklearn.datasets`

There is no `moxie.datasets` module. Bundled loaders (`load_iris`,
`load_digits`, ...), generators (`make_classification`, `make_blobs`,
`make_moons`, ...), svmlight I/O and network fetchers are deferred. Tests and
notebooks load data in Python and share it as NumPy files.

## `sklearn.inspection`

There is no `moxie.inspection` module. `permutation_importance`,
`partial_dependence`, `PartialDependenceDisplay` and `DecisionBoundaryDisplay`
are deferred. Forest and tree impurity importances remain estimator attributes.

## `sklearn.exceptions`

Errors are Mojo `Error` values whose message starts with the Python class
name, for example `NotFittedError:` or `ValueError:` (see
[interfaces](interfaces.md)). There are no exception or warning classes.
Warnings such as `ConvergenceWarning` are emitted by each family, as stderr
messages or recorded warning lists; their family docs describe them.
Estimators adopting the shared [fit warning contract](interfaces.md#fit-warnings)
record reference categories and messages as `moxie.warnings.FitWarning` values.
