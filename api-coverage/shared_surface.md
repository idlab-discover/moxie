# Shared surface API coverage

Tracker [#31](https://github.com/idlab-discover/moxie/pull/31). Audit baseline Moxie
`2b4bfb19`, with local scikit-learn 1.10.dev0 at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. Coverage follows that checkout's
public exports and API index, plus the tracker-specific helper and composition
cases. The [root manifest](../DEPENDENCIES.json) defines the assembled public
imports. Estimator-specific behavior belongs in the relevant family map.
“Adapted” indicates a supported native contract with a concrete Mojo spelling
or representation difference. “Partial” indicates a reference feature remains
missing. “Open” indicates an absent API. A source/test citation records present
coverage. See [validation](#validation) for what was executed in this checkout.

## Tracker disposition

| Part | Disposition | Remaining acceptance work |
| --- | --- | --- |
| 1. Metrics | **Partial, substantial delivery.** The current assembly covers 82 of 86 pinned root exports within the stated native scope, including the cluster namespace. The two Euclidean aliases are now exported at the pinned root path. | Complete bounded pairwise argmin/chunking, further distance options, and display options with typed native equivalents. Keep sparse and external array backends in their own backlog. |
| 2. Datasets | **Open.** There is no native datasets module. | Decide how to ship licensed assets and a typed result. Port bundled loaders and dense generators against the pinned fixtures and RNG. Network/cache and SVMlight are separate work. |
| 3. Inspection | **Open.** There is no native inspection module. A typed scorer contract now exists. | Start with seeded dense permutation importance using `TypedScorer`, then response and grid adapters for brute partial dependence. Estimator-specific recursion and SVG displays need separate work. |
| 4. Predicates and pipeline | **Delivered for declared native capabilities.** The three missing predicates are public. Supervised Pipeline already declares conditional classifier and regressor mixins in [its owner](../src/moxie/_pipeline_sequential.mojo). `is_clusterer` uses `ClusterIdentity`. [Pinned predicate parity](../tests/shared_surface/parity.py) exercises these paths. | Wrappers with weaker capabilities still differ, including optional-target outlier Pipeline. Define identity independently of inference and score requirements with the wrapper owners. |
| 5. SelfTrainingClassifier | **Partial, delivered within #28 scope.** `95421e2b` adds conditional conformance for predicting and scoring adapters in [the estimator](../families/semi_supervised/src/moxie/semi_supervised/_self_training.mojo). | [The semi-supervised map](semi_supervised.md) covers adapter-specific contracts and follow-ups. Predict-only adapters still lack `ClassifierMixin`, whose shared contract requires scoring. Decouple identity from capability if the owner needs to classify those wrappers before scoring support. |
| 6. Public utilities | **Partial.** The assembled `moxie.utils` now exports RNG normalization. Fitted-state validation is public and the target-kind engine is private. | Add typed aligned-array resampling and weighted sampling tests, reusable dense validation with explicit shape/dtype policies, then class/sample weighting with pinned parity. |
| 7. Errors and warnings | **Partial.** The public fitted-state check now accepts custom messages and uses the native estimator name. Warnings have per-estimator records where supported. | Dynamic arbitrary attribute tests need a separate explicit typed capability. Typed error values and a warning delivery policy need a shared decision. |
| Cross-family #20 part 1 | **Owner follow-up.** Root acceptance is tracked by #20. | Run root build/test at that owner. This audit uses scoped binaries. |

The historical report's 208-row totals and blanket metrics absence describe the
October verification. Delivery reports `output/ticket-run-20261125/31-*/result.json`
locate later probes, including the final Int32 scoring slice. The earlier
`moxie-ticket-31` checkout was clean at `276ee400`, an ancestor of this audit
baseline. A path-limited Git diff for metrics, base, utils and their tests
showed no difference at the audit baseline. No interrupted
changes remained to recover. The requested implementation PR list was empty.
The October local predicate patch is historical evidence. Its Pipeline
conformances are already present, and its proposed clusterer predicate would
discard the current `ClusterIdentity` contract.

## Base estimators

| `sklearn.base` name | Status | Current source, evidence and boundary |
| --- | --- | --- |
| `BaseEstimator` | Adapted | [base.mojo](../src/moxie/base.mojo), [core contracts](../tests/test_contracts.mojo). Typed trait with associated `Params` and explicit fitted-state hook. |
| `BaseEstimator.get_params` | Adapted | [base.mojo](../src/moxie/base.mojo), [core contracts](../tests/test_contracts.mojo). Typed record with estimator-owned deep handling. Python signature reflection is absent. |
| `BaseEstimator.set_params` | Adapted | [base.mojo](../src/moxie/base.mojo), [core contracts](../tests/test_contracts.mojo), [fluent contracts](../tests/test_fluent.mojo). Mutates and returns a borrow. Nested configuration is typed, with no universal heterogeneous keyword map. |
| `BaseEstimator.__sklearn_clone__` | Adapted | [base.mojo](../src/moxie/base.mojo), [core contracts](../tests/test_contracts.mojo). Estimator hook normally creates an unfitted value. Frozen delegates its own fitted-copy semantics. |
| `BaseEstimator.__sklearn_is_fitted__` | Adapted | [base.mojo](../src/moxie/base.mojo), [core contracts](../tests/test_contracts.mojo). Required explicit hook on the native trait. Python also discovers attributes or looks at `requires_fit` tags. |
| `BaseEstimator.__sklearn_tags__` | Partial | [base.mojo](../src/moxie/base.mojo), [calibration tag parity](../tests/calibration/check_tags.py). Optional provider covers selected input and target fields. Full tags need typed fields and adoption across estimators. |
| `BaseEstimator.get_metadata_routing` | Partial | [metadata_routing.mojo](../src/moxie/metadata_routing.mojo), [routing parity](../tests/frozen/compare_metadata_routing.py). Method-specific typed requests exist. No universal route graph traversal. |
| `BaseEstimator.__repr__ / _repr_html_` | Open | Python repr machinery has no shared display contract. Establish a native estimator formatting protocol before porting it. |
| `clone` | Adapted | [base.mojo](../src/moxie/base.mojo), [core contracts](../tests/test_contracts.mojo). Typed estimator cloning and no Python `safe=False` object/container deepcopy fallback. |
| `ClassifierMixin` | Adapted | [base.mojo](../src/moxie/base.mojo), [kind contracts](../tests/test_estimator_kinds.mojo). Requires fit, predict and typed weighted-score capability. Concrete estimators implement accuracy and tags separately. |
| `RegressorMixin` | Adapted | [base.mojo](../src/moxie/base.mojo), [kind contracts](../tests/test_estimator_kinds.mojo). Requires fit, predict and typed weighted-score capability. Concrete estimators implement R² themselves. |
| `ClusterMixin` | Adapted | [base.mojo](../src/moxie/base.mojo), [kind contracts](../tests/test_estimator_kinds.mojo). Requires native `fit_predict` and extends `ClusterIdentity`; unseen-data prediction is a separate capability. |
| `DensityMixin` | Adapted | [base.mojo](../src/moxie/base.mojo), [kind contracts](../tests/test_estimator_kinds.mojo). Typed score and score_samples, with aggregation defined by the estimator. |
| `OutlierMixin` | Adapted | [base.mojo](../src/moxie/base.mojo), [kind contracts](../tests/test_estimator_kinds.mojo). Fit, prediction and decision capabilities. Estimators supply their training-label API instead of inheriting a default fit_predict. |
| `TransformerMixin` | Adapted | [base.mojo](../src/moxie/base.mojo), [fluent contracts](../tests/test_fluent.mojo). Transform, training transform and configurable output use separate traits. Native labeled containers replace pandas/polars output. |
| `OneToOneFeatureMixin` | Partial | [feature metadata](../src/moxie/_feature_metadata.mojo), [feature metadata contracts](../tests/tree/test_metadata.mojo). Concrete estimators implement typed feature naming. No automatic universal ancestor. |
| `ClassNamePrefixFeaturesOutMixin` | Partial | [feature metadata](../src/moxie/_feature_metadata.mojo), [Nystroem contracts](../tests/kernel_approximation/nystroem/contracts.mojo). Concrete implementations supply names and width. A reusable shared naming mixin would require typed dimensions. |
| `BiclusterMixin` | Open | Biclustering estimators are deferred by the cluster owner. Add row/column masks and get_submatrix with those estimators. |
| `MetaEstimatorMixin` | Open | Python marker has no generic typed equivalent. A native composition identity contract would need consumers. |
| `MultiOutputMixin` | Partial | [base.mojo](../src/moxie/base.mojo). Optional `TargetTags.multi_output` covers the flag where implemented. No shared mixin sets it automatically. |
| `is_clusterer` | Adapted | [base.mojo](../src/moxie/base.mojo), [pipeline parity](../tests/pipeline/unsupervised_parity.py). Compile-time ClusterIdentity query, including frozen clusterers and optional-target clusterer pipelines. |
| `is_classifier` | Adapted | [base.mojo](../src/moxie/base.mojo), [public predicate probe](../tests/shared_surface/public_api.mojo). Queries ClassifierMixin of a typed BaseEstimator instance. Broader Python identity remains partial because its trait also requires prediction and scoring. |
| `is_regressor` | Adapted | [base.mojo](../src/moxie/base.mojo), [public predicate probe](../tests/shared_surface/public_api.mojo). Queries RegressorMixin of a typed BaseEstimator instance. Broader Python identity remains partial because its trait also requires prediction and scoring. |
| `is_outlier_detector` | Adapted | [base.mojo](../src/moxie/base.mojo), [public predicate probe](../tests/shared_surface/public_api.mojo). Queries OutlierMixin of a typed BaseEstimator instance. Broader Python identity remains partial because its trait also requires prediction and decision_function. |

## Metrics

| `sklearn.metrics` name | Status | Native source and test | Native boundary |
| --- | --- | --- | --- |
| `ConfusionMatrixDisplay` | Partial | [_confusion_display.mojo](../src/moxie/metrics/_confusion_display.mojo), [confusion_matrix_display_parity.py](../tests/metrics/confusion_matrix_display_parity.py) | Native SVG with typed figure and native styling subset. No matplotlib axes or artist options. |
| `DetCurveDisplay` | Partial | [_det_display.mojo](../src/moxie/metrics/_det_display.mojo), [det_curve_display_parity.py](../tests/metrics/det_curve_display_parity.py) | Native binary SVG with styling restrictions, including one curve and no matplotlib axes. |
| `DistanceMetric` | Open | — | Neighbor engine has typed row metrics but no public factory/object with the pinned distance catalog and pairwise interface. Coordinate a facade with that owner. |
| `PrecisionRecallDisplay` | Partial | [_precision_recall_display.mojo](../src/moxie/metrics/_precision_recall_display.mojo), [precision_recall_display_parity.py](../tests/metrics/precision_recall_display_parity.py) | Native binary SVG. No cross-validation constructor or multi-curve plotting. |
| `PredictionErrorDisplay` | Partial | [_prediction_error_display.mojo](../src/moxie/metrics/_prediction_error_display.mojo), [prediction_error_display_parity.py](../tests/metrics/prediction_error_display_parity.py) | Native single-output SVG for actual/predicted or residual plots. No matplotlib artist options. |
| `RocCurveDisplay` | Partial | [_roc_display.mojo](../src/moxie/metrics/_roc_display.mojo), [roc_curve_display_parity.py](../tests/metrics/roc_curve_display_parity.py) | Native binary SVG from estimator or predictions. No cross-validation constructor or multi-curve plotting. |
| `accuracy_score` | Adapted | [_classification.mojo](../src/moxie/metrics/_classification.mojo), [int32_classification_parity.py](../tests/metrics/int32_classification_parity.py) | Agreement uses matching typed label representations and Float64 weights. Dense multilabel is supported. Empty and all-zero-weight inputs raise. |
| `adjusted_mutual_info_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `adjusted_rand_score` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `auc` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [ranking_parity.py](../tests/metrics/ranking_parity.py) | Dense Float32/64 scores and typed labels/weights. Curves use named Float64 arrays and stderr warning text. |
| `average_precision_score` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [ranking_parity.py](../tests/metrics/ranking_parity.py) | Binary, multiclass and multilabel. Use average_precision_score_raw for per-output values. |
| `balanced_accuracy_score` | Adapted | [_confusion.mojo](../src/moxie/metrics/_confusion.mojo), [parity.py](../tests/metrics/parity.py) | Single-label dense targets and Float64 weights. Adjustment uses observed classes. |
| `brier_score_loss` | Adapted | [_brier.mojo](../src/moxie/metrics/_brier.mojo), [brier_parity.py](../tests/metrics/brier_parity.py) | Use Optional[Bool] for scale_by_half, with None for automatic scaling. Float64 score and typed weights. |
| `calinski_harabasz_score` | Adapted | [_clustering_centroids.mojo](../src/moxie/metrics/_clustering_centroids.mojo), [clustering_centroids_parity.py](../tests/metrics/clustering_centroids_parity.py) | Finite dense features and rank-one labels. Accumulation widens to Float64. |
| `check_scoring` | Adapted | [_scorer_factory.mojo](../families/model_selection/src/moxie/model_selection/_scorer_factory.mojo), [scorer_factory_parity.py](../tests/metrics/scorer_factory_parity.py) | Thin callback binds response and options. Named lists and homogeneous typed scorer maps are supported; arbitrary Python callable/kwargs containers are absent. |
| `class_likelihood_ratios` | Adapted | [_confusion.mojo](../src/moxie/metrics/_confusion.mojo), [likelihood_ratios_parity.py](../tests/metrics/likelihood_ratios_parity.py) | Two effective classes. Use a typed positive/negative replacement tuple; warnings go to stderr. |
| `classification_report` | Adapted | [_report.mojo](../src/moxie/metrics/_report.mojo), [parity.py](../tests/metrics/parity.py) | Use classification_report_dict for the typed report. Its rows and optional accuracy have concrete types. Text uses native numeric formatting. |
| `cluster` | Adapted | [manifest](../DEPENDENCIES.json) | Assembled subpackage with native function exports. |
| `cluster.adjusted_mutual_info_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `cluster.adjusted_rand_score` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `cluster.calinski_harabasz_score` | Adapted | [_clustering_centroids.mojo](../src/moxie/metrics/_clustering_centroids.mojo), [clustering_centroids_parity.py](../tests/metrics/clustering_centroids_parity.py) | Finite dense features and rank-one labels. Accumulation widens to Float64. |
| `cluster.completeness_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `cluster.consensus_score` | Adapted | [_bicluster.mojo](../src/moxie/metrics/_bicluster.mojo), [consensus_score_parity.py](../tests/metrics/consensus_score_parity.py) | Dense Boolean membership arrays with Jaccard or a typed callback. Python array interchange is absent. |
| `cluster.contingency_matrix` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `cluster.davies_bouldin_score` | Adapted | [_clustering_centroids.mojo](../src/moxie/metrics/_clustering_centroids.mojo), [clustering_centroids_parity.py](../tests/metrics/clustering_centroids_parity.py) | Finite dense features and rank-one labels. Accumulation widens to Float64. |
| `cluster.entropy` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense partition entropy. Preserves the pinned empty result without Python deprecation warnings. |
| `cluster.expected_mutual_information` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Nonnegative dense Int64 counts. Requires n_samples to equal the count total. |
| `cluster.fowlkes_mallows_score` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `cluster.homogeneity_completeness_v_measure` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `cluster.homogeneity_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `cluster.mutual_info_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `cluster.normalized_mutual_info_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `cluster.pair_confusion_matrix` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `cluster.rand_score` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `cluster.silhouette_samples` | Partial | [_silhouette.mojo](../src/moxie/metrics/_silhouette.mojo), [silhouette_parity.py](../tests/metrics/silhouette_parity.py) | Dense, precomputed and native callbacks with Float64 outputs. String dispatch lacks SciPy-only distances and kwargs such as standardized-Euclidean variance. |
| `cluster.silhouette_score` | Partial | [_silhouette.mojo](../src/moxie/metrics/_silhouette.mojo), [silhouette_parity.py](../tests/metrics/silhouette_parity.py) | Dense, precomputed and native callbacks with Float64 outputs. String dispatch lacks SciPy-only distances and kwargs such as standardized-Euclidean variance. |
| `cluster.v_measure_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `cohen_kappa_score` | Adapted | [_confusion.mojo](../src/moxie/metrics/_confusion.mojo), [cohen_kappa_parity.py](../tests/metrics/cohen_kappa_parity.py) | Dense single-label ordered domains, typed labels and Float64 weights. |
| `completeness_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `confusion_matrix` | Adapted | [_confusion.mojo](../src/moxie/metrics/_confusion.mojo), [parity.py](../tests/metrics/parity.py) | Single-label dense targets and typed ordered labels. Separate integer and floating confusion overloads select the result dtype. |
| `confusion_matrix_at_thresholds` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [threshold_confusion_parity.py](../tests/metrics/threshold_confusion_parity.py) | Returns a typed threshold record. Dense scores/weights and typed labels. |
| `consensus_score` | Adapted | [_bicluster.mojo](../src/moxie/metrics/_bicluster.mojo), [consensus_score_parity.py](../tests/metrics/consensus_score_parity.py) | Dense Boolean membership arrays with Jaccard or a typed callback. Python array interchange is absent. |
| `coverage_error` | Adapted | [_multilabel_ranking.mojo](../src/moxie/metrics/_multilabel_ranking.mojo), [multilabel_ranking_parity.py](../tests/metrics/multilabel_ranking_parity.py) | Dense indicator and score matrices. Float64 reduction and typed sample weights where supported. |
| `d2_absolute_error_score` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `d2_brier_score` | Adapted | [_brier.mojo](../src/moxie/metrics/_brier.mojo), [brier_parity.py](../tests/metrics/brier_parity.py) | Dense typed labels and Float64 weights. Fixed skill-score scaling and stderr warning text. |
| `d2_log_loss_score` | Adapted | [_log_loss.mojo](../src/moxie/metrics/_log_loss.mojo), [d2_log_loss_parity.py](../tests/metrics/d2_log_loss_parity.py) | Dense Float32/64 probabilities. Typed class list and Float64 weights; clipping uses probability dtype. |
| `d2_pinball_score` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `d2_tweedie_score` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `davies_bouldin_score` | Adapted | [_clustering_centroids.mojo](../src/moxie/metrics/_clustering_centroids.mojo), [clustering_centroids_parity.py](../tests/metrics/clustering_centroids_parity.py) | Finite dense features and rank-one labels. Accumulation widens to Float64. |
| `dcg_score` | Adapted | [_discounted_gain.mojo](../src/moxie/metrics/_discounted_gain.mojo), [discounted_gain_parity.py](../tests/metrics/discounted_gain_parity.py) | Dense Float32/64 score arrays and typed weights. Only native ranking options are exposed. |
| `det_curve` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [ranking_parity.py](../tests/metrics/ranking_parity.py) | Dense Float32/64 scores and typed labels/weights. Curves use named Float64 arrays and stderr warning text. |
| `euclidean_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Available at both moxie.metrics and moxie.metrics.pairwise. Dense named path preserves Float32 for two Float32 inputs. No cached X/Y norms. |
| `explained_variance_score` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `f1_score` | Adapted | [_precision_recall.mojo](../src/moxie/metrics/_precision_recall.mojo), [parity.py](../tests/metrics/parity.py) | Dense labels/indicators and Float64 weights. Per-label values use a typed record or a separate raw entry point. |
| `fbeta_score` | Adapted | [_precision_recall.mojo](../src/moxie/metrics/_precision_recall.mojo), [parity.py](../tests/metrics/parity.py) | Dense labels/indicators and Float64 weights. Per-label values use a typed record or a separate raw entry point. |
| `fowlkes_mallows_score` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `get_scorer` | Adapted | [_classification_scoring.mojo](../families/model_selection/src/moxie/model_selection/_classification_scoring.mojo), [scorer_registry_parity.py](../tests/metrics/scorer_registry_parity.py) | get_scorer binds the estimator and weight dtype at compile time. Target and response capabilities are checked by the typed registry. |
| `get_scorer_names` | Adapted | [_classification_scoring.mojo](../families/model_selection/src/moxie/model_selection/_classification_scoring.mojo), [scorer_registry_parity.py](../tests/metrics/scorer_registry_parity.py) | Returns a sorted native list. Score applicability depends on the typed estimator. |
| `hamming_loss` | Adapted | [_classification.mojo](../src/moxie/metrics/_classification.mojo), [parity.py](../tests/metrics/parity.py) | Agreement uses matching typed label representations and Float64 weights. Dense multilabel is supported. Empty and all-zero-weight inputs raise. |
| `hinge_loss` | Adapted | [_hinge_loss.mojo](../src/moxie/metrics/_hinge_loss.mojo), [hinge_loss_parity.py](../tests/metrics/hinge_loss_parity.py) | Dense decision arrays and sorted class labels. Final reduction widens to Float64. |
| `homogeneity_completeness_v_measure` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `homogeneity_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `jaccard_score` | Adapted | [_precision_recall.mojo](../src/moxie/metrics/_precision_recall.mojo), [jaccard_parity.py](../tests/metrics/jaccard_parity.py) | Typed dense labels and indicator matrices. Use jaccard_score_raw for average=None. |
| `label_ranking_average_precision_score` | Adapted | [_multilabel_ranking.mojo](../src/moxie/metrics/_multilabel_ranking.mojo), [multilabel_ranking_parity.py](../tests/metrics/multilabel_ranking_parity.py) | Dense indicator and score matrices. Float64 reduction and typed sample weights where supported. |
| `label_ranking_loss` | Adapted | [_multilabel_ranking.mojo](../src/moxie/metrics/_multilabel_ranking.mojo), [multilabel_ranking_parity.py](../tests/metrics/multilabel_ranking_parity.py) | Dense indicator and score matrices. Float64 reduction and typed sample weights where supported. |
| `log_loss` | Adapted | [_log_loss.mojo](../src/moxie/metrics/_log_loss.mojo), [parity.py](../tests/metrics/parity.py) | Dense Float32/64 probabilities. Typed class list and Float64 weights; clipping uses probability dtype. |
| `make_scorer` | Adapted | [_scorer_factory.mojo](../families/model_selection/src/moxie/model_selection/_scorer_factory.mojo), [scorer_factory_parity.py](../tests/metrics/scorer_factory_parity.py) | Thin callback binds response and options. Named lists and homogeneous typed scorer maps are supported; arbitrary Python callable/kwargs containers are absent. |
| `matthews_corrcoef` | Adapted | [_confusion.mojo](../src/moxie/metrics/_confusion.mojo), [matthews_parity.py](../tests/metrics/matthews_parity.py) | Dense single-label domains with Float64 reduction. |
| `max_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_absolute_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_absolute_percentage_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_gamma_deviance` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_pinball_loss` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_poisson_deviance` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_squared_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_squared_log_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `mean_tweedie_deviance` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `median_absolute_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `metric_at_thresholds` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [threshold_metric_parity.py](../tests/metrics/threshold_metric_parity.py) | Typed callback result and named threshold record. Capture metric options in a closure. Empty/all-zero input raises ValueError. |
| `multilabel_confusion_matrix` | Adapted | [_precision_recall.mojo](../src/moxie/metrics/_precision_recall.mojo), [multilabel_confusion_parity.py](../tests/metrics/multilabel_confusion_parity.py) | Typed dense result. Supports classwise and samplewise indicators; no sparse inputs. |
| `mutual_info_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `nan_euclidean_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Available at both moxie.metrics and moxie.metrics.pairwise. Dense named path preserves Float32 for two Float32 inputs. Borrows inputs and has no copy flag. |
| `ndcg_score` | Adapted | [_discounted_gain.mojo](../src/moxie/metrics/_discounted_gain.mojo), [discounted_gain_parity.py](../tests/metrics/discounted_gain_parity.py) | Dense Float32/64 score arrays and typed weights. Only native ranking options are exposed. |
| `normalized_mutual_info_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `pair_confusion_matrix` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `pairwise.additive_chi2_kernel` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise.check_paired_arrays` | Open | — | Matching-row dispatch privately checks shape and finiteness. Native public validation would need an owned/borrowed result contract. |
| `pairwise.check_pairwise_arrays` | Open | — | Private validation is specific to native dispatch and does not expose a general coercion or ensure_all_finite policy. |
| `pairwise.chi2_kernel` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise.cosine_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Dense nonempty matrices and typed callbacks. Dispatch returns Float64; no general SciPy metric catalog or n_jobs. |
| `pairwise.cosine_similarity` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise.distance_metrics` | Open | — | No public name/function map. Native implementations have different signatures, so define a typed descriptor or name-list API. |
| `pairwise.euclidean_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Dense named path preserves Float32 for two Float32 inputs. No cached X/Y norms. |
| `pairwise.haversine_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Dense nonempty matrices and typed callbacks. Dispatch returns Float64; no general SciPy metric catalog or n_jobs. |
| `pairwise.kernel_metrics` | Open | — | No public kernel name/function map. Native kernels have heterogeneous options and dtype-specialized signatures. |
| `pairwise.laplacian_kernel` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise.linear_kernel` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise.manhattan_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Dense nonempty matrices and typed callbacks. Dispatch returns Float64; no general SciPy metric catalog or n_jobs. |
| `pairwise.nan_euclidean_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Dense named path preserves Float32 for two Float32 inputs. Borrows inputs and has no copy flag. |
| `pairwise.paired_cosine_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Matching nonempty dense row shapes. Built-ins preserve Float32 for two Float32 inputs; typed callbacks return Float64 where supported. |
| `pairwise.paired_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Matching nonempty dense row shapes. Built-ins preserve Float32 for two Float32 inputs; typed callbacks return Float64 where supported. |
| `pairwise.paired_euclidean_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Matching nonempty dense row shapes. Built-ins preserve Float32 for two Float32 inputs; typed callbacks return Float64 where supported. |
| `pairwise.paired_manhattan_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Matching nonempty dense row shapes. Built-ins preserve Float32 for two Float32 inputs; typed callbacks return Float64 where supported. |
| `pairwise.pairwise_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Dense nonempty matrices and typed callbacks. Dispatch returns Float64; no general SciPy metric catalog or n_jobs. |
| `pairwise.pairwise_distances_argmin` | Open | — | No public row/column argmin over generic distance domains. Specify bounded reduction and first-index tie behavior. |
| `pairwise.pairwise_distances_argmin_min` | Open | — | No public combined index/distance result. Share the planned argmin reducer and test both axes. |
| `pairwise.pairwise_distances_chunked` | Open | — | No chunk iterator or reducer callback contract. Define typed chunk results and working-memory behavior. |
| `pairwise.pairwise_kernels` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Eight dense kernels, precomputed and native callbacks. Float64 runtime dispatch; no dense_output or n_jobs switches. |
| `pairwise.polynomial_kernel` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise.rbf_kernel` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise.sigmoid_kernel` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Dense typed inputs and native options. No sparse output or parallel dispatch. |
| `pairwise_distances` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_distances_parity.py](../tests/metrics/pairwise_distances_parity.py) | Dense nonempty matrices and typed callbacks. Dispatch returns Float64; no general SciPy metric catalog or n_jobs. |
| `pairwise_distances_argmin` | Open | — | No public row/column argmin over generic distance domains. Specify bounded reduction and first-index tie behavior. |
| `pairwise_distances_argmin_min` | Open | — | No public combined index/distance result. Share the planned argmin reducer and test both axes. |
| `pairwise_distances_chunked` | Open | — | No chunk iterator or reducer callback contract. Define typed chunk results and working-memory behavior. |
| `pairwise_kernels` | Partial | [pairwise.mojo](../src/moxie/metrics/pairwise.mojo), [pairwise_kernels_parity.py](../tests/metrics/pairwise_kernels_parity.py) | Eight dense kernels, precomputed and native callbacks. Float64 runtime dispatch; no dense_output or n_jobs switches. |
| `precision_recall_curve` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [ranking_parity.py](../tests/metrics/ranking_parity.py) | Dense Float32/64 scores and typed labels/weights. Curves use named Float64 arrays and stderr warning text. |
| `precision_recall_fscore_support` | Adapted | [_precision_recall.mojo](../src/moxie/metrics/_precision_recall.mojo), [parity.py](../tests/metrics/parity.py) | Dense labels/indicators and Float64 weights. Per-label values use a typed record or a separate raw entry point. |
| `precision_score` | Adapted | [_precision_recall.mojo](../src/moxie/metrics/_precision_recall.mojo), [parity.py](../tests/metrics/parity.py) | Dense labels/indicators and Float64 weights. Per-label values use a typed record or a separate raw entry point. |
| `r2_score` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `rand_score` | Adapted | [_clustering.mojo](../src/moxie/metrics/_clustering.mojo), [clustering_parity.py](../tests/metrics/clustering_parity.py) | Dense rank-one numeric or string partitions. No sparse contingency output. |
| `recall_score` | Adapted | [_precision_recall.mojo](../src/moxie/metrics/_precision_recall.mojo), [parity.py](../tests/metrics/parity.py) | Dense labels/indicators and Float64 weights. Per-label values use a typed record or a separate raw entry point. |
| `roc_auc_score` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [ranking_parity.py](../tests/metrics/ranking_parity.py) | Binary, multiclass OvR/OvO and multilabel. Use roc_auc_score_raw for supported per-output cases. |
| `roc_curve` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [ranking_parity.py](../tests/metrics/ranking_parity.py) | Dense Float32/64 scores and typed labels/weights. Curves use named Float64 arrays and stderr warning text. |
| `root_mean_squared_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `root_mean_squared_log_error` | Adapted | [_regression.mojo](../src/moxie/metrics/_regression.mojo), [regression_parity.py](../tests/metrics/regression_parity.py) | Finite dense inputs are widened to Float64. Use output_weight or a separate `*_raw` call where supported. |
| `silhouette_samples` | Partial | [_silhouette.mojo](../src/moxie/metrics/_silhouette.mojo), [silhouette_parity.py](../tests/metrics/silhouette_parity.py) | Dense, precomputed and native callbacks with Float64 outputs. String dispatch lacks SciPy-only distances and kwargs such as standardized-Euclidean variance. |
| `silhouette_score` | Partial | [_silhouette.mojo](../src/moxie/metrics/_silhouette.mojo), [silhouette_parity.py](../tests/metrics/silhouette_parity.py) | Dense, precomputed and native callbacks with Float64 outputs. String dispatch lacks SciPy-only distances and kwargs such as standardized-Euclidean variance. |
| `top_k_accuracy_score` | Adapted | [_ranking.mojo](../src/moxie/metrics/_ranking.mojo), [ranking_parity.py](../tests/metrics/ranking_parity.py) | Dense Float32/64 scores and typed labels/weights. Curves use named Float64 arrays and stderr warning text. |
| `v_measure_score` | Adapted | [_clustering_information.mojo](../src/moxie/metrics/_clustering_information.mojo), [clustering_information_parity.py](../tests/metrics/clustering_information_parity.py) | Dense rank-one partitions or explicit Int64 contingency overload where supported. |
| `zero_one_loss` | Adapted | [_classification.mojo](../src/moxie/metrics/_classification.mojo), [parity.py](../tests/metrics/parity.py) | Agreement uses matching typed label representations and Float64 weights. Dense multilabel is supported. Empty and all-zero-weight inputs raise. |

The [metrics guides](../docs/shared-surface.md#sklearnmetrics) specify dtype,
shape, warning and option restrictions for each family. In particular,
find regression raw vectors and single-output exceptions in
[regression](../docs/metrics/regression.md), averaging and signed-weight rules
in [classification](../docs/metrics/classification.md) and
[ranking](../docs/metrics/ranking.md), and callback/dtype contracts in
[pairwise](../docs/metrics/pairwise.md). Some scalar precision/recall/F-score
functions use the per-label `precision_recall_fscore_support` result for
Python's dynamic `average=None` return. Native regression
`r2_score_raw` returns one NaN per output for a one-row target, where the pinned
Python implementation returns a scalar NaN. Adjusted mutual information can
differ on degenerate singleton partitions because native degenerate handling
avoids a zero denominator caused by rounding. See the
[clustering contract](../docs/metrics/clustering.md#information-scores).

Display tests compare computed coordinates/labels against the pinned oracle
and inspect SVG output. Matplotlib artist parity requires a graphics interface
that the native SVG figures do not expose. For ROC, precision-recall, and DET,
current rendering handles a single binary curve. The pinned ROC and
precision-recall cross-validation factories would need multi-curve records
and a CV adapter.

## Datasets

| `sklearn.datasets` name | Status | Reason and follow-up |
| --- | --- | --- |
| `clear_data_home` | Open | No native dataset cache contract. Define its configured directory and deletion semantics with fetchers. |
| `dump_svmlight_file` | Open | Sparse storage and SVMlight format integration are on the maintainer's sparsity backlog. |
| `fetch_20newsgroups` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_20newsgroups_vectorized` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_california_housing` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_covtype` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_file` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_kddcup99` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_lfw_pairs` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_lfw_people` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_olivetti_faces` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_openml` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_rcv1` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `fetch_species_distributions` | Open | Requires a network, cache and asset/license policy. Design native fetch/cache separately from local loading. |
| `get_data_home` | Open | No native dataset cache contract. Define its configured directory and deletion semantics with fetchers. |
| `load_breast_cancer` | Open | No bundled assets or typed loader. Ship pinned licensed resources and verify values, shape and metadata. |
| `load_diabetes` | Open | No bundled assets or typed loader. Ship pinned licensed resources and verify values, shape and metadata. |
| `load_digits` | Open | No bundled assets or typed loader. Ship pinned licensed resources and verify values, shape and metadata. |
| `load_files` | Open | No native file-tree loader. Define text/bytes, path ordering and a typed result. |
| `load_iris` | Open | No bundled assets or typed loader. Ship pinned licensed resources and verify values, shape and metadata. |
| `load_linnerud` | Open | No bundled assets or typed loader. Ship pinned licensed resources and verify values, shape and metadata. |
| `load_sample_image` | Open | No licensed image bundle/decoder contract. Decide packaging and owned image dtype/shape. |
| `load_sample_images` | Open | No licensed image bundle/decoder contract. Decide packaging and owned image dtype/shape. |
| `load_svmlight_file` | Open | Sparse storage and SVMlight format integration are on the maintainer's sparsity backlog. |
| `load_svmlight_files` | Open | Sparse storage and SVMlight format integration are on the maintainer's sparsity backlog. |
| `load_wine` | Open | No bundled assets or typed loader. Ship pinned licensed resources and verify values, shape and metadata. |
| `make_biclusters` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_blobs` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_checkerboard` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_circles` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_classification` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_friedman1` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_friedman2` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_friedman3` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_gaussian_quantiles` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_hastie_10_2` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_low_rank_matrix` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_moons` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_multilabel_classification` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. Route sparse output to the sparsity backlog. |
| `make_regression` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_s_curve` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_sparse_coded_signal` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_sparse_spd_matrix` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_sparse_uncorrelated` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_spd_matrix` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |
| `make_swiss_roll` | Open | No native generator. Port dense modes using the shared RNG and verify draw order plus output shapes. |

## Inspection

| `sklearn.inspection` name | Status | Reason and follow-up |
| --- | --- | --- |
| `permutation_importance` | Open | No native shuffle/evaluation adapter. Bind TypedScorer and test seed, sample weights and feature column ordering. |
| `partial_dependence` | Open | No grid builder or response adapter. Implement dense brute evaluation before estimator-specific recursion. |
| `PartialDependenceDisplay` | Open | Depends on partial dependence results and a native multi-panel figure contract. |
| `DecisionBoundaryDisplay` | Open | Needs a typed 2D prediction grid, classifier response selection, and a native renderer. |

## Utilities

| `sklearn.utils` name | Status | Current source, evidence and boundary |
| --- | --- | --- |
| `Bunch` | Open | Dynamic mapping/attribute records need a native typed result for each loader. |
| `ClassifierTags` | Open | Classifier identity and optional capabilities have traits. No shared classifier tag record. |
| `DataConversionWarning` | Open | No Python warning category classes. See the warning table. |
| `InputTags` | Partial | [base.mojo](../src/moxie/base.mojo), [tag contract](../tests/calibration/test_tags.mojo). Only one_d_array and two_d_array are available. Add fields only with tested consumers. |
| `RegressorTags` | Open | Regressor identity uses a trait. No shared regressor tag record. |
| `Tags` | Partial | EstimatorTags in [base.mojo](../src/moxie/base.mojo), [tag contract](../tests/calibration/test_tags.mojo). Full Python capability metadata is absent. |
| `TargetTags` | Partial | [base.mojo](../src/moxie/base.mojo), [tag contract](../tests/calibration/test_tags.mojo). Required/single-output/multi-output fields only. |
| `TransformerTags` | Open | Transform capabilities use traits. No shared transformer tag record. |
| `_align_api_if_sparse` | Open | Backend alignment needs the sparse interoperability owner. |
| `_safe_indexing` | Open | Selected CV adapters slice typed rows. No general axis, mask, slice or array/dataframe protocol. |
| `all_estimators` | Open | No runtime discovery catalogue for compiled generic types. A native registry would need an explicit inventory. |
| `arrayfuncs.min_pos` | Open | No public typed minimum-positive primitive with the reference sentinel rules. |
| `as_float_array` | Open | No public cast/copy policy for array-like inputs. Define typed dense conversion and finite checks. |
| `assert_all_finite` | Open | Finite checks are caller-specific. Define reusable dense NaN/infinity semantics first. |
| `check_X_y` | Open | Validation is estimator-local. Need typed dtype coercion, target rank and paired cardinality rules. |
| `check_array` | Open | No shared dense validation composition for dtype, rank, shape, finiteness and ownership. |
| `check_consistent_length` | Open | FittedState can compare sample counts. General heterogeneous variadic input cardinality needs a typed adapter. |
| `check_random_state` | Adapted | Exported by [root assembly](../DEPENDENCIES.json) from [_random.mojo](../shared/random/src/moxie/_random.mojo). [Public API parity](../tests/shared_surface/parity.py). Int creates a fresh stream, mutable state borrows it, and None leases a process stream. Returns a scoped handle. |
| `check_scalar` | Open | Typed signatures and caller validation replace dynamic type tests. No shared range and error formatting contract. |
| `check_symmetric` | Open | No public typed symmetry validation and repair API. Define tolerance, ownership and warning behavior. |
| `column_or_1d` | Open | No shared shape coercion plus device/warning rules. Design dense vector and one-column overloads. |
| `compute_class_weight` | Open | Private balancing in [Ridge labels](../src/moxie/linear_model/_ridge_labels.mojo) and [forest sampling](../src/moxie/ensemble/_sampling.mojo). Unify with typed class order, modes and sample weights. |
| `compute_sample_weight` | Open | No public typed class-to-row mapping or subsample/multioutput weighting contract. Compose with class weights. |
| `deprecated` | Open | No Python decorator runtime. Use native compiler/API deprecation mechanisms where supported. |
| `discovery.all_displays` | Open | No registry of native figure types. Add an explicit registry if needed by consumers. |
| `discovery.all_estimators` | Open | Same runtime registration gap as all_estimators. |
| `discovery.all_functions` | Open | No registry for compiled generic functions. |
| `estimator_checks.check_estimator` | Open | Native contracts are explicit and family-scoped. No general test harness over dynamic estimator objects. |
| `estimator_checks.estimator_checks_generator` | Open | No native generic check enumeration or skip policy. |
| `estimator_checks.parametrize_with_checks` | Open | Pinned helper integrates with Python pytest. A native generator needs compile-time fixtures. |
| `estimator_html_repr` | Open | No generic native estimator HTML or representation protocol. |
| `extmath.density` | Open | No public dense/sparse density helper. Couple sparse semantics to its storage contract. |
| `extmath.fast_logdet` | Open | No public validated log-determinant utility. Coordinate with the linalg owner for singular and signed determinant behavior. |
| `extmath.randomized_range_finder` | Open | No general public range finder. A typed entry point belongs with the decomposition SVD engine. |
| `extmath.randomized_svd` | Partial | Dense estimator paths use the decomposition SVD engine. No general utility for arbitrary operands and solver options. See [SVD engine contract](../families/decomposition/shared/svd_engine/docs/api.md). |
| `extmath.safe_sparse_dot` | Open | Dense multiplication exists in the numerical owners. Sparse dispatch is on the sparsity backlog. |
| `extmath.weighted_mode` | Open | No public weighted mode along arbitrary axes. Specify stable ties and shape, then validate against pinned cases. |
| `gen_batches` | Open | No public chunk/slice iterator with pinned remainder and minimum batch semantics. |
| `gen_even_slices` | Open | No public slice iterator with pinned equitable partition and n_samples behavior. |
| `get_tags` | Partial | [base.mojo](../src/moxie/base.mojo), [tag contract](../tests/calibration/test_tags.mojo). Available from moxie.base and requires explicit EstimatorTagsProvider. No fallback for unrelated types. |
| `graph.single_source_shortest_path_length` | Open | No public graph traversal helper with cutoff and pinned reachable-label behavior. Needs a graph representation. |
| `indexable` | Open | No generic heterogeneous conversion and length-check protocol for Python iterables. |
| `metadata_routing` | Partial | [metadata_routing.mojo](../src/moxie/metadata_routing.mojo), [pipeline fit-metadata parity](../tests/pipeline/fit_metadata_parity.py). Typed method requests and explicit parent forwarding. No general Python router namespace. |
| `metadata_routing.MetadataRequest` | Partial | [metadata_routing.mojo](../src/moxie/metadata_routing.mojo). Typed key-level requests, including aliases. No dynamic per-method request tree. |
| `metadata_routing.MetadataRouter` | Open | [metadata_routing.mojo](../src/moxie/metadata_routing.mojo). Concrete compositions own forwarding. No shared dynamic routing graph. |
| `metadata_routing.MethodMapping` | Open | The concrete composition decides which child methods receive metadata. No runtime method graph. |
| `metadata_routing.get_routing_for_object` | Open | Typed provider getters expose snapshots. No dynamic getter for arbitrary estimators and routers. |
| `metadata_routing.process_routing` | Partial | [metadata_routing.mojo](../src/moxie/metadata_routing.mojo). Concrete compositions resolve and validate per-method requests. No general graph traversal helper. |
| `metaestimators.available_if` | Partial | [base.mojo](../src/moxie/base.mojo). Conditional traits and explicit availability methods cover selected capabilities. No dynamic descriptor. |
| `multiclass.check_classification_targets` | Partial | [_labels.mojo](../shared/labels/src/moxie/_labels.mojo), [labels parity](../shared/labels/tests/parity.py). Private dense labels and indicator validation. No Python object/sparse adaptation. |
| `multiclass.class_distribution` | Open | [_labels.mojo](../shared/labels/src/moxie/_labels.mojo) encodes columns. No exposed per-output class-prior/weight calculation. |
| `multiclass.is_multilabel` | Partial | [_labels.mojo](../shared/labels/src/moxie/_labels.mojo), [labels parity](../shared/labels/tests/parity.py). Query target kind internally. No public predicate and the native target representation is narrower. |
| `multiclass.type_of_target` | Partial | [_labels.mojo](../shared/labels/src/moxie/_labels.mojo), [labels parity](../shared/labels/tests/parity.py). Private typed dense inputs. Sklearn's input_name/raise_unknown, Python object and sparse paths are absent. |
| `multiclass.unique_labels` | Partial | [_labels.mojo](../shared/labels/src/moxie/_labels.mojo), [labels parity](../shared/labels/tests/parity.py). Per-column domains exist privately. No public variadic sorted union or mixed-kind checks. |
| `murmurhash3_32` | Open | No public integer/string/bytes MurmurHash API. Validate seed, signedness and byte-order parity with a native implementation. |
| `parallel.Parallel` | Open | No public joblib equivalent. Native tasks need an explicit execution and configuration propagation contract. |
| `parallel.delayed` | Open | No joblib-compatible deferred task wrapper. Design with an execution API. |
| `random.sample_without_replacement` | Partial | [_random.mojo](../shared/random/src/moxie/_random.mojo), [sampler parity](../shared/random/tests/parity.py). Private typed method/dispatch accepts explicit native RNG; no matching public module path. |
| `resample` | Open | [_random.mojo](../shared/random/src/moxie/_random.mojo) provides indices, without aligned array gathering, stratification or weighted replacement API. |
| `safe_mask` | Open | No general dense/sparse mask adapter. Typed dense indexing and sparse mask semantics need dedicated contracts. |
| `safe_sqr` | Open | No matching public helper with array validation and sparse/copy semantics. Define dense ownership behavior first. |
| `shuffle` | Open | [_random.mojo](../shared/random/src/moxie/_random.mojo) provides permutations, without a common typed multi-array gather API. |
| `sparsefuncs.incr_mean_variance_axis` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs.inplace_column_scale` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs.inplace_csr_column_scale` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs.inplace_row_scale` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs.inplace_swap_column` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs.inplace_swap_row` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs.mean_variance_axis` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs_fast.inplace_csr_row_normalize_l1` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `sparsefuncs_fast.inplace_csr_row_normalize_l2` | Open | Public sparse operation deferred to the maintainer's sparse storage backlog. |
| `validation.check_is_fitted` | Partial | [validation.mojo](../src/moxie/utils/validation.mojo), [public API parity](../tests/shared_surface/parity.py). Hook-based validation with reflected struct name and optional message. Every literal `%(name)s` is substituted. Dynamic attribute lookup, `all_or_any`, and Python percent-formatting are absent. |
| `validation.check_memory` | Open | Python joblib.Memory has no native cache protocol. |
| `validation.has_fit_parameter` | Partial | [base.mojo](../src/moxie/base.mojo). Traits express specific fit capabilities. Native runtime discovery of arbitrary keyword names is absent. |
| `validation.validate_data` | Open | [validation.mojo](../src/moxie/utils/validation.mojo) records fit dimensions. No public validation/feature-name reset utility that works on all estimator representations. |

## Exceptions and warnings

| `sklearn.exceptions` name | Status | Native boundary |
| --- | --- | --- |
| `ConvergenceWarning` | Adapted | [FitWarning record](../src/moxie/warnings.mojo), [fit warning test](../tests/multioutput/test_chain_cv_warnings.mojo). Category string in a record or stderr according to the estimator. |
| `DataConversionWarning` | Open | No shared typed warning class or process-wide filter. Define a native record and delivery policy with relevant consumers. |
| `DataDimensionalityWarning` | Open | No shared typed warning class or process-wide filter. Define a native record and delivery policy with relevant consumers. |
| `EfficiencyWarning` | Open | No shared typed warning class or process-wide filter. Define a native record and delivery policy with relevant consumers. |
| `EstimatorCheckFailedWarning` | Open | No shared typed warning class or process-wide filter. Define a native record and delivery policy with relevant consumers. |
| `FitFailedWarning` | Open | [multimetric error-policy probe](../tests/metrics/multimetric_scoring_parity.py). CV uses a typed error policy. No general warning class or Python filter. |
| `NotFittedError` | Adapted | [validation.mojo](../src/moxie/utils/validation.mojo), [core contracts](../tests/test_contracts.mojo). `Error` with a category prefix. No separate catchable class. |
| `PositiveSpectrumWarning` | Open | No shared typed warning class or process-wide filter. Define a native record and delivery policy with relevant consumers. |
| `SkipTestWarning` | Open | No shared typed warning class or process-wide filter. Define a native record and delivery policy with relevant consumers. |
| `UndefinedMetricWarning` | Adapted | [ranking source](../src/moxie/metrics/_ranking.mojo), [ranking parity](../tests/metrics/ranking_parity.py). Prefixed stderr on implemented cases. |
| `UnsetMetadataPassedError` | Adapted | [metadata_routing.mojo](../src/moxie/metadata_routing.mojo), [routing parity](../tests/pipeline/fit_metadata_parity.py). A Mojo `Error` with the reference prefix. |

## Configuration, callbacks and experimental imports

| Pinned API | Status | Reason and follow-up |
| --- | --- | --- |
| `sklearn.get_config` | Open | No shared process/thread configuration dictionary. APIs use typed parameters or explicit metadata. |
| `sklearn.set_config` | Open | A configuration owner would need typed fields and defined thread scope for backend, validation and routing settings. |
| `sklearn.config_context` | Open | No scoped global configuration object. Needs restoration and thread semantics if introduced. |
| `sklearn.show_versions` | Open | No native dependency introspection function. Build receipts and the compatible lock carry version provenance. |
| `sklearn.callback.AutoPropagatedCallback` | Open | No automatic fit lifecycle propagation through native compositions. |
| `sklearn.callback.CallbackContext` | Open | No typed lifecycle context with estimator and method information. |
| `sklearn.callback.CallbackSupportMixin` | Open | No shared callback registration capability or fit notification hooks. |
| `sklearn.callback.FitCallback` | Open | No shared typed fit lifecycle callback protocol. |
| `sklearn.callback.ProgressBar` | Open | Requires a fit lifecycle and native progress sink. |
| `sklearn.callback.ScoringMonitor` | Open | Requires callbacks for typed responses and scoring during fit. |
| `sklearn.callback.ScoringMonitorLog` | Open | Requires an agreed scoring event record and logging interface. |
| `sklearn.callback.with_callbacks` | Open | No scoped callback context with propagation and restoration semantics. |
| `sklearn.experimental.enable_iterative_imputer` | Adapted | The dense estimator is imported directly via the [impute exports](../families/impute/EXPORTS.json). Native imports have no Python enablement side effect. |
| `sklearn.experimental.enable_halving_search_cv` | Open | The model-selection halving declarations are unsupported. Implement successive halving before adding any equivalent opt-in. |
| `sklearn.experimental.enable_hist_gradient_boosting` | Adapted | The pinned import is a deprecated no-op. Native estimator availability is tracked by [ensemble](ensemble.md). |

## Validation

Current checkout rerun on Mojo 1.0.0 (ed45d567), using the existing locked Pixi
environment. The assembler required the lock's published Snappy package at the
consumer-relative location. Only that artifact was copied into the worktree's
ignored `.pixi/envs/default/lib/mojo`. Builds and generated receipts are ignored.

- Assembled root dependencies from the current `DEPENDENCIES.json` into
  `builds/deps`.
- Compiled [pairwise distances](../tests/metrics/pairwise_distances.mojo) and ran
  [pinned parity](../tests/metrics/pairwise_distances_parity.py). Matched 611
  values in 59 arrays and 24 error cases. The comparator checks the installed
  oracle source against local Git. The Float32/Float64 tolerances are recorded
  in the [pairwise guide](../docs/metrics/pairwise.md#validation).
- Compiled [Int32 metric and CV cases](../tests/metrics/int32_classification.mojo)
  at the audit baseline and [matched all 20](../tests/metrics/int32_classification_parity.py).
  Integral labels, predictions and confusion counts match exactly. Scores
  involving independent LBFGS fits allow a tolerance of `1e-7`.
- Compiled [public shared API contracts](../tests/shared_surface/public_api.mojo)
  and [matched 27 records exactly](../tests/shared_surface/parity.py).
  Cases cover concrete, composed, frozen and self-training estimator kinds,
  fitted/unfitted/cloned state, default and custom messages, and seeded,
  borrowed and default RNG streams. Native assertions also verify rejection
  of invalid seeds and overlapping default-stream leases.
- [Core contracts](../tests/test_contracts.mojo) and [concrete mixin
  contracts](../tests/test_estimator_kinds.mojo) passed. The latter needed
  `RandomForestRegressor[]` to instantiate the current parameterized type.
  The older fixture used the bare name, which now denotes a type generator.
- [Fluent contracts](../tests/test_fluent.mojo) passed for concrete, generic,
  incremental and composition callers. The [negative compile
  probes](../tests/check_compile_fail.sh) rejected missing prediction,
  immutable mutation and escaping local borrows.

Reproduce from the repository root with the locked tools on `PATH` and
`MODULAR_HOME` pointing to their `share/max` directory.

```bash
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mkdir -p builds/shared-surface-final
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/metrics/pairwise_distances.mojo -o builds/shared-surface-final/pairwise_distances
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/shared_surface/public_api.mojo -o builds/shared-surface-final/public_api
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/metrics/int32_classification.mojo -o builds/shared-surface-final/int32_classification
mojo build -O1 --fp-mode=contract=off -I builds/deps -I examples tests/test_contracts.mojo -o builds/shared-surface-final/core_contracts
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/frozen tests/test_fluent.mojo -o builds/shared-surface-final/fluent_contracts
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/test_estimator_kinds.mojo -o builds/shared-surface-final/estimator_kinds
builds/shared-surface-final/core_contracts
builds/shared-surface-final/fluent_contracts
builds/shared-surface-final/estimator_kinds
bash tests/check_compile_fail.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ref=../moxie/builds/reference-env/bin/python
"$ref" tests/metrics/pairwise_distances_parity.py builds/shared-surface-final/pairwise_distances
"$ref" tests/shared_surface/parity.py builds/shared-surface-final/public_api
"$ref" tests/metrics/int32_classification_parity.py builds/shared-surface-final/int32_classification
```

Historical evidence includes the October
[digits notebook](../notebooks/shared_surface/plot_digits_classification.ipynb),
random and label parity, core contracts, and subsequent metrics probes in the
November delivery reports. The notebook's old metrics import-failure cells
describe its historical run. The report's later raw/Snappy checks and earlier
failure reflect different assembled packages. No codec or root acceptance
conclusion is drawn here. Probes outside the scoped rerun remain historical
because this audit did not execute the full metric, estimator, codec or
notebook suites.

The repository uses typed traits, owned arrays and native errors. Full
drop-in acceptance remains open across the explicit gaps above. This map can
close the tracking inventory while the remaining work stays with the relevant
owners.
