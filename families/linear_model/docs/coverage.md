# Dense API coverage

The target is every dense public API in the local scikit-learn
`sklearn/linear_model/__init__.py` at revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`.

From the Moxie root, run `pixi run linear-model-build` and then
`pixi run python families/linear_model/tools/coverage.py`. This compares the
reference with the public imports that were actually generated. Export availability
is not evidence of complete behavior. Historical `_api.mojo` declarations remain in Git history and are excluded
from the assembled package.

| Public names | Current implementation and remaining dense work |
| --- | --- |
| LinearRegression | Dense least squares and nonnegative least squares; see least_squares scope and parity suite |
| Ridge, RidgeClassifier, ridge_regression | Dense direct, iterative and positive solvers, including SAG/SAGA |
| ElasticNet, Lasso | Cyclic and random residual and Gram fitting, including supplied Gram matrices. Static `path` methods accept vector and matrix targets. `sparse_coef_` is a sparse deferral |
| enet_path, lasso_path | [Dense coordinate paths](../algorithms/elastic_net/docs/api.md#regularization-paths) use residual and Gram solvers for vectors and block residual updates for matrices. |
| MultiTaskElasticNet, MultiTaskLasso | [Dense multi-task coordinate regression and paths](../algorithms/multitask/docs/api.md) with cyclic or seeded random block updates |
| RidgeCV | [Dense leave-one-out and explicit fold selection](../algorithms/ridge_cv/docs/api.md), with eigen and SVD leave-one-out modes, weights, per-target leave-one-out alphas and named or callable regression scorers in both modes. |
| RidgeClassifierCV | [Dense leave-one-out and explicit fold selection](../algorithms/ridge_cv/docs/api.md#ridgeclassifiercv), with class and sample weighting, negative squared-error leave-one-out selection by default and compatible named or callable scorers in both modes. |
| ElasticNetCV, LassoCV | [Dense single-target coordinate CV](../algorithms/coordinate_cv/docs/api.md) |
| MultiTaskElasticNetCV, MultiTaskLassoCV | [Dense multi-task coordinate CV](../algorithms/coordinate_cv/docs/api.md#multitasklassocv-and-multitaskelasticnetcv) |
| lars_path, lars_path_gram | [Dense least-angle and Lasso paths](../algorithms/lars/docs/api.md) |
| Lars, LassoLars | [Dense least-angle estimators](../algorithms/lars/docs/api.md#lars-and-lassolars), with multiple targets, optional Gram input, and full-path or endpoint fitting |
| LassoLarsIC | [Dense AIC and BIC selection](../algorithms/lars/docs/api.md#lassolarsic), with supplied or estimated noise variance |
| LarsCV, LassoLarsCV | [Dense fold path selection and refit](../algorithms/lars/docs/api.md#larscv-and-lassolarscv) |
| orthogonal_mp, orthogonal_mp_gram | [Dense fixed-count and residual-tolerance OMP](../algorithms/omp/docs/api.md), with per-target paths and diagnostics |
| OrthogonalMatchingPursuit | [Dense Float32/Float64 regression](../algorithms/omp/docs/api.md), including multioutput and per-target diagnostics |
| OrthogonalMatchingPursuitCV | [Dense single-target OMP with cross-validation](../algorithms/omp/docs/api.md#orthogonalmatchingpursuitcv) |
| BayesianRidge | Dense empirical-Bayes fitting, full posterior covariance and predictive uncertainty; see [API and validation](../algorithms/bayesian/docs/api.md) |
| ARDRegression | Missing |
| LogisticRegression | [Dense L-BFGS, Newton-CG, Newton-Cholesky, Newton-CD-Gram, SAG and SAGA](../algorithms/logistic/docs/api.md) with L2 or no penalty. Newton-CD-Gram, SAGA and binary Newton-CD also support L1 and elastic net. Binary LIBLINEAR supports primal L1 and primal or dual L2. |
| LogisticRegressionCV | [Dense cross-validation with L-BFGS, four Newton solvers, SAG, SAGA and binary LIBLINEAR](../algorithms/logistic_cv/docs/api.md) with C and L1-ratio grids, fold paths, optional refit and legacy fitted snapshots. Scorers include accuracy, balanced accuracy, Matthews correlation, precision, recall, F1, Jaccard, negative log loss, negative Brier loss, D² log-loss and Brier scores, binary and multiclass ROC AUC, average precision, top-two accuracy, binary likelihood ratios and partition agreement. |
| PoissonRegressor, GammaRegressor, TweedieRegressor | Missing |
| HuberRegressor, QuantileRegressor, RANSACRegressor, TheilSenRegressor | Missing |
| SGDClassifier, SGDRegressor, SGDOneClassSVM | Missing |
| Perceptron, PassiveAggressiveClassifier, PassiveAggressiveRegressor | Missing |

The [multinomial notebook](../../../notebooks/linear_model/plot_logistic_multinomial.ipynb)
compares default L-BFGS and one-vs-rest classification against the pinned
reference. Both logistic and both Ridge classifiers accept Boolean vectors
or single-column targets with Float32 and Float64 features.
LogisticRegression supports independent fit and score
weight requests in native pipelines. The [calibration curve notebook](../../../notebooks/naive_bayes/plot_calibration_curve.ipynb)
uses LogisticRegression as a baseline. The [digits pipeline notebook](../../../notebooks/cross_family/plot_digits_pipe.ipynb)
uses LogisticRegression in a stratified grid search over PCA components and
regularization strength. The
[breast-cancer feature-selection notebook](../../../notebooks/feature_selection/plot_select_from_model_diabetes.ipynb)
uses LogisticRegression in backward selection with stratified ROC AUC scoring
and in the final pipeline refit. No linear model implements
`ModelSchema` persistence (see `docs/serialization.md`).

Sparse matrices and sparse coefficient conversion remain outside the dense
scope. The missing dense entries above are unfinished work, not exclusions.
Moxie owns the supported subset and all remaining family work. Integration
does not imply that the unfinished dense algorithms are implemented.

Build and native contract commands are `pixi run build` and `pixi run test`.
The test command runs the family contracts, real fluent estimator consumers,
child contracts, isolated namespace consumers and rejection checks.
`pixi run parity` runs the child differential suites against local reference
sources. `pixi run start` runs the public estimator example. Keep raw results
under ignored `builds/`; do not infer acceptance from this inventory.
