# Supported public API

`moxie.linear_model` exports these dense estimators and solver functions:

| Public names | Contract |
| --- | --- |
| LinearRegression, LinearRegressionParams | [Least squares](../algorithms/least_squares/docs/api.md) |
| Ridge, RidgeParams, RidgeClassifier, RidgeClassifierParams, ridge_regression, RidgeRegressionResult, ClassWeight | [Ridge](../algorithms/ridge/docs/api.md) |
| RidgeCV, RidgeCVParams, RidgeCVScorer | [Cross-validated ridge regression](../algorithms/ridge_cv/docs/api.md) |
| RidgeClassifierCV, RidgeClassifierCVParams, RidgeClassifierCVScorer | [Cross-validated ridge classification](../algorithms/ridge_cv/docs/api.md#ridgeclassifiercv) |
| ElasticNet, ElasticNetParams, Lasso, LassoParams, enet_path, lasso_path, CoordinatePathResult | [Coordinate estimators](../algorithms/elastic_net/docs/api.md) |
| LassoCV, ElasticNetCV, MultiTaskLassoCV, MultiTaskElasticNetCV, CoordinateCVParams | [Dense coordinate CV](../algorithms/coordinate_cv/docs/api.md) |
| MultiTaskElasticNet, MultiTaskElasticNetParams, MultiTaskLasso, MultiTaskLassoParams | [Dense multi-task coordinate regression](../algorithms/multitask/docs/api.md) |
| BayesianRidge, BayesianRidgeParams | [Bayesian ridge](../algorithms/bayesian/docs/api.md) |
| LogisticRegression, LogisticRegressionParams | [Logistic regression](../algorithms/logistic/docs/api.md) |
| LogisticRegressionCV, LogisticRegressionCVParams, LogisticRegressionCVLegacyAttributes, LogisticRegressionCVScorer | [Cross-validated logistic regression](../algorithms/logistic_cv/docs/api.md) |
| orthogonal_mp, orthogonal_mp_gram, OMPGramResult | [Orthogonal matching pursuit](../algorithms/omp/docs/api.md) |
| OrthogonalMatchingPursuit, OrthogonalMatchingPursuitParams | [Dense OMP regressor](../algorithms/omp/docs/api.md#orthogonalmatchingpursuit) |
| OrthogonalMatchingPursuitCV, OrthogonalMatchingPursuitCVParams, OMPCV | [Cross-validated OMP](../algorithms/omp/docs/api.md#orthogonalmatchingpursuitcv) |
| lars_path, lars_path_gram, LeastAnglePathResult | [Dense least-angle paths](../algorithms/lars/docs/api.md) |
| Lars, LassoLars, LeastAngleParams | [Dense least-angle regressors](../algorithms/lars/docs/api.md#lars-and-lassolars) |
| LarsCV, LassoLarsCV, LeastAngleCVParams, LinearCV | [Cross-validated least-angle paths](../algorithms/lars/docs/api.md#larscv-and-lassolarscv) |
| LassoLarsIC, LassoLarsICParams | [Information-criterion selection](../algorithms/lars/docs/api.md#lassolarsic) |

The capability traits `LinearRegressor`, `LinearClassifier`,
`ProbabilisticLinearClassifier`, `OnlineLinearRegressor`, and
`OnlineLinearClassifier` remain public. A trait is not an implemented estimator.

The typed parameter records, borrowed fluent mutation returns, errors, array
shapes and unsupported modes are documented in the child contracts and Moxie's
[shared interfaces](../../../docs/interfaces.md). The historical `_api.mojo`
declarations are not exported or installed; their signatures remain available
in the standalone repository's recorded Git history. Missing dense APIs are
listed in [coverage.md](coverage.md). No full scikit-learn parity is claimed.
