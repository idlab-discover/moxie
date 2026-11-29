"""Supported dense linear models; see families/linear_model/docs/scope.md."""
from moxie.linear_model._bayes import BayesianRidge
from moxie.linear_model._bayes import BayesianRidgeParams
from moxie.linear_model._ridge_labels import ClassWeight
from moxie.linear_model._coordinate_cv import (
    CoordinateCVParams, ElasticNetCV, LassoCV, MultiTaskElasticNetCV, MultiTaskLassoCV,
)
from moxie.linear_model._coordinate_descent import CoordinatePathResult, enet_path, lasso_path
from moxie.linear_model._coordinate_descent import ElasticNet
from moxie.linear_model._coordinate_descent import ElasticNetParams
from moxie.linear_model._coordinate_descent import Lasso
from moxie.linear_model._coordinate_descent import LassoParams
from moxie.linear_model._base import LinearClassifier
from moxie.linear_model._least_angle import LeastAnglePathResult, lars_path, lars_path_gram
from moxie.linear_model._lars_cv import LarsCV, LassoLarsCV, LeastAngleCVParams
from moxie.linear_model._linear_cv import LinearCV
from moxie.linear_model._lars_estimator import Lars, LassoLars, LeastAngleParams
from moxie.linear_model._lasso_lars_ic import LassoLarsIC, LassoLarsICParams
from moxie.linear_model._least_squares import LinearRegression
from moxie.linear_model._least_squares import LinearRegressionParams
from moxie.linear_model._base import LinearRegressor
from moxie.linear_model._base import OnlineLinearClassifier
from moxie.linear_model._base import OnlineLinearRegressor
from moxie.linear_model._base import ProbabilisticLinearClassifier
from moxie.linear_model._logistic import LogisticRegression
from moxie.linear_model._logistic import LogisticRegressionParams
from moxie.linear_model._logistic_cv import (
    LogisticRegressionCV,
    LogisticRegressionCVLegacyAttributes,
    LogisticRegressionCVParams,
    LogisticRegressionCVScorer,
)
from moxie.linear_model._multitask import (
    MultiTaskElasticNet,
    MultiTaskElasticNetParams,
    MultiTaskLasso,
    MultiTaskLassoParams,
)
from moxie.linear_model._omp import OMPGramResult, orthogonal_mp, orthogonal_mp_gram
from moxie.linear_model._omp_cv import (
    OMPCV,
    OrthogonalMatchingPursuitCV,
    OrthogonalMatchingPursuitCVParams,
)
from moxie.linear_model._omp_estimator import (
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitParams,
)
from moxie.linear_model._ridge import Ridge
from moxie.linear_model._ridge import RidgeClassifier
from moxie.linear_model._ridge import RidgeClassifierParams
from moxie.linear_model._ridge import RidgeParams
from moxie.linear_model._ridge import RidgeRegressionResult
from moxie.linear_model._ridge import ridge_regression
from moxie.linear_model._ridge_cv import (
    RidgeCV, RidgeCVParams, RidgeCVScorer, RidgeClassifierCV, RidgeClassifierCVParams,
    RidgeClassifierCVScorer,
)
