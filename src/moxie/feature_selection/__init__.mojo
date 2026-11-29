"""Dense feature selection implementations."""
from moxie.feature_selection._base import FeatureSelector, SupervisedSelector, UnsupervisedSelector
from moxie.feature_selection._selection import SelectionState, SupportResult
from moxie.feature_selection._contracts import ScoreResult, UnivariateScorer, SelectionPolicy, ImportanceProvider
from moxie.feature_selection._rfe import RFECV, RFECVParams, RFECVResults, RFECVResultColumn
from moxie.feature_selection._univariate_selection import GenericUnivariateSelect, SelectFdr, SelectFpr, SelectFwe, SelectKBest, SelectPercentile, chi2, f_classif, f_oneway, f_regression, r_regression, BuiltinScorer, ConfiguredScorer, SelectionParameter, SelectorParams
from moxie.feature_selection._variance_threshold import VarianceThreshold
from ._from_model import SelectFromModel, SelectFromModelParams, ModelThreshold, MaxFeatures, FeatureLimitPolicy
from ._model_importance import DenseFeatureImportance, SelectionEstimator, IncrementalSelectionEstimator, SelectionClassLabels
from ._linear_model_importance import BayesianRidgeImportance, LassoImportance, ElasticNetImportance, LinearRegressionImportance
from ._ridge_importance import RidgeImportance
from ._ridge_cv_importance import RidgeCVImportance
from ._coordinate_cv_importance import (
    ElasticNetCVImportance, LassoCVImportance,
    MultiTaskElasticNetCVImportance, MultiTaskLassoCVImportance,
)
from ._selector_mixin import SelectorMixin
from ._rfe import RFE, RFEParams, FeatureCount

from ._mutual_info import mutual_info_classif, mutual_info_regression, DiscreteFeatures
from ._mutual_info_scorer import MutualInfoScorer

from ._sequential import SequentialFeatureSelector, SequentialAdapter, SequentialCV, SequentialCount, SequentialParams
from ._sequential_adapter import DenseSupervisedCV, EstimatorCVScore

from ._incremental_pca_importance import IncrementalPCAImportance, IncrementalPCAUpdateParams

from ._tree_importance import DecisionTreeClassifierImportance
from ._forest_importance import ForestImportance

from ._linear_svc_importance import LinearSVCImportance
from ._linear_svr_importance import LinearSVRImportance
from ._least_angle_importance import (
    LarsCVImportance, LarsImportance, LassoLarsCVImportance, LassoLarsICImportance,
    LassoLarsImportance,
)
from ._multitask_importance import MultiTaskElasticNetImportance, MultiTaskLassoImportance
from ._omp_importance import (
    OrthogonalMatchingPursuitCVImportance, OrthogonalMatchingPursuitImportance,
)
from ._svc_importance import NuSVCImportance, NuSVRImportance, SVCImportance, SVRImportance
from ._logistic_importance import LogisticRegressionImportance
from ._logistic_cv_importance import LogisticRegressionCVImportance
from ._ridge_classifier_importance import RidgeClassifierCVImportance, RidgeClassifierImportance
