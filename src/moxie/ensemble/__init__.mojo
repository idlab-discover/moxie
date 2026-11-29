"""Contracts for the ensemble family."""
from ._base import (
    EnsembleClassifier,
    EnsembleRegressor,
    ProbabilisticEnsemble,
    DecisionEnsemble,
    ForestInspection,
    StagedPredictor,
    IsolationDetector,
)

from ._engine_api import DenseForestInspection
from ._forest_engine import BaseEnsemble

# Public scikit-learn API scaffold.
from ._api import RandomTreesEmbedding
from ._iforest import IsolationContamination, IsolationForest, IsolationForestParams, IsolationMaxSamples

from ._bagging_classifier import BaggingClassifier, BaggingClassifierParams
from ._bagging import BaggingRegressor, BaggingRegressorParams

from ._adaboost_classifier import AdaBoostClassifier, AdaBoostClassifierParams
from ._adaboost_regressor import AdaBoostRegressor, AdaBoostRegressorParams

from ._forest import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor

from ._hist_gradient_boosting.common import HistGradientBoostingCategoricalFeatures
from ._hist_gradient_boosting.regressor import HistGradientBoostingRegressor, HistGradientBoostingRegressorParams
from ._hist_gradient_boosting.classifier import (
    HistGradientBoostingClassifier,
    HistGradientBoostingClassifierParams,
)

from ._gb import (
    GradientBoostingMonitor,
    GradientBoostingRegressor,
    GradientBoostingRegressorParams,
    GradientBoostingStage,
)
from ._gb_classifier import GradientBoostingClassifier, GradientBoostingClassifierParams
from ._voting import VotingClassifier, VotingClassifierParams, VotingRegressor, VotingRegressorParams
from ._stacking import StackingCV, StackingRegressor, StackingRegressorParams
from ._stacking_classifier import StackingClassifier, StackingClassifierParams
