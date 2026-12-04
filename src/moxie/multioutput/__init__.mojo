"""Multioutput meta-estimators (sklearn.multioutput). See docs/multioutput.md."""

from moxie.multioutput._contracts import (
    MultiOutputClassifierAPI,
    MultiOutputClassifierPartialFitMetadata,
    MultiOutputClassifierPartialFitParameters,
    MultiOutputFitMetadata,
    MultiOutputFitParameters,
    MultiOutputProbability,
    MultiOutputRegressorAPI,
    MultiOutputRegressorPartialFitMetadata,
    MultiOutputRegressorPartialFitParameters,
)
from moxie.multioutput._multioutput import (
    ChainCV,
    ChainFolds,
    ChainMethod,
    ChainParams,
    ChainSplitter,
    ClassifierChain,
    IndependentParams,
    MultiOutputClassifier,
    MultiOutputRegressor,
    RegressorChain,
)
from moxie.multioutput._utils import ChainResponses
from moxie.utils.multiclass import StringTarget
