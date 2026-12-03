"""Pure Mojo estimator contracts, dense Dummy estimators and discriminant analysis."""
from .base import BaseEstimator, SupervisedEstimator, UnsupervisedEstimator
from .base import (
    Predictor,
    ClassifierMixin,
    RegressorMixin,
    TransformerMixin,
    clone,
)

from .dummy import DummyClassifier, DummyRegressor
from .dummy_serialization import DummyClassifierSchema, DummyRegressorSchema

from .discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
