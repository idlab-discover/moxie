"""Interfaces for the svm family contracts; no algorithms are implemented. See docs/family.md."""
from moxie.base import (
    ClassifierMixin,
    DecisionFunction,
    LogProbabilityPredictor,
    OutlierMixin,
    ProbabilityAvailability,
    RegressorMixin,
    SampleScorer,
)


trait SupportVectorClassifier(ClassifierMixin, DecisionFunction):
    pass


trait ProbabilisticSVC(LogProbabilityPredictor, ProbabilityAvailability, SupportVectorClassifier):
    pass


trait SupportVectorRegressor(RegressorMixin):
    pass


trait OneClassSupportVector(OutlierMixin, SampleScorer):
    pass
