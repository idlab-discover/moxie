"""Interfaces for the svm family contracts; no algorithms are implemented. See docs/family.md."""
from moxie.base import (
    ClassifierMixin,
    DecisionFunction,
    LogProbabilityPredictor,
    OutlierMixin,
    RegressorMixin,
    SampleScorer,
)


trait SupportVectorClassifier(ClassifierMixin, DecisionFunction):
    pass


trait ProbabilisticSVC(LogProbabilityPredictor, SupportVectorClassifier):
    def has_predict_proba(self) raises -> Bool:
        """Return whether the current configuration exposes probability methods."""
        return True


trait SupportVectorRegressor(RegressorMixin):
    pass


trait OneClassSupportVector(OutlierMixin, SampleScorer):
    pass
