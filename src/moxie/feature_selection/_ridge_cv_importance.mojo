"""Coefficient adapter for native dense RidgeCV."""

from moxie.linear_model._ridge_cv import RidgeCV, RidgeCVScorer, _NoRidgeCVScorer
from ._model_importance import DenseFeatureImportance


def _coefficients[dtype: DType, Scorer: RidgeCVScorer](
    model: RidgeCV[dtype, Scorer],
) raises -> model.Input:
    return model.coef_.copy()


comptime RidgeCVImportance[
    dt: DType = DType.float64,
    Scorer: RidgeCVScorer = _NoRidgeCVScorer,
] = DenseFeatureImportance[RidgeCV[dt, Scorer], dt, coefficients=_coefficients[dt, Scorer]]
