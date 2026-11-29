"""Coefficient adapters for dense LassoCV and ElasticNetCV."""

from moxie.linear_model._coordinate_cv import _CoordinateCV
from ._model_importance import DenseFeatureImportance


def _coefficients[lasso: Bool, dtype: DType](
    model: _CoordinateCV[lasso, dtype],
) raises -> model.Input:
    return model.coef_.copy()


def _l1_default[lasso: Bool, dtype: DType](
    model: _CoordinateCV[lasso, dtype],
) -> Bool:
    return lasso or (
        model.__sklearn_is_fitted__() and abs(model.l1_ratio_ - 1) <= 1.001e-5
    )


comptime LassoCVImportance[dt: DType = DType.float64] = DenseFeatureImportance[
    _CoordinateCV[True, dt], dt,
    coefficients=_coefficients[True, dt], l1_default=_l1_default[True, dt],
]

comptime ElasticNetCVImportance[dt: DType = DType.float64] = DenseFeatureImportance[
    _CoordinateCV[False, dt], dt,
    coefficients=_coefficients[False, dt], l1_default=_l1_default[False, dt],
]
