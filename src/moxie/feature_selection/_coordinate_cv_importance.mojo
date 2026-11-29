"""Coefficient adapters for dense coordinate-descent CV regressors."""

from moxie.linear_model._coordinate_cv import _CoordinateCV
from ._model_importance import DenseFeatureImportance


def _coefficients[lasso: Bool, dtype: DType, multitask: Bool = False](
    model: _CoordinateCV[lasso, dtype, multitask],
) raises -> model.Input:
    return model.coef_.copy()


def _l1_default[lasso: Bool, dtype: DType, multitask: Bool = False](
    model: _CoordinateCV[lasso, dtype, multitask],
) -> Bool:
    # sklearn applies the fitted-ratio rule only to single-target ElasticNetCV.
    return lasso or (
        not multitask and model.__sklearn_is_fitted__()
        and abs(model.l1_ratio_ - 1) <= 1.001e-5
    )


comptime LassoCVImportance[dt: DType = DType.float64] = DenseFeatureImportance[
    _CoordinateCV[True, dt], dt,
    coefficients=_coefficients[True, dt], l1_default=_l1_default[True, dt],
]

comptime ElasticNetCVImportance[dt: DType = DType.float64] = DenseFeatureImportance[
    _CoordinateCV[False, dt], dt,
    coefficients=_coefficients[False, dt], l1_default=_l1_default[False, dt],
]

comptime MultiTaskLassoCVImportance[dt: DType = DType.float64] = DenseFeatureImportance[
    _CoordinateCV[True, dt, True], dt,
    coefficients=_coefficients[True, dt, True], l1_default=_l1_default[True, dt, True],
]

comptime MultiTaskElasticNetCVImportance[dt: DType = DType.float64] = DenseFeatureImportance[
    _CoordinateCV[False, dt, True], dt,
    coefficients=_coefficients[False, dt, True], l1_default=_l1_default[False, dt, True],
]
