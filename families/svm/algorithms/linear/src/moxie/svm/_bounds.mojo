# Adapted from sklearn/svm/_bounds.py; BSD-3-Clause.
"""Dense l1_min_c using the accepted matrix product and shared axis reduction."""
import numojo as nm
from std.math import abs, isfinite, max
from moxie.utils.extmath import sum_axis2d
from moxie.utils.validation import check_consistent_length
from moxie.svm._contracts import (
    Dense, _classifier_array_labels, _kernel_float64, validate_matrix,
)
from moxie.svm._linear import _labels, _codes


def l1_min_c[Label: Copyable & Comparable & Deinitable](
    X: Dense, y: List[Label], *, loss: String = "squared_hinge",
    fit_intercept: Bool = True, intercept_scaling: Float64 = 1.0,
) raises -> Float64:
    validate_matrix(X)
    check_consistent_length(X.shape[0], len(y))
    if loss != "squared_hinge" and loss != "log":
        raise Error("ValueError: loss must be squared_hinge or log")
    if not isfinite(intercept_scaling) or intercept_scaling <= 0:
        raise Error("ValueError: intercept_scaling must be positive and finite")
    var classes = _labels(y)
    var codes = _codes(y, classes)
    var rows = len(classes)
    if rows <= 2:
        rows = 1
    var signs = nm.full[DType.float64](nm.Shape(rows, X.shape[0]), -1.0)
    for i in range(X.shape[0]):
        if len(classes) == 2:
            if codes.unsafe_get(i) == 1:
                signs.unsafe_set(i, 1.0)
        elif len(classes) > 2:
            signs.unsafe_set(Int(codes.unsafe_get(i)) * X.shape[0] + i, 1.0)
    var product = signs @ X
    var denominator = Float64(0)
    for i in range(product.size):
        denominator = max(denominator, abs(product.unsafe_get(i)))
    if fit_intercept:
        var sums = sum_axis2d(signs, 1)
        for i in range(rows):
            denominator = max(denominator, abs(sums.unsafe_get(i) * intercept_scaling))
    if denominator == 0:
        raise Error("ValueError: ill-posed l1_min_c: all coefficients always zero")
    if loss == "log":
        return 2.0 / denominator
    return 0.5 / denominator


def l1_min_c[Label: Copyable & Comparable & Deinitable](
    X: nm.NDArray[DType.float32], y: List[Label], *, loss: String = "squared_hinge",
    fit_intercept: Bool = True, intercept_scaling: Float64 = 1.0,
) raises -> Float64:
    return l1_min_c(
        _kernel_float64(X), y, loss=loss, fit_intercept=fit_intercept,
        intercept_scaling=intercept_scaling,
    )


def l1_min_c[dtype: DType, target_dtype: DType](
    X: nm.NDArray[dtype], y: nm.NDArray[target_dtype], *,
    loss: String = "squared_hinge", fit_intercept: Bool = True,
    intercept_scaling: Float64 = 1.0,
) raises -> Float64:
    """Compute the bound for a rank-one array of discrete labels."""
    comptime assert dtype == DType.float32 or dtype == DType.float64, (
        "l1_min_c requires Float32 or Float64 features"
    )
    comptime assert (
        target_dtype.is_integral() or target_dtype == DType.bool
        or target_dtype == DType.float32 or target_dtype == DType.float64
    ), "l1_min_c requires integer, Boolean, Float32 or Float64 array labels"
    if X.ndim != 2:
        raise Error("ValueError: expected dense rank-2 input")
    var labels = _classifier_array_labels[Scalar[target_dtype]](y, X.shape[0])
    comptime if dtype == DType.float64:
        return l1_min_c(
            rebind[Dense](X), labels, loss=loss, fit_intercept=fit_intercept,
            intercept_scaling=intercept_scaling,
        )
    else:
        return l1_min_c(
            _kernel_float64(X), labels, loss=loss, fit_intercept=fit_intercept,
            intercept_scaling=intercept_scaling,
        )
