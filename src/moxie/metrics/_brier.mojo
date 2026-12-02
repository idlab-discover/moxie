# Brier score semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Brier loss and Brier skill score for dense probabilities."""

from std.math import isfinite, nan, sqrt
from std.sys import stderr

from moxie.utils.multiclass import StringTarget, type_of_target
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._confusion import _Label, _numeric_labels, _validate_weights
from moxie.metrics._log_loss import (
    _d2_undefined, _numeric_probability_labels, _probability_class_codes,
)
from moxie.metrics._ranking import _binary_classes
from numojo import Item, NDArray


def _probability_columns[dtype: DType](y_proba: NDArray[dtype]) raises -> Int:
    comptime assert dtype == DType.float32 or dtype == DType.float64, (
        "Brier scores require Float32 or Float64 probabilities"
    )
    if y_proba.ndim == 1:
        return 1
    if y_proba.ndim != 2 or y_proba.shape[1] == 0:
        raise Error("ValueError: y_proba must be a vector or a nonempty matrix")
    return y_proba.shape[1]


def _brier_reduce[
    dtype: DType, TargetValue: def(Int, Int) raises -> Float64, //, skill: Bool,
](
    y_proba: NDArray[dtype], rows: Int, columns: Int, target_value: TargetValue,
    weights: _Weights, scale_by_half: Optional[Bool],
) raises -> Float64:
    _check_rows(rows, y_proba.shape[0])
    _validate_weights(weights, rows)
    comptime eps = Float64(2.0 ** -23 if dtype == DType.float32 else 2.0 ** -52)
    comptime tolerance = sqrt(eps) + 1e-8
    var classes = max(2, columns)
    var mean = List[Float64]()
    comptime if skill:
        mean = List[Float64](length=classes, fill=0)
    var loss: Float64 = 0
    var weight_sum: Float64 = 0
    var unnormalized = False
    for row in range(rows):
        var weight = weights.value()[Item(row)] if weights else Float64(1)
        var positive: Scalar[dtype] = 0
        if columns == 1:
            positive = y_proba[Item(row)] if y_proba.ndim == 1 else y_proba[Item(row, 0)]
        var row_sum: Float64 = 0
        var row_loss: Float64 = 0
        for column in range(classes):
            var probability: Scalar[dtype]
            if columns == 1:
                probability = 1 - positive if column == 0 else positive
            else:
                probability = y_proba[Item(row, column)]
            if not isfinite(probability) or probability < 0 or probability > 1:
                raise Error("ValueError: y_proba values must be finite and in [0, 1]")
            var target = target_value(row, column)
            var residual = target - Float64(probability)
            row_loss += residual * residual
            row_sum += Float64(probability)
            comptime if skill:
                mean[column] += weight * target
        if columns > 1 and abs(Float64(Scalar[dtype](row_sum)) - 1) > tolerance:
            unnormalized = True
        loss += weight * row_loss
        weight_sum += weight
    if unnormalized:
        print(
            "UserWarning: The y_prob values do not sum to one. Make sure to pass probabilities.",
            file=stderr,
        )
    if weight_sum == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    comptime if skill:
        for column in range(classes):
            mean[column] /= weight_sum
        var null_loss: Float64 = 0
        for row in range(rows):
            var weight = weights.value()[Item(row)] if weights else Float64(1)
            var row_loss: Float64 = 0
            for column in range(classes):
                var residual = target_value(row, column) - mean[column]
                row_loss += residual * residual
            null_loss += weight * row_loss
        var baseline = null_loss / weight_sum
        var observed = loss / weight_sum
        if baseline == 0:
            if observed == 0:
                print("RuntimeWarning: invalid value encountered in divide", file=stderr)
            else:
                print("RuntimeWarning: divide by zero encountered in divide", file=stderr)
        return 1 - observed / baseline
    else:
        var scale: Float64 = 0.5 if scale_by_half.or_else(classes == 2) else 1
        return loss / weight_sum * scale


def _brier_single[Label: _Label, dtype: DType, //, skill: Bool](
    y_true: List[Label], y_proba: NDArray[dtype], columns: Int, sample_weight: _Weights,
    pos_label: Optional[Label], labels: Optional[List[Label]], scale_by_half: Optional[Bool],
    numeric_labels: Optional[Tuple[Label, Label, Label]],
) raises -> Float64:
    _check_rows(len(y_true), y_proba.shape[0])
    if columns == 1:
        var classes = _binary_classes(y_true)
        var positive: Label
        if pos_label:
            positive = pos_label.value().copy()
        elif numeric_labels:
            ref conventional = numeric_labels.value()
            ref highest = classes[len(classes) - 1]
            # A fold containing only 0 or -1 still uses 1 as the positive class.
            if len(classes) == 1 and (highest == conventional[0] or highest == conventional[1]):
                positive = conventional[2].copy()
            else:
                positive = highest.copy()
        else:
            raise Error("ValueError: specify pos_label for binary string targets")

        def binary_target(row: Int, column: Int) raises {imm y_true, imm positive} -> Float64:
            return Float64((y_true[row] == positive) == (column == 1))

        return _brier_reduce[skill](
            y_proba, len(y_true), columns, binary_target, sample_weight, scale_by_half,
        )

    var encoding = _probability_class_codes(y_true, labels, "Brier loss")
    if encoding.classes != columns:
        raise Error("ValueError: class count does not match y_proba")

    def multiclass_target(row: Int, column: Int) raises {imm encoding} -> Float64:
        return Float64(encoding.codes[row] == column)

    return _brier_reduce[skill](
        y_proba, len(y_true), columns, multiclass_target, sample_weight, scale_by_half,
    )


def _brier_numeric[target_dtype: DType, dtype: DType, //, skill: Bool](
    y_true: NDArray[target_dtype], y_proba: NDArray[dtype], sample_weight: _Weights,
    pos_label: Optional[Scalar[target_dtype]], labels: Optional[List[Scalar[target_dtype]]],
    scale_by_half: Optional[Bool],
) raises -> Float64:
    if y_true.ndim == 0:
        raise Error("ValueError: y_true must be a vector or matrix")
    comptime if skill:
        if _d2_undefined(y_true.shape[0], y_proba, sample_weight):
            return nan[DType.float64]()
    var columns = _probability_columns(y_proba)
    if y_true.ndim == 2 and y_true.shape[1] > 1:
        if columns != y_true.shape[1] or labels or type_of_target(y_true) != "multilabel-indicator":
            raise Error("ValueError: expected a matching indicator target with implicit column labels")

        def indicator_target(row: Int, column: Int) raises {imm y_true} -> Float64:
            return Float64(y_true[Item(row, column)])

        return _brier_reduce[skill](
            y_proba, y_true.shape[0], columns, indicator_target, sample_weight, scale_by_half,
        )
    var order: Optional[List[Scalar[target_dtype]]] = None
    if columns > 1:
        order = _numeric_probability_labels(labels)
    comptime Label = Scalar[target_dtype]
    return _brier_single[skill](
        _numeric_labels(y_true), y_proba, columns, sample_weight, pos_label, order, scale_by_half,
        (Label(0), Label(-1), Label(1)),
    )


def _brier_list[Label: _Label, dtype: DType, //, skill: Bool](
    y_true: List[Label], y_proba: NDArray[dtype], sample_weight: _Weights,
    pos_label: Optional[Label], labels: Optional[List[Label]], scale_by_half: Optional[Bool],
) raises -> Float64:
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    comptime if skill:
        if _d2_undefined(len(y_true), y_proba, sample_weight):
            return nan[DType.float64]()
    var numeric_labels: Optional[Tuple[Label, Label, Label]] = None
    comptime if Label == Int:
        numeric_labels = rebind_var[Tuple[Label, Label, Label]]((0, -1, 1))
    return _brier_single[skill](
        y_true, y_proba, _probability_columns(y_proba), sample_weight,
        pos_label, labels, scale_by_half, numeric_labels,
    )


def brier_score_loss[target_dtype: DType, dtype: DType](
    y_true: NDArray[target_dtype], y_proba: NDArray[dtype], *, sample_weight: _Weights = None,
    pos_label: Optional[Scalar[target_dtype]] = None, labels: Optional[List[Scalar[target_dtype]]] = None,
    scale_by_half: Optional[Bool] = None,
) raises -> Float64:
    """Mean squared probability error for dense numeric labels or indicators."""
    return _brier_numeric[False](y_true, y_proba, sample_weight, pos_label, labels, scale_by_half)


def brier_score_loss[Label: _Label, dtype: DType](
    y_true: List[Label], y_proba: NDArray[dtype], *, sample_weight: _Weights = None,
    pos_label: Optional[Label] = None, labels: Optional[List[Label]] = None,
    scale_by_half: Optional[Bool] = None,
) raises -> Float64:
    """Mean squared probability error for integer or string labels."""
    return _brier_list[False](y_true, y_proba, sample_weight, pos_label, labels, scale_by_half)


def brier_score_loss[dtype: DType](
    y_true: StringTarget, y_proba: NDArray[dtype], *, sample_weight: _Weights = None,
    pos_label: Optional[String] = None, labels: Optional[List[String]] = None,
    scale_by_half: Optional[Bool] = None,
) raises -> Float64:
    """Mean squared probability error for a single column of string labels."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return _brier_list[False](
        y_true.values(), y_proba, sample_weight, pos_label, labels, scale_by_half,
    )


def d2_brier_score[target_dtype: DType, dtype: DType](
    y_true: NDArray[target_dtype], y_proba: NDArray[dtype], *, sample_weight: _Weights = None,
    pos_label: Optional[Scalar[target_dtype]] = None, labels: Optional[List[Scalar[target_dtype]]] = None,
) raises -> Float64:
    """Fraction of Brier loss explained for dense numeric labels or indicators."""
    return _brier_numeric[True](y_true, y_proba, sample_weight, pos_label, labels, None)


def d2_brier_score[Label: _Label, dtype: DType](
    y_true: List[Label], y_proba: NDArray[dtype], *, sample_weight: _Weights = None,
    pos_label: Optional[Label] = None, labels: Optional[List[Label]] = None,
) raises -> Float64:
    """Fraction of Brier loss explained for integer or string labels."""
    return _brier_list[True](y_true, y_proba, sample_weight, pos_label, labels, None)


def d2_brier_score[dtype: DType](
    y_true: StringTarget, y_proba: NDArray[dtype], *, sample_weight: _Weights = None,
    pos_label: Optional[String] = None, labels: Optional[List[String]] = None,
) raises -> Float64:
    """Fraction of Brier loss explained for a single column of string labels."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return _brier_list[True](y_true.values(), y_proba, sample_weight, pos_label, labels, None)
