# Hinge loss semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Hinge loss on dense binary and multiclass decisions."""

from std.math import isfinite

from moxie.utils.multiclass import StringTarget, _find, _unique
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._confusion import _Label, _numeric_labels, _validate_weights
from numojo import Item, NDArray


def _hinge_loss[Label: _Label, dtype: DType](
    y_true: List[Label], pred_decision: NDArray[dtype],
    labels: Optional[List[Label]], sample_weight: _Weights,
) raises -> Float64:
    comptime assert dtype in (DType.float32, DType.float64, DType.int64), (
        "hinge_loss requires Float32, Float64 or Int64 decisions"
    )
    if pred_decision.ndim != 1 and pred_decision.ndim != 2:
        raise Error("ValueError: pred_decision must be a vector or matrix")
    var rows = len(y_true)
    _check_rows(rows, pred_decision.shape[0])
    _validate_weights(sample_weight, rows)

    var classes = _unique(labels.value()) if labels else _unique(y_true)
    var multiclass = len(classes) > 2
    var columns = pred_decision.shape[1] if pred_decision.ndim == 2 else 1
    if multiclass:
        if columns != len(classes):
            raise Error("ValueError: multiclass decisions require one column per class")
    else:
        if labels:
            # Binary sign is defined by observed targets in the reference.
            classes = _unique(y_true)
        if columns != 1 or len(classes) > 2:
            raise Error(
                "ValueError: binary decisions require one column and at most two observed classes"
            )

    var total: Float64 = 0
    var weight_sum: Float64 = 0
    for row in range(rows):
        var loss: Float64
        if multiclass:
            var actual = _find(classes, y_true[row])
            if actual < 0:
                raise Error("ValueError: y_true contains labels absent from labels")
            var correct = pred_decision[Item(row, actual)]
            var competing = pred_decision[Item(row, 1 if actual == 0 else 0)]
            for column in range(columns):
                var decision = pred_decision[Item(row, column)]
                if not isfinite(Float64(decision)):
                    raise Error("ValueError: pred_decision must be finite")
                if column != actual:
                    competing = max(competing, decision)
            loss = Float64(1 - (correct - competing))
        else:
            var decision = (
                pred_decision[Item(row)]
                if pred_decision.ndim == 1
                else pred_decision[Item(row, 0)]
            )
            if not isfinite(Float64(decision)):
                raise Error("ValueError: pred_decision must be finite")
            # A singleton observed class is encoded as -1 by LabelBinarizer.
            var positive = len(classes) == 2 and y_true[row] == classes[1]
            comptime if dtype == DType.int64:
                loss = Float64(1 - (decision if positive else -decision))
            else:
                var margin = Float64(decision)
                loss = 1 - (margin if positive else -margin)
        var weight = sample_weight.value()[Item(row)] if sample_weight else Float64(1)
        total += weight * max(0.0, loss)
        weight_sum += weight

    if weight_sum == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    return total / weight_sum


def hinge_loss[target_dtype: DType, dtype: DType](
    y_true: NDArray[target_dtype], pred_decision: NDArray[dtype], *,
    labels: Optional[List[Scalar[target_dtype]]] = None, sample_weight: _Weights = None,
) raises -> Float64:
    """Average hinge loss for dense numeric labels and decision scores."""
    comptime if target_dtype.is_floating_point():
        if labels:
            for label in labels.value():
                if not isfinite(label):
                    raise Error("ValueError: labels must be finite")
    return _hinge_loss(_numeric_labels(y_true), pred_decision, labels, sample_weight)


def hinge_loss[dtype: DType](
    y_true: StringTarget, pred_decision: NDArray[dtype], *,
    labels: Optional[List[String]] = None, sample_weight: _Weights = None,
) raises -> Float64:
    """Average hinge loss for dense string labels and decision scores."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return _hinge_loss(y_true.values(), pred_decision, labels, sample_weight)


def hinge_loss[Label: _Label, dtype: DType](
    y_true: List[Label], pred_decision: NDArray[dtype], *,
    labels: Optional[List[Label]] = None, sample_weight: _Weights = None,
) raises -> Float64:
    """Average hinge loss for integer or string lists and dense decision scores."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    return _hinge_loss(y_true, pred_decision, labels, sample_weight)
