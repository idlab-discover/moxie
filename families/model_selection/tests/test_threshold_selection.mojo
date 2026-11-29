from std.math import inf, nan
from std.testing import assert_equal, assert_raises

from moxie.model_selection._classification_threshold import (
    _ThresholdCurve, _select_threshold, _threshold_grid,
)
from numojo import Item, NDArray, Shape, Strides, array


def emit[dtype: DType](name: String, values: NDArray[dtype]) raises:
    for point in range(values.size):
        print(name, point, values[Item(point)])


def check_sampled_folds[dtype: DType](name: String) raises where dtype.is_floating_point():
    var first = _threshold_grid(Scalar[dtype](-0.23), Scalar[dtype](1.06), 4)
    var second = _threshold_grid(Scalar[dtype](0.12), Scalar[dtype](1.35), 4)
    var reversed_knots = array[dtype]([1.5, 0.875, 0.875, 0.75], [4])
    var reversed_scores = array[DType.float64]([1.0, 0.5, 0.375, 0.25], [4])
    var folds: List[_ThresholdCurve[dtype]] = [
        _ThresholdCurve(first^, array[DType.float64]([0.7, 0.9, 0.8, 0.4], [4])),
        _ThresholdCurve(second^, array[DType.float64]([0.75, 0.79, 0.93, 0.55], [4])),
        _ThresholdCurve(
            reversed_knots.view_with_layout(Shape(4), Strides(-1), 3),
            reversed_scores.view_with_layout(Shape(4), Strides(-1), 3),
        ),
    ]
    var selection = _select_threshold(folds, 17)
    emit(name + "_grid", selection.curve.thresholds)
    emit(name + "_scores", selection.curve.scores)
    print(name + "_best", 0, selection.best_index)


def check_mixed_folds(name: String, upper: Float64) raises:
    var narrow = _threshold_grid(Float32(-0.23), Float32(1.06), 4)
    var folds = List[_ThresholdCurve[DType.float64]]()
    folds.append(_ThresholdCurve(
        narrow.astype[DType.float64](),
        array[DType.float64]([0.7, 0.9, 0.8, 0.4], [4]),
        widened_from_float32=True,
    ))
    folds.append(_ThresholdCurve(
        _threshold_grid(0.12, upper, 4),
        array[DType.float64]([0.75, 0.79, 0.93, 0.55], [4]),
    ))
    var selection = _select_threshold(folds, 17)
    emit(name + "_grid", selection.curve.thresholds)
    emit(name + "_scores", selection.curve.scores)
    print(name + "_best", 0, selection.best_index)


def main() raises:
    check_sampled_folds[DType.float32]("float32")
    check_sampled_folds[DType.float64]("float64")
    check_mixed_folds("mixed_narrow_bounds", 1.0)
    check_mixed_folds("mixed_wide_bound", 1.35)

    var min_knot = -0.25
    var max_knot = 1.25
    var knots = _threshold_grid(min_knot, max_knot, 4)
    var tied: List[_ThresholdCurve[DType.float64]] = [
        _ThresholdCurve(knots.view(), array[DType.float64]([0.0, 1.0, 1.0, 0.0], [4])),
    ]
    assert_equal(_select_threshold(tied, 7).best_index, 2)
    assert_equal(_threshold_grid(min_knot, max_knot, 1)[Item(0)], min_knot)

    var cutoffs = array[DType.float64]([-1, 0.25, 0.5, 0.75, 2], [5])
    var explicit = _select_threshold(tied, cutoffs)
    cutoffs[Item(0)] = -2
    emit("explicit_grid", explicit.curve.thresholds)
    emit("explicit_scores", explicit.curve.scores)
    print("explicit_best", 0, explicit.best_index)

    var nonfinite: List[_ThresholdCurve[DType.float64]] = [
        _ThresholdCurve(
            knots^, array[DType.float64]([0.0, inf[DType.float64](), inf[DType.float64](), nan[DType.float64]()], [4]),
        ),
    ]
    var nonfinite_selection = _select_threshold(nonfinite, 7)
    emit("nonfinite_scores", nonfinite_selection.curve.scores)
    print("nonfinite_best", 0, nonfinite_selection.best_index)

    with assert_raises(contains="at least one fold"):
        _ = _select_threshold(List[_ThresholdCurve[DType.float64]](), 7)
    with assert_raises(contains="thresholds must be positive"):
        _ = _select_threshold(tied, 0)
    with assert_raises(contains="aligned nonempty vectors"):
        var mismatched: List[_ThresholdCurve[DType.float64]] = [
            _ThresholdCurve(_threshold_grid(min_knot, max_knot, 2), NDArray[DType.float64](Shape(3))),
        ]
        _ = _select_threshold(mismatched, 7)
    with assert_raises(contains="finite and ascending"):
        var unsorted: List[_ThresholdCurve[DType.float64]] = [
            _ThresholdCurve(array[DType.float64]([0.0, 2.0, 1.0], [3]), NDArray[DType.float64](Shape(3))),
        ]
        _ = _select_threshold(unsorted, 7)
    with assert_raises(contains="constant predictions"):
        var nearly_constant: List[_ThresholdCurve[DType.float64]] = [
            _ThresholdCurve(_threshold_grid(1.0, 1.000001, 3), NDArray[DType.float64](Shape(3))),
        ]
        _ = _select_threshold(nearly_constant, 7)
