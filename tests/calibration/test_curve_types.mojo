from std.testing import assert_equal, assert_raises
import numojo as nm
from moxie.calibration import calibration_curve


def assert_two_bins(
    result: Tuple[nm.NDArray[DType.float64], nm.NDArray[DType.float64]],
) raises:
    assert_equal(result[0].size, 2)
    assert_equal(result[1].size, 2)
    assert_equal(result[0].item(0), 0)
    assert_equal(result[0].item(1), 1)
    assert_equal(result[1].item(0), 0.125)
    assert_equal(result[1].item(1), 0.875)


def main() raises:
    var y = nm.zeros[DType.float32](nm.Shape(4))
    var p = nm.zeros[DType.float32](nm.Shape(4))
    y[nm.Item(2)] = 1
    y[nm.Item(3)] = 1
    p[nm.Item(1)] = 0.25
    p[nm.Item(2)] = 0.75
    p[nm.Item(3)] = 1
    assert_two_bins(calibration_curve(y, p, n_bins=2))
    var columns = nm.array[DType.float32](
        "[[0, 9], [0.25, 9], [0.75, 9], [1, 9]]"
    )
    var reversed_column = columns.view_with_layout(
        nm.Shape(4, 1), nm.NDArrayStrides(-2, 1), 6
    )
    var reversed_labels = y.view_with_layout(
        nm.Shape(4), nm.NDArrayStrides(-1), 3
    )
    assert_two_bins(calibration_curve(reversed_labels, reversed_column, n_bins=2))
    var labels64 = y.astype[DType.float64]()
    var columns64 = columns.astype[DType.float64]()
    var reversed_labels64 = labels64.view_with_layout(
        nm.Shape(4), nm.NDArrayStrides(-1), 3
    )
    var reversed_column64 = columns64.view_with_layout(
        nm.Shape(4, 1), nm.NDArrayStrides(-2, 1), 6
    )
    assert_two_bins(calibration_curve(reversed_labels64, reversed_column64, n_bins=2))
    with assert_raises(contains="one-dimensional array or single column"):
        _ = calibration_curve(y, columns)
    var labels: List[String] = ["no", "no", "yes", "yes"]
    assert_two_bins(calibration_curve(labels, p, n_bins=2, pos_label=String("yes")))
    var reversed_strings: List[String] = ["yes", "yes", "no", "no"]
    assert_two_bins(
        calibration_curve(
            reversed_strings, reversed_column, n_bins=2, pos_label=String("yes")
        )
    )
    with assert_raises():
        _ = calibration_curve(labels, p)
    labels[0] = "third"
    with assert_raises():
        _ = calibration_curve(labels, p, pos_label=String("yes"))
    print("PASS: Float32 and string-label calibration curves with strided columns")
