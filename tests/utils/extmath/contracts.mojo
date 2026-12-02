"""Contracts for the dense reductions in moxie.utils.extmath."""
from moxie.utils.extmath import sum_axis2d, row_squared_norms
from numojo import Shape, Item
import numojo as nm
from std.testing import assert_equal, assert_raises


def reductions[dtype: DType]() raises:
    # [[0, 1, 2], [3, 4, 5]]
    var a = nm.zeros[dtype](Shape(2, 3))
    for i in range(2):
        for j in range(3):
            a[Item(i, j)] = Scalar[dtype](i * 3 + j)

    var norms = row_squared_norms(a)
    assert_equal(norms.ndim, 1)
    assert_equal(norms.size, 2)
    assert_equal(norms.item(0), 5)
    assert_equal(norms.item(1), 50)

    var columns = sum_axis2d(a, 0)
    assert_equal(columns.size, 3)
    assert_equal(columns.item(0), 3)
    assert_equal(columns.item(2), 7)
    # Negative axes follow NumPy: -2 is axis 0, -1 is axis 1.
    var negative = sum_axis2d(a, -2)
    for j in range(3):
        assert_equal(negative.item(j), columns.item(j))
    var rows = sum_axis2d(a, -1)
    assert_equal(rows.size, 2)
    assert_equal(rows.item(0), 3)
    assert_equal(rows.item(1), 12)

    # Summing over an empty axis yields zeros of the remaining length.
    var empty = nm.zeros[dtype](Shape(0, 3))
    var reduced = sum_axis2d(empty, 0)
    assert_equal(reduced.size, 3)
    assert_equal(reduced.item(0), 0)

    with assert_raises(contains="ValueError"):
        _ = sum_axis2d(a, 2)
    with assert_raises(contains="ValueError"):
        _ = sum_axis2d(a, -3)
    var vector = nm.zeros[dtype](Shape(3))
    with assert_raises(contains="ValueError"):
        _ = sum_axis2d(vector, 0)
    with assert_raises(contains="ValueError"):
        _ = row_squared_norms(vector)


def main() raises:
    reductions[DType.float32]()
    reductions[DType.float64]()
    print("PASS extmath reductions")
