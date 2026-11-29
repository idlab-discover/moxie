from std.math import nan
from std.testing import assert_equal, assert_raises

from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSCanonical, PLSRegression
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray, Shape, ones, zeros


def encode(values: NDArray[DType.float64]) raises -> String:
    var fields = List[String](capacity=values.size)
    for i in range(values.size):
        fields.append(String(values.unsafe_get(i)))
    return String(values.shape[0]) + ":" + String(values.shape[1]) + ":" + ",".join(fields)


def check_blocks[flavor: Int](var model: _PLS[flavor, DType.float64]) raises:
    var x = zeros[DType.float64](Shape(6, 3))
    var y = zeros[DType.float64](Shape(6, 2))
    for i in range(x.size):
        x.unsafe_set(i, Float64((i * i + 3 * i) % 19 - 9))
    for i in range(y.size):
        y.unsafe_set(i, Float64((i * i + 2 * i) % 13 - 6))

    var x_scores = ones[DType.float32](Shape(2, 2))
    x_scores.unsafe_set(1, -0.75)
    x_scores.unsafe_set(2, 0.25)
    x_scores.unsafe_set(3, 2.5)
    var y_scores = zeros[DType.float64](Shape(3, 2))
    for i in range(y_scores.size):
        y_scores.unsafe_set(i, Float64(i - 2) / 3.0)

    var x_table = ColumnTable(x_scores, ["second", "first"])
    var y_table = ColumnTable(y_scores, ["target_b", "target_a"])
    var first_y = zeros[DType.float64](Shape(3))
    var second_y = zeros[DType.float64](Shape(3, 1))
    for i in range(3):
        first_y.unsafe_set(i, y_scores.unsafe_get(2 * i))
        second_y.unsafe_set(i, y_scores.unsafe_get(2 * i + 1))
    var gathered_y = ColumnTable(second_y, ["target_a"])
    gathered_y.add_numeric("target_b", first_y, position=0)
    var invalid_y = ColumnTable(ones[DType.float64](Shape(3, 1)), ["only"])
    with assert_raises(contains="NotFittedError"):
        _ = model.inverse_transform(x_table, invalid_y)

    _ = model.fit(x, y)
    var dense = model.inverse_transform(x_scores, y_scores)
    var named_x = model.inverse_transform(x_table, y_scores)
    var named_y = model.inverse_transform(x_scores, y_table)
    var named_both = model.inverse_transform(x_table, y_table)
    var gathered = model.inverse_transform(x_table, gathered_y)
    var reverse_dtypes = model.inverse_transform(
        x_scores.astype[DType.float64](), y_scores.astype[DType.float32]()
    )
    var explicit_dtype = model.inverse_transform[DType.float64](
        x_scores.astype[DType.float64](), y_scores
    )
    var expected_x = encode(dense.x_scores)
    var expected_y = encode(dense.y_scores)
    assert_equal(encode(named_x.x_scores), expected_x)
    assert_equal(encode(named_x.y_scores), expected_y)
    assert_equal(encode(named_y.x_scores), expected_x)
    assert_equal(encode(named_y.y_scores), expected_y)
    assert_equal(encode(named_both.x_scores), expected_x)
    assert_equal(encode(named_both.y_scores), expected_y)
    assert_equal(encode(gathered.x_scores), expected_x)
    assert_equal(encode(gathered.y_scores), expected_y)
    assert_equal(encode(explicit_dtype.x_scores), expected_x)
    assert_equal(encode(explicit_dtype.y_scores), expected_y)
    assert_equal(encode(reverse_dtypes.x_scores), expected_x)

    with assert_raises(contains="y has 1 columns"):
        _ = model.inverse_transform(x_table, invalid_y)
    var invalid_x = ones[DType.float32](Shape(2, 1))
    with assert_raises(contains="X has 1 columns"):
        _ = model.inverse_transform(invalid_x, invalid_y)
    y_scores.unsafe_set(0, nan[DType.float64]())
    var nonfinite_y = ColumnTable(y_scores, ["target_b", "target_a"])
    with assert_raises(contains="NaN"):
        _ = model.inverse_transform(x_scores, nonfinite_y)

    print(model.name() + "|" + expected_x + "|" + expected_y + "|" + encode(reverse_dtypes.y_scores))


def main() raises:
    check_blocks(PLSRegression(2))
    check_blocks(PLSCanonical(2, algorithm="svd"))
    check_blocks(CCA(2))
