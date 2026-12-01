"""Native numeric array targets at the LDA and QDA public entry points."""
from std.math import inf, nan
from std.testing import assert_equal, assert_false, assert_raises
from numojo import Item, NDArray, Shape, zeros
from numojo.core.layout.ndstrides import NDArrayStrides
from moxie.base import clone
from moxie._discriminant_analysis._labels import supports_numeric_array_labels
from moxie.compose import ColumnTable
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from support.fixtures import matrix


def check[dtype: DType]() raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var X = matrix[dtype](6, 1, [2.0, 3.0, 5.0, -5.0, -3.0, -2.0])
    var table = Table(zeros[dtype](Shape(6, 0)), [])
    table.add_numeric("length", X.reshape(Shape(6)))
    var wrong_names = Table(X, ["width"])
    var weights = matrix[dtype](1, 6, [4.0, 1.0, 1.0, 1.0, 1.0, 1.0]).reshape(Shape(6))
    var low = 9007199254740992
    var high = low + 1
    var expected: List[Int] = [high, high, high, low, low, low]
    var backing = zeros[DType.int64](Shape(12))
    for row in range(6):
        backing.unsafe_set(11 - 2 * row, Int64(expected[row]))
    var y = backing.view_with_layout(Shape(6), NDArrayStrides(-2), 11)
    var column = backing.view_with_layout(Shape(6, 1), NDArrayStrides(-2, 1), 11)
    var invalid = zeros[DType.int64](Shape(6, 2))
    var short = zeros[DType.int64](Shape(5))
    var scoring = zeros[DType.int64](Shape(6))
    for row in range(6):
        scoring[Item(row)] = y[Item(row)]
    scoring[Item(0)] = Int64(low)

    var lda = LinearDiscriminantAnalysis[dtype]()
    var qda = QuadraticDiscriminantAnalysis[dtype]()
    with assert_raises(contains="NotFittedError"):
        _ = lda.score(X, invalid)
    with assert_raises(contains="NotFittedError"):
        _ = qda.score(table, invalid)

    assert_equal(lda.fit(X, column).predict(X), expected)
    assert_equal(qda.fit(X, y).predict(X), expected)
    assert_equal(lda.score(X, y), 1.0)
    assert_equal(qda.score(X, column), 1.0)
    assert_equal(lda.fit(table, y).feature_names_in_.value(), ["length"])
    assert_equal(qda.fit(table, column).feature_names_in_.value(), ["length"])
    assert_equal(lda.classes_, [low, high])
    assert_equal(qda.classes_, [low, high])
    var lda_score = lda.score(table, scoring, sample_weight=weights.copy())
    var qda_score = qda.score(table, scoring, sample_weight=weights.copy())
    var lda_labels = lda.predict(table)
    var qda_labels = qda.predict(table)
    var lda_probabilities = lda.predict_proba(table).reshape(Shape(12))
    var qda_probabilities = qda.predict_proba(table).reshape(Shape(12))
    print("lda|", String(dtype), "|", lda_labels, "|", lda_probabilities.tolist(), "|", lda_score, sep="")
    print("qda|", String(dtype), "|", qda_labels, "|", qda_probabilities.tolist(), "|", qda_score, sep="")
    with assert_raises(contains="feature names"):
        _ = lda.score(wrong_names, y)
    with assert_raises(contains="feature names"):
        _ = qda.score(wrong_names, y)

    var direct = lda.fit_transform(X, y)
    var named = lda.fit_transform(table, column)
    var component = lda.fit_transform_table(X, column)
    var named_component = lda.fit_transform_table(table, y)
    var output = lda.fit_transform_output(X, y)
    var named_output = lda.set_output(transform="table").fit_transform_output(table, column)
    assert_equal(component.schema().names, ["lineardiscriminantanalysis0"])
    assert_equal(named_component.schema().names, component.schema().names)
    assert_equal(named_output[Table].schema().names, component.schema().names)
    for row in range(6):
        var value = direct.item(row, 0)
        assert_equal(named.item(row, 0), value)
        assert_equal(component.values().item(row, 0), value)
        assert_equal(named_component.values().item(row, 0), value)
        assert_equal(output[Dense].item(row, 0), value)
        assert_equal(named_output[Table].values().item(row, 0), value)
        assert_equal(y[Item(row)], Int64(expected[row]))
    print("projection|", String(dtype), "|", direct.tolist(), sep="")

    assert_false(clone(lda).__sklearn_is_fitted__())
    assert_false(clone(qda).__sklearn_is_fitted__())
    with assert_raises(contains="one-dimensional array or a single column"):
        _ = lda.fit_transform_output(table, invalid)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = qda.fit(table, short)
    assert_false(lda.__sklearn_is_fitted__())
    assert_false(qda.__sklearn_is_fitted__())
    assert_false(Bool(lda.feature_names_in_))
    assert_false(Bool(qda.feature_names_in_))

    var typed_lda = LinearDiscriminantAnalysis[dtype, Int64]()
    var typed_qda = QuadraticDiscriminantAnalysis[dtype, Int64]()
    assert_equal(typed_lda.fit(X, y).classes_, [Int64(low), Int64(high)])
    assert_equal(typed_qda.fit(X, y).classes_, [Int64(low), Int64(high)])


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_other_widths[DType.float32]()
    check_other_widths[DType.float64]()
    check_floating[DType.float32, DType.float64]()
    check_floating[DType.float64, DType.float32]()
    check_boolean[DType.float32]()
    check_boolean[DType.float64]()
    print("PASS: discriminant classifiers accept native numeric array targets")


def check_other_widths[dtype: DType]() raises:
    var X = matrix[dtype](6, 1, [2.0, 3.0, 5.0, -5.0, -3.0, -2.0])
    var table = ColumnTable[dtype](X, ["length"])
    var weights = matrix[dtype](1, 6, [4.0, 1.0, 1.0, 1.0, 1.0, 1.0]).reshape(Shape(6))
    var signed = zeros[DType.int32](Shape(6))
    var wide = zeros[DType.uint64](Shape(6, 1))
    var unsigned = zeros[DType.uint32](Shape(6))
    var low = UInt64(9223372036854775808)
    var high = low + 1
    for row in range(6):
        signed[Item(row)] = 500 if row < 3 else -500
        wide[Item(row, 0)] = high if row < 3 else low
        unsigned[Item(row)] = 4000000001 if row < 3 else 4000000000

    var lda = LinearDiscriminantAnalysis[dtype, Int32]()
    var qda = QuadraticDiscriminantAnalysis[dtype, UInt64]()
    var projection = lda.fit_transform_table(table, signed)
    assert_equal(lda.classes_, [Int32(-500), Int32(500)])
    assert_equal(lda.fit(table, signed).predict(X), [
        Int32(500), Int32(500), Int32(500), Int32(-500), Int32(-500), Int32(-500),
    ])
    assert_equal(qda.fit(X, wide).classes_, [low, high])
    var expected: List[UInt64] = [high, high, high, low, low, low]
    var labels = qda.fit(table, wide).predict(table)
    assert_equal(labels, expected)
    assert_equal(lda.score(table, signed), 1.0)
    wide[Item(0, 0)] = low
    var score = qda.score(table, wide, sample_weight=weights.copy())
    var probabilities = qda.predict_proba(table).reshape(Shape(12))
    print("qda-uint64|", String(dtype), "|", labels, "|", probabilities.tolist(), "|", score, sep="")
    print("projection-int32|", String(dtype), "|", projection.values().tolist(), sep="")

    var default_lda = LinearDiscriminantAnalysis[dtype]()
    assert_equal(default_lda.fit(X, unsigned).classes_, [4000000000, 4000000001])
    assert_equal(default_lda.score(X, unsigned), 1.0)


def check_floating[dtype: DType, target_dtype: DType]() raises where (
    supports_numeric_array_labels[Scalar[target_dtype], target_dtype]
    and supports_numeric_array_labels[Int, target_dtype]
):
    comptime Label = Scalar[target_dtype]
    var X = matrix[dtype](6, 1, [2.0, 3.0, 5.0, -5.0, -3.0, -2.0])
    var table = ColumnTable[dtype](X, ["length"])
    var backing = zeros[target_dtype](Shape(12))
    var high = Label(500)
    var low = Label(-500)
    var expected: List[Label] = [high, high, high, low, low, low]
    for row in range(6):
        backing.unsafe_set(11 - 2 * row, expected[row])
    var y = backing.view_with_layout(Shape(6), NDArrayStrides(-2), 11)
    var column = backing.view_with_layout(Shape(6, 1), NDArrayStrides(-2, 1), 11)

    var lda = LinearDiscriminantAnalysis[dtype, Label]()
    var qda = QuadraticDiscriminantAnalysis[dtype, Label]()
    var projected = lda.set_output(transform="table").fit_transform_output(table, column)
    assert_equal(lda.classes_, [low, high])
    assert_equal(qda.fit(table, y).classes_, [low, high])
    assert_equal(lda.predict(table), expected)
    assert_equal(qda.predict(table), expected)
    print("projection-float|", String(dtype), "|", projected[ColumnTable[dtype]].values().tolist(), sep="")
    var weights = matrix[dtype](1, 6, [4.0, 1.0, 1.0, 1.0, 1.0, 1.0]).reshape(Shape(6))
    var scoring = y.copy()
    scoring[Item(0)] = low
    var lda_probabilities = lda.predict_proba(table).reshape(Shape(12))
    var qda_probabilities = qda.predict_proba(table).reshape(Shape(12))
    print("lda-float|", String(dtype), "|", lda.predict(table), "|",
          lda_probabilities.tolist(), "|", lda.score(table, scoring, weights.copy()), sep="")
    print("qda-float|", String(dtype), "|", qda.predict(table), "|",
          qda_probabilities.tolist(), "|", qda.score(table, scoring, weights.copy()), sep="")
    for row in range(6):
        assert_equal(y[Item(row)], expected[row])

    var default_lda = LinearDiscriminantAnalysis[dtype]()
    var default_qda = QuadraticDiscriminantAnalysis[dtype]()
    assert_equal(default_lda.fit(X, y).classes_, [-500, 500])
    assert_equal(default_qda.fit(X, column).classes_, [-500, 500])
    assert_equal(default_lda.score(X, column), 1.0)
    assert_equal(default_qda.score(X, y), 1.0)

    scoring[Item(0)] = Label(0.5)
    with assert_raises(contains="continuous y"):
        _ = lda.score(table, scoring)
    with assert_raises(contains="continuous y"):
        _ = qda.fit(X, scoring)
    assert_false(qda.__sklearn_is_fitted__())
    scoring[Item(0)] = Label(nan[DType.float64]())
    with assert_raises(contains="NaN or infinity"):
        _ = lda.fit_transform_table(table, scoring)
    assert_false(lda.__sklearn_is_fitted__())
    scoring[Item(0)] = Label(inf[DType.float64]())
    with assert_raises(contains="NaN or infinity"):
        _ = default_qda.score(X, scoring)
    scoring[Item(0)] = Label(9223372036854775808.0)
    with assert_raises(contains="continuous y"):
        _ = default_lda.fit(X, scoring)
    scoring[Item(0)] = Label(-9223372036854775808.0)
    assert_equal(default_lda.fit(X, scoring).classes_[0], -9223372036854775808)

    assert_equal(lda.fit(X, expected).predict(X), expected)
    assert_equal(qda.fit(table, expected).predict(table), expected)
    assert_equal(lda.score(X, expected), 1.0)
    assert_equal(qda.score(table, expected), 1.0)
    var list_labels = expected.copy()
    list_labels[0] = Label(0.5)
    with assert_raises(contains="continuous y"):
        _ = lda.score(X, list_labels)
    with assert_raises(contains="continuous y"):
        _ = qda.score(table, list_labels)
    with assert_raises(contains="continuous y"):
        _ = lda.fit_transform_table(table, list_labels.copy())
    with assert_raises(contains="continuous y"):
        _ = qda.fit(X, list_labels)
    assert_false(lda.__sklearn_is_fitted__())
    assert_false(qda.__sklearn_is_fitted__())

    list_labels[0] = Label(nan[DType.float64]())
    with assert_raises(contains="NaN or infinity"):
        _ = lda.fit(X, list_labels)
    list_labels[0] = Label(inf[DType.float64]())
    with assert_raises(contains="NaN or infinity"):
        _ = qda.fit(table, list_labels)
    list_labels[0] = Label(9223372036854775808.0)
    with assert_raises(contains="continuous y"):
        _ = qda.fit(X, list_labels)
    list_labels[0] = Label(-9223372036854775808.0)
    assert_equal(lda.fit(X, list_labels).classes_[0], list_labels[0])


def check_boolean[dtype: DType]() raises:
    comptime Logical = Scalar[DType.bool]
    comptime Table = ColumnTable[dtype]
    var X = matrix[dtype](6, 1, [2.0, 3.0, 5.0, -5.0, -3.0, -2.0])
    var table = Table(X, ["length"])
    var expected: List[Bool] = [True, True, True, False, False, False]
    var backing = zeros[DType.bool](Shape(12))
    for row in range(6):
        backing.unsafe_set(11 - 2 * row, Logical(expected[row]))
    var y = backing.view_with_layout(Shape(6), NDArrayStrides(-2), 11)
    var column = backing.view_with_layout(Shape(6, 1), NDArrayStrides(-2, 1), 11)

    var lda = LinearDiscriminantAnalysis[dtype, Bool]()
    var qda = QuadraticDiscriminantAnalysis[dtype, Bool]()
    var projection = lda.set_output(transform="table").fit_transform_output(table, column)
    assert_equal(lda.classes_, [False, True])
    assert_equal(qda.fit(table, column).classes_, [False, True])
    assert_equal(lda.predict(table), expected)
    assert_equal(qda.predict(table), expected)
    print("projection-bool|", String(dtype), "|", projection[Table].values().tolist(), sep="")

    var weights = matrix[dtype](1, 6, [4.0, 1.0, 1.0, 1.0, 1.0, 1.0]).reshape(Shape(6))
    var scoring = y.copy()
    scoring[Item(0)] = Logical(False)
    var lda_labels = lda.predict(table)
    var qda_labels = qda.predict(table)
    var lda_probabilities = lda.predict_proba(table).reshape(Shape(12))
    var qda_probabilities = qda.predict_proba(table).reshape(Shape(12))
    print("lda-bool|", String(dtype), "|", lda_labels, "|",
          lda_probabilities.tolist(), "|", lda.score(table, scoring, weights.copy()), sep="")
    print("qda-bool|", String(dtype), "|", qda_labels, "|",
          qda_probabilities.tolist(), "|", qda.score(table, scoring, weights.copy()), sep="")
    for row in range(6):
        assert_equal(Bool(y[Item(row)]), expected[row])

    var default_lda = LinearDiscriminantAnalysis[dtype]()
    var default_qda = QuadraticDiscriminantAnalysis[dtype]()
    assert_equal(default_lda.fit(X, y).classes_, [0, 1])
    assert_equal(default_qda.fit(X, column).classes_, [0, 1])
    assert_equal(default_lda.score(X, column), 1.0)
    assert_equal(default_qda.score(X, y), 1.0)

    var scalar_lda = LinearDiscriminantAnalysis[dtype, Logical]()
    assert_equal(scalar_lda.fit(X, column).classes_, [Logical(False), Logical(True)])
    var invalid = zeros[DType.bool](Shape(6, 2))
    with assert_raises(contains="one-dimensional array or a single column"):
        _ = qda.fit(table, invalid)
    assert_false(qda.__sklearn_is_fitted__())
