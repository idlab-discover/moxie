from std.testing import assert_equal, assert_raises, assert_true
from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSCanonical, PLSRegression, PLSSVD
from moxie.cross_decomposition._contracts import PairedScores
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray, Shape, ones, zeros
from serialization import encode_values, inputs, same_array, same_scores, targets

comptime F64 = DType.float64


def mixed_target(y: NDArray[F64]) raises -> ColumnTable[F64]:
    var rows = y.shape[0]
    var first = zeros[DType.int64](Shape(rows))
    var second = zeros[F64](Shape(rows, 1))
    for row in range(rows):
        first.unsafe_set(row, Int64(y.item(row, 0)))
        second.unsafe_set(row, y.item(row, 1))
    var table = ColumnTable(second, ["alpha"])
    table.add_numeric("zeta", first, position=0)
    return table^


def emit(name: String, operation: String, scores: PairedScores, x_rows: Int, y_rows: Int) raises:
    assert_equal(scores.x_scores.shape, Shape(x_rows, 2))
    assert_equal(scores.y_scores.shape, Shape(y_rows, 2))
    print(name + "|" + operation + "|" + encode_values(scores.x_scores) + "|" + encode_values(scores.y_scores))


@no_inline
def check_pls[flavor: Int](var model: _PLS[flavor, F64]) raises:
    var x = inputs[F64]()
    var y = targets[F64](False)
    var x_table = ColumnTable(x, ["x0", "x1", "x2"])
    var y_table = ColumnTable(y, ["zeta", "alpha"])
    var query = mixed_target(targets[F64](False, rows=4))
    var original_query = query._numeric_input()
    var training = model.fit_transform(x_table, y_table)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.transform(x, y_table), training)
    same_scores(model.fit(x, y_table).transform(x_table, y_table), training)
    assert_true(not model.feature_names_in_)
    same_scores(model.fit_transform(x, y_table), training)
    _ = model.fit(x_table, mixed_target(y))
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    var projection = model.transform(x_table, query)
    var weights = ones[F64](Shape(6))
    weights.unsafe_set(0, 2.0)
    var score = model.score(x_table, y_table, weights.copy())
    assert_equal(model.score(x, y_table, weights.copy()), score)
    assert_equal(model.score(x, y, weights.copy()), score)
    same_array(x_table.values(), x)
    same_array(y_table.values(), y)
    same_array(query._numeric_input(), original_query)
    emit(model.name(), "fit_transform", training, 6, 6)
    emit(model.name(), "transform", projection, 6, 4)
    print(model.name() + "|score|" + String(score))
    var bad = ColumnTable(zeros[F64](Shape(6, 0)), List[String]())
    bad.add_strings("label", ["a", "b", "c", "d", "e", "f"])
    with assert_raises(contains="TypeError"):
        _ = model.fit(x_table, bad)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.transform(x_table, query), projection)


@no_inline
def check_plssvd() raises:
    var model = PLSSVD(n_components=2)
    var x = inputs[F64]()
    var y = targets[F64](False)
    var x_table = ColumnTable(x, ["x0", "x1", "x2"])
    var y_table = ColumnTable(y, ["zeta", "alpha"])
    var query = mixed_target(targets[F64](False, rows=4))
    var training = model.fit_transform(x_table, y_table)
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_scores(model.transform(x, y_table), training)
    same_scores(model.fit(x, y_table).transform(x_table, y_table), training)
    assert_true(not model.feature_names_in_)
    same_scores(model.fit_transform(x, y_table), training)
    _ = model.fit(x_table, mixed_target(y))
    assert_equal(model.feature_names_in_.value(), ["x0", "x1", "x2"])
    same_array(x_table.values(), x)
    same_array(y_table.values(), y)
    emit(model.name(), "fit_transform", training, 6, 6)
    emit(model.name(), "transform", model.transform(x_table, query), 6, 4)


def main() raises:
    check_pls(PLSRegression(n_components=2, copy=False))
    check_pls(PLSCanonical(n_components=2, algorithm="svd", copy=False))
    check_pls(CCA(n_components=2, copy=False))
    check_plssvd()
    var model = PLSRegression[DType.float32](n_components=1)
    var x = inputs[DType.float32]()
    var y = targets[DType.float32](True).reshape(Shape(6, 1))
    _ = model.fit(x, ColumnTable(y, ["single"]))
    var prediction = model.predict(x)
    assert_equal(prediction.shape, Shape(6, 1))
    print(model.name() + "|single_target|" + encode_values(prediction))
