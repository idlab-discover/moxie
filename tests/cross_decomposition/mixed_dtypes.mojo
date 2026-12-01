from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSSVD, PLSCanonical, PLSRegression, PairedTableScores
from moxie.cross_decomposition._contracts import PairedScores
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray, Shape, array
from std.testing import assert_equal, assert_raises
from serialization import same_array, same_scores


def emit[dtype: DType](key: String, values: NDArray[dtype]) raises:
    var dimensions = String(values.shape[0])
    if values.ndim == 2:
        dimensions += "," + String(values.shape[1])
    var line = key + "|" + String(dtype) + "|" + dimensions
    for i in range(values.size):
        line += "|" + String(Float64(values.unsafe_get(i)))
    print(line)


def emit_scores(key: String, scores: PairedScores) raises:
    emit(key + "|xs", scores.x_scores)
    emit(key + "|ys", scores.y_scores)


def emit_named_scores[dtype: DType, y_dtype: DType](
    key: String, scores: PairedTableScores, names: List[String],
    X: ColumnTable[dtype], y: ColumnTable[y_dtype],
) raises:
    assert_equal(scores.x_scores.schema().names, names)
    emit(key + "|xs", scores.x_scores.values())
    emit(key + "|ys", scores.y_scores)
    emit(key + "|X", X.values())
    emit(key + "|y", y.values())


def features[dtype: DType]() raises -> NDArray[dtype]:
    return array[dtype]([1, 2, 4, 2, 7, 0, 9, 4, 12, 8], [5, 2])


def targets[dtype: DType](rank: Int) raises -> NDArray[dtype]:
    if rank == 1:
        return array[dtype]([2, 4, 3, 11, 8], [5])
    return array[dtype]([2, 7, 4, 3, 3, 1, 11, 0, 8, 9], [5, 2])


@no_inline
def check_named_pls[flavor: Int, dtype: DType, y_dtype: DType](
    var model: _PLS[flavor, dtype], X: NDArray[dtype], y: NDArray[y_dtype],
) raises:
    var feature_names: List[String] = ["first", "second"]
    var named_x = ColumnTable(X.copy(), feature_names)
    var expected = model.fit_transform(X, y)
    same_scores(model.fit_transform(named_x, y), expected)
    assert_equal(model.feature_names_in_.value(), feature_names)
    same_array(model.transform_table(named_x, y).y_scores, expected.y_scores)
    if y.ndim == 1:
        assert_equal(model.predict(named_x).ndim, 1)
        return

    var target_names: List[String] = ["target_b", "target_a"]
    var named_y = ColumnTable(y.copy(), target_names)
    var prefix = model.name() + "|" + String(dtype) + "|2|named_"
    var names = model.get_feature_names_out()
    same_scores(model.fit_transform(X, named_y), expected)
    same_array(model.fit_transform_x(named_x, named_y), expected.x_scores)
    _ = model.set_params(copy=False).set_output(transform="table")
    var borrowed = model.fit_transform_output(named_x, named_y)
    emit_named_scores(prefix + "borrowed", borrowed[PairedTableScores], names, named_x, named_y)
    emit(prefix + "borrowed|prediction", model.predict(named_x))
    var short_target = ColumnTable(array[y_dtype]([2, 7, 4, 3], [2, 2]), target_names)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = model.fit_inplace(named_x, short_target)
    assert_equal(model.feature_names_in_.value(), feature_names)
    same_scores(model.transform(named_x, named_y), expected)

    var copy_x = ColumnTable(X.copy(), feature_names)
    var copy_y = ColumnTable(y.copy(), target_names)
    var in_place = model.fit_transform_output_inplace(copy_x, copy_y)
    emit_named_scores(prefix + "inplace", in_place[PairedTableScores], names, copy_x, copy_y)
    emit(prefix + "inplace|prediction", model.predict(named_x))

    _ = model.fit(named_x, named_y)
    var projected = model.transform_output(named_x, named_y, copy=False)
    emit_named_scores(prefix + "projection", projected[PairedTableScores], names, named_x, named_y)


@no_inline
def check_named_svd[dtype: DType, y_dtype: DType](
    var model: PLSSVD[dtype], X: NDArray[dtype], y: NDArray[y_dtype],
) raises:
    var feature_names: List[String] = ["first", "second"]
    var named_x = ColumnTable(X.copy(), feature_names)
    var expected = model.fit_transform(X, y)
    same_scores(model.fit_transform(named_x, y), expected)
    assert_equal(model.feature_names_in_.value(), feature_names)
    same_array(model.transform_table(named_x, y).y_scores, expected.y_scores)
    if y.ndim == 1:
        return

    var target_names: List[String] = ["target_b", "target_a"]
    var named_y = ColumnTable(y.copy(), target_names)
    var prefix = model.name() + "|" + String(dtype) + "|2|named_"
    var names = model.get_feature_names_out()
    same_scores(model.fit_transform(X, named_y), expected)
    same_array(model.fit_transform_x(named_x, named_y), expected.x_scores)
    _ = model.set_params(copy=False)
    var borrowed = model.fit_transform_table(named_x, named_y)
    emit_named_scores(prefix + "borrowed", borrowed, names, named_x, named_y)

    var copy_x = ColumnTable(X.copy(), feature_names)
    var copy_y = ColumnTable(y.copy(), target_names)
    var in_place = model.fit_transform_table_inplace(copy_x, copy_y)
    emit_named_scores(prefix + "inplace", in_place, names, copy_x, copy_y)

    _ = model.fit(named_x, named_y).set_output(transform="table")
    var projected = model.transform_output(named_x, named_y)
    emit_named_scores(prefix + "projection", projected[PairedTableScores], names, named_x, named_y)


def check_pls[flavor: Int, dtype: DType, y_dtype: DType](
    var model: _PLS[flavor, dtype], rank: Int,
) raises:
    var X = features[dtype]()
    var y = targets[y_dtype](rank)
    var prefix = model.name() + "|" + String(dtype) + "|" + String(rank) + "|"
    _ = model.set_output(transform="table")
    for mode in ["borrowed", "inplace", "inplace_copy"]:
        var x_work = X.copy()
        var y_work = y.copy()
        _ = model.set_params(copy=mode == "inplace_copy")
        var key = prefix + mode
        if mode == "borrowed":
            var labeled = model.fit_transform_output(x_work, y_work)
            ref scores = labeled[PairedTableScores]
            assert_equal(scores.x_scores.schema().names[0], model.get_feature_names_out()[0])
            emit(key + "|xs", scores.x_scores.values())
            emit(key + "|ys", scores.y_scores)
        else:
            emit_scores(key, model.fit_transform_inplace(x_work, y_work))
        emit(key + "|X", x_work)
        emit(key + "|y", y_work)
        emit(key + "|prediction", model.predict(X))

    var x_query = X.copy()
    var y_query = y.copy()
    _ = model.fit(X, y)
    emit_scores(prefix + "projection", model.transform(x_query, y_query, copy=False))
    emit(prefix + "projection|X", x_query)
    emit(prefix + "projection|y", y_query)

    var wrong_length = NDArray[y_dtype](Shape(1))
    var before = model.predict(X)
    _ = model.set_params(copy=False)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = model.fit_inplace(X, wrong_length)
    assert_equal(model.predict(X).unsafe_get(0), before.unsafe_get(0))
    assert_equal(X.unsafe_get(0), Scalar[dtype](1))
    check_named_pls(model^, X, y)


def check_svd[dtype: DType, y_dtype: DType](rank: Int) raises:
    var model = PLSSVD[dtype](n_components=1)
    var X = features[dtype]()
    var y = targets[y_dtype](rank)
    var prefix = model.name() + "|" + String(dtype) + "|" + String(rank) + "|"
    for mode in ["borrowed", "inplace", "inplace_copy"]:
        var x_work = X.copy()
        var y_work = y.copy()
        _ = model.set_params(copy=mode == "inplace_copy")
        var key = prefix + mode
        if mode == "borrowed":
            var scores = model.fit_transform_table(x_work, y_work)
            assert_equal(scores.x_scores.schema().names[0], "plssvd0")
            emit(key + "|xs", scores.x_scores.values())
            emit(key + "|ys", scores.y_scores)
        else:
            emit_scores(key, model.fit_transform_inplace(x_work, y_work))
        emit(key + "|X", x_work)
        emit(key + "|y", y_work)

    _ = model.fit(X, y)
    emit_scores(prefix + "projection", model.transform(X, y))
    emit(prefix + "projection|X", X)
    emit(prefix + "projection|y", y)

    var wrong_length = NDArray[y_dtype](Shape(1))
    var before = model.transform(X)
    _ = model.set_params(copy=False)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = model.fit_inplace(X, wrong_length)
    assert_equal(model.transform(X).unsafe_get(0), before.unsafe_get(0))
    assert_equal(X.unsafe_get(0), Scalar[dtype](1))
    check_named_svd(model^, X, y)


def check_order[dtype: DType, y_dtype: DType]() raises:
    for rank in [1, 2]:
        check_pls[_, dtype, y_dtype](PLSRegression[dtype](n_components=1), rank)
        check_pls[_, dtype, y_dtype](PLSCanonical[dtype](n_components=1), rank)
        check_pls[_, dtype, y_dtype](CCA[dtype](n_components=1), rank)
        check_svd[dtype, y_dtype](rank)


def main() raises:
    check_order[DType.float32, DType.float64]()
    check_order[DType.float64, DType.float32]()
