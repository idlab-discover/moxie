from moxie.cross_decomposition import CCA, PLSSVD, PLSCanonical, PLSRegression, PairedTableScores
from moxie.cross_decomposition._contracts import PairedScores
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray, Shape, array
from std.testing import assert_equal, assert_raises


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


def features[dtype: DType]() raises -> NDArray[dtype]:
    return array[dtype]([1, 2, 4, 2, 7, 0, 9, 4, 12, 8], [5, 2])


def targets[dtype: DType](rank: Int) raises -> NDArray[dtype]:
    if rank == 1:
        return array[dtype]([2, 4, 3, 11, 8], [5])
    return array[dtype]([2, 7, 4, 3, 3, 1, 11, 0, 8, 9], [5, 2])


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


def check_order[dtype: DType, y_dtype: DType]() raises:
    for rank in [1, 2]:
        check_pls[_, dtype, y_dtype](PLSRegression[dtype](n_components=1), rank)
        check_pls[_, dtype, y_dtype](PLSCanonical[dtype](n_components=1), rank)
        check_pls[_, dtype, y_dtype](CCA[dtype](n_components=1), rank)
        check_svd[dtype, y_dtype](rank)


def main() raises:
    check_order[DType.float32, DType.float64]()
    check_order[DType.float64, DType.float32]()
