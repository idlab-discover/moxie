"""Native model files for the two dense SparsePCA estimators."""

from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises
from numojo import NDArray, NDArrayStrides, Shape, zeros
from moxie.base import clone
from moxie.decomposition import SparsePCA, MiniBatchSparsePCA
from moxie.decomposition_serialization import SparsePCASchema, MiniBatchSparsePCASchema
from moxie.serialization import dumps, load_model, save_model


def training_data[dtype: DType]() raises -> NDArray[dtype]:
    var data = zeros[dtype](Shape(4, 3))
    var values = [4, 1, 0, -3, 2, 6, 9, 2, 3, 4, 7, 2]
    for i in range(len(values)):
        data.unsafe_set(i, Scalar[dtype](values[i]))
    return data^


def same[dtype: DType](actual: NDArray[dtype], expected: NDArray[dtype]) raises:
    assert_equal(actual.shape, expected.shape)
    for i in range(actual.size):
        assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))


def batch[dtype: DType](path: String) raises:
    comptime Schema = SparsePCASchema[dtype]
    var data = training_data[dtype]()
    var strided = data.view_with_layout(Shape(3, 3), NDArrayStrides(1, 4), 0)
    var model = SparsePCA[dtype](4, U_init=data.copy(), V_init=strided^, method="cd",
        max_iter=2, tol=0, alpha=0.3, n_jobs=1, random_state=12)
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(model)))
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError: SparsePCA"):
        _ = fresh.transform(data)

    _ = model.fit(data)
    _ = fresh.fit(data)
    same(fresh.transform(data), model.transform(data))
    var params = model.get_params()
    params.n_components = 1
    params.max_iter = 0
    params.ridge_alpha = 0.2
    params.V_init = None
    _ = model.set_params(params)
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_equal(restored.n_components.or_else(0), 1)
    assert_equal(restored.n_components_, 4)
    assert_equal(restored.error_, model.error_)
    assert_false(clone(restored).__sklearn_is_fitted__())
    var expected = model.transform(data)
    same(restored.transform(data), expected)
    same(restored.inverse_transform(expected), model.inverse_transform(expected))
    model.components_.unsafe_set(0, 99)
    same(restored.transform(data), expected)

    var archive = Schema.encode(restored)
    archive.schema_version = 2
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Schema.decode(archive)
    archive.schema_version = 1
    archive.payloads[1].shape = [3, 4]
    with assert_raises(contains="invalid shape for components_"):
        _ = Schema.decode(archive)
    restored.error_.append(0)
    with assert_raises(contains="invalid SparsePCA objective history length"):
        _ = Schema.encode(restored)


def callback[dtype: DType](step: Int, dictionary: NDArray[dtype], cost: Float64) raises:
    pass


def mini_batch[dtype: DType](path: String) raises:
    comptime Schema = MiniBatchSparsePCASchema[dtype]
    var data = training_data[dtype]()
    var model = MiniBatchSparsePCA[dtype](2, alpha=0.3, method="cd", max_iter=3,
        shuffle=False, batch_size=2, n_jobs=1, max_no_improvement=None,
        random_state=12, callback=callback[dtype])
    with assert_raises(contains="callback must be cleared"):
        save_model[Schema](model, path)
    model.callback = None
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(model)))
    with assert_raises(contains="NotFittedError: MiniBatchSparsePCA"):
        _ = fresh.transform(data)

    _ = model.fit(data)
    _ = fresh.fit(data)
    same(fresh.transform(data), model.transform(data))
    model.n_components = None
    model.max_iter = 0
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_equal(restored.n_components_, 2)
    assert_equal(restored.n_iter_, model.n_iter_)
    var projection = restored.transform(data)
    same(projection, model.transform(data))
    same(restored.inverse_transform(projection), model.inverse_transform(projection))
    var archive = Schema.encode(restored)
    with assert_raises(contains="estimator"):
        _ = SparsePCASchema[dtype].decode(archive)
    archive.payloads[1].name = "unknown"
    with assert_raises(contains="mean_"):
        _ = Schema.decode(archive)


def main() raises:
    var path = String(argv()[1])
    batch[DType.float32](path)
    batch[DType.float64](path)
    mini_batch[DType.float32](path)
    mini_batch[DType.float64](path)
    print("PASS: SparsePCA and MiniBatchSparsePCA file contracts in Float32 and Float64")
