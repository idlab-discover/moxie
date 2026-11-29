"""Model file contracts for batch DictionaryLearning."""

from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises
from numojo import NDArray, NDArrayStrides, Shape, zeros
from moxie.base import clone
from moxie.decomposition import DictionaryLearning
from moxie.decomposition_serialization import DictionaryLearningSchema
from moxie.serialization import dumps, load_model, save_model


def callback[dtype: DType](
    step: Int, code: NDArray[dtype], dictionary: NDArray[dtype], cost: Float64,
) raises:
    pass


def check[dtype: DType](path: String) raises:
    comptime Schema = DictionaryLearningSchema[dtype]
    var data = zeros[dtype](Shape(4, 2))
    var values = [4, 1, -3, 2, 9, 2, 4, 7]
    for i in range(len(values)):
        data.unsafe_set(i, Scalar[dtype](values[i]))
    var initial_code = data.copy()
    var initial_dict = data.view_with_layout(Shape(2, 2), NDArrayStrides(1, 2), 2)
    var model = DictionaryLearning[dtype](
        3, alpha=0.3, max_iter=3, tol=0, fit_algorithm="cd",
        transform_algorithm="threshold", transform_alpha=0.15, n_jobs=1,
        code_init=initial_code^, dict_init=initial_dict^, callback=callback[dtype],
        split_sign=True, random_state=12, positive_code=True, positive_dict=True,
        transform_max_iter=20,
    )
    with assert_raises(contains="callback must be cleared"):
        save_model[Schema](model, path)
    model.callback = None
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(model)))
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(Bool(fresh.callback))
    with assert_raises(contains="NotFittedError: DictionaryLearning"):
        _ = fresh.transform(data)

    _ = model.fit(data)
    _ = fresh.fit(data)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(model)))
    var params = model.get_params()
    params.n_components = 1
    params.max_iter = 0
    params.code_init = None
    _ = model.set_params(params)
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_equal(restored.n_components.or_else(0), 1)
    assert_equal(restored.components_.shape, Shape(3, 2))
    assert_equal(restored.n_iter_, 3)
    assert_equal(restored.error_, model.error_)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var expected = model.transform(data)
    var projection = restored.transform(data)
    assert_equal(projection.shape, expected.shape)
    for i in range(projection.size):
        assert_equal(projection.unsafe_get(i), expected.unsafe_get(i))
    model.components_.unsafe_set(0, 99)
    assert_equal(restored.components_.unsafe_get(0), fresh.components_.unsafe_get(0))

    var archive = Schema.encode(restored)
    archive.schema_version = 2
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Schema.decode(archive)
    archive.schema_version = 1
    archive.payloads[1].shape = [2, 3]
    with assert_raises(contains="invalid shape for components_"):
        _ = Schema.decode(archive)
    restored.error_.append(0)
    with assert_raises(contains="invalid DictionaryLearning objective history length"):
        _ = Schema.encode(restored)


def main() raises:
    var path = String(argv()[1])
    check[DType.float32](path)
    check[DType.float64](path)
    print("PASS: DictionaryLearning file contracts in Float32 and Float64")
