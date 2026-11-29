"""File and continuation contracts for MiniBatchDictionaryLearning."""

from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from numojo import NDArray, NDArrayStrides, Shape, zeros
from moxie.base import clone
from moxie.decomposition import MiniBatchDictionaryLearning
from moxie.decomposition_serialization import MiniBatchDictionaryLearningSchema
from moxie.serialization import dumps, load_model, save_model


def callback[dtype: DType](step: Int, dictionary: NDArray[dtype], cost: Float64) raises:
    raise Error("restored callback invoked")


def check[dtype: DType](path: String) raises:
    comptime Schema = MiniBatchDictionaryLearningSchema[dtype]
    var data = zeros[dtype](Shape(4, 2))
    var values = [4, 1, -3, 2, 9, 2, 4, 7]
    for i in range(len(values)):
        data.unsafe_set(i, Scalar[dtype](values[i]))
    var initial = data.view_with_layout(Shape(2, 2), NDArrayStrides(1, 2), 2)
    var model = MiniBatchDictionaryLearning[dtype](
        3, alpha=0.3, max_iter=3, batch_size=2, tol=0, shuffle=False,
        max_no_improvement=None, fit_algorithm="lars", transform_algorithm="threshold",
        transform_n_nonzero_coefs=2, transform_alpha=0.15, n_jobs=1,
        dict_init=initial^, callback=callback[dtype], split_sign=True,
        random_state=12, positive_dict=True, transform_max_iter=20,
    )
    with assert_raises(contains="callback must be cleared"):
        save_model[Schema](model, path)
    model.callback = None
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(model)))
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(Bool(fresh.callback))
    with assert_raises(contains="NotFittedError: MiniBatchDictionaryLearning"):
        _ = fresh.transform(data)

    _ = model.partial_fit(data)
    _ = fresh.partial_fit(data)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(model)))
    var params = model.get_params()
    params.n_components = 1
    params.random_state = 29
    params.fit_algorithm = "cd"
    _ = model.set_params(params)
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_equal(restored.n_components.or_else(0), 1)
    assert_equal(restored._stats.algorithm, "lasso_lars")
    assert_equal(restored.components_.shape, Shape(3, 2))
    assert_equal(restored.n_steps_, 1)
    assert_equal(restored.n_iter_, 0)
    assert_false(clone(restored).__sklearn_is_fitted__())

    _ = model.partial_fit(data)
    assert_equal(restored.n_steps_, 1)
    _ = restored.partial_fit(data)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))

    var archive = Schema.encode(restored)
    archive.schema_version = 2
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Schema.decode(archive)
    archive.schema_version = 1
    archive.payloads[1].shape = [24, 26]
    with assert_raises(contains="invalid shape for rng"):
        _ = Schema.decode(archive)
    archive.payloads[1].shape = [624]
    archive.payloads[3].shape = [1, 9]
    with assert_raises(contains="invalid shape for gram"):
        _ = Schema.decode(archive)
    restored.n_iter_ = restored.n_steps_ + 1
    with assert_raises(contains="invalid MiniBatchDictionaryLearning iteration counts"):
        _ = Schema.encode(restored)

    # Zero-iteration fit still initializes the atoms and the stream.
    var zero = MiniBatchDictionaryLearning[dtype](
        3, alpha=100, max_iter=0, random_state=12, dict_init=zeros[dtype](Shape(0, 2)),
    )
    _ = zero.fit(data)
    save_model[Schema](zero, path)
    var resumed = load_model[Schema](path)
    assert_true(resumed.__sklearn_is_fitted__())
    assert_equal(resumed.n_steps_, 0)
    assert_equal(dumps(Schema.encode(resumed)), dumps(Schema.encode(zero)))
    # With empty statistics and zero codes, the next batch resamples all atoms.
    var position = resumed._stats.rng.state_position()
    _ = zero.partial_fit(data)
    _ = resumed.partial_fit(data)
    assert_true(resumed._stats.rng.state_position() != position)
    assert_equal(dumps(Schema.encode(resumed)), dumps(Schema.encode(zero)))
    resumed.callback = callback[dtype]
    resumed.max_iter = 1
    with assert_raises(contains="restored callback invoked"):
        _ = resumed.fit(data)

    var randomized = MiniBatchDictionaryLearning[dtype](3, max_iter=0, random_state=12)
    # Three features and thirteen sketch columns leave a cached normal.
    _ = randomized.fit(zeros[dtype](Shape(4, 3)))
    assert_true(randomized._stats.rng.has_gauss())
    save_model[Schema](randomized, path)
    var cached = load_model[Schema](path)
    assert_equal(dumps(Schema.encode(cached)), dumps(Schema.encode(randomized)))


def main() raises:
    var path = String(argv()[1])
    check[DType.float32](path)
    check[DType.float64](path)
    print("PASS: MiniBatchDictionaryLearning file and continuation contracts in Float32 and Float64")
