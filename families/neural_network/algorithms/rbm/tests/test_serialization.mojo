from std.math import inf
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from numojo import NDArrayStrides, Shape, array

from moxie.utils._random import RandomState
from moxie.base import clone
from moxie.neural_network import BernoulliRBM
from moxie.neural_network.rbm_serialization import BernoulliRBMSchema
from moxie.serialization import BinaryWriter, dumps, load_model, save_model


def round_trips[dtype: DType]() raises:
    comptime Schema = BernoulliRBMSchema[dtype]
    var path = "builds/rbm-" + String(dtype) + ".moxie"
    var pixels: List[Scalar[dtype]] = [1, 0, 0, 0, 1, 1, 1, 1, 0]
    var X = array(pixels, [3, 3])
    var model = BernoulliRBM[dtype](
        3, learning_rate=0.07, batch_size=2, n_iter=0, verbose=1
    )
    save_model[Schema](model, path)
    var fresh = load_model[Schema](path)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(Bool(fresh.random_state))
    assert_equal(fresh.n_components, 3)
    assert_equal(fresh.learning_rate, 0.07)
    assert_equal(fresh.batch_size, 2)
    assert_equal(fresh.n_iter, 0)
    assert_equal(fresh.verbose, 1)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform(X)

    var rng = RandomState(11)
    _ = model.fit(X, rng)
    save_model[Schema](model, path)
    var borrowed = load_model[Schema](path)
    with assert_raises(contains="explicit mutable RNG context"):
        _ = borrowed.gibbs(X)
    var paired_rng = rng.copy()
    assert_equal(borrowed.gibbs(X, paired_rng).tolist(), model.gibbs(X, rng).tolist())
    assert_equal(paired_rng.next_uint32(), rng.next_uint32())

    model = BernoulliRBM[dtype](3, batch_size=2, n_iter=0, random_state=17)
    comptime if dtype == DType.float64:
        # Three by three initial draws leave a cached Gaussian in the owned stream.
        _ = model.partial_fit(X)
        assert_true(model._rng.has_gauss())
    else:
        _ = model.fit(X)
        _ = model.gibbs(X)
        _ = model.partial_fit(X)
    _ = model.set_params(n_components=4, batch_size=3, random_state=Optional[Int](29))
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_equal(restored.n_components, 4)
    assert_equal(restored.batch_size, 3)
    assert_equal(restored.random_state.or_else(-1), 29)
    assert_equal(restored.get_n_features_in(), 3)
    assert_equal(restored.get_feature_names_out(), model.get_feature_names_out())
    assert_equal(restored.transform(X).tolist(), model.transform(X).tolist())
    assert_equal(restored.score_samples(X).tolist(), model.score_samples(X).tolist())
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_false(clone(restored).__sklearn_is_fitted__())

    assert_equal(restored.gibbs(X).tolist(), model.gibbs(X).tolist())
    _ = restored.partial_fit(X)
    _ = model.partial_fit(X)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_equal(restored.gibbs(X).tolist(), model.gibbs(X).tolist())
    restored.components_.unsafe_set(0, inf[dtype]())
    assert_true(model.components_.unsafe_get(0) != restored.components_.unsafe_get(0))

    # Learned values are serialized in logical order, including negative strides.
    var strided = model.components_.view_with_layout(Shape(3, 3), NDArrayStrides(3, -1), 2)
    var expected = strided.tolist()
    model.components_ = strided^
    restored = Schema.decode(Schema.encode(model))
    assert_equal(restored.components_.tolist(), expected)


def invalid_states() raises:
    comptime Schema = BernoulliRBMSchema[DType.float64]
    var pixels: List[Float64] = [1, 0, 0, 0, 1, 1]
    var X = array(pixels, [2, 3])
    var model = BernoulliRBM(2, random_state=7, n_iter=0)
    _ = model.partial_fit(X)
    var archive = Schema.encode(model)

    with assert_raises(contains="dtype mismatch"):
        _ = BernoulliRBMSchema[DType.float32].decode(archive)
    var wrong_version = archive.copy()
    wrong_version.schema_version += 1
    with assert_raises(contains="state schema"):
        _ = Schema.decode(wrong_version)

    var trailing = archive.copy()
    trailing.manifest.append(0)
    with assert_raises():
        _ = Schema.decode(trailing)
    var unknown = archive.copy()
    unknown.payloads[0].name = "unknown"
    with assert_raises(contains="missing array"):
        _ = Schema.decode(unknown)
    var extra = archive.copy()
    var values: List[Float64] = [0]
    var one: List[Int] = [1]
    extra.add_array[DType.float64]("extra", one, values)
    with assert_raises(contains="payload count"):
        _ = Schema.decode(extra)

    var wrong_shape = archive.copy()
    wrong_shape.payloads[0].shape = [3, 2]
    with assert_raises(contains="inconsistent RBM learned shapes"):
        _ = Schema.decode(wrong_shape)
    var nonfinite = archive.copy()
    var writer = BinaryWriter()
    writer.scalar[DType.float64](inf[DType.float64]())
    var encoded = writer^.finish()
    for i in range(len(encoded)):
        nonfinite.payloads[0].data[i] = encoded[i]
    with assert_raises(contains="nonfinite RBM array"):
        _ = Schema.decode(nonfinite)

    model.h_samples_.unsafe_set(0, 0.5)
    with assert_raises(contains="fantasy particles must be binary"):
        _ = Schema.encode(model)

    var invalid_rng = archive.copy()
    for i in range(len(invalid_rng.payloads[4].data)):
        invalid_rng.payloads[4].data[i] = 0
    with assert_raises(contains="nonzero word"):
        _ = Schema.decode(invalid_rng)

    var unfitted = BernoulliRBM()
    unfitted.n_features_in_ = 1
    with assert_raises(contains="learned shapes"):
        _ = Schema.encode(unfitted)


def main() raises:
    round_trips[DType.float64]()
    round_trips[DType.float32]()
    invalid_states()
    print("PASS RBM persistence, owned and borrowed RNG lifecycle, and malformed state")
