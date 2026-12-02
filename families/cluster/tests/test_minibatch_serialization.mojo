import numojo as nm
from std.testing import assert_equal, assert_raises, assert_true

from moxie import clone
from moxie.utils._random import RandomState, check_random_state, seed_global_random_state
from moxie.cluster import MiniBatchKMeans, MiniBatchKMeansSchema
from moxie.cluster._kmeans import KMeansInit, KMeansNInit
from moxie.serialization import dtype_code, dumps, load_model, save_model


def round_trip[dtype: DType]() raises:
    comptime Schema = MiniBatchKMeansSchema[dtype]
    var x = nm.zeros[dtype](nm.Shape(6, 2))
    for i in range(6):
        x[nm.Item(i, 0)] = Scalar[dtype](i % 3 + 20 * (i // 3))
        x[nm.Item(i, 1)] = Scalar[dtype](10 * (i // 3))
    var backing = nm.zeros[dtype](nm.Shape(8))
    backing[nm.Item(5)] = 20
    backing[nm.Item(4)] = 10
    var initial = backing.view_with_layout(
        nm.Shape(2, 2), nm.NDArrayStrides(3, -1), 2,
    )
    var model = MiniBatchKMeans[dtype](
        2, init=KMeansInit[dtype](initial), max_iter=5, batch_size=3,
        random_state=0, tol=0.02, max_no_improvement=None, init_size=4,
        n_init=KMeansNInit(3), reassignment_ratio=0.2,
    )
    var path = "builds/minibatch-" + String(dtype_code[dtype]()) + ".moxie"
    _ = model.set_fit_request(sample_weight="training_weight")
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_true(not restored.__sklearn_is_fitted__())
    assert_true(restored.get_metadata_routing().value().isa[NoneType]())
    with assert_raises():
        _ = restored.predict(x)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_true(restored.params.init.centers.value().is_c_contiguous())

    _ = model.fit(x)
    _ = restored.fit(x)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    _ = model.set_params(
        n_clusters=3, batch_size=1, compute_labels=False,
        init=KMeansInit[dtype]("random"),
    )
    save_model[Schema](model, path)
    restored = load_model[Schema](path)
    assert_true(restored.get_metadata_routing().value().isa[NoneType]())
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_equal(restored.params.n_clusters, 3)
    assert_equal(restored._batch_size, 3)
    assert_equal(restored.n_features_in_, 2)
    assert_equal(restored.cluster_centers_.shape[0], 2)
    assert_equal(restored.score(x), model.score(x))
    assert_equal(restored.get_feature_names_out(), model.get_feature_names_out())
    var predictions = restored.predict(x)
    var expected_predictions = model.predict(x)
    var transformed = restored.transform(x)
    var expected_transformed = model.transform(x)
    for i in range(x.shape[0]):
        assert_equal(predictions.item(i), expected_predictions.item(i))
        for j in range(transformed.shape[1]):
            assert_equal(transformed.item(i, j), expected_transformed.item(i, j))
    with assert_raises():
        _ = restored.predict(nm.ones[dtype](nm.Shape(6, 1)))

    var fresh = clone(restored)
    assert_true(not fresh.__sklearn_is_fitted__())
    restored.cluster_centers_[nm.Item(0, 0)] = 999
    restored._counts[nm.Item(0)] = 999
    assert_true(model.cluster_centers_.item(0, 0) != 999)
    assert_true(model._counts.item(0) != 999)
    _ = restored.fit(x)
    _ = fresh.fit(x)
    # A labels-disabled refit can retain labels from the previous fit.
    assert_equal(restored.labels_.size, 6)
    assert_equal(fresh.labels_.size, 0)
    assert_equal(restored.cluster_centers_.shape[0], 3)
    assert_equal(restored.score(x), fresh.score(x))

    _ = model.set_params(n_clusters=1)
    _ = model.fit(x)
    restored = Schema.decode(Schema.encode(model))
    assert_equal(restored.cluster_centers_.shape[0], 1)
    assert_equal(restored.labels_.item(5), 1)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))


def resume[dtype: DType]() raises:
    comptime Schema = MiniBatchKMeansSchema[dtype]
    var x = nm.zeros[dtype](nm.Shape(6, 1))
    for i in range(6):
        x.unsafe_set(i, Scalar[dtype](i))
    var centers = nm.full[dtype](nm.Shape(3, 1), 100)
    centers.unsafe_set(0, 0)
    var model = MiniBatchKMeans[dtype](
        3, init=KMeansInit[dtype](centers), compute_labels=False,
        random_state=42, batch_size=2, reassignment_ratio=0.5,
    )
    _ = model.partial_fit(x)
    assert_true(not model.n_iter_)
    assert_true(not model.inertia_)
    assert_equal(model.labels_.size, 0)
    # Subsequent batches must use the captured stream even after config edits.
    _ = model.set_params(compute_labels=True, random_state=Optional[Optional[Int]](None))
    _ = model._random_state.value().standard_normal()
    var restored = Schema.decode(Schema.encode(model))
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_true(restored._random_state.value().has_gauss())
    assert_equal(
        restored._random_state.value().standard_normal(),
        model._random_state.value().standard_normal(),
    )
    var weights = nm.ones[dtype](nm.Shape(6))
    weights.unsafe_set(0, 30)
    var prior_position = model._random_state.value().state_position()
    for _ in range(17):
        _ = model.partial_fit(x, sample_weight=weights.view())
        _ = restored.partial_fit(x, sample_weight=weights.view())
        assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_true(model._random_state.value().state_position() != prior_position)

    # Signed sample weights can produce negative inertia.
    var signed = MiniBatchKMeans[dtype](
        3, init=KMeansInit[dtype](centers), random_state=42,
        reassignment_ratio=0,
    )
    var negative = nm.full[dtype](nm.Shape(6), -1)
    _ = signed.partial_fit(x, sample_weight=negative.view())
    var decoded = Schema.decode(Schema.encode(signed))
    assert_true(decoded.inertia_.value() < 0)

    # The archive preserves labels from the preceding labelled batch.
    _ = model.set_params(compute_labels=False)
    _ = model.partial_fit(nm.ones[dtype](nm.Shape(1, 1)))
    restored = Schema.decode(Schema.encode(model))
    assert_equal(restored.labels_.size, 6)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))


def external_streams() raises:
    comptime Schema = MiniBatchKMeansSchema
    var x = nm.zeros[DType.float64](nm.Shape(6, 1))
    for i in range(6):
        x.unsafe_set(i, Float64(i))
    var centers = nm.full[DType.float64](nm.Shape(3, 1), 100)
    centers.unsafe_set(0, 0)
    var model = MiniBatchKMeans(
        3, init=KMeansInit[DType.float64](centers), reassignment_ratio=0.5,
    )
    var rng = RandomState(9)
    _ = model.partial_fit(x, random_state=rng)
    var restored = Schema.decode(Schema.encode(model))
    assert_true(not restored._random_state)
    var resumed_rng = rng.copy()
    _ = model.partial_fit(x, random_state=rng)
    _ = restored.partial_fit(x, random_state=resumed_rng)
    assert_equal(dumps(Schema.encode(restored)), dumps(Schema.encode(model)))
    assert_equal(rng.next_uint32(), resumed_rng.next_uint32())

    seed_global_random_state(42)
    var shared = clone(model)
    _ = shared.partial_fit(x)
    var expected = shared._random_state.value().copy()
    var want = expected.next_uint32()
    _ = shared.set_params(random_state=Optional[Optional[Int]](7))
    var resumed = Schema.decode(Schema.encode(shared))
    assert_true(resumed._uses_global_rng)
    with check_random_state(None) as global_rng:
        assert_equal(global_rng[].next_uint32(), want)
        # A restored global model still participates in the active lease.
        with assert_raises():
            _ = resumed.partial_fit(x)


def invalid_archives() raises:
    comptime Schema = MiniBatchKMeansSchema
    var x = nm.ones[DType.float64](nm.Shape(4, 2))
    var model = MiniBatchKMeans(2, random_state=0)
    _ = model.partial_fit(x)
    var archive = Schema.encode(model)
    with assert_raises():
        _ = MiniBatchKMeansSchema[DType.float32].decode(archive)

    var bad = archive.copy()
    bad.schema_version = 2
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    bad.type_id = "moxie.KMeans"
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    bad.manifest.append(0)
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    _ = bad.manifest.pop()
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    # Position precedes the 624 UInt32 words, the cache flag and cached value.
    bad.manifest[len(bad.manifest) - (8 + 624 * 4 + 8 + 8)] = 255
    bad.manifest[len(bad.manifest) - (7 + 624 * 4 + 8 + 8)] = 255
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    bad.payloads[0].shape = [1, 4]
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    bad.payloads[1].data[0] = 2
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    bad.payloads[2].dtype = dtype_code[DType.int64]()
    with assert_raises():
        _ = Schema.decode(bad)
    bad = archive.copy()
    bad.payloads[2].name = bad.payloads[0].name
    with assert_raises():
        _ = Schema.decode(bad)

    var unfitted = MiniBatchKMeans()
    unfitted.n_steps_ = 2
    with assert_raises():
        _ = Schema.encode(unfitted)


def main() raises:
    round_trip[DType.float32]()
    round_trip[DType.float64]()
    resume[DType.float32]()
    resume[DType.float64]()
    external_streams()
    invalid_archives()
    print("PASS: MiniBatchKMeans archive and incremental continuation contracts")
