import numojo as nm
from std.testing import assert_equal, assert_raises, assert_true

from moxie.base import clone
from moxie.cluster import KMeans, KMeansSchema
from moxie.cluster._kmeans import KMeansInit, KMeansNInit
from moxie.serialization import dtype_code, dumps, load_model, save_model


def round_trip[dtype: DType]() raises:
    comptime Schema = KMeansSchema[dtype]
    var x = nm.zeros[dtype](nm.Shape(6, 2))
    for i in range(6):
        x[nm.Item(i, 0)] = Scalar[dtype](i % 3 + 20 * (i // 3))
        x[nm.Item(i, 1)] = Scalar[dtype](10 * (i // 3))
    var storage = nm.zeros[dtype](nm.Shape(8))
    storage[nm.Item(5)] = 20
    storage[nm.Item(4)] = 10
    var initial = storage.view_with_layout(nm.Shape(2, 2), nm.NDArrayStrides(3, -1), 2)
    var original = KMeans[dtype](
        2, init=KMeansInit[dtype](initial), n_init=KMeansNInit(3),
        max_iter=17, tol=0.02, random_state=0, copy_x=False, algorithm="elkan",
    )
    _ = original.set_fit_request(sample_weight="weights")

    var path = "builds/kmeans-" + String(dtype_code[dtype]()) + ".moxie"
    save_model[Schema](original, path)
    var fresh = load_model[Schema](path)
    assert_true(not fresh.__sklearn_is_fitted__())
    assert_true(fresh.get_metadata_routing().value().isa[NoneType]())
    with assert_raises():
        _ = fresh.predict(x)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(original)))
    ref restored_initial = fresh.params.init.centers.value()
    assert_true(restored_initial.is_c_contiguous())
    for i in range(2):
        for j in range(2):
            assert_equal(restored_initial.item(i, j), initial.item(i, j))

    _ = original.fit(x)
    _ = fresh.fit(x)
    assert_equal(dumps(Schema.encode(fresh)), dumps(Schema.encode(original)))
    _ = original.set_params(n_clusters=3, max_iter=1, init=KMeansInit[dtype]("random"))
    save_model[Schema](original, path)
    var fitted = load_model[Schema](path)

    assert_true(fitted.__sklearn_is_fitted__())
    assert_equal(fitted.params.n_clusters, 3)
    assert_equal(fitted.cluster_centers_.shape[0], 2)
    assert_equal(fitted.n_features_in_, 2)
    assert_equal(fitted.n_iter_, original.n_iter_)
    assert_equal(fitted.n_distinct_clusters_, original.n_distinct_clusters_)
    assert_equal(fitted.inertia_, original.inertia_)
    assert_equal(fitted.score(x), original.score(x))
    assert_equal(fitted.get_feature_names_out(), original.get_feature_names_out())
    assert_equal(dumps(Schema.encode(fitted)), dumps(Schema.encode(original)))
    var predicted = fitted.predict(x)
    var expected = original.predict(x)
    var distances = fitted.transform(x)
    var expected_distances = original.transform(x)
    for i in range(6):
        assert_equal(fitted.labels_.item(i), original.labels_.item(i))
        assert_equal(predicted.item(i), expected.item(i))
        for j in range(2):
            assert_equal(distances.item(i, j), expected_distances.item(i, j))
    var wrong_features = nm.ones[dtype](nm.Shape(6, 1))
    with assert_raises():
        _ = fitted.predict(wrong_features)

    var cloned = clone(fitted)
    assert_true(not cloned.__sklearn_is_fitted__())
    fitted.cluster_centers_[nm.Item(0, 0)] = 999
    assert_true(original.cluster_centers_.item(0, 0) != 999)
    _ = fitted.fit(x)
    _ = cloned.fit(x)
    assert_equal(fitted.cluster_centers_.shape[0], 3)
    assert_equal(dumps(Schema.encode(fitted)), dumps(Schema.encode(cloned)))


def fit_validates_configuration() raises:
    # Constructor settings can be archived before fit validates their shape.
    var scalar = nm.full[DType.float64](nm.Shape(1), 3)[0]
    var model = KMeans(2, init=KMeansInit[DType.float64](scalar))
    var restored = KMeansSchema.decode(KMeansSchema.encode(model))
    assert_equal(restored.params.init.centers.value().ndim, 0)
    assert_equal(restored.params.init.centers.value().unsafe_get(0), 3.0)
    var x = nm.ones[DType.float64](nm.Shape(4, 2))
    with assert_raises():
        _ = restored.fit(x)


def invalid_archives() raises:
    var x = nm.ones[DType.float64](nm.Shape(4, 2))
    var model = KMeans(2, random_state=42)
    _ = model.fit(x)
    assert_equal(model.n_distinct_clusters_, 1)
    var archive = KMeansSchema.encode(model)
    with assert_raises():
        _ = KMeansSchema[DType.float32].decode(archive)

    var bad = archive.copy()
    bad.schema_version = 2
    with assert_raises():
        _ = KMeansSchema.decode(bad)
    bad = archive.copy()
    bad.type_id = "moxie.MiniBatchKMeans"
    with assert_raises():
        _ = KMeansSchema.decode(bad)
    bad = archive.copy()
    bad.manifest.append(0)
    with assert_raises():
        _ = KMeansSchema.decode(bad)
    bad = archive.copy()
    bad.payloads[0].shape = [1, 4]
    with assert_raises():
        _ = KMeansSchema.decode(bad)
    bad = archive.copy()
    bad.payloads[1].name = bad.payloads[0].name
    with assert_raises():
        _ = KMeansSchema.decode(bad)
    bad = archive.copy()
    bad.payloads[1].dtype = dtype_code[DType.float64]()
    with assert_raises():
        _ = KMeansSchema.decode(bad)
    bad = archive.copy()
    bad.payloads[1].data[0] = 2
    with assert_raises():
        _ = KMeansSchema.decode(bad)
    bad = archive.copy()
    bad.payloads[1].data[0] = 1
    with assert_raises():
        _ = KMeansSchema.decode(bad)

    var unfitted = KMeans()
    unfitted.labels_ = model.labels_.copy()
    with assert_raises():
        _ = KMeansSchema.encode(unfitted)


def main() raises:
    round_trip[DType.float32]()
    round_trip[DType.float64]()
    fit_validates_configuration()
    invalid_archives()
    print("PASS: KMeans archive contracts in Float32 and Float64")
