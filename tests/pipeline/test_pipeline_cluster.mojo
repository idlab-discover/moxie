"""Typed fit_predict with predictive and non-predictive clusterers."""
from moxie.base import (
    ClusterIdentity, ClusterMixin, FitPredictor, Predictor, TransformerMixin,
    clone, is_clusterer,
)
from moxie.cluster import BisectingKMeans, DBSCAN, KMeans, MiniBatchKMeans
from moxie.frozen import FrozenEstimator
from moxie.pipeline import Passthrough, UnsupervisedPipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, NDArrayStrides, Shape, full, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from unsupervised_fixtures import query_data, training_data


def fit_predict[C: ClusterMixin](
    mut pipe: C, X: C.Input, y: Optional[C.Target] = None,
) raises -> C.Labels:
    return pipe.fit_predict(X, y)


def check_dbscan() raises:
    comptime Estimator = UnsupervisedPipeline[StandardScaler[DType.float32], DBSCAN[DType.float32]]
    comptime assert not conforms_to(Estimator, Predictor)
    comptime assert not conforms_to(Estimator, TransformerMixin)
    var pipe = UnsupervisedPipeline(StandardScaler[DType.float32](), DBSCAN[DType.float32](eps=0.55, min_samples=2))
    var X = training_data[DType.float32]()
    assert_false(pipe.__sklearn_is_fitted__())
    with assert_raises():
        _ = fit_predict(pipe, zeros[DType.float32](Shape(0, 2)))
    assert_false(pipe.__sklearn_is_fitted__())
    var labels = fit_predict(pipe, X)
    assert_true(pipe.__sklearn_is_fitted__())
    assert_equal(labels.shape[0], X.shape[0])
    var line = ResultLine("dbscan")
    line.add("labels", labels)
    labels.unsafe_set(0, -99)
    assert_equal(pipe.estimator.labels_.unsafe_get(0), 0)

    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.estimator.eps = 0.15
    _ = fresh.set_params(params).fit(X)
    line.add("refit", fresh.estimator.labels_)
    line.add("original", pipe.estimator.labels_)
    line.emit()


def check_kmeans() raises:
    var centers = zeros[DType.float64](Shape(2, 2))
    centers.unsafe_set(0, -1)
    centers.unsafe_set(1, -1)
    centers.unsafe_set(2, 1)
    centers.unsafe_set(3, 1)
    var pipe = make_pipeline(
        StandardScaler(), make_pipeline(StandardScaler(), KMeans(n_clusters=2, init=centers, n_init=1)),
    )
    var X = training_data[DType.float64]()
    var query = query_data[DType.float64]()
    assert_equal(pipe.estimator.estimator_name, "kmeans")
    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(query)
    var target = Optional[NDArray[DType.float64]](zeros[DType.float64](Shape(X.shape[0])))
    var labels = fit_predict(pipe, X, target)
    with assert_raises():
        _ = pipe.predict(zeros[DType.float64](Shape(2, 1)))
    var line = ResultLine("kmeans")
    line.add("labels", labels)
    line.add("predictions", pipe.predict(query))
    line.add("distances", pipe.transform(query))
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    line.add("fit_transform", fresh.fit_transform(X))
    var frozen_final = FrozenEstimator(pipe.estimator.copy())
    var frozen_pipeline = make_pipeline(StandardScaler(), frozen_final^)
    comptime assert conforms_to(type_of(frozen_pipeline), ClusterIdentity)
    comptime assert not conforms_to(type_of(frozen_pipeline), FitPredictor)
    assert_true(is_clusterer(frozen_pipeline))
    assert_false(frozen_pipeline.transformer.__sklearn_is_fitted__())
    var identity = zeros[DType.int64](Shape(2))
    identity.unsafe_set(0, Int64(is_clusterer(frozen_pipeline)))
    _ = frozen_pipeline.fit(X)
    identity.unsafe_set(1, Int64(is_clusterer(frozen_pipeline)))
    var predicted = frozen_pipeline.predict(query)
    var original = pipe.predict(query)
    for row in range(query.shape[0]):
        assert_equal(predicted.unsafe_get(row), original.unsafe_get(row))
    line.add("frozen_identity", identity)
    line.add("frozen_predictions", predicted)
    line.emit()


def check_weighted_dbscan[dtype: DType]() raises:
    var pipe = make_pipeline(
        StandardScaler[dtype](), make_pipeline(StandardScaler[dtype](), DBSCAN[dtype](eps=0.55, min_samples=2)),
    )
    var X = training_data[dtype]()
    var outer = zeros[dtype](Shape(X.shape[0]))
    var inner = zeros[dtype](Shape(X.shape[0]))
    for row in range(X.shape[0]):
        outer.unsafe_set(row, 1)
        inner.unsafe_set(row, 1)
    outer.unsafe_set(8, 20)
    inner.unsafe_set(4, 20)
    _ = pipe.transformer.set_fit_request(sample_weight="outer_weight")
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_predict(X, metadata={"sample_weight": inner.copy()})
    _ = pipe.estimator.transformer.set_fit_request(sample_weight="inner_weight")
    with assert_raises(contains="Pipeline.fit_predict got unexpected metadata keys"):
        _ = pipe.fit_predict(X, metadata={"outer_weight": outer.copy(), "unknown": inner.copy()})
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.__sklearn_is_fitted__())

    var labels = pipe.fit_predict(X, metadata={"outer_weight": outer^, "inner_weight": inner^})
    assert_true(pipe.__sklearn_is_fitted__())
    var line = ResultLine("weighted_dbscan_f32" if dtype == DType.float32 else "weighted_dbscan_f64")
    line.add("labels", labels)
    line.add("outer_mean", pipe.transformer.mean_.value())
    line.add("inner_mean", pipe.estimator.transformer.mean_.value())
    line.add("refit", pipe.fit_predict(X, metadata=Dict[String, NDArray[dtype]]()))
    line.emit()


def check_terminal_weights[dtype: DType]() raises:
    var X = training_data[dtype]()
    var weight_storage = zeros[dtype](Shape(2 * X.shape[0]))
    weight_storage.unsafe_set(17, 3)
    var weights = weight_storage.view_with_layout(Shape(X.shape[0]), NDArrayStrides(2), 1)
    var direct = make_pipeline(Passthrough[NDArray[dtype]](), DBSCAN[dtype](eps=0.55, min_samples=2))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    _ = direct.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    assert_false(direct.__sklearn_is_fitted__())

    _ = direct.estimator.set_fit_request(sample_weight=True)
    var labels = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    assert_equal(labels.item(8), 0)
    var refit = clone(direct)
    assert_false(refit.__sklearn_is_fitted__())
    _ = refit.fit(X, metadata={"sample_weight": weights.copy()})
    assert_equal(refit.estimator.labels_.item(8), 0)

    var prefix = StandardScaler[dtype]()
    _ = prefix.set_fit_request(sample_weight="scale_weight")
    var terminal = clone(direct.estimator)
    _ = terminal.set_fit_request(sample_weight="cluster_weight").set_fit_request()
    var nested = make_pipeline(prefix^, make_pipeline(Passthrough[NDArray[dtype]](), terminal^))
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.fit_predict(X, metadata={"cluster_weight": weights.copy(), "unknown": weights.copy()})
    assert_false(nested.transformer.__sklearn_is_fitted__())
    assert_false(nested.__sklearn_is_fitted__())

    var scale_weights = zeros[dtype](Shape(X.shape[0]))
    for row in range(X.shape[0]):
        scale_weights.unsafe_set(row, 1)
    scale_weights.unsafe_set(0, 2)
    var combined = nested.fit_predict(X, metadata={
        "scale_weight": scale_weights^, "cluster_weight": weights^,
    })
    var ordinary = nested.fit_predict(X, metadata=Dict[String, NDArray[dtype]]())
    assert_true(combined.item(8) >= 0)
    assert_equal(ordinary.item(8), -1)
    var line = ResultLine("terminal_dbscan_f32" if dtype == DType.float32 else "terminal_dbscan_f64")
    line.add("direct", labels)
    line.add("fit", refit.estimator.labels_)
    line.add("nested", combined)
    line.add("refit", ordinary)
    line.emit()


def check_copy_dbscan[dtype: DType]() raises:
    var original = training_data[dtype]()
    var backing = zeros[dtype](Shape(original.shape[0], 3))
    for row in range(original.shape[0]):
        backing.unsafe_set(3 * row, original.unsafe_get(2 * row))
        backing.unsafe_set(3 * row + 1, original.unsafe_get(2 * row + 1))
        backing.unsafe_set(3 * row + 2, 99)
    var X = backing.view_with_layout(original.shape, NDArrayStrides(3, 1), 0)
    var snapshot = backing.tolist()

    var scaler = StandardScaler[dtype]()
    _ = scaler.fit(X)
    var unset = make_pipeline(FrozenEstimator(scaler.copy()), DBSCAN[dtype](eps=0.55, min_samples=2))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit_predict(X, metadata={"copy": False})
    assert_false(unset.estimator.__sklearn_is_fitted__())

    _ = scaler.set_transform_request(copy="scale_copy")
    var direct = make_pipeline(FrozenEstimator(scaler^), DBSCAN[dtype](eps=0.55, min_samples=2))
    var nested = make_pipeline(
        StandardScaler[dtype](with_mean=False, with_std=False), clone(direct),
    )
    with assert_raises(contains="Pipeline.fit_predict got unexpected metadata keys"):
        _ = nested.fit_predict(X, metadata={"scale_copy": False, "unknown": True})
    assert_false(nested.transformer.__sklearn_is_fitted__())
    assert_false(nested.estimator.estimator.__sklearn_is_fitted__())

    var labels = direct.fit_predict(X, metadata={"scale_copy": False})
    var copied = nested.fit_predict(X, metadata={"scale_copy": True})
    var target = Optional[NDArray[dtype]](zeros[dtype](Shape(X.shape[0])))
    var reused = nested.fit_predict(X, target, metadata={"scale_copy": False})
    var ordinary = nested.fit_predict(X, metadata=Dict[String, Bool]())
    assert_equal(labels.tolist(), copied.tolist())
    assert_equal(labels.tolist(), reused.tolist())
    assert_equal(labels.tolist(), ordinary.tolist())
    assert_equal(backing.tolist(), snapshot)
    var line = ResultLine("copy_dbscan_f32" if dtype == DType.float32 else "copy_dbscan_f64")
    line.add("labels", labels)
    line.emit()


def check_joint_dbscan[dtype: DType]() raises:
    var X = training_data[dtype]()
    var snapshot = X.tolist()
    var frozen_scaler = StandardScaler[dtype]()
    _ = frozen_scaler.fit(X).set_transform_request(copy="scale_copy")
    var scaler = StandardScaler[dtype]()
    _ = scaler.set_fit_request(sample_weight="scale_weight")
    var dbscan = DBSCAN[dtype](eps=0.25, min_samples=2)
    _ = dbscan.set_fit_request(sample_weight="cluster_weight")
    var pipe = make_pipeline(
        scaler^, make_pipeline(FrozenEstimator(frozen_scaler^), dbscan^),
    )
    var scale_weights = full[dtype](Shape(X.shape[0]), 1)
    scale_weights.unsafe_set(0, 2)
    var cluster_weights = zeros[dtype](Shape(X.shape[0]))
    cluster_weights.unsafe_set(8, 3)
    var unknown_weights = {"unknown": cluster_weights.copy()}
    var weights = {"scale_weight": scale_weights^, "cluster_weight": cluster_weights^}

    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(X, metadata=weights, copy_metadata={"unknown": False})
    with assert_raises(contains="Pipeline.fit_predict got unexpected metadata keys"):
        _ = pipe.fit_predict(
            X, metadata=unknown_weights,
            copy_metadata={"scale_copy": False},
        )
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.__sklearn_is_fitted__())

    var line = ResultLine("joint_dbscan_f32" if dtype == DType.float32 else "joint_dbscan_f64")
    _ = pipe.fit(X, metadata=weights, copy_metadata={"scale_copy": False})
    line.add("fit", pipe.estimator.estimator.labels_)
    line.add("weighted_mean", pipe.transformer.mean_.value())
    var target = Optional[NDArray[dtype]](zeros[dtype](Shape(X.shape[0])))
    var labels = pipe.fit_predict(X, target, metadata=weights, copy_metadata={"scale_copy": True})
    assert_true(labels.item(8) >= 0)
    line.add("fit_predict", labels)
    var weights_only = pipe.fit_predict(X, metadata=weights, copy_metadata=Dict[String, Bool]())
    assert_equal(weights_only.tolist(), labels.tolist())
    _ = pipe.fit(
        X, metadata=Dict[String, NDArray[dtype]](), copy_metadata={"scale_copy": False},
    )
    assert_equal(pipe.estimator.estimator.labels_.item(8), -1)
    line.add("copy_only_fit", pipe.estimator.estimator.labels_)
    assert_equal(X.tolist(), snapshot)
    line.emit()


def check_weighted_kmeans[dtype: DType]() raises:
    var X = training_data[dtype]()
    var initial = full[dtype](Shape(2, 2), -1)
    initial.unsafe_set(2, 1)
    initial.unsafe_set(3, 1)
    var backing = full[dtype](Shape(2 * X.shape[0]), -99)
    for row in range(X.shape[0]):
        backing.unsafe_set(2 * row + 1, 1)
    backing.unsafe_set(17, 30)
    var weights = backing.view_with_layout(Shape(X.shape[0]), NDArrayStrides(2), 1)
    var direct = make_pipeline(
        Passthrough[NDArray[dtype]](), KMeans[dtype](n_clusters=2, init=initial, n_init=1),
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    _ = direct.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = direct.fit(X, metadata={"sample_weight": weights.copy()})
    assert_false(direct.__sklearn_is_fitted__())

    _ = direct.estimator.set_fit_request(sample_weight=True)
    var labels = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    var line = ResultLine("weighted_kmeans_f32" if dtype == DType.float32 else "weighted_kmeans_f64")
    line.add("direct_labels", labels)
    line.add("direct_centers", direct.estimator.cluster_centers_)
    labels.unsafe_set(0, -1)
    assert_equal(direct.estimator.labels_.item(0), 0)

    var tail = clone(direct)
    assert_false(tail.__sklearn_is_fitted__())
    _ = tail.estimator.set_fit_request(sample_weight="cluster_weight")
    var nested = make_pipeline(StandardScaler[dtype](), tail^)
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.fit_predict(X, metadata={
            "cluster_weight": weights.copy(), "unknown": weights.copy(),
        })
    assert_false(nested.transformer.__sklearn_is_fitted__())
    assert_false(nested.__sklearn_is_fitted__())

    var fresh = clone(nested)
    _ = fresh.fit(X, metadata={"cluster_weight": weights.copy()})
    line.add("fit_centers", fresh.estimator.estimator.cluster_centers_)
    line.add("nested_labels", nested.fit_predict(X, metadata={"cluster_weight": weights.copy()}))
    line.add("nested_centers", nested.estimator.estimator.cluster_centers_)
    line.add("training_distances", nested.fit_transform(X, metadata={"cluster_weight": weights^}))
    line.add("refit_labels", nested.fit_predict(X))
    line.add("refit_centers", nested.estimator.estimator.cluster_centers_)
    line.emit()


def check_weighted_minibatch[dtype: DType]() raises:
    var X = training_data[dtype]()
    var initial = full[dtype](Shape(2, 2), -1)
    initial.unsafe_set(2, 1)
    initial.unsafe_set(3, 1)
    var backing = full[dtype](Shape(2 * X.shape[0]), -99)
    for row in range(X.shape[0]):
        backing.unsafe_set(2 * row + 1, 1)
    backing.unsafe_set(17, 30)
    var weights = backing.view_with_layout(Shape(X.shape[0]), NDArrayStrides(2), 1)
    var direct = make_pipeline(
        Passthrough[NDArray[dtype]](),
        MiniBatchKMeans[dtype](2, init=initial, n_init=1, max_iter=10, random_state=42),
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    assert_false(direct.__sklearn_is_fitted__())

    _ = direct.estimator.set_fit_request(sample_weight=True)
    var labels = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    var line = ResultLine("weighted_minibatch_f32" if dtype == DType.float32 else "weighted_minibatch_f64")
    line.add("direct_labels", labels)
    line.add("direct_centers", direct.estimator.cluster_centers_)
    labels.unsafe_set(0, -1)
    assert_true(direct.estimator.labels_.item(0) >= 0)

    var tail = clone(direct)
    _ = tail.estimator.set_fit_request(sample_weight="cluster_weight")
    var nested = make_pipeline(StandardScaler[dtype](), tail^)
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.fit_predict(X, metadata={"unknown": weights.copy()})
    assert_false(nested.transformer.__sklearn_is_fitted__())

    var fresh = clone(nested)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X, metadata={"cluster_weight": weights.copy()})
    line.add("fit_centers", fresh.estimator.estimator.cluster_centers_)
    line.add("nested_labels", nested.fit_predict(X, metadata={"cluster_weight": weights.copy()}))
    line.add("nested_centers", nested.estimator.estimator.cluster_centers_)
    line.add("training_distances", nested.fit_transform(X, metadata={"cluster_weight": weights^}))
    line.add("refit_labels", nested.fit_predict(X))
    line.add("refit_centers", nested.estimator.estimator.cluster_centers_)
    line.emit()


def check_weighted_bisecting[dtype: DType]() raises:
    var X = training_data[dtype]()
    var backing = full[dtype](Shape(2 * X.shape[0]), -99)
    for row in range(X.shape[0]):
        backing.unsafe_set(2 * row + 1, 1)
    backing.unsafe_set(17, 30)
    var weights = backing.view_with_layout(Shape(X.shape[0]), NDArrayStrides(2), 1)
    var direct = make_pipeline(
        Passthrough[NDArray[dtype]](), BisectingKMeans[dtype](2, random_state=42),
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    _ = direct.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = direct.fit(X, metadata={"sample_weight": weights.copy()})
    assert_false(direct.__sklearn_is_fitted__())

    _ = direct.estimator.set_fit_request(sample_weight=True)
    var labels = direct.fit_predict(X, metadata={"sample_weight": weights.copy()})
    var line = ResultLine("weighted_bisecting_f32" if dtype == DType.float32 else "weighted_bisecting_f64")
    line.add("direct_labels", labels)
    line.add("direct_centers", direct.estimator.cluster_centers_)
    var first_label = labels.item(0)
    labels.unsafe_set(0, -1)
    assert_equal(direct.estimator.labels_.item(0), first_label)

    var tail = clone(direct)
    _ = tail.estimator.set_fit_request(sample_weight="cluster_weight")
    var nested = make_pipeline(StandardScaler[dtype](), tail^)
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.fit_transform(X, metadata={
            "cluster_weight": weights.copy(), "unknown": weights.copy(),
        })
    assert_false(nested.transformer.__sklearn_is_fitted__())

    var fresh = clone(nested)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X, metadata={"cluster_weight": weights.copy()})
    line.add("fit_centers", fresh.estimator.estimator.cluster_centers_)
    line.add("nested_labels", nested.fit_predict(X, metadata={"cluster_weight": weights.copy()}))
    line.add("nested_centers", nested.estimator.estimator.cluster_centers_)
    line.add("training_distances", nested.fit_transform(X, metadata={"cluster_weight": weights^}))
    line.add("refit_labels", nested.fit_predict(X))
    line.add("refit_centers", nested.estimator.estimator.cluster_centers_)
    line.emit()


def main() raises:
    check_dbscan()
    check_kmeans()
    check_weighted_dbscan[DType.float32]()
    check_weighted_dbscan[DType.float64]()
    check_terminal_weights[DType.float32]()
    check_terminal_weights[DType.float64]()
    check_copy_dbscan[DType.float32]()
    check_copy_dbscan[DType.float64]()
    check_joint_dbscan[DType.float32]()
    check_joint_dbscan[DType.float64]()
    check_weighted_kmeans[DType.float32]()
    check_weighted_kmeans[DType.float64]()
    check_weighted_minibatch[DType.float32]()
    check_weighted_minibatch[DType.float64]()
    check_weighted_bisecting[DType.float32]()
    check_weighted_bisecting[DType.float64]()
