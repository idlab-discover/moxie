"""Typed fit_predict with predictive and non-predictive clusterers."""
from moxie.base import (
    ClusterIdentity, ClusterMixin, FitPredictor, Predictor, TransformerMixin,
    clone, is_clusterer,
)
from moxie.cluster import DBSCAN, KMeans
from moxie.frozen import FrozenEstimator
from moxie.pipeline import UnsupervisedPipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape, zeros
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


def main() raises:
    check_dbscan()
    check_kmeans()
    check_weighted_dbscan[DType.float32]()
    check_weighted_dbscan[DType.float64]()
