"""Aggregate scoring through dense cluster pipelines."""
from moxie.base import UnsupervisedScorer, WeightedUnsupervisedScorer, clone
from moxie.cluster import BisectingKMeans, DBSCAN, KMeans, MiniBatchKMeans
from moxie.frozen import FrozenEstimator
from moxie.metadata_routing import ScoreMetadataRequestProvider
from moxie.neighbors import KernelDensity
from moxie.pipeline import UnsupervisedPipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, NDArrayStrides, Shape, full, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_raises, assert_true
from union_fixtures import TestTransformer


def unweighted_score[C: UnsupervisedScorer](
    pipe: C, X: C.Input,
) raises -> Float64 where conforms_to(C.Target, Deinitable):
    return pipe.score(X)


def check_score[C: WeightedUnsupervisedScorer & Deinitable](
    mut pipe: C, X: C.Input, query: C.Input,
    weights: Optional[C.ScoreWeight], invalid_weights: Optional[C.ScoreWeight],
    name: String,
) raises where conforms_to(C.Target, Deinitable) and conforms_to(C.ScoreWeight, Deinitable):
    with assert_raises(contains="NotFittedError"):
        _ = pipe.score(query, sample_weight=weights)
    _ = pipe.fit(X)

    var ordinary = unweighted_score(pipe, query)
    var weighted = pipe.score(query, sample_weight=weights)
    assert_equal(pipe.score(query, sample_weight=None), ordinary)
    assert_true(weighted < ordinary)
    with assert_raises(contains="weights must have shape"):
        _ = pipe.score(query, sample_weight=invalid_weights)
    assert_equal(pipe.score(query, sample_weight=weights), weighted)

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.score(query)

    var line = ResultLine(name)
    line.scalar("ordinary", ordinary)
    line.scalar("weighted", weighted)
    line.emit()


def emit_routed_score(name: String, score: Float64):
    var line = ResultLine(name)
    line.scalar("score", score)
    line.emit()


def check_frozen_score[dtype: DType](
    X: NDArray[dtype], query: NDArray[dtype], mut weights: NDArray[dtype],
    initial: NDArray[dtype], suffix: String,
) raises:
    comptime Clusterer = KMeans[dtype]
    comptime Scaler = StandardScaler[dtype]
    comptime Frozen = FrozenEstimator[FrozenEstimator[Clusterer]]
    comptime assert conforms_to(Frozen, WeightedUnsupervisedScorer & ScoreMetadataRequestProvider)
    comptime assert conforms_to(FrozenEstimator[KernelDensity[dtype]], UnsupervisedScorer)
    comptime assert not conforms_to(FrozenEstimator[KernelDensity[dtype]], WeightedUnsupervisedScorer)
    comptime assert not conforms_to(FrozenEstimator[DBSCAN[dtype]], UnsupervisedScorer)
    comptime assert not conforms_to(FrozenEstimator[DBSCAN[dtype]], ScoreMetadataRequestProvider)

    var scaler = Scaler()
    _ = scaler.fit(X)
    var clusterer = Clusterer(2, init=initial.copy(), n_init=1)
    _ = clusterer.set_score_request(sample_weight="validation_weight")
    var scaled_query = scaler.transform(query)
    var unfitted = FrozenEstimator(clone(clusterer))
    assert_equal(unfitted.get_score_request().requested_name().value(), "validation_weight")
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.score(scaled_query, sample_weight=weights.view())

    _ = clusterer.fit(scaler.transform(X))
    var frozen = FrozenEstimator(FrozenEstimator(clusterer^))
    var ordinary = unweighted_score(frozen, scaled_query)
    var weighted = frozen.score(scaled_query, sample_weight=weights.view())
    assert_true(weighted < ordinary)
    assert_equal(frozen.score(scaled_query, sample_weight=None), ordinary)
    _ = frozen.fit(scaled_query)
    assert_equal(frozen.score(scaled_query, sample_weight=weights.view()), weighted)

    var pipe = make_pipeline(Scaler(), clone(frozen))
    _ = pipe.transformer.set_transform_request(copy="scale_copy")
    var metadata = {"validation_weight": weights.view()}
    _ = pipe.fit(X)
    assert_equal(pipe.score(query), ordinary)
    assert_equal(pipe.score(query, metadata=metadata), weighted)
    assert_equal(pipe.score(query, copy_metadata={"scale_copy": False}), ordinary)
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.score(query, metadata={"sample_weight": weights.view()})
    with assert_raises(contains="weights must have shape"):
        _ = pipe.score(query, metadata={"validation_weight": zeros[dtype](Shape(2))})
    var copied = clone(pipe)
    _ = copied.fit(X)
    assert_equal(copied.score(query, metadata=metadata), weighted)

    var line = ResultLine("frozen_kmeans_" + suffix)
    line.scalar("ordinary", ordinary)
    line.scalar("weighted", pipe.score(
        query, metadata=metadata, copy_metadata={"scale_copy": False},
    ))
    var frozen_pipeline = FrozenEstimator(FrozenEstimator(pipe^))
    var copies = {"scale_copy": False}
    assert_equal(frozen_pipeline.score(query, metadata=metadata), weighted)
    assert_equal(frozen_pipeline.score(query, copy_metadata=copies), ordinary)
    assert_equal(frozen_pipeline.score(
        query, sample_weight=weights.view(), copy_metadata=copies,
    ), weighted)
    assert_equal(frozen_pipeline.score(
        query, sample_weight=weights.view(), copy_metadata={},
    ), weighted)
    line.scalar("whole_pipeline", frozen_pipeline.score(
        query, metadata=metadata, copy_metadata=copies,
    ))
    var parent = make_pipeline(
        Scaler(with_mean=False, with_std=False), clone(frozen_pipeline),
    )
    _ = parent.transformer.set_transform_request(copy="outer_copy")
    _ = parent.fit(X)
    copies["outer_copy"] = True
    line.scalar("nested_pipeline", parent.score(
        query, metadata=metadata, copy_metadata=copies,
    ))
    with assert_raises(contains="unexpected metadata keys"):
        _ = parent.score(query, metadata=metadata, copy_metadata={"unknown": False})
    line.emit()


def check_dtype[dtype: DType](suffix: String) raises:
    comptime Dense = NDArray[dtype]
    comptime Scaler = StandardScaler[dtype]
    comptime assert conforms_to(UnsupervisedPipeline[Scaler, KernelDensity[dtype]], UnsupervisedScorer)
    comptime assert not conforms_to(UnsupervisedPipeline[Scaler, KernelDensity[dtype]], WeightedUnsupervisedScorer)
    comptime assert not conforms_to(UnsupervisedPipeline[Scaler, KernelDensity[dtype]], ScoreMetadataRequestProvider)
    comptime assert not conforms_to(UnsupervisedPipeline[Scaler, DBSCAN[dtype]], UnsupervisedScorer)

    var X = zeros[dtype](Shape(8, 2))
    for row in range(8):
        X.unsafe_set(2 * row, Scalar[dtype](2 if row < 4 else 6))
        X.unsafe_set(2 * row + 1, Scalar[dtype](-2 if row < 4 else 4))
    var query = zeros[dtype](Shape(3, 2))
    query.unsafe_set(0, 3)
    query.unsafe_set(1, -2)
    query.unsafe_set(2, 4)
    query.unsafe_set(3, 4)
    query.unsafe_set(4, 8)
    query.unsafe_set(5, 7)
    var snapshot = query.tolist()

    var backing = full[dtype](Shape(6), -1)
    var weights = backing.view_with_layout(Shape(3), NDArrayStrides(2), 1)
    backing.unsafe_set(1, 1)
    backing.unsafe_set(3, 2)
    backing.unsafe_set(5, 4)
    var weight_snapshot = backing.tolist()
    var invalid = Optional[Dense](zeros[dtype](Shape(2)))
    var initial = full[dtype](Shape(2, 2), -1)
    initial.unsafe_set(2, 1)
    initial.unsafe_set(3, 1)

    check_frozen_score(X, query, weights, initial, suffix)

    var kmeans = make_pipeline(Scaler(), KMeans[dtype](2, init=initial.copy(), n_init=1))
    check_score(kmeans, X, query, Optional[Dense](weights.view()), invalid, "kmeans_" + suffix)
    assert_equal(
        kmeans.score(query, sample_weight=weights.view()),
        kmeans.score(query, Optional[Dense](zeros[dtype](Shape(3))), sample_weight=weights.view()),
    )
    var canonical = {"sample_weight": weights.view()}
    var aliased = {"validation_weight": weights.view()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = kmeans.score(query, metadata=canonical)
    _ = kmeans.estimator.set_fit_request(sample_weight=String("training_weight"))
    _ = kmeans.estimator.set_score_request(sample_weight=True)
    var weighted = kmeans.score(query, sample_weight=weights.view())
    assert_equal(kmeans.score(query, metadata=canonical), weighted)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = kmeans.score(query, copy_metadata={"copy": False})
    _ = kmeans.transformer.set_transform_request(copy=True)
    assert_equal(kmeans.score(query, copy_metadata={"copy": False}), kmeans.score(query))
    emit_routed_score("kmeans_routed_" + suffix, kmeans.score(
        query, metadata=canonical, copy_metadata={"copy": False},
    ))
    assert_equal(kmeans.estimator.get_metadata_routing().requested_name().value(), "training_weight")
    with assert_raises(contains="weights must have shape"):
        _ = kmeans.score(query, metadata={"sample_weight": invalid.value().view()})
    _ = kmeans.estimator.set_score_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = kmeans.score(query, metadata=canonical)
    assert_equal(kmeans.score(query, sample_weight=weights.view()), weighted)
    assert_equal(kmeans.score(query, metadata=Dict[String, Dense]()), kmeans.score(query))

    var minibatch = make_pipeline(
        Scaler(with_std=False),
        make_pipeline(
            Scaler(with_mean=False),
            MiniBatchKMeans[dtype](2, init=initial^, n_init=1, random_state=42),
        ),
    )
    check_score(minibatch, X, query, Optional[Dense](weights.view()), invalid, "minibatch_" + suffix)
    _ = minibatch.estimator.estimator.set_score_request(sample_weight=String("validation_weight"))
    _ = minibatch.estimator.estimator.set_score_request()
    _ = minibatch.transformer.set_transform_request(copy="outer_copy")
    _ = minibatch.estimator.transformer.set_transform_request(copy="inner_copy")
    var copies = {"outer_copy": True, "inner_copy": False}
    assert_equal(minibatch.get_score_request().requested_name().value(), "validation_weight")
    var minibatch_weighted = minibatch.score(query, sample_weight=weights.view())
    assert_equal(minibatch.score(query, metadata=aliased), minibatch_weighted)
    assert_equal(minibatch.score(query, copy_metadata=copies), minibatch.score(query))
    assert_equal(minibatch.score(query, copy_metadata={}), minibatch.score(query))
    assert_equal(minibatch.score(
        query, sample_weight=weights.view(), copy_metadata=copies,
    ), minibatch_weighted)
    emit_routed_score("minibatch_routed_" + suffix, minibatch.score(
        query, metadata=aliased, copy_metadata=copies,
    ))
    with assert_raises(contains="unexpected metadata"):
        _ = minibatch.score(query, metadata=canonical)
    with assert_raises(contains="unexpected metadata"):
        _ = minibatch.score(query, metadata={"validation_weight": weights.view(), "unknown": weights.view()})
    var fresh = clone(minibatch)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.score(query, metadata=aliased, copy_metadata=copies)
    _ = fresh.fit(X)
    assert_equal(fresh.score(query, metadata=aliased, copy_metadata=copies), minibatch_weighted)
    with assert_raises(contains="Pipeline.score got unexpected metadata keys"):
        _ = fresh.score(
            zeros[dtype](Shape(3, 1)), metadata=aliased,
            copy_metadata={"outer_copy": True, "unknown": False},
        )
    _ = minibatch.estimator.estimator.set_score_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = minibatch.score(query, metadata=canonical)
    assert_equal(fresh.score(query, metadata=aliased), minibatch_weighted)

    var bisecting = make_pipeline(
        Scaler(with_std=False),
        Scaler(with_mean=False),
        BisectingKMeans[dtype](2, random_state=42),
    )
    check_score(bisecting, X, query, Optional[Dense](weights.view()), invalid, "bisecting_" + suffix)
    _ = bisecting.estimator.estimator.set_score_request(sample_weight=String("validation_weight"))
    emit_routed_score("bisecting_routed_" + suffix, bisecting.score(query, metadata=aliased))
    assert_equal(query.tolist(), snapshot)
    assert_equal(backing.tolist(), weight_snapshot)


def check_density_copy() raises:
    comptime dtype = DType.float64
    var X = full[dtype](Shape(4, 1), 1)
    var query = full[dtype](Shape(2, 1), 3)
    var pipe = make_pipeline(
        StandardScaler(with_std=False),
        make_pipeline(StandardScaler(with_mean=False), KernelDensity(bandwidth=0.5)),
    )
    _ = pipe.estimator.transformer.set_transform_request(copy="inner_copy")
    _ = pipe.fit(X)
    var score = pipe.score(query, copy_metadata={"inner_copy": False})
    assert_equal(score, pipe.score(query))
    assert_equal(query.tolist(), [3.0, 3.0])
    emit_routed_score("density_copy", score)

    var probe = TestTransformer[dtype, routed_copy=True]()
    probe.copy_request.set("probe_copy")
    var observable = make_pipeline(probe^, KernelDensity(bandwidth=0.5))
    _ = observable.fit(X)
    var frozen = FrozenEstimator(observable^)
    var expected = query.copy()
    expected.itemset(0, 103.0)
    assert_equal(
        frozen.score(query, copy_metadata={"probe_copy": False}),
        frozen.score(expected),
    )
    assert_equal(query.tolist(), [3.0, 3.0])


def main() raises:
    check_dtype[DType.float32]("f32")
    check_dtype[DType.float64]("f64")
    check_density_copy()
