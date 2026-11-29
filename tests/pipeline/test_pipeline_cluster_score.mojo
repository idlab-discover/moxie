"""Aggregate scoring through dense cluster pipelines."""
from moxie.base import UnsupervisedScorer, WeightedUnsupervisedScorer, clone
from moxie.cluster import BisectingKMeans, DBSCAN, KMeans, MiniBatchKMeans
from moxie.neighbors import KernelDensity
from moxie.pipeline import UnsupervisedPipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, NDArrayStrides, Shape, full, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_raises, assert_true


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


def check_dtype[dtype: DType](suffix: String) raises:
    comptime Dense = NDArray[dtype]
    comptime Scaler = StandardScaler[dtype]
    comptime assert conforms_to(UnsupervisedPipeline[Scaler, KernelDensity[dtype]], UnsupervisedScorer)
    comptime assert not conforms_to(UnsupervisedPipeline[Scaler, KernelDensity[dtype]], WeightedUnsupervisedScorer)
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

    var kmeans = make_pipeline(Scaler(), KMeans[dtype](2, init=initial.copy(), n_init=1))
    check_score(kmeans, X, query, Optional[Dense](weights.view()), invalid, "kmeans_" + suffix)
    assert_equal(
        kmeans.score(query, sample_weight=weights.view()),
        kmeans.score(query, Optional[Dense](zeros[dtype](Shape(3))), sample_weight=weights.view()),
    )
    var minibatch = make_pipeline(
        Scaler(with_std=False),
        make_pipeline(
            Scaler(with_mean=False),
            MiniBatchKMeans[dtype](2, init=initial^, n_init=1, random_state=42),
        ),
    )
    check_score(minibatch, X, query, Optional[Dense](weights.view()), invalid, "minibatch_" + suffix)
    var bisecting = make_pipeline(
        Scaler(with_std=False),
        Scaler(with_mean=False),
        BisectingKMeans[dtype](2, random_state=42),
    )
    check_score(bisecting, X, query, Optional[Dense](weights.view()), invalid, "bisecting_" + suffix)
    assert_equal(query.tolist(), snapshot)
    assert_equal(backing.tolist(), weight_snapshot)


def main() raises:
    check_dtype[DType.float32]("f32")
    check_dtype[DType.float64]("f64")
