"""Aggregate scoring through borrowed Pipeline slices."""
from moxie.cluster import KMeans
from moxie.linear_model import LogisticRegression
from moxie.neighbors import KernelDensity
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape, full
from parity_io import ResultLine
from std.testing import assert_equal, assert_raises
from unsupervised_fixtures import query_data, training_data


def test_classifier(X: NDArray[DType.float64], query: NDArray[DType.float64]) raises:
    var y = NDArray[DType.int64](Shape(9))
    for i in range(9):
        y.unsafe_set(i, Int64(-2 if i < 4 else 7))
    var truth = full[DType.int64](Shape(3), 7)
    truth.itemset(1, -2)
    var weights = full[DType.float64](Shape(3), 1)
    weights.itemset(1, 4)

    var pipe = make_pipeline(StandardScaler(), StandardScaler(with_mean=False), LogisticRegression())
    var full_slice = pipe.flat_slice[]()
    with assert_raises(contains="NotFittedError"):
        _ = full_slice.score(query, truth)
    _ = pipe.fit(X, y)

    var scaled = pipe.step[0]().transform(query)
    var prepared = pipe.flat_steps().step[1]().transform(scaled)
    var score = full_slice.score(query, truth, sample_weight=weights.view())
    assert_equal(score, pipe.score(query, truth, sample_weight=weights.view()))
    assert_equal(pipe.slice[]().score(query, truth, weights.view()), score)
    assert_equal(pipe.slice[-1]().score(scaled, truth, weights.view()), score)
    assert_equal(pipe.flat_slice[1]().score(scaled, truth, weights.view()), score)
    assert_equal(pipe.flat_slice[-1]().score(prepared, truth, weights.view()), score)
    var line = ResultLine("classifier")
    line.scalar("ordinary", full_slice.score(query, truth))
    line.scalar("weighted", score)

    _ = pipe.fit(X, 5 - y)
    var refitted = full_slice.score(query, truth, weights.view())
    assert_equal(refitted, pipe.score(query, truth, weights.view()))
    line.scalar("refitted", refitted)
    line.emit()


def test_unsupervised(X: NDArray[DType.float64], query: NDArray[DType.float64]) raises:
    var centers = full[DType.float64](Shape(2, 2), -1)
    centers.itemset(2, 1)
    centers.itemset(3, 1)
    var pipe = make_pipeline(StandardScaler(), KMeans(2, init=centers^, n_init=1), KernelDensity())
    var prefix = pipe.flat_slice[stop=-1]()
    with assert_raises(contains="NotFittedError"):
        _ = prefix.score(query)
    _ = pipe.fit(X)

    var weights = full[DType.float64](Shape(3), 1)
    weights.itemset(1, 4)
    var scaled = pipe.step[0]().transform(query)
    var kmeans = pipe.flat_slice[1, 2]()
    var score = prefix.score(query, sample_weight=weights.view())
    assert_equal(kmeans.score(scaled, sample_weight=weights.view()), score)
    assert_equal(prefix.score(query, weights.view(), sample_weight=weights.view()), score)
    with assert_raises(contains="weights must have shape"):
        _ = prefix.score(query, sample_weight=full[DType.float64](Shape(2), 1))

    var prepared = kmeans.transform(scaled)
    var density = pipe.flat_slice[]().score(query)
    assert_equal(pipe.slice[]().score(query), density)
    assert_equal(pipe.flat_slice[1]().score(scaled), density)
    assert_equal(pipe.flat_slice[-1]().score(prepared), density)
    var line = ResultLine("unsupervised")
    line.scalar("ordinary_cluster", prefix.score(query))
    line.scalar("weighted_cluster", score)
    line.scalar("density", density)
    line.emit()


def main() raises:
    var X = training_data[DType.float64]()
    var query = query_data[DType.float64]()
    test_classifier(X, query)
    test_unsupervised(X, query)
