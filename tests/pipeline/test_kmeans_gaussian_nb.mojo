"""Dense KMeans distances feed GaussianNB through the public pipeline factory."""

from std.testing import assert_equal, assert_raises

from numojo import Item, NDArray, Shape, zeros

from moxie.base import clone
from moxie.cluster import KMeans
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.pipeline import make_pipeline
from parity_io import ResultLine


def check_pipeline[dtype: DType](name: String) raises:
    var X = NDArray[dtype](Shape(20, 2))
    var y = NDArray[DType.int64](Shape(20))
    for i in range(20):
        X[Item(i, 0)] = Scalar[dtype](4 * (i % 10) + i // 10)
        X[Item(i, 1)] = Scalar[dtype]((i * 7) % 11)
        var group = i % 10 >= 5
        if i == 2 or i == 17:
            group = not group
        y[Item(i)] = 7 if group else -2
    var query = NDArray[dtype](Shape(5, 2))
    for i in range(5):
        query[Item(i, 0)] = Scalar[dtype](9 * i + 2)
        query[Item(i, 1)] = Scalar[dtype]((i * 3) % 11)
    query[Item(2, 0)] = 18
    query[Item(2, 1)] = 10

    var pipe = make_pipeline(
        KMeans[dtype](10, n_init=4, random_state=0),
        GaussianNB[NumericDomain[DType.int64], dtype](),
    )
    assert_equal(pipe.transformer_name, "kmeans")
    assert_equal(pipe.estimator_name, "gaussiannb")
    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(query)
    _ = pipe.fit(X, y)
    with assert_raises(contains="ValueError"):
        _ = pipe.predict(zeros[dtype](Shape(1, 1)))

    var original = ResultLine(name)
    original.add("classes", pipe.classes_())
    original.add("prediction", pipe.predict(query))
    var probabilities: NDArray[dtype] = pipe.predict_proba(query)
    original.add("probabilities", probabilities)
    original.emit()

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(query)
    _ = fresh.fit(X, y)
    var params = fresh.get_params()
    assert_equal(params.transformer.n_clusters, 10)
    params.estimator.var_smoothing = 0.05
    _ = fresh.set_params(params).fit(X, y + 10)
    assert_equal(pipe.classes_()[Item(0)], -2)

    var refit = ResultLine(name + "_refit")
    refit.add("classes", fresh.classes_())
    refit.add("prediction", fresh.predict(query))
    refit.add("probabilities", fresh.predict_proba(query))
    refit.emit()


def main() raises:
    check_pipeline[DType.float32]("float32")
    check_pipeline[DType.float64]("float64")
