"""Native string columns through production multioutput components."""
import numojo as nm
from numojo import Shape
from std.testing import assert_equal, assert_raises
from moxie.base import WeightedIncrementalClassifier, clone
from moxie.compose import ColumnTable
from moxie.dummy import DummyClassifier
from moxie.multioutput import MultiOutputClassifier, StringTarget
from moxie.naive_bayes import GaussianNB, StringDomain
from moxie.svm import SVC


def update[E: WeightedIncrementalClassifier](
    mut model: E, X: E.Input, y: E.Target, classes: Optional[E.Classes], weights: E.PartialFitWeight,
) raises:
    _ = model.partial_fit(X, y, classes, sample_weight=weights)


def main() raises:
    var X = nm.array[DType.float64](List[Float64]([0.0, 1.0, 2.0, 8.0, 9.0, 10.0]), [6, 1])
    var y = StringTarget(["z", "bleu", "a", "vert", "z", "écru", "a", "bleu", "a", "vert", "z", "écru"], 6, 2)
    var weights = nm.array[DType.float64](List[Float64]([1.0, 1.0, 1.0, 2.0, 2.0, 1.0]), [6])
    var table = ColumnTable(X, List[String](["time"]))
    var model = MultiOutputClassifier[DummyClassifier[], string_labels=True](DummyClassifier(), n_jobs=2)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    with assert_raises(contains="rank 2"):
        _ = model.fit(X, StringTarget(["a", "z"]))
    with assert_raises(contains="sample count"):
        _ = model.fit(X, StringTarget(["a", "z"], 2, 1))
    with assert_raises(contains="sample_weight"):
        _ = model.fit(X, y, sample_weight=X)
    _ = model.fit(table, y, sample_weight=weights)
    assert_equal(model.feature_names_in_.value()[0], "time")
    assert_equal(model.classes_[0], List[String](["a", "z"]))
    assert_equal(model.classes_[1], List[String](["bleu", "vert", "écru"]))
    var prediction = model.predict(table)
    assert_equal(prediction.rows(), 6)
    assert_equal(prediction.columns(), 2)
    var probabilities = model.predict_proba(table)
    assert_equal(probabilities[0].shape, Shape(6, 2))
    assert_equal(probabilities[1].shape, Shape(6, 3))
    for row in range(prediction.rows()):
        for column in range(prediction.columns()):
            print("LABEL", prediction.get(row, column))
    for classes in model.classes_:
        for value in classes:
            print("CLASS", value)
    for matrix in probabilities:
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                print("PROBA", matrix.item(row, column))
    print("SCORE", model.score(table, y))
    with assert_raises(contains="target shape"):
        _ = model.score(X, StringTarget(["a", "z", "a", "a", "z", "z"], 6, 1))
    with assert_raises(contains="does not accept sample_weight"):
        _ = model.score(X, y, weights.copy())
    var fresh = clone(model)
    assert_equal(fresh.get_params().n_jobs.value(), 2)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(X)
    _ = model.fit(X, StringTarget(["new", "new", "new", "new", "new", "new"], 6, 1))
    assert_equal(len(model.classes_), 1)
    assert_equal(model.predict(X).get(0), "new")
    assert_equal(Bool(model.feature_names_in_), False)

    comptime Bayes = GaussianNB[StringDomain]
    var online = MultiOutputClassifier[Bayes, string_labels=True](Bayes(), n_jobs=2)
    var first_X = nm.array[DType.float64](List[Float64]([0.0, 2.0, 8.0, 10.0]), [4, 1])
    var first_y = StringTarget(["low", "α", "low", "α", "high", "β", "high", "β"], 4, 2)
    var classes = List[List[String]]([List[String](["low", "high"]), List[String](["β", "α"])])
    var first_weights = nm.ones[DType.float64](Shape(4))
    with assert_raises(contains="first partial_fit requires classes"):
        _ = online.partial_fit(first_X, first_y)
    update(online, first_X, first_y, classes^, first_weights)
    var next_X = nm.array[DType.float64](List[Float64]([1.0, 9.0]), [2, 1])
    var next_y = StringTarget(["low", "α", "high", "β"], 2, 2)
    _ = online.partial_fit(next_X, next_y)
    assert_equal(online.classes_[0], List[String](["high", "low"]))
    assert_equal(online.classes_[1], List[String](["α", "β"]))
    assert_equal(online.score(next_X, next_y), 1.0)
    assert_equal(online.predict_proba(next_X)[1].shape, Shape(2, 2))
    var online_prediction = online.predict(X)
    for row in range(online_prediction.rows()):
        for column in range(online_prediction.columns()):
            print("ONLINE", online_prediction.get(row, column))

    comptime BinarySVC = SVC[String]
    var svm = MultiOutputClassifier[BinarySVC, string_labels=True](BinarySVC(kernel="linear"))
    _ = svm.fit(first_X, first_y)
    var svm_prediction = svm.predict(X)
    for row in range(svm_prediction.rows()):
        for column in range(svm_prediction.columns()):
            print("SVC", svm_prediction.get(row, column))
