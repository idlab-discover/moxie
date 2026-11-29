"""UTF-8 classifier chains with production GaussianNB links."""
import numojo as nm
from numojo import NDArray, Shape
from std.testing import assert_equal, assert_raises
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.multioutput import ClassifierChain, StringTarget
from moxie.naive_bayes import GaussianNB, NumericDomain


def print_labels(name: String, labels: StringTarget) raises:
    for row in range(labels.rows()):
        for column in range(labels.columns()):
            print(name, labels.get(row, column))


def print_response(name: String, response: NDArray[DType.float64]) raises:
    for row in range(response.shape[0]):
        for column in range(response.shape[1]):
            print(name, response.item(row, column))


def main() raises:
    comptime Component = GaussianNB[NumericDomain[DType.int64]]
    comptime Chain = ClassifierChain[Component, string_labels=True]
    var X = nm.array[DType.float64](List[Float64]([-3., -2., -1., 0., 1., 2., 3., 4.]), [8, 1])
    var y = StringTarget([
        "écru", "β", "écru", "α", "noir", "α", "écru", "β",
        "noir", "α", "noir", "β", "écru", "β", "noir", "α",
    ], 8, 2)
    var weights = nm.array[DType.float64](List[Float64]([1., 2., 3., 1., 1., 2., 1., 4.]), [8])
    var table = ColumnTable(X, List[String](["time"]))
    var model = Chain(Component(), order=List[Int]([1, 0]))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    with assert_raises(contains="rank 2"):
        _ = model.fit(X, StringTarget(["noir", "écru"]))
    with assert_raises(contains="sample count"):
        _ = model.fit(X, StringTarget(["noir", "écru"], 2, 1))
    _ = model.fit(table, y, sample_weight=weights)
    assert_equal(model.feature_names_in_.value()[0], "time")
    assert_equal(model.order_, List[Int]([1, 0]))
    assert_equal(model.classes_[0], List[String](["α", "β"]))
    assert_equal(model.classes_[1], List[String](["noir", "écru"]))
    var predicted = model.predict(table)
    assert_equal(predicted.rank(), 2)
    assert_equal(predicted.rows(), 8)
    assert_equal(predicted.columns(), 2)
    print_labels("FIT_LABEL", predicted)
    print_response("FIT_PROBA", model.predict_proba(table))
    print("FIT_SCORE", model.score(table, y, weights.copy()))

    predicted.set(0, "unseen", 1)
    assert_equal(model.score(table, predicted), 0.875)
    assert_equal(model.score(table, predicted, weights.copy()), 14.0 / 15.0)
    with assert_raises(contains="one value per sample"):
        _ = model.score(table, y, X.copy())
    var zero_weights = nm.zeros[DType.float64](Shape(8))
    with assert_raises(contains="sum to zero"):
        _ = model.score(table, y, zero_weights^)
    var renamed = ColumnTable(X, List[String](["renamed"]))
    with assert_raises(contains="feature names"):
        _ = model.predict(renamed)
    with assert_raises(contains="rank 2"):
        _ = model.fit(X, StringTarget(["invalid"]))
    assert_equal(model.score(table, predicted), 0.875)

    var cv = Chain(
        Component(), order=List[Int]([1, 0]), cv=2,
        chain_method=List[String](["decision_function", "predict_proba"]),
    )
    _ = cv.fit(X, y)
    assert_equal(cv.chain_method_, "predict_proba")
    print_labels("CV_LABEL", cv.predict(X))
    print_response("CV_PROBA", cv.predict_proba(X))
    print_response("CV_LOG_PROBA", cv.predict_log_proba(X))
    var fresh = clone(cv)
    assert_equal(fresh.get_params().cv[Int], 2)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(X)

    var replacement = StringTarget(["low", "high", "low", "high", "low", "high", "low", "high"], 8, 1)
    var params = model.get_params()
    params.order = None
    _ = model.set_params(params)
    _ = model.fit(X, replacement)
    assert_equal(len(model.classes_), 1)
    assert_equal(model.classes_[0], List[String](["high", "low"]))
    assert_equal(model.predict(X).columns(), 1)
    assert_equal(Bool(model.feature_names_in_), False)
