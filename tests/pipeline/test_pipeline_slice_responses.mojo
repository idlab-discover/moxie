"""Inference capabilities of borrowed immediate and flat Pipeline slices."""
from moxie.linear_model import LogisticRegression
from moxie.neighbors import LocalOutlierFactor
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import Probability, SVC
from numojo import NDArray, Shape
from parity_io import ResultLine
from std.testing import assert_equal, assert_raises
from unsupervised_fixtures import query_data, training_data


def assert_same_values(
    actual: NDArray[DType.float64], expected: NDArray[DType.float64],
) raises:
    assert_equal(actual.shape, expected.shape)
    for i in range(actual.size):
        assert_equal(actual.item(i), expected.item(i))


def check_probability_availability() raises:
    var pipe = make_pipeline(StandardScaler(), StandardScaler(), SVC(probability=False))
    var immediate = pipe.slice[]()
    var immediate_tail = pipe.slice[-1]()
    var full = pipe.flat_slice[]()
    var tail = pipe.flat_slice[1]()
    var leaf = pipe.flat_slice[-1]()
    var configurations: List[Bool] = [False, True, False]
    var flags = NDArray[DType.int64](Shape(len(configurations), 9))
    for configuration in range(len(configurations)):
        var enabled = configurations[configuration]
        pipe.estimator.estimator.probability = Probability(enabled)
        var available: List[Bool] = [
            immediate.has_predict_proba(), immediate_tail.has_predict_proba(),
            full.has_predict_proba(), tail.has_predict_proba(), leaf.has_predict_proba(),
            pipe.slice[stop=-1]().has_predict_proba(), pipe.flat_slice[stop=-1]().has_predict_proba(),
            pipe.slice[stop=0]().has_predict_proba(), pipe.flat_slice[stop=0]().has_predict_proba(),
        ]
        for i in range(len(available)):
            assert_equal(available[i], enabled and i < 5)
            flags.unsafe_set(configuration * len(available) + i, Int64(1 if available[i] else 0))
    var line = ResultLine("probability_availability")
    line.add("flags", flags)
    line.emit()


def main() raises:
    check_probability_availability()
    var X = training_data[DType.float64]()
    var query = query_data[DType.float64]()
    var y = NDArray[DType.int64](Shape(9))
    for i in range(9):
        y.unsafe_set(i, Int64(-2 if i < 4 else 7))

    var classifier = make_pipeline(
        StandardScaler(), StandardScaler(with_mean=False), LogisticRegression(tol=1e-10),
    )
    var full = classifier.flat_slice[]()
    var immediate = classifier.slice[]()
    var class_tail = classifier.flat_slice[1]()
    var last = classifier.flat_slice[-1]()
    assert_equal(immediate.has_predict_proba(), True)
    assert_equal(last.has_predict_proba(), True)
    with assert_raises(contains="NotFittedError"):
        _ = full.predict_log_proba(query)
    with assert_raises(contains="NotFittedError"):
        _ = full.decision_function(query)
    with assert_raises(contains="NotFittedError"):
        _ = immediate.classes_()
    with assert_raises(contains="NotFittedError"):
        _ = last.get_classes()
    _ = classifier.fit(X, y)

    var first = classifier.step[0]().transform(query)
    var prepared = classifier.flat_steps().step[1]().transform(first)
    var log_probabilities = full.predict_log_proba(query)
    var decisions = full.decision_function(query)
    comptime assert type_of(log_probabilities) == NDArray[DType.float64]
    comptime assert type_of(decisions) == NDArray[DType.float64]
    assert_equal(log_probabilities.ndim, 2)
    assert_equal(decisions.ndim, 1)
    assert_same_values(log_probabilities, classifier.predict_log_proba(query))
    assert_same_values(decisions, classifier.decision_function(query))
    var line = ResultLine("classifier")
    line.add("full_log", log_probabilities)
    line.add("full_decision", decisions)
    line.add("immediate_log", classifier.slice[]().predict_log_proba(query))
    line.add("immediate_decision", classifier.slice[-1]().decision_function(first))
    line.add("flat_tail_log", classifier.flat_slice[1]().predict_log_proba(first))
    line.add("leaf_decision", last.decision_function(prepared))
    line.emit()

    var classes = full.classes_()
    comptime assert type_of(classes) == NDArray[DType.int64]
    assert_equal(classes.shape, Shape(2))
    line = ResultLine("classes")
    line.add("flat_full", classes)
    classes.unsafe_set(0, Int64(42))
    assert_equal(full.get_classes().item(0), Int64(-2))
    line.add("immediate_full", immediate.classes_())
    line.add("immediate_tail", classifier.slice[-1]().classes_())
    line.add("flat_tail", class_tail.get_classes())
    line.add("flat_leaf", last.classes_())

    for i in range(9):
        y.unsafe_set(i, Int64(13 if i < 4 else 3))
    _ = classifier.fit(X, y)
    line.add("refitted_immediate", immediate.get_classes())
    line.add("refitted_tail", class_tail.classes_())
    line.add("refitted_leaf", last.get_classes())
    line.emit()

    var outlier = make_pipeline(
        StandardScaler(), StandardScaler(with_mean=False),
        LocalOutlierFactor(n_neighbors=2, novelty=True),
    )
    var tail = outlier.flat_slice[1]()
    with assert_raises(contains="NotFittedError"):
        _ = tail.score_samples(query)
    _ = outlier.fit(X)
    first = outlier.step[0]().transform(query)
    prepared = outlier.flat_steps().step[1]().transform(first)
    var samples = outlier.flat_slice[]().score_samples(query)
    comptime assert type_of(samples) == NDArray[DType.float64]
    assert_equal(samples.ndim, 1)
    assert_same_values(samples, outlier.score_samples(query))
    line = ResultLine("outlier")
    line.add("full", samples)
    line.add("tail", tail.score_samples(first))
    line.add("leaf", outlier.flat_slice[-1]().score_samples(prepared))
    line.add("immediate", outlier.slice[]().score_samples(query))

    _ = outlier.fit(X + 2.0)
    first = outlier.step[0]().transform(query)
    line.add("refitted_tail", tail.score_samples(first))
    line.emit()
