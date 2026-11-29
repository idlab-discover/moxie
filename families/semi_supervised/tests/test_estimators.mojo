from std.math import isnan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from numojo import Item, zeros, Shape, NDArray, NDArrayStrides
from moxie.base import (
    ClassifierMixin, DecisionFunction, LogProbabilityPredictor, Predictor,
    ProbabilityPredictor, SupervisedEstimator, SupervisedScorer,
)
from moxie.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier, GraphClassifierAdapter
from moxie.semi_supervised import NumericClassifierAdapter, SVCAdapter
from moxie.linear_model import LogisticRegression
from moxie.semi_supervised._numeric_adapter import _label_list
from moxie.svm import SVC
from moxie.semi_supervised._label_propagation import GraphClassifier
from moxie.semi_supervised._affinity import RBFAffinity
from moxie.semi_supervised._probability import RowNormalizer
from moxie.semi_supervised._contracts import ZeroMassPolicy, DenseAffinity

@fieldwise_init
struct Asymmetric(DenseAffinity, Copyable, Movable):
    comptime Input = NDArray[DType.float64]
    def affinity(self, train: Self.Input, query: Self.Input) raises -> NDArray[DType.float64]:
        var result = zeros[DType.float64](Shape(train.shape[0], query.shape[0]))
        for i in range(train.shape[0]):
            for j in range(query.shape[0]):
                result.unsafe_set(i * query.shape[0] + j, Float64(1 + i + 2*j))
        return result^

def graph[dtype: DType, spreading: Bool]() raises:
    var X = zeros[dtype](Shape(4, 2))
    X.unsafe_set(2, 1)
    X.unsafe_set(4, 0.9)
    X.unsafe_set(6, 0.1)
    var model = GraphClassifier[spreading, dtype](gamma=2)
    with assert_raises():
        _ = model.predict(X)
    model.fit(X, List[Int]([7, 3, -1, -1]))
    assert_equal(model.classes_, List[Int]([3, 7]))
    assert_equal(model.transduction_, List[Int]([7, 3, 3, 7]))
    assert_equal(model.predict(X), List[Int]([7, 3, 3, 7]))
    assert_equal(model.score(X, [7, 3, 3, 7]), 1.0)
    for invalid_weight in List[Float64]([Float64("nan"), Float64("inf"), -Float64("inf")]):
        with assert_raises():
            _ = model.score(X, [7, 3, 3, 7], List[Float64]([1.0, 1.0, 1.0, invalid_weight]))
    with assert_raises():
        _ = model.score(X, [7, 3, 3, 7], List[Float64]([1.0]))
    with assert_raises():
        _ = model.score(X, [7, 3, 3, 7], List[Float64]([1.0, -1.0, 0.0, 0.0]))
    assert_equal(model.score(X, [7, 3, 3, 3], List[Float64]([1.0, 2.0, 3.0, -1.0])), 1.2)
    assert_true(model.n_iter_ > 0)
    var cloned = model.__sklearn_clone__()
    assert_false(cloned.__sklearn_is_fitted__())
    X.unsafe_set(0, 99)
    assert_equal(Float64(model.X_.unsafe_get(0)), 0.0)
    X.unsafe_set(0, 0)
    var params = model.get_params()
    params.gamma = 0
    model.set_params(params)
    model.set_params(gamma=0.0)
    model.fit(X, List[Int]([7, 3, -1, -1]))
    assert_equal(model.n_features_in_, 2)
    with assert_raises():
        model.fit(X, List[Int]([-1, -1, -1, -1]))
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises():
        model.fit(X, List[Int]([1]))
    var invalid = GraphClassifier[spreading, dtype](kernel="knn")
    with assert_raises():
        invalid.fit(X, List[Int]([7, 3, -1, -1]))
    var view = X.view_with_layout(Shape(4, 1), NDArrayStrides(2, 1), 0)
    model.fit(view, List[Int]([7, 3, -1, -1]))
    assert_equal(model.n_features_in_, 1)
    _ = model.predict_proba(view)

def direct_svc_contract() raises:
    var X = zeros[DType.float64](Shape(6, 1))
    var features: List[Float64] = [-3.0, -2.8, -2.9, 3.0, 2.8, 2.9]
    for i in range(len(features)):
        X.unsafe_set(i, features[i])

    var base = SVCAdapter(SVC[String](probability=True, random_state=42))
    var model = SelfTrainingClassifier[type_of(base)](base^, threshold=0.0)
    comptime assert conforms_to(type_of(model), ClassifierMixin & LogProbabilityPredictor & DecisionFunction)
    var labels: List[Optional[String]] = [
        String("z"), String("z"), None, String("-1"), String("-1"), None,
    ]
    _ = model.fit(X, labels)
    assert_equal(model.classes_, List[String](["-1", "z"]))
    assert_equal(model.predict(X), List[String](["z", "z", "z", "-1", "-1", "-1"]))
    var truth = model.predict(X)
    var tagged_truth = List[Optional[String]]()
    for label in truth:
        tagged_truth.append(label)
    assert_equal(model.score(X, truth), 1.0)
    assert_equal(model.score(X, tagged_truth), 1.0)
    with assert_raises(contains="requires a label for every row"):
        _ = model.score(X, labels)
    assert_equal(model.labeled_iter_, List[Int]([0, 0, 1, 0, 0, 1]))

    var disabled = SVCAdapter(SVC[String](probability=False))
    var without_probabilities = SelfTrainingClassifier[type_of(disabled)](disabled^)
    with assert_raises(contains="fitted estimator does not expose predict_proba"):
        _ = without_probabilities.fit(X, labels)
    assert_false(without_probabilities.__sklearn_is_fitted__())
    _ = without_probabilities.set_params(max_iter=Optional[Optional[Int]](Optional(0))).fit(X, labels)
    assert_equal(without_probabilities.predict(X), model.predict(X))
    with assert_raises(contains="fitted estimator does not expose predict_proba"):
        _ = without_probabilities.predict_proba(X)

    var pairwise = SVCAdapter(SVC[String](kernel="precomputed", probability=True))
    var precomputed = SelfTrainingClassifier[type_of(pairwise)](pairwise^)
    with assert_raises(contains="requires a feature kernel"):
        _ = precomputed.fit(zeros[DType.float64](Shape(6, 6)), labels)


def strided_classifier_responses() raises:
    var labels = zeros[DType.int64](Shape(4))
    labels.unsafe_set(3, 9007199254740993)
    labels.unsafe_set(1, -7)
    var label_view = labels.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    assert_equal(_label_list(label_view), List[Int]([9007199254740993, -7]))

    var buffer = zeros[DType.float32](Shape(2, 4))
    buffer.unsafe_set(1, 0.25)
    buffer.unsafe_set(3, 0.75)
    buffer.unsafe_set(5, 0.875)
    buffer.unsafe_set(7, 0.125)
    var view = buffer.view_with_layout(Shape(2, 2), NDArrayStrides(4, 2), 1)
    var response = NumericClassifierAdapter[LogisticRegression[DType.float32]]._response(view^)
    assert_equal(response[Item(0, 0)], 0.25)
    assert_equal(response[Item(0, 1)], 0.75)
    assert_equal(response[Item(1, 0)], 0.875)
    assert_equal(response[Item(1, 1)], 0.125)


def fit_warning_lifecycle() raises:
    var X = zeros[DType.float64](Shape(4, 1))
    X.unsafe_set(1, 1)
    var partial_labels: List[Int] = [0, 1, -1, -1]
    var full_labels: List[Int] = [0, 1, 0, 0]
    var graph = LabelSpreading(max_iter=1)
    assert_equal(len(graph.fit_warnings), 0)
    _ = graph.fit(X, partial_labels)
    assert_equal(len(graph.fit_warnings), 1)
    assert_false(graph.converged_)
    assert_equal(len(graph.__sklearn_clone__().fit_warnings), 0)
    var graph_copy = graph.copy()
    graph_copy.fit_warnings[0].message = "changed"
    with assert_raises():
        _ = graph.fit(X, List[Int]([0]))
    assert_equal(graph.fit_warnings[0].message, "max_iter=1 was reached without convergence.")
    _ = graph.set_params(max_iter=100).fit(X, partial_labels)
    assert_true(graph.converged_)
    assert_equal(len(graph.fit_warnings), 0)

    var base = GraphClassifierAdapter[True](LabelSpreading(max_iter=1))
    var model = SelfTrainingClassifier(base^, criterion="k_best")
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit(X, full_labels)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].message, "y contains no unlabeled samples")
    assert_equal(len(model.estimator_.value().estimator.fit_warnings), 1)
    assert_equal(len(model.__sklearn_clone__().fit_warnings), 0)
    var model_copy = model.copy()
    model_copy.fit_warnings[0].message = "changed"
    X.unsafe_set(0, Float64("nan"))
    with assert_raises():
        _ = model.fit(X, partial_labels)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].message, "y contains no unlabeled samples")
    X.unsafe_set(0, 0)
    _ = model.set_params(k_best=2).fit(X, partial_labels)
    assert_equal(len(model.fit_warnings), 0)


def main() raises:
    fit_warning_lifecycle()
    strided_classifier_responses()
    direct_svc_contract()
    graph[DType.float64, False]()
    graph[DType.float64, True]()
    graph[DType.float32, False]()
    graph[DType.float32, True]()
    var X = zeros[DType.float64](Shape(4, 1))
    X.unsafe_set(1, 1)
    X.unsafe_set(2, 0.9)
    X.unsafe_set(3, 0.1)
    var custom = LabelSpreading[DType.float64, Asymmetric]("callable", affinity=Asymmetric())
    custom.fit(X, List[Int]([0, 1, -1, -1]))
    _ = custom.predict_proba(X)
    var custom_copy = custom.__sklearn_clone__()
    custom_copy.set_params(custom.get_params())
    custom_copy.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(custom_copy.transduction_, custom.transduction_)
    var strings = LabelPropagation[DType.float64, RBFAffinity[DType.float64], String](gamma=2)
    var labels: List[Optional[String]] = [String("z"), String("a"), None, None]
    strings.fit(X, labels)
    assert_equal(strings.classes_, List[String](["a", "z"]))
    assert_equal(strings.predict(X), List[String](["z", "a", "a", "z"]))
    var string_base = GraphClassifierAdapter[False, DType.float64, String](strings.__sklearn_clone__())
    var string_model = SelfTrainingClassifier[type_of(string_base)](string_base.copy(), threshold=0.5)
    string_model.fit(X, labels)
    assert_equal(string_model.predict(X), List[String](["z", "a", "a", "z"]))
    var base = GraphClassifierAdapter(LabelPropagation(gamma=2))
    var model = SelfTrainingClassifier[type_of(base)](base.copy(), threshold=0.5)
    comptime assert conforms_to(type_of(model), ClassifierMixin & ProbabilityPredictor)
    comptime assert not conforms_to(type_of(model), LogProbabilityPredictor)
    comptime assert not conforms_to(type_of(model), DecisionFunction)
    with assert_raises():
        _ = model.predict_proba(X)
    model.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(model.n_iter_, 1)
    assert_equal(model.termination_condition_, "all_labeled")
    assert_equal(model.labeled_iter_, List[Int]([0, 0, 1, 1]))
    assert_equal(model.predict(X), List[Int]([0, 1, 1, 0]))
    assert_equal(model.score(X, [0, 1, 1, 0]), 1.0)
    with assert_raises(contains="sample weights sum to zero"):
        _ = model.score(X, [0, 1, 1, 0], zeros[DType.float64](Shape(4)))
    assert_false(base.estimator.__sklearn_is_fitted__())
    var cloned = model.__sklearn_clone__()
    assert_false(cloned.__sklearn_is_fitted__())
    model.set_params(max_iter=Optional[Optional[Int]](Optional(0)))
    model.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(model.n_iter_, 0)
    assert_equal(model.termination_condition_, "max_iter")
    assert_equal(model.labeled_iter_, List[Int]([0, 0, -1, -1]))
    model.max_iter = None
    model.criterion = "k_best"
    model.k_best = 1
    model.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(model.n_iter_, 2)
    model.max_iter = 10
    model.criterion = "threshold"
    model.threshold = 0.9999
    model.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(model.termination_condition_, "no_change")
    model.max_iter = 1
    model.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(model.termination_condition_, "max_iter")
    model.fit(X, List[Int]([0, 1, 1, 0]))
    assert_equal(model.n_iter_, 0)
    assert_equal(model.termination_condition_, "all_labeled")
    var tied_base = GraphClassifierAdapter(LabelPropagation(gamma=0))
    var tied = SelfTrainingClassifier[type_of(tied_base)](tied_base.copy(), criterion="k_best", k_best=1, max_iter=1)
    tied.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(tied.labeled_iter_, List[Int]([0, 0, 1, -1]))
    assert_equal(tied.transduction_[2].value(), 0)
    var missing = SelfTrainingClassifier()
    comptime assert conforms_to(type_of(missing), SupervisedEstimator)
    comptime assert not conforms_to(type_of(missing), Predictor)
    comptime assert not conforms_to(type_of(missing), SupervisedScorer)
    with assert_raises():
        missing.fit(X, List[Int]([0, 1, -1, -1]))
    var weights = List[Float64]([1.0, 2.0, 3.0, 4.0])
    var weighted = LabelPropagation(gamma=2)
    weighted.fit(X, List[Int]([0, 1, -1, -1]))
    assert_equal(weighted.score(X, [0, 1, 1, 1], weights.copy()), 0.6)
    var empty = zeros[DType.float64](Shape(0, 1))
    with assert_raises():
        _ = weighted.predict(empty)
    var wrong_features = zeros[DType.float64](Shape(1, 2))
    with assert_raises():
        _ = weighted.predict(wrong_features)
    X.unsafe_set(0, Float64("nan"))
    with assert_raises():
        weighted.fit(X, List[Int]([0, 1, -1, -1]))
    X.unsafe_set(0, 0)
    var zero = zeros[DType.float64](Shape(1, 2))
    var normalized = RowNormalizer().normalize(zero, ZeroMassPolicy.PRESERVE)
    assert_equal(normalized.unsafe_get(0), 0.0)
    var ieee = RowNormalizer().normalize(zero, ZeroMassPolicy.IEEE_DIVIDE)
    assert_true(isnan(ieee.unsafe_get(0)))
    zero.unsafe_set(0, 1)
    zero.unsafe_set(1, -1)
    normalized = RowNormalizer().normalize(zero, ZeroMassPolicy.PRESERVE)
    assert_equal(normalized.unsafe_get(0), 1.0)
    assert_equal(normalized.unsafe_get(1), -1.0)
    with assert_raises():
        _ = RowNormalizer().normalize(zero, 9)
    print("PASS dense graph and self-training contracts")
