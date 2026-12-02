"""Native contracts and deterministic sklearn input for fixed thresholds."""

from moxie.utils.multiclass import StringTarget
from moxie.base import (
    ClassifierClasses, ClassifierMixin, DecisionFunction, NumericClassifierClasses,
    ProbabilityPredictor, WeightedSupervisedEstimator, clone,
)
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.linear_model import LogisticRegression
from moxie.metadata_routing import FitWeightRouter
from moxie.model_selection import FixedThresholdClassifier
from moxie.naive_bayes import GaussianNB, StringDomain
from moxie.svm import LinearSVC
from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def fixture[dtype: DType](values: List[Scalar[dtype]], matrix: Bool = False) raises -> NDArray[dtype]:
    var size = len(values)
    var result = NDArray[dtype](Shape(size, 1) if matrix else Shape(size))
    for i in range(size):
        result.unsafe_set(i, values[i])
    return result^


def as_list(x: NDArray[DType.int64]) raises -> List[Int]:
    assert_equal(x.ndim, 1)
    var result = List[Int](capacity=x.size)
    for i in range(x.size):
        result.append(Int(x.item(i)))
    return result^


def logistic_cases[dtype: DType]() raises:
    var X = fixture[dtype]([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0], matrix=True)
    var y = fixture[DType.int64]([-3, -3, -3, -3, 7, 7, 7, 7])
    var flipped = fixture[DType.int64]([7, 7, 7, 7, -3, -3, -3, -3])
    var test = fixture[dtype]([-3.0, -1.0, 0.0, 1.0, 3.0], matrix=True)
    var truth = fixture[DType.int64]([-3, -3, -3, 7, 7])
    var weights = fixture[dtype]([1.0, 1.0, 5.0, 2.0, 1.0])

    var base = LogisticRegression[dtype](fit_intercept=False)
    _ = base.fit(X, y)
    var frozen = FrozenEstimator(base^)
    var model = FixedThresholdClassifier(frozen.copy())
    comptime assert conforms_to(type_of(model), ClassifierMixin)
    comptime assert conforms_to(type_of(model), NumericClassifierClasses)
    assert_true(model.__sklearn_is_fitted__())
    assert_false(Bool(model.estimator_))
    assert_equal(model.get_n_features_in(), 1)
    assert_equal(as_list(model.classes_()), [-3, 7])
    var predicted = as_list(model.predict(test))
    assert_equal(predicted[2], 7)
    print("default", String(dtype), predicted)
    var backing = NDArray[dtype](Shape(10))
    var strided = backing.view_with_layout(Shape(5), NDArrayStrides(-2), 9)
    for row in range(5):
        strided[Item(row)] = weights[Item(row)]
    print("strided-score", String(dtype), model.score(test, truth, strided^))
    print("weighted-score", String(dtype), model.score(test, truth, weights^))

    _ = model.set_params(threshold=0.9)
    print("probability", String(dtype), as_list(model.predict(test)))
    _ = model.set_params(pos_label=Int64(-3), response_method=String("predict_proba"))
    print("first-probability", String(dtype), as_list(model.predict(test)))
    _ = model.set_params(threshold=1.2, response_method=String("decision_function"))
    print("first-decision", String(dtype), as_list(model.predict(test)))

    var params = model.get_params()
    params.threshold = None
    _ = model.set_params(params)
    var expected = as_list(model.predict(test))
    assert_equal(expected[2], -3)
    print("first-decision-auto", String(dtype), expected)
    _ = model.fit(X, flipped)
    assert_true(Bool(model.estimator_))
    var refitted = as_list(model.predict(test))
    var cloned = as_list(clone(model).predict(test))
    assert_equal(refitted, expected)
    assert_equal(cloned, expected)
    print("frozen-refit", String(dtype), refitted)
    print("frozen-clone", String(dtype), cloned)

    var probabilities = model.predict_proba(test)
    var log_probabilities = model.predict_log_proba(test)
    var decision = model.decision_function(test)
    var expected_probabilities = frozen.predict_proba(test)
    var expected_log = frozen.predict_log_proba(test)
    var expected_decision = frozen.decision_function(test)
    for i in range(probabilities.size):
        assert_equal(probabilities.unsafe_get(i), expected_probabilities.unsafe_get(i))
        assert_equal(log_probabilities.unsafe_get(i), expected_log.unsafe_get(i))
    for i in range(decision.size):
        assert_equal(decision.unsafe_get(i), expected_decision.unsafe_get(i))

    _ = model.set_params(pos_label=Int64(9))
    with assert_raises():
        _ = model.predict(test)
    _ = model.set_params(response_method=String("unknown"))
    with assert_raises():
        _ = model.fit(X, y)


def lifecycle() raises:
    var X = fixture[DType.float64]([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], matrix=True)
    var y = fixture[DType.int64]([-3, -3, -3, 7, 7, 7])
    var flipped = fixture[DType.int64]([7, 7, 7, -3, -3, -3])
    var multiclass = fixture[DType.int64]([-3, -3, 0, 0, 7, 7])
    var weights = fixture[DType.float64]([2.0, 1.0, 3.0, 2.0, 1.0, 4.0])
    var model = FixedThresholdClassifier(LogisticRegression(fit_intercept=False), threshold=0.78)
    with assert_raises():
        _ = model.predict(X)
    with assert_raises():
        _ = model.classes_()
    _ = model.fit(X, y, sample_weight=weights)
    assert_false(model.estimator.__sklearn_is_fitted__())
    assert_false(clone(model).__sklearn_is_fitted__())
    var expected = as_list(model.predict(X))
    print("weighted-fit", "float64", expected)
    with assert_raises():
        _ = model.fit(X, multiclass)
    assert_equal(as_list(model.predict(X)), expected)
    with assert_raises():
        _ = model.fit(X, fixture[DType.int64]([7]))
    _ = model.fit(X, flipped, sample_weight=weights)
    print("repeat-fit", "float64", as_list(model.predict(X)))

    var lda = LinearDiscriminantAnalysis()
    var listed: List[Int] = [-3, -3, -3, 7, 7, 7]
    _ = lda.fit(X, listed)
    var frozen_lda = FixedThresholdClassifier(FrozenEstimator(lda^), threshold=0.9)
    assert_equal(frozen_lda.classes_(), [-3, 7])
    assert_equal(frozen_lda.get_n_features_in(), 1)
    print("lda-threshold", "float64", frozen_lda.predict(X))
    print("lda-score", "float64", frozen_lda.score(X, listed))

    var multiclass_base = LogisticRegression()
    _ = multiclass_base.fit(X, multiclass)
    var invalid = FixedThresholdClassifier(multiclass_base^)
    assert_equal(as_list(invalid.classes_()), [-3, 0, 7])
    with assert_raises():
        _ = invalid.predict(X)
    assert_equal(invalid.predict_proba(X).shape[1], 3)


def string_label_cases() raises:
    var X = fixture[DType.float64]([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], matrix=True)
    var test = fixture[DType.float64]([-3.0, -1.0, 0.0, 1.0, 3.0], matrix=True)
    var y: List[String] = ["zebra", "zebra", "zebra", "ant", "ant", "ant"]
    var flipped: List[String] = ["ant", "ant", "ant", "zebra", "zebra", "zebra"]
    var truth: List[String] = ["zebra", "zebra", "ant", "ant", "ant"]
    var weights = fixture[DType.float64]([1.0, 1.0, 5.0, 2.0, 1.0])
    var model = FixedThresholdClassifier(LinearDiscriminantAnalysis[L=String]())
    comptime assert conforms_to(type_of(model), ClassifierClasses)
    comptime assert not conforms_to(type_of(model), NumericClassifierClasses)
    with assert_raises():
        _ = model.predict(test)
    _ = model.fit(X, y)
    assert_equal(model.get_n_features_in(), 1)
    print("string-classes", "float64", " ".join(model.classes_()))
    print("string-auto", "float64", " ".join(model.predict(test)))
    print("string-score", "float64", model.score(test, truth, weights^))

    _ = model.set_params(pos_label=String("ant"), threshold=0.8)
    print("string-first-probability", "float64", " ".join(model.predict(test)))
    _ = model.set_params(response_method=String("decision_function"), threshold=1.0)
    print("string-first-decision", "float64", " ".join(model.predict(test)))
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    _ = cloned.fit(X, y)
    assert_equal(cloned.predict(test), model.predict(test))
    var params = model.get_params()
    assert_equal(params.pos_label.value(), "ant")
    _ = model.set_params(pos_label=String("missing"))
    with assert_raises(contains="pos_label is not a fitted class"):
        _ = model.predict(test)
    _ = model.set_params(params)
    _ = model.fit(X, flipped)
    print("string-refit", "float64", " ".join(model.predict(test)))

    var frozen = FrozenEstimator(model.estimator_.value().copy())
    var fixed = FixedThresholdClassifier(frozen^, pos_label=String("ant"), threshold=0.8)
    assert_true(fixed.__sklearn_is_fitted__())
    _ = fixed.fit(X, y)
    print("string-frozen", "float64", " ".join(clone(fixed).predict(test)))
    var multiclass: List[String] = ["ant", "ant", "zebra", "zebra", "bee", "bee"]
    with assert_raises(contains="only binary classification"):
        _ = fixed.fit(X, multiclass)


def gaussian_string_target_cases[dtype: DType]() raises:
    var X = fixture[dtype]([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], matrix=True)
    var test = fixture[dtype]([-3.0, -1.0, -0.025, 1.0, 3.0], matrix=True)
    var y = StringTarget(["zebra", "zebra", "zebra", "ant", "ant", "ant"])
    var flipped = StringTarget(["ant", "ant", "ant", "zebra", "zebra", "zebra"])
    var truth = StringTarget(["zebra", "zebra", "zebra", "ant", "ant"])
    var fit_weights: List[Float64] = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    var score_weights: List[Float64] = [1.0, 1.0, 5.0, 2.0, 1.0]
    var model = FixedThresholdClassifier(GaussianNB[StringDomain, dtype]())
    comptime assert conforms_to(type_of(model), WeightedSupervisedEstimator)
    comptime assert conforms_to(type_of(model), FitWeightRouter)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises():
        _ = model.predict(test)

    var unweighted = model.fit(X, y).predict(test)
    assert_equal(unweighted.rank(), 1)
    print("gaussian-auto", String(dtype), " ".join(unweighted.values()))
    var weighted = model.fit(X, y, sample_weight=fit_weights).predict(test)
    assert_true(weighted.values() != unweighted.values())
    assert_false(model.estimator.__sklearn_is_fitted__())
    assert_false(clone(model).__sklearn_is_fitted__())
    var classes = model.classes_()
    assert_equal(classes.rank(), 1)
    print("gaussian-classes", String(dtype), " ".join(classes.values()))
    classes.set(0, "changed")
    assert_equal(model.classes_().get(0), "ant")
    print("gaussian-weighted-fit", String(dtype), " ".join(weighted.values()))
    print("gaussian-weighted-score", String(dtype), model.score(test, truth, score_weights^))

    var standard_metadata = {"sample_weight": fit_weights.copy()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, flipped, metadata=standard_metadata)
    _ = model.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, flipped, metadata=standard_metadata)
    assert_equal(model.predict(test).values(), weighted.values())

    _ = model.estimator.set_fit_request(sample_weight=True)
    assert_equal(model.fit(X, y, metadata=standard_metadata).predict(test).values(), weighted.values())
    _ = model.estimator.set_fit_request(sample_weight="training_weight")
    var aliased_metadata = {"training_weight": fit_weights.copy()}
    var routed = model.fit(X, y, metadata=aliased_metadata).predict(test)
    assert_equal(routed.values(), weighted.values())
    assert_equal(aliased_metadata["training_weight"], fit_weights)
    print("gaussian-routed-fit", String(dtype), " ".join(routed.values()))

    var cloned = clone(model)
    assert_equal(cloned.get_fit_weight_requests()[0].requested_name().value(), "training_weight")
    var nested = FixedThresholdClassifier(cloned^)
    assert_equal(nested.fit(X, y, metadata=aliased_metadata).predict(test).values(), routed.values())
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, flipped, metadata=standard_metadata)
    with assert_raises():
        _ = model.fit(X, flipped, metadata={"training_weight": List[Float64]([1.0])})
    assert_equal(model.predict(test).values(), routed.values())
    assert_equal(model.fit(X, y, metadata=Dict[String, List[Float64]]()).predict(test).values(), unweighted.values())
    _ = model.fit(X, y, metadata=aliased_metadata)

    with assert_raises():
        _ = model.score(test, truth, List[Float64]([1.0]))

    _ = model.set_params(pos_label=String("ant"), threshold=0.8)
    print("gaussian-first-probability", String(dtype), " ".join(model.predict(test).values()))
    var previous = model.predict(test).values()
    with assert_raises(contains="only binary classification"):
        _ = model.fit(X, StringTarget(["a", "b", "c", "a", "b", "c"]))
    assert_equal(model.predict(test).values(), previous)
    with assert_raises():
        _ = model.fit(X, StringTarget(["short"]))
    _ = model.fit(X, flipped)
    print("gaussian-repeat-fit", String(dtype), " ".join(model.predict(test).values()))

    var frozen = FixedThresholdClassifier(
        FrozenEstimator(model.estimator_.value().copy()),
        pos_label=String("ant"), threshold=0.8,
    )
    _ = frozen.fit(X, y)
    var snapshot = clone(frozen).predict(test)
    assert_equal(snapshot.values(), model.predict(test).values())
    print("gaussian-frozen", String(dtype), " ".join(snapshot.values()))


def linear_svc_cases() raises:
    var X = fixture[DType.float64]([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], matrix=True)
    var test = fixture[DType.float64]([-3.0, -1.0, 0.0, 1.0, 3.0], matrix=True)
    var y: List[Float64] = [-3, -3, -3, 7, 7, 7]
    var flipped: List[Float64] = [7, 7, 7, -3, -3, -3]
    var truth: List[Float64] = [-3, -3, -3, 7, 7]
    var weights = fixture[DType.float64]([1.0, 1.0, 5.0, 2.0, 1.0])
    var model = FixedThresholdClassifier(LinearSVC(fit_intercept=False))
    comptime assert conforms_to(type_of(model), DecisionFunction)
    comptime assert not conforms_to(type_of(model), ProbabilityPredictor)
    comptime assert conforms_to(type_of(model), NumericClassifierClasses)
    comptime assert type_of(model).ClassLabelDType == DType.float64
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(test)

    var predicted: List[Float64] = model.fit(X, y).predict(test)
    assert_equal(predicted[2], 7.0)
    assert_false(model.estimator.__sklearn_is_fitted__())
    assert_false(clone(model).__sklearn_is_fitted__())
    var classes = model.classes_()
    assert_equal(classes, [-3.0, 7.0])
    classes[0] = 10.0
    assert_equal(model.classes_()[0], -3.0)
    var decision = model.decision_function(test)
    assert_equal(decision.ndim, 1)
    assert_equal(decision.size, 5)
    assert_equal(decision[Item(2)], 0.0)
    print("linear-svc-classes", "float64", model.classes_())
    print("linear-svc-auto", "float64", predicted)
    print("linear-svc-weighted-score", "float64", model.score(test, truth, weights^))

    _ = model.set_params(pos_label=Float64(-3), response_method=String("decision_function"))
    assert_equal(model.predict(test)[2], -3.0)
    print("linear-svc-first-auto", "float64", model.predict(test))
    _ = model.set_params(threshold=0.9)
    print("linear-svc-first-cutoff", "float64", model.predict(test))
    _ = model.set_params(response_method=String("predict_proba"))
    with assert_raises(contains="does not provide the requested response_method"):
        _ = model.predict(test)
    _ = model.set_params(response_method=String("auto"))
    var previous = model.predict(test)
    var multiclass: List[Float64] = [-3, -3, 0, 0, 7, 7]
    with assert_raises(contains="only binary classification"):
        _ = model.fit(X, multiclass)
    var continuous: List[Float64] = [-3.5, -3.5, -3.5, 7, 7, 7]
    with assert_raises(contains="only binary classification"):
        _ = model.fit(X, continuous)
    assert_equal(model.predict(test), previous)
    print("linear-svc-refit", "float64", model.fit(X, flipped).predict(test))
    var frozen = FixedThresholdClassifier(
        FrozenEstimator(model.estimator_.value().copy()), threshold=0.9, pos_label=Float64(-3),
    )
    _ = frozen.fit(X, y)
    print("linear-svc-frozen", "float64", clone(frozen).predict(test))

    comptime SingleSVC = LinearSVC[Float32]
    var single = FixedThresholdClassifier(
        SingleSVC(), pos_label=rebind[Scalar[SingleSVC.ClassLabelDType]](Float32(-3)),
    )
    var single_y: List[Float32] = [-3, -3, -3, 7, 7, 7]
    var single_predicted: List[Float32] = single.fit(X, single_y).predict(X)
    assert_equal(single_predicted, single_y)
    assert_equal(single.score(X, single_y), 1.0)

    comptime IntegerSVC = LinearSVC[Int64]
    var integer = FixedThresholdClassifier(
        IntegerSVC(), pos_label=rebind[Scalar[IntegerSVC.ClassLabelDType]](Int64(-3)),
    )
    var integer_y: List[Int64] = [-3, -3, -3, 7, 7, 7]
    var integer_predicted: List[Int64] = integer.fit(X, integer_y).predict(X)
    assert_equal(integer_predicted, integer_y)
    assert_equal(integer.score(X, integer_y), 1.0)


def main() raises:
    logistic_cases[DType.float32]()
    logistic_cases[DType.float64]()
    lifecycle()
    string_label_cases()
    gaussian_string_target_cases[DType.float32]()
    gaussian_string_target_cases[DType.float64]()
    linear_svc_cases()
