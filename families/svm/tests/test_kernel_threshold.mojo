"""Fixed thresholds for dense SVC and NuSVC with native numeric labels."""

from moxie.base import (
    NumericClassifierClasses, ProbabilityAvailability, WeightedSupervisedEstimator, clone,
)
from moxie._feature_metadata import InputFeatureCount
from moxie.calibration import adapt_classifier
from moxie.frozen import FrozenEstimator
from moxie.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV
from moxie.svm import LinearSVC, NuSVC, Probability, ProbabilisticSVC, SVC
from numojo import Item, NDArray, Shape, array
from std.testing import assert_equal, assert_false, assert_raises, assert_true

comptime Dense = NDArray[DType.float64]
comptime BooleanLabels = List[Scalar[DType.bool]]
comptime BooleanSVC = SVC[Scalar[DType.bool]]


def column(values: List[Float64]) raises -> Dense:
    var result = Dense(Shape(len(values), 1))
    for i in range(len(values)):
        result[Item(i, 0)] = values[i]
    return result^


def check_probability[E: ProbabilisticSVC & Deinitable](
    estimator: E, phase: String, expected: Bool,
) raises:
    var available = estimator.has_predict_proba()
    assert_equal(available, expected)
    assert_equal(clone(estimator).has_predict_proba(), expected)
    print(phase, 1 if available else 0)


def check_int32_fixed[
    E: NumericClassifierClasses & WeightedSupervisedEstimator & Deinitable,
](
    var child: E, name: String, X: E.Input, query: E.Input, y: E.Target,
    truth: E.Target, weights: E.SampleWeight,
) raises where conforms_to(E.SampleWeight, Copyable & Deinitable) and conforms_to(E.Target, Deinitable):
    comptime assert E.ClassLabelDType == DType.int32
    comptime assert E.Target == List[Int32]
    var model = FixedThresholdClassifier(
        child^, threshold=0.6,
        pos_label=rebind[Scalar[E.ClassLabelDType]](Int32(-2_000_000_000)),
        response_method="decision_function",
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(query)
    _ = model.fit(X, y)
    assert_false(clone(model).__sklearn_is_fitted__())
    var classes = rebind_var[List[Int32]](model.classes_())
    var predictions = rebind_var[List[Int32]](model.predict(query))
    assert_equal(classes, [-2_000_000_000, -1_999_999_999])
    print(name + "-classes", classes)
    print(name + "-labels", predictions)
    print(name + "-score", model.score(query, truth, weights.copy()))


def check_int32_thresholds(X: Dense, query: Dense, weights: Dense) raises:
    var low = Int32(-2_000_000_000)
    var high = Int32(-1_999_999_999)
    var labels: List[Int32] = [low, low, low, low, high, high, high, high]
    var truth: List[Int32] = [low, low, low, high, high]
    check_int32_fixed(
        SVC[Int32](kernel="linear", tol=1e-9), "svc-int32", X, query, labels, truth, weights,
    )
    check_int32_fixed(
        NuSVC[Int32](kernel="linear", tol=1e-9), "nu-svc-int32", X, query, labels, truth, weights,
    )
    check_int32_fixed(
        LinearSVC[Int32](dual=False, random_state=0, tol=1e-9),
        "linear-svc-int32", X, query, labels, truth, weights,
    )
    var grid = Dense(Shape(3))
    grid[Item(0)] = -0.5
    grid[Item(1)] = 0.0
    grid[Item(2)] = 0.5
    var tuned = TunedThresholdClassifierCV(
        LinearSVC[Int32](dual=False, random_state=0, tol=1e-9),
        response_method="decision_function", cv=2, thresholds=grid^, store_cv_results=True,
    )
    _ = tuned.fit(X, labels)
    var classes: List[Int32] = tuned.get_classes()
    var predictions: List[Int32] = tuned.predict(query)
    print("linear-svc-int32-tuned-classes", classes)
    print("linear-svc-int32-tuned-labels", predictions)
    print("linear-svc-int32-tuned-score", tuned.score(query, truth, weights.copy()))
    print("linear-svc-int32-tuned-threshold", tuned.best_threshold_())
    print("linear-svc-int32-tuned-best-score", tuned.best_score_())

    var binary_labels: List[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
    var params = tuned.get_params()
    for name in ["neg_brier_score", "d2_brier_score", "neg_log_loss", "d2_log_loss_score", "top_k_accuracy"]:
        params.scoring = name.copy()
        _ = tuned.set_params(params).fit(X, binary_labels)
        var prefix = "linear-svc-int32-" + name
        var curve = tuned.cv_results_()
        var scores = List[Float64](capacity=curve.scores.size)
        for i in range(curve.scores.size):
            scores.append(curve.scores[Item(i)])
        print(prefix + "-scores", scores)
        print(prefix + "-threshold", tuned.best_threshold_())
        print(prefix + "-labels", tuned.predict(query))


def check_boolean_thresholds(X: Dense, query: Dense, weights: Dense) raises:
    var y: BooleanLabels = [False, False, False, False, True, True, True, True]
    var truth: BooleanLabels = [False, False, False, True, True]
    var negative: Scalar[DType.bool] = False
    var fixed = FixedThresholdClassifier(
        BooleanSVC(kernel="linear", tol=1e-9),
        threshold=0.6, pos_label=rebind[Scalar[BooleanSVC.ClassLabelDType]](negative),
    )
    var fixed_predictions: BooleanLabels = fixed.fit(X, y).predict(query)
    var classes: BooleanLabels = fixed.classes_()
    assert_equal(classes, [False, True])
    print("svc-bool-classes", classes)
    print("svc-bool-labels", fixed_predictions)
    print("svc-bool-score", fixed.score(query, truth, weights.copy()))

    var array_labels = array[DType.bool](
        [False, False, False, False, True, True, True, True], [8],
    )
    var child = BooleanSVC(kernel="linear", tol=1e-9)
    _ = child.fit(X, array_labels)
    var frozen = FixedThresholdClassifier(
        FrozenEstimator(child^), threshold=0.6,
        pos_label=rebind[Scalar[BooleanSVC.ClassLabelDType]](negative),
    )
    assert_equal(frozen.classes_(), classes)
    assert_equal(frozen.predict(query), fixed_predictions)

    var nu_fixed = FixedThresholdClassifier(
        NuSVC[Scalar[DType.bool]](kernel="linear", probability=True, random_state=23, tol=1e-9),
        threshold=0.8,
    )
    var nu_predictions: BooleanLabels = nu_fixed.fit(X, y).predict(query)
    assert_equal(nu_fixed.classes_(), classes)
    print("nu-svc-bool-labels", nu_predictions)

    var grid = array[DType.float64]([-1.1, -0.5, 0.0, 0.5, 1.1], [5])
    var tuner = TunedThresholdClassifierCV(
        LinearSVC[Scalar[DType.bool]](dual=False, random_state=0, tol=1e-9),
        cv=2, thresholds=grid^, store_cv_results=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = tuner.predict(query)
    var params = tuner.get_params()
    for name in [
        "balanced_accuracy", "f1", "roc_auc", "average_precision", "neg_brier_score",
        "d2_log_loss_score", "top_k_accuracy", "neg_mean_squared_error", "adjusted_rand_score",
    ]:
        params.scoring = name.copy()
        var score_weights = Optional[Dense]()
        if name != "adjusted_rand_score":
            score_weights = array[DType.float64]([1, 3, 2, 5, 1, 4, 1, 2], [8])
        _ = tuner.set_params(params).fit(X, y, fit_weights=None, score_weights=score_weights^)
        var prediction: BooleanLabels = tuner.predict(query)
        assert_equal(tuner.get_classes(), classes)
        var prefix = "linear-svc-bool-" + name
        print(prefix + "-threshold", tuner.best_threshold_())
        print(prefix + "-score", tuner.best_score_())
        print(prefix + "-labels", prediction)
        print(prefix + "-curve", tuner.cv_results_().scores.tolist())
        print(prefix + "-grid", tuner.cv_results_().thresholds.tolist())

    var cutoff = tuner.best_threshold_()
    for name in ["neg_max_error", "neg_median_absolute_error"]:
        params.scoring = name.copy()
        _ = tuner.set_params(params)
        with assert_raises(contains="Boolean subtraction"):
            _ = tuner.fit(X, y)
        assert_equal(tuner.best_threshold_(), cutoff)
    assert_false(clone(tuner).__sklearn_is_fitted__())


def main() raises:
    comptime assert conforms_to(SVC[], ProbabilityAvailability)
    comptime assert conforms_to(NuSVC[Int], ProbabilityAvailability)
    comptime assert conforms_to(FrozenEstimator[SVC[]], ProbabilityAvailability)
    comptime assert conforms_to(SVC[], NumericClassifierClasses)
    comptime assert conforms_to(NuSVC[Int], NumericClassifierClasses)
    comptime assert SVC[Float32].ClassLabelDType == DType.float32
    comptime assert NuSVC[Int64].ClassLabelDType == DType.int64
    comptime assert NuSVC[Scalar[DType.bool]].ClassLabelDType == DType.bool
    comptime assert not conforms_to(SVC[String], NumericClassifierClasses)
    comptime assert not conforms_to(NuSVC[String], NumericClassifierClasses)
    comptime assert conforms_to(SVC[String], InputFeatureCount)
    comptime assert conforms_to(NuSVC[String], InputFeatureCount)
    comptime assert conforms_to(LinearSVC[String], InputFeatureCount)

    var X = column([-4.0, -3.0, -2.0, -0.25, 0.25, 2.0, 3.0, 4.0])
    var query = column([-3.0, -1.0, 0.0, 1.0, 3.0])
    var weights = Dense(Shape(5))
    var weight_values: List[Float64] = [1.0, 3.0, 2.0, 5.0, 1.0]
    for i in range(len(weight_values)):
        weights[Item(i)] = weight_values[i]
    check_int32_thresholds(X, query, weights)
    check_boolean_thresholds(X, query, weights)

    var labels: List[Float64] = [-3, -3, -3, -3, 7, 7, 7, 7]
    var truth: List[Float64] = [-3, -3, -3, 7, 7]
    var fitted = SVC(kernel="linear")
    with assert_raises(contains="AttributeError"):
        _ = fitted.get_n_features_in()
    check_probability(fitted, "svc-proba-default", False)
    _ = fitted.set_params(probability=Probability(False))
    check_probability(fitted, "svc-proba-explicit-false", False)
    _ = fitted.fit(X, labels)
    _ = fitted.set_params(probability=Probability(True))
    check_probability(fitted, "svc-proba-enabled-after-fit", True)
    with assert_raises(contains="NotFittedError"):
        _ = fitted.predict_proba(query)
    _ = fitted.set_params(probability=Probability(False))
    var frozen = FrozenEstimator(fitted^)
    assert_false(frozen.has_predict_proba())
    var frozen_threshold = FixedThresholdClassifier(frozen.copy())
    print("svc-frozen-auto", frozen_threshold.predict(query))
    var adapter = adapt_classifier(frozen^)
    assert_true(adapter.__sklearn_is_fitted__())
    assert_true(adapter._builtin_reader)

    var svc = FixedThresholdClassifier(
        SVC(kernel="linear", tol=1e-9), threshold=0.6,
        pos_label=Float64(-3), response_method="decision_function",
    )
    with assert_raises(contains="NotFittedError"):
        _ = svc.predict(query)
    with assert_raises(contains="NotFittedError"):
        _ = svc.get_n_features_in()
    _ = svc.fit(X, labels)
    assert_false(svc.estimator.__sklearn_is_fitted__())
    assert_false(clone(svc).__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = clone(svc).get_n_features_in()
    var classes = svc.classes_()
    assert_equal(classes, [-3.0, 7.0])
    classes[0] = 100.0
    assert_equal(svc.classes_(), [-3.0, 7.0])
    print("svc-classes", svc.classes_())
    print("svc-labels", svc.predict(query))
    print("svc-score", svc.score(query, truth, weights.copy()))
    print("svc-features", svc.get_n_features_in())
    _ = svc.set_params(response_method="auto")
    print("svc-auto-decision", svc.predict(query))
    _ = svc.set_params(response_method="predict_proba")
    with assert_raises(contains="predict_proba"):
        _ = svc.predict(query)
    _ = svc.set_params(response_method="decision_function")
    var wider = Dense(Shape(X.shape[0], 2))
    for i in range(X.shape[0]):
        wider[Item(i, 0)] = X[Item(i, 0)]
        wider[Item(i, 1)] = 0.0
    with assert_raises(contains="ValueError"):
        _ = svc.fit(wider, List[Float64]())
    assert_equal(svc.get_n_features_in(), 1)
    _ = svc.fit(wider, labels)
    print("svc-refit-features", svc.get_n_features_in())

    var nu_labels: List[Int] = [-3, -3, -3, -3, 7, 7, 7, 7]
    var nu_truth: List[Int] = [-3, -3, -3, 7, 7]
    check_probability(NuSVC[Int](), "nu-svc-proba-default", False)
    var nu_child = NuSVC[Int](kernel="linear", nu=0.5, probability=True, random_state=23, tol=1e-9)
    check_probability(nu_child, "nu-svc-proba-enabled-before-fit", True)
    with assert_raises(contains="NotFittedError"):
        _ = nu_child.predict_proba(query)
    var nu_svc = FixedThresholdClassifier(
        nu_child^, threshold=0.8,
    )
    _ = nu_svc.fit(X, nu_labels)
    assert_equal(nu_svc.classes_(), [-3, 7])
    print("nu-svc-classes", nu_svc.classes_())
    print("nu-svc-labels", nu_svc.predict(query))
    print("nu-svc-score", nu_svc.score(query, nu_truth, weights^))
    print("nu-svc-features", nu_svc.get_n_features_in())

    var linear = FixedThresholdClassifier(LinearSVC(dual=False, random_state=0))
    _ = linear.fit(wider, labels)
    print("linear-svc-features", linear.get_n_features_in())

    var calibrated = NuSVC[Int](kernel="linear", probability=True, random_state=23)
    _ = calibrated.fit(X, nu_labels)
    check_probability(calibrated, "nu-svc-proba-enabled-after-fit", True)
    _ = calibrated.set_params(probability=Probability(False))
    check_probability(calibrated, "nu-svc-proba-disabled-after-fit", False)
    with assert_raises(contains="AttributeError"):
        _ = calibrated.predict_log_proba(query)
