"""Fixed thresholds for dense SVC and NuSVC with native numeric labels."""

from moxie.base import NumericClassifierClasses, clone
from moxie.calibration import adapt_classifier
from moxie.frozen import FrozenEstimator
from moxie.model_selection import FixedThresholdClassifier
from moxie.svm import NuSVC, SVC
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises, assert_true

comptime Dense = NDArray[DType.float64]


def column(values: List[Float64]) raises -> Dense:
    var result = Dense(Shape(len(values), 1))
    for i in range(len(values)):
        result[Item(i, 0)] = values[i]
    return result^


def main() raises:
    comptime assert conforms_to(SVC[], NumericClassifierClasses)
    comptime assert conforms_to(NuSVC[Int], NumericClassifierClasses)
    comptime assert SVC[Float32].ClassLabelDType == DType.float32
    comptime assert NuSVC[Int64].ClassLabelDType == DType.int64
    comptime assert not conforms_to(SVC[String], NumericClassifierClasses)
    comptime assert not conforms_to(NuSVC[String], NumericClassifierClasses)

    var X = column([-4.0, -3.0, -2.0, -0.25, 0.25, 2.0, 3.0, 4.0])
    var query = column([-3.0, -1.0, 0.0, 1.0, 3.0])
    var weights = Dense(Shape(5))
    var weight_values: List[Float64] = [1.0, 3.0, 2.0, 5.0, 1.0]
    for i in range(len(weight_values)):
        weights[Item(i)] = weight_values[i]

    var labels: List[Float64] = [-3, -3, -3, -3, 7, 7, 7, 7]
    var truth: List[Float64] = [-3, -3, -3, 7, 7]
    var svc = FixedThresholdClassifier(
        SVC(kernel="linear", tol=1e-9), threshold=0.6,
        pos_label=Float64(-3), response_method="decision_function",
    )
    with assert_raises(contains="NotFittedError"):
        _ = svc.predict(query)
    _ = svc.fit(X, labels)
    assert_false(svc.estimator.__sklearn_is_fitted__())
    assert_false(clone(svc).__sklearn_is_fitted__())
    var classes = svc.classes_()
    assert_equal(classes, [-3.0, 7.0])
    classes[0] = 100.0
    assert_equal(svc.classes_(), [-3.0, 7.0])
    print("svc-classes", svc.classes_())
    print("svc-labels", svc.predict(query))
    print("svc-score", svc.score(query, truth, weights.copy()))
    _ = svc.set_params(response_method="auto")
    with assert_raises(contains="predict_proba"):
        _ = svc.predict(query)

    var fitted = SVC(kernel="linear")
    _ = fitted.fit(X, labels)
    var adapter = adapt_classifier(FrozenEstimator(fitted^))
    assert_true(adapter.__sklearn_is_fitted__())
    assert_true(adapter._builtin_reader)

    var nu_labels: List[Int] = [-3, -3, -3, -3, 7, 7, 7, 7]
    var nu_truth: List[Int] = [-3, -3, -3, 7, 7]
    var nu_svc = FixedThresholdClassifier(
        NuSVC[Int](kernel="linear", nu=0.5, probability=True, random_state=23, tol=1e-9),
        threshold=0.8,
    )
    _ = nu_svc.fit(X, nu_labels)
    assert_equal(nu_svc.classes_(), [-3, 7])
    print("nu-svc-classes", nu_svc.classes_())
    print("nu-svc-labels", nu_svc.predict(query))
    print("nu-svc-score", nu_svc.score(query, nu_truth, weights^))
