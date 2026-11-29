"""Ordered, owned labels from LDA and QDA pipelines with string targets."""
from std.testing import assert_equal, assert_raises
from numojo import NDArray, Shape

from moxie.base import (
    ClassifierClasses, NumericClassifierClasses, ProbabilityPredictor, clone,
)
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from parity_io import ResultLine


comptime Dense = NDArray[DType.float64]
comptime Labels = List[String]
comptime LDA = LinearDiscriminantAnalysis[DType.float64, String]
comptime QDA = QuadraticDiscriminantAnalysis[DType.float64, String]


def check_labels(name: String, stage: String, classes: Labels, expected: String) raises:
    var actual = " ".join(classes)
    assert_equal(actual, expected)
    print(name, stage, actual)


def check_classifier[E: ClassifierClasses & ProbabilityPredictor & Deinitable](
    var estimator: E, name: String, X: Dense, y: Labels, replacement: Labels,
) raises where (
    E.Input == Dense and E.Target == Labels
    and E.Prediction == Labels and E.Probabilities == Dense
):
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[Labels](estimator.get_classes())

    var pipe = make_pipeline(
        StandardScaler(), make_pipeline(StandardScaler(), estimator^),
    )
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[Labels](pipe.classes_())
    _ = pipe.fit(X, rebind[E.Target](y))

    var estimator_classes = rebind_var[Labels](pipe.estimator.estimator.get_classes())
    assert_equal(len(estimator_classes), 3)
    assert_equal(estimator_classes[0], "ant")
    estimator_classes[0] = "changed"
    var nested_classes = rebind_var[Labels](pipe.get_classes())
    assert_equal(nested_classes[0], "ant")
    nested_classes[0] = "changed"

    check_labels(name, "estimator", rebind_var[Labels](pipe.estimator.estimator.get_classes()), "ant yak zebra")
    check_labels(name, "direct", rebind_var[Labels](pipe.estimator.classes_()), "ant yak zebra")
    check_labels(name, "nested", rebind_var[Labels](pipe.classes_()), "ant yak zebra")
    print(name, "predictions", " ".join(rebind_var[Labels](pipe.predict(X))))
    var result = ResultLine(name)
    result.add("probabilities", rebind_var[Dense](pipe.predict_proba(X)))
    result.emit()

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[Labels](fresh.classes_())
    _ = fresh.fit(X, rebind[E.Target](replacement))
    check_labels(name, "clone", rebind_var[Labels](fresh.classes_()), "bee dog")
    check_labels(name, "original", rebind_var[Labels](pipe.classes_()), "ant yak zebra")
    _ = pipe.fit(X, rebind[E.Target](replacement))
    check_labels(name, "refit", rebind_var[Labels](pipe.classes_()), "bee dog")


def main() raises:
    comptime assert conforms_to(LinearDiscriminantAnalysis[], NumericClassifierClasses)
    comptime assert conforms_to(QuadraticDiscriminantAnalysis[], NumericClassifierClasses)
    comptime assert not conforms_to(LDA, NumericClassifierClasses)
    comptime assert not conforms_to(QDA, NumericClassifierClasses)

    var X = Dense(Shape(12, 2))
    var values: List[Float64] = [
        -3, 0, -2, 1, -4, 1, -3, 3,
        0, 0, 2, 1, 1, 2, 0, 3,
        4, 0, 5, 1, 3, 1, 4, 3,
    ]
    for i in range(X.size):
        X.unsafe_set(i, values[i])
    var y: Labels = [
        "zebra", "zebra", "zebra", "zebra",
        "ant", "ant", "ant", "ant",
        "yak", "yak", "yak", "yak",
    ]
    var replacement: Labels = [
        "dog", "dog", "dog", "dog",
        "bee", "bee", "bee", "bee",
        "dog", "dog", "dog", "dog",
    ]
    check_classifier(LDA(), "lda", X, y, replacement)
    check_classifier(QDA(), "qda", X, y, replacement)
