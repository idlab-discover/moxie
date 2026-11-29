"""Class labels through direct and nested classifier pipelines."""
from std.testing import assert_equal, assert_raises
from numojo import NDArray, Shape

from moxie.base import ClassifierClasses, NumericClassifierClasses, clone
from moxie.dummy import DummyRegressor
from moxie.frozen import FrozenEstimator
from moxie.linear_model import LogisticRegression
from moxie.neural_network import MLPClassifier
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import LinearSVC, NuSVC, SVC
from parity_io import ResultLine


def ordered_classes[E: NumericClassifierClasses](
    estimator: E,
) raises -> E.Target:
    comptime assert E.ClassLabelDType == DType.int64
    return estimator.get_classes()


def check_logistic(X: NDArray[DType.float64]) raises:
    var y = NDArray[DType.int64](Shape(6))
    for i in range(6):
        y.unsafe_set(i, Int64(7 if i < 3 else -2))

    var pipe = make_pipeline(
        StandardScaler(), make_pipeline(StandardScaler(), LogisticRegression()),
    )
    with assert_raises(contains="NotFittedError"):
        _ = pipe.classes_()
    _ = pipe.fit(X, y)
    var classes = pipe.classes_()
    assert_equal(classes.unsafe_get(0), -2)
    assert_equal(classes.unsafe_get(1), 7)
    classes.unsafe_set(0, 0)

    var result = ResultLine("logistic")
    result.add("classes", pipe.estimator.classes_())
    result.add("nested_classes", ordered_classes(pipe))
    result.add("probabilities", pipe.predict_proba(X))

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = ordered_classes(fresh)
    _ = fresh.fit(X, y + 10)
    result.add("clone_classes", fresh.classes_())
    result.add("original_classes", pipe.classes_())
    _ = pipe.fit(X, y + 20)
    result.add("refit_classes", pipe.classes_())
    result.emit()


def classes_of[E: ClassifierClasses](estimator: E) raises -> E.Target:
    return estimator.get_classes()


def check_svc(X: NDArray[DType.float64]) raises:
    comptime ScaledSVC = Pipeline[StandardScaler[], SVC[String]]
    comptime assert conforms_to(ScaledSVC, ClassifierClasses)
    comptime assert not conforms_to(ScaledSVC, NumericClassifierClasses)
    var y: List[String] = ["zebra", "zebra", "zebra", "ant", "ant", "ant"]
    var pipe = make_pipeline(
        StandardScaler(), make_pipeline(StandardScaler(), SVC[String](kernel="linear")),
    )
    with assert_raises(contains="NotFittedError"):
        _ = pipe.classes_()
    _ = pipe.fit(X, y)
    var classes = pipe.classes_()
    assert_equal(classes[0], "ant")
    classes[0] = "changed"
    print("svc_direct", " ".join(pipe.estimator.classes_()))
    print("svc_nested", " ".join(classes_of(pipe)))
    print("svc_predict", " ".join(pipe.predict(X)))

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = classes_of(fresh)
    var frozen = FrozenEstimator(pipe.copy())
    var new_labels: List[String] = ["bee", "bee", "bee", "yak", "yak", "yak"]
    _ = pipe.fit(X, new_labels)
    print("svc_refit", " ".join(pipe.classes_()))
    print("svc_frozen", " ".join(classes_of(frozen)))


def check_svm_classes[E: ClassifierClasses & Deinitable](
    var final: E, name: String, X: NDArray[DType.float64],
) raises where (
    E.Input == NDArray[DType.float64]
    and E.Target == List[String]
    and E.Prediction == List[String]
):
    var y: List[String] = ["zebra", "zebra", "zebra", "ant", "ant", "ant"]
    var new_labels: List[String] = ["bee", "bee", "bee", "yak", "yak", "yak"]
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[List[String]](classes_of(final))
    var pipe = make_pipeline(StandardScaler(), make_pipeline(StandardScaler(), final^))
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[List[String]](pipe.classes_())

    _ = pipe.fit(X, rebind[E.Target](y))
    var classes = rebind_var[List[String]](classes_of(pipe))
    assert_equal(len(classes), 2)
    assert_equal(classes[0], "ant")
    classes[0] = "changed"
    print(name + "_direct", " ".join(rebind_var[List[String]](pipe.estimator.classes_())))
    print(name + "_nested", " ".join(rebind_var[List[String]](pipe.classes_())))
    print(name + "_predict", " ".join(rebind_var[List[String]](pipe.predict(X))))

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[List[String]](classes_of(fresh))
    _ = fresh.fit(X, rebind[E.Target](new_labels))
    assert_equal(rebind_var[List[String]](classes_of(pipe))[0], "ant")
    print(name + "_clone", " ".join(rebind_var[List[String]](classes_of(fresh))))
    _ = pipe.fit(X, rebind[E.Target](new_labels))
    print(name + "_refit", " ".join(rebind_var[List[String]](classes_of(pipe))))


def check_mlp() raises:
    comptime Labels = NDArray[DType.int32]
    var X = NDArray[DType.float32](Shape(6, 1))
    var y = Labels(Shape(6))
    var indicators = Labels(Shape(6, 3))
    for row in range(6):
        X.unsafe_set(row, Float32(row))
        y.unsafe_set(row, Int32(7 if row < 3 else -2))
        indicators.unsafe_set(3 * row, Int32(row < 3))
        indicators.unsafe_set(3 * row + 1, Int32(row >= 3))
        indicators.unsafe_set(3 * row + 2, 0)
    var model = MLPClassifier[DType.float32, DType.int32](
        hidden_layer_sizes=[3], random_state=0, max_iter=4,
    )
    with assert_raises(contains="NotFittedError"):
        _ = classes_of(model)
    var pipe = make_pipeline(
        StandardScaler[DType.float32](),
        make_pipeline(StandardScaler[DType.float32](), model^),
    )
    with assert_raises(contains="NotFittedError"):
        _ = pipe.classes_()
    _ = pipe.fit(X, y)
    var classes: Labels = classes_of(pipe)
    assert_equal(classes.shape, Shape(2))
    classes.unsafe_set(0, 99)
    assert_equal(pipe.classes_().unsafe_get(0), -2)
    assert_equal(pipe.predict_proba(X).shape, Shape(6, 2))

    var result = ResultLine("mlp")
    result.add("direct", pipe.estimator.classes_())
    result.add("nested", pipe.classes_())
    result.add("estimator", pipe.estimator.estimator.classes_())

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = classes_of(fresh)
    _ = fresh.fit(X, y + 20)
    result.add("clone", fresh.classes_())
    result.add("original", pipe.classes_())
    _ = pipe.fit(X, indicators)
    assert_equal(pipe.predict_proba(X).shape, Shape(6, 3))
    result.add("multilabel", classes_of(pipe))
    result.emit()


def main() raises:
    comptime assert not conforms_to(
        Pipeline[StandardScaler[], DummyRegressor[]], ClassifierClasses
    )
    var X = NDArray[DType.float64](Shape(6, 1))
    for i in range(X.size):
        X.unsafe_set(i, Float64(i))
    check_logistic(X)
    check_svc(X)
    check_svm_classes(LinearSVC[String](random_state=0), "linear_svc", X)
    check_svm_classes(NuSVC[String](kernel="linear", random_state=0), "nu_svc", X)
    check_mlp()
