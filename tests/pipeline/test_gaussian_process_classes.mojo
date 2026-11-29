"""Ordered and owned GaussianProcessClassifier class labels in nested pipelines."""
from numojo import NDArray, Shape
from std.testing import assert_equal, assert_raises

from moxie.base import NumericClassifierClasses, clone
from moxie.gaussian_process import GaussianProcessClassifier
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from parity_io import ResultLine


def main() raises:
    var X = NDArray[DType.float64](Shape(9, 1))
    var y = NDArray[DType.int64](Shape(9))
    var replacement = NDArray[DType.int64](Shape(9))
    var labels: List[Int64] = [9, -7, 2]
    for i in range(X.size):
        X.unsafe_set(i, Float64(i - 4))
        y.unsafe_set(i, labels[i // 3])
        replacement.unsafe_set(i, Int64(4 if i < 4 else -2))

    var model = GaussianProcessClassifier(optimizer=None)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_classes()
    var pipe = make_pipeline(
        StandardScaler(), make_pipeline(StandardScaler(), model^),
    )
    comptime assert conforms_to(type_of(pipe), NumericClassifierClasses)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.classes_()
    _ = pipe.fit(X, y)

    var classes: NDArray[DType.int64] = pipe.get_classes()
    assert_equal(classes.ndim, 1)
    assert_equal(classes.size, 3)
    assert_equal(classes.unsafe_get(0), -7)
    classes.unsafe_set(0, 100)
    assert_equal(pipe.classes_().unsafe_get(0), -7)

    var result = ResultLine("gpc")
    result.add("estimator_classes", pipe.estimator.estimator.classes_())
    result.add("inner_classes", pipe.estimator.classes_())
    result.add("classes", pipe.classes_())
    result.add("predictions", pipe.predict(X))
    result.add("probabilities", pipe.predict_proba(X))

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.classes_()
    result.add("clone_classes", fresh.fit(X, replacement).classes_())
    result.add("original_classes", pipe.classes_())
    result.add("refit_classes", pipe.fit(X, replacement).classes_())
    result.emit()
