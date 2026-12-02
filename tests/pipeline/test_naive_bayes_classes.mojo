"""Ordered and independently owned classes from discrete Naive Bayes pipelines."""
from std.testing import assert_equal, assert_raises
from numojo import NDArray, Shape

from moxie.utils.multiclass import StringTarget
from moxie.base import ClassifierClasses, ProbabilityPredictor, clone
from moxie.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB, StringDomain
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler
from parity_io import ResultLine


def emit_classes(name: String, stage: String, classes: StringTarget) raises:
    assert_equal(classes.rank(), 1)
    var labels = List[String]()
    for i in range(classes.rows()):
        labels.append(classes.get(i))
    print(name, stage, " ".join(labels))


def check_classifier[E: ClassifierClasses & ProbabilityPredictor & Deinitable](
    var estimator: E, name: String, X: NDArray[DType.float64],
) raises where (
    E.Input == NDArray[DType.float64]
    and E.Target == StringTarget
    and E.Probabilities == NDArray[DType.float64]
):
    var y = StringTarget(["zebra", "ant", "yak", "zebra", "ant", "yak"])
    var replacement = StringTarget(["cat", "bee", "cat", "cat", "bee", "cat"])
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[StringTarget](estimator.get_classes())

    var pipe = make_pipeline(
        MinMaxScaler(), make_pipeline(MinMaxScaler((0.0, 4.0)), estimator^),
    )
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[StringTarget](pipe.classes_())
    _ = pipe.fit(X, rebind[E.Target](y))

    var classes = rebind_var[StringTarget](pipe.estimator.estimator.get_classes())
    assert_equal(classes.rows(), 3)
    assert_equal(classes.get(0), "ant")
    classes.set(0, "changed")
    var nested_classes = rebind_var[StringTarget](pipe.classes_())
    assert_equal(nested_classes.get(0), "ant")
    nested_classes.set(0, "changed")

    emit_classes(name, "estimator", rebind_var[StringTarget](pipe.estimator.estimator.get_classes()))
    emit_classes(name, "direct", rebind_var[StringTarget](pipe.estimator.classes_()))
    emit_classes(name, "nested", rebind_var[StringTarget](pipe.classes_()))
    var result = ResultLine(name)
    result.add("probabilities", rebind_var[NDArray[DType.float64]](pipe.predict_proba(X)))
    result.emit()

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[StringTarget](fresh.classes_())
    _ = fresh.fit(X, rebind[E.Target](replacement))
    emit_classes(name, "clone", rebind_var[StringTarget](fresh.classes_()))
    emit_classes(name, "original", rebind_var[StringTarget](pipe.classes_()))
    _ = pipe.fit(X, rebind[E.Target](replacement))
    emit_classes(name, "refit", rebind_var[StringTarget](pipe.classes_()))


def main() raises:
    var X = NDArray[DType.float64](Shape(6, 2))
    var values: List[Float64] = [4, 1, 0, 4, 1, 0, 3, 1, 1, 4, 2, 0]
    for i in range(X.size):
        X.unsafe_set(i, values[i])
    check_classifier(BernoulliNB[StringDomain](), "bernoulli", X)
    check_classifier(CategoricalNB[StringDomain](), "categorical", X)
    check_classifier(ComplementNB[StringDomain](), "complement", X)
    check_classifier(MultinomialNB[StringDomain](), "multinomial", X)
