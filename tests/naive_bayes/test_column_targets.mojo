"""Single-column targets through native Naive Bayes fit, updates and score."""
import numojo as nm
from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie._naive_bayes_dense import dense_from_lists
from moxie.base import ClassifierClasses, WeightedIncrementalClassifier, clone
from moxie.naive_bayes import (
    BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB,
    NaiveBayesClassifier, NumericDomain, StringDomain,
)
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler

comptime Array = NDArray[DType.float64]
comptime BooleanTarget = NDArray[DType.bool]
comptime BooleanDomain = NumericDomain[DType.bool]


def target_vector[T: Copyable & Deinitable](target: T) raises -> List[String]:
    comptime if T == BooleanTarget:
        ref values = rebind[BooleanTarget](target)
        assert_equal(values.ndim, 1)
        var labels = List[String](capacity=values.size)
        for i in range(values.size):
            labels.append("true" if Bool(values[Item(i)]) else "false")
        return labels^
    else:
        comptime assert T == StringTarget
        ref values = rebind[StringTarget](target)
        assert_equal(values.rank(), 1)
        return values.values()


def emit[
    E: ClassifierClasses & Deinitable,
](
    model: E, name: String, stage: String, X: Array, y: E.Target, probabilities: Array,
) raises where (
    E.Input == Array and E.Prediction == E.Target and E.SampleWeight == List[Float64]
    and conforms_to(E.Target, Copyable & Deinitable)
    and conforms_to(E.SampleWeight, Deinitable)
):
    var classes = target_vector(model.get_classes())
    var labels = target_vector(rebind_var[E.Target](model.predict(rebind[E.Input](X))))
    assert_equal(len(classes), 2)
    assert_equal(len(labels), X.shape[0])
    assert_equal(probabilities.shape.tolist(), [len(labels), len(classes)])
    var weights: List[Float64] = [2.0, 1.0, 3.0, 4.0]
    var score = model.score(rebind[E.Input](X), y, sample_weight=rebind_var[E.SampleWeight](weights^))
    print(name, stage, "classes", classes[0], classes[1], score)
    for i in range(len(labels)):
        print(name, stage, "row", labels[i], probabilities[Item(i, 0)], probabilities[Item(i, 1)])


def check[
    E: NaiveBayesClassifier & ClassifierClasses & WeightedIncrementalClassifier & Deinitable,
](
    var model: E, name: String, X: Array, y: E.Target, chunk: E.Target, classes: E.Target, bad: E.Target,
) raises where (
    E.Input == Array and E.Prediction == E.Target and E.Classes == E.Target
    and E.Probabilities == Array and E.SampleWeight == List[Float64]
    and E.PartialFitWeight == List[Float64] and conforms_to(E.Target, Copyable & Deinitable)
    and conforms_to(E.Classes, Deinitable) and conforms_to(E.SampleWeight, Deinitable)
    and conforms_to(E.Probabilities, Deinitable)
):
    _ = model.fit(rebind[E.Input](X), y)
    var fitted_probabilities = rebind_var[Array](model.predict_proba(rebind[E.Input](X)))
    with assert_raises(contains="single-column"):
        _ = model.fit(rebind[E.Input](X), bad)
    with assert_raises(contains="single-column"):
        _ = model.score(rebind[E.Input](X), bad)
    assert_equal(rebind_var[Array](model.predict_proba(rebind[E.Input](X))).tolist(), fitted_probabilities.tolist())
    emit(model, name, "fit", X, y, fitted_probabilities)

    var updated = clone(model)
    assert_false(updated.__sklearn_is_fitted__())
    var first = dense_from_lists([[0.0, 3.0], [4.0, 0.0]])
    var second = dense_from_lists([[1.0, 2.0], [3.0, 1.0]])
    var weights: List[Float64] = [1.0, 2.0]
    with assert_raises(contains="single-column"):
        _ = updated.partial_fit(rebind[E.Input](first), chunk, classes=rebind_var[E.Classes](bad.copy()))
    assert_false(updated.__sklearn_is_fitted__())
    _ = updated.partial_fit(rebind[E.Input](first), chunk, classes=rebind_var[E.Classes](classes.copy()))
    _ = updated.partial_fit(
        rebind[E.Input](second), chunk, classes=rebind_var[E.Classes](classes.copy()),
        sample_weight=rebind[E.PartialFitWeight](weights),
    )
    emit(updated, name, "incremental", X, y, rebind_var[Array](updated.predict_proba(rebind[E.Input](X))))


def main() raises:
    var X = dense_from_lists([[0.0, 3.0], [4.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    var storage = nm.zeros[DType.bool](Shape(4, 2))
    storage[Item(1, 1)] = True
    storage[Item(3, 1)] = True
    var y = storage.view_with_layout(Shape(4, 1), NDArrayStrides(-2, 1), 7)
    var chunk = storage.view_with_layout(Shape(2, 1), NDArrayStrides(-2, 1), 7)
    check(GaussianNB[BooleanDomain](), "GaussianNB-bool", X, y, chunk, chunk, storage)
    check(MultinomialNB[BooleanDomain](), "MultinomialNB-bool", X, y, chunk, chunk, storage)
    check(ComplementNB[BooleanDomain](), "ComplementNB-bool", X, y, chunk, chunk, storage)
    check(BernoulliNB[BooleanDomain](), "BernoulliNB-bool", X, y, chunk, chunk, storage)
    check(CategoricalNB[BooleanDomain](), "CategoricalNB-bool", X, y, chunk, chunk, storage)

    var strings = StringTarget(["éclair", "apple", "éclair", "apple"], 4, 1)
    var pair = StringTarget(["éclair", "apple"], 2, 1)
    var wide = StringTarget(["éclair", "apple", "éclair", "apple", "éclair", "apple", "éclair", "apple"], 4, 2)
    check(GaussianNB[StringDomain](), "GaussianNB-string", X, strings, pair, pair, wide)
    check(MultinomialNB[StringDomain](), "MultinomialNB-string", X, strings, pair, pair, wide)
    check(ComplementNB[StringDomain](), "ComplementNB-string", X, strings, pair, pair, wide)
    check(BernoulliNB[StringDomain](), "BernoulliNB-string", X, strings, pair, pair, wide)
    check(CategoricalNB[StringDomain](), "CategoricalNB-string", X, strings, pair, pair, wide)

    var numeric_pipe = make_pipeline(MinMaxScaler(), GaussianNB[BooleanDomain]())
    _ = numeric_pipe.fit(X, y)
    emit(numeric_pipe, "GaussianNB-bool", "pipeline", X, y, numeric_pipe.predict_proba(X))
    var string_pipe = make_pipeline(MinMaxScaler(), MultinomialNB[StringDomain]())
    _ = string_pipe.fit(X, strings)
    emit(string_pipe, "MultinomialNB-string", "pipeline", X, strings, string_pipe.predict_proba(X))
