"""Boolean labels through fit, incremental updates, pipelines and archives."""
import numojo as nm
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.naive_bayes._dense import dense_from_lists
from moxie.base import NumericClassifierClasses, WeightedIncrementalClassifier, clone
from moxie.naive_bayes import NaiveBayesClassifier, NumericDomain
from moxie.naive_bayes_serialization import (
    BernoulliNBSchema, CategoricalNBSchema, ComplementNBSchema,
    GaussianNBSchema, MultinomialNBSchema,
)
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler
from moxie.serialization import ModelSchema, dumps, loads

comptime Target = NDArray[DType.bool]
comptime Array = NDArray[DType.float64]
comptime Domain = NumericDomain[DType.bool]


def labels(values: List[Bool]) raises -> Target:
    var y = nm.zeros[DType.bool](Shape(len(values)))
    for i in range(len(values)):
        y[Item(i)] = Scalar[DType.bool](values[i])
    return y^


def emit(name: String, stage: String, classes: Target, prediction: Target, proba: Array) raises:
    assert_equal(classes.ndim, 1)
    assert_equal(classes.tolist(), labels([False, True]).tolist())
    assert_equal(prediction.ndim, 1)
    assert_equal(proba.ndim, 2)
    assert_equal(proba.shape[0], prediction.size)
    assert_equal(proba.shape[1], classes.size)
    for row in range(prediction.size):
        print(name, stage, Int(Bool(prediction[Item(row)])), proba[Item(row, 0)], proba[Item(row, 1)])


def check[
    E: NaiveBayesClassifier & NumericClassifierClasses & WeightedIncrementalClassifier
        & Copyable & Deinitable,
    S: ModelSchema,
](
    var model: E, name: String, X: Array, y: Target,
) raises where (
    E.Input == Array and E.Target == Target and E.Prediction == Target and
    E.Classes == Target and E.Probabilities == Array and E.PartialFitWeight == List[Float64]
    and E.ClassLabelDType == DType.bool and S.Model == E
    and conforms_to(E.Classes, Deinitable) and conforms_to(E.Prediction, Deinitable)
    and conforms_to(S.Model, Deinitable)
):
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(rebind[E.Input](X))
    var blank = dumps(S.encode(rebind[S.Model](model)))
    var restored_blank = rebind_var[E](S.decode(loads(blank)))
    assert_false(restored_blank.__sklearn_is_fitted__())
    assert_equal(dumps(S.encode(rebind[S.Model](restored_blank))), blank)
    _ = model.fit(rebind[E.Input](X), rebind[E.Target](y))
    var classes = rebind_var[Target](model.get_classes())
    classes[Item(0)] = Scalar[DType.bool](True)
    emit(name, "fit", rebind_var[Target](model.get_classes()),
         rebind_var[Target](model.predict(rebind[E.Input](X))),
         rebind_var[Array](model.predict_proba(rebind[E.Input](X))))
    var fitted_bytes = dumps(S.encode(rebind[S.Model](model)))
    var restored = rebind_var[E](S.decode(loads(fitted_bytes)))
    assert_equal(dumps(S.encode(rebind[S.Model](restored))), fitted_bytes)
    emit(name, "archive", rebind_var[Target](restored.get_classes()),
         rebind_var[Target](restored.predict(rebind[E.Input](X))),
         rebind_var[Array](restored.predict_proba(rebind[E.Input](X))))

    var updated = clone(model)
    assert_false(updated.__sklearn_is_fitted__())
    var first = dense_from_lists([[0.0, 3.0], [4.0, 0.0]])
    var second = dense_from_lists([[1.0, 2.0], [3.0, 1.0]])
    var chunk_y = labels([True, False])
    var proposed = labels([True, False])
    var weights: List[Float64] = [1.0, 2.0]
    _ = updated.partial_fit(
        rebind[E.Input](first), rebind[E.Target](chunk_y),
        classes=rebind_var[E.Classes](proposed^),
    )
    _ = updated.partial_fit(
        rebind[E.Input](second), rebind[E.Target](chunk_y),
        sample_weight=rebind[E.PartialFitWeight](weights),
    )
    with assert_raises(contains="classes differ"):
        _ = updated.partial_fit(
            rebind[E.Input](second), rebind[E.Target](chunk_y),
            classes=rebind_var[E.Classes](labels([True])),
        )
    emit(name, "incremental", rebind_var[Target](updated.get_classes()),
         rebind_var[Target](updated.predict(rebind[E.Input](X))),
         rebind_var[Array](updated.predict_proba(rebind[E.Input](X))))

    var pipe = make_pipeline(MinMaxScaler(), clone(model))
    _ = pipe.fit(X, rebind[E.Target](y))
    var pipe_classes = rebind_var[Target](pipe.classes_())
    emit(name, "pipeline", pipe_classes, rebind_var[Target](pipe.predict(X)),
         rebind_var[Array](pipe.predict_proba(X)))


def main() raises:
    var X = dense_from_lists([[0.0, 3.0], [4.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    # A negative stride catches accidental flat backing-storage indexing.
    var reversed = labels([False, True, False, True])
    var y = reversed.view_with_layout(Shape(4), nm.NDArrayStrides(-1), 3)
    comptime Gaussian = GaussianNBSchema[Domain]
    comptime Multinomial = MultinomialNBSchema[Domain]
    comptime Complement = ComplementNBSchema[Domain]
    comptime Bernoulli = BernoulliNBSchema[Domain]
    comptime Categorical = CategoricalNBSchema[Domain]
    check[Gaussian.Model, Gaussian](Gaussian.Model(), "GaussianNB", X, y)
    check[Multinomial.Model, Multinomial](Multinomial.Model(), "MultinomialNB", X, y)
    check[Complement.Model, Complement](Complement.Model(), "ComplementNB", X, y)
    check[Bernoulli.Model, Bernoulli](Bernoulli.Model(), "BernoulliNB", X, y)
    check[Categorical.Model, Categorical](Categorical.Model(), "CategoricalNB", X, y)
