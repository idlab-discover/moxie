"""Native integer class order, prediction and persistence for dense Naive Bayes."""
import numojo as nm
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie._naive_bayes_dense import dense_from_lists
from moxie.base import NumericClassifierClasses, WeightedIncrementalClassifier, clone
from moxie.naive_bayes import NaiveBayesClassifier, NumericDomain
from moxie.naive_bayes_serialization import (
    BernoulliNBSchema, CategoricalNBSchema, ComplementNBSchema,
    GaussianNBSchema, MultinomialNBSchema, _read_classes,
)
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler
from moxie.serialization import BinaryReader, BinaryWriter, ModelSchema, dumps, loads

comptime Array = NDArray[DType.float64]


def labels[label: DType](low: Scalar[label], high: Scalar[label]) raises -> NDArray[label]:
    var y = nm.zeros[label](Shape(4))
    y[Item(0)] = low
    y[Item(1)] = high
    y[Item(2)] = low
    y[Item(3)] = high
    return y^


def emit[label: DType](
    name: String, stage: String, classes: NDArray[label],
    prediction: NDArray[label], probability: Array, low: Scalar[label], high: Scalar[label],
) raises:
    assert_equal(classes.ndim, 1)
    assert_equal(classes.size, 2)
    assert_equal(classes[Item(0)], low)
    assert_equal(classes[Item(1)], high)
    assert_equal(prediction.ndim, 1)
    assert_equal(prediction.size, 4)
    assert_equal(probability.ndim, 2)
    assert_equal(probability.shape[0], prediction.size)
    assert_equal(probability.shape[1], classes.size)
    for i in range(prediction.size):
        print(name, String(label), stage, prediction[Item(i)],
              probability[Item(i, 0)], probability[Item(i, 1)])


def check[
    label: DType,
    E: NaiveBayesClassifier & NumericClassifierClasses & WeightedIncrementalClassifier
        & Copyable & Deinitable,
    S: ModelSchema,
](
    var model: E, name: String, X: Array, low: Scalar[label], high: Scalar[label],
) raises where (
    E.Input == Array and E.Target == NDArray[label] and E.Prediction == NDArray[label]
    and E.Classes == NDArray[label] and E.Probabilities == Array
    and E.SampleWeight == List[Float64] and E.PartialFitWeight == List[Float64]
    and E.ClassLabelDType == label and S.Model == E
    and conforms_to(E.Classes, Deinitable) and conforms_to(E.Prediction, Deinitable)
    and conforms_to(S.Model, Deinitable) and conforms_to(E.SampleWeight, Deinitable)
):
    comptime Target = NDArray[label]
    var backing = labels[label](low, high)
    var y = backing.view_with_layout(Shape(4, 1), nm.NDArrayStrides(-1, 1), 3)
    var declared = backing.view_with_layout(Shape(2, 1), nm.NDArrayStrides(-1, 1), 3)
    var malformed = backing.view_with_layout(Shape(2, 2), nm.NDArrayStrides(2, 1), 0)
    with assert_raises(contains="single-column"):
        _ = model.fit(rebind[E.Input](X), rebind[E.Target](malformed))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(rebind[E.Input](X))
    var blank = dumps(S.encode(rebind[S.Model](model)))
    var loaded_blank = rebind_var[E](S.decode(loads(blank)))
    assert_false(loaded_blank.__sklearn_is_fitted__())
    _ = model.fit(rebind[E.Input](X), rebind[E.Target](y))
    emit(name, "fit", rebind_var[Target](model.get_classes()),
         rebind_var[Target](model.predict(rebind[E.Input](X))),
         rebind_var[Array](model.predict_proba(rebind[E.Input](X))), low, high)

    var fitted_bytes = dumps(S.encode(rebind[S.Model](model)))
    var loaded = rebind_var[E](S.decode(loads(fitted_bytes)))
    assert_equal(dumps(S.encode(rebind[S.Model](loaded))), fitted_bytes)
    emit(name, "archive", rebind_var[Target](loaded.get_classes()),
         rebind_var[Target](loaded.predict(rebind[E.Input](X))),
         rebind_var[Array](loaded.predict_proba(rebind[E.Input](X))), low, high)

    var updated = clone(model)
    assert_false(updated.__sklearn_is_fitted__())
    var first = dense_from_lists([[0.0, 3.0], [4.0, 0.0]])
    var second = dense_from_lists([[1.0, 2.0], [3.0, 1.0]])
    _ = updated.partial_fit(rebind[E.Input](first), rebind[E.Target](declared),
                            classes=rebind_var[E.Classes](declared.copy()))
    var weights: List[Float64] = [1.0, 2.0]
    _ = updated.partial_fit(rebind[E.Input](second), rebind[E.Target](declared),
                            sample_weight=rebind[E.PartialFitWeight](weights))
    emit(name, "incremental", rebind_var[Target](updated.get_classes()),
         rebind_var[Target](updated.predict(rebind[E.Input](X))),
         rebind_var[Array](updated.predict_proba(rebind[E.Input](X))), low, high)
    var score_weights: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var score = updated.score(
        rebind[E.Input](X), rebind[E.Target](y),
        sample_weight=Optional[E.SampleWeight](rebind_var[E.SampleWeight](score_weights^)),
    )
    print(name, String(label), "score", score)


def check_gaussian[label: DType](X: Array, low: Scalar[label], high: Scalar[label]) raises:
    comptime Schema = GaussianNBSchema[NumericDomain[label]]
    check[label, Schema.Model, Schema](Schema.Model(), "GaussianNB", X, low, high)


def reject_out_of_range_class[label: DType, wire: DType](value: Scalar[wire]) raises:
    var writer = BinaryWriter()
    writer.uint(1)
    writer.scalar(value)
    var reader = BinaryReader(Span(writer.data))
    with assert_raises(contains="class label out of range"):
        _ = _read_classes[NumericDomain[label]](reader)


def main() raises:
    reject_out_of_range_class[DType.int8, DType.int32](-129)
    reject_out_of_range_class[DType.int16, DType.int32](32768)
    reject_out_of_range_class[DType.uint8, DType.uint32](256)
    reject_out_of_range_class[DType.uint16, DType.uint32](65536)
    var X = dense_from_lists([[0.0, 3.0], [4.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    check_gaussian[DType.int8](X, -128, 127)
    check_gaussian[DType.int16](X, -32768, 32767)
    check_gaussian[DType.int32](X, -2147483648, 2147483647)
    check_gaussian[DType.uint8](X, 0, 255)
    check_gaussian[DType.uint16](X, 0, 65535)
    check_gaussian[DType.uint32](X, 0, 4294967295)
    # Adjacent UInt64 values remain distinct above Int64's range and Float64's
    # range of consecutive integers.
    comptime Low = UInt64(18446744073709551614)
    comptime High = UInt64(18446744073709551615)
    comptime Domain = NumericDomain[DType.uint64]
    var extremes = Domain.from_classes(labels[DType.uint64](High, 0)).classes()
    assert_equal(extremes[Item(0)], UInt64(0))
    assert_equal(extremes[Item(1)], High)
    comptime Multinomial = MultinomialNBSchema[Domain]
    comptime Complement = ComplementNBSchema[Domain]
    comptime Bernoulli = BernoulliNBSchema[Domain]
    comptime Categorical = CategoricalNBSchema[Domain]
    check_gaussian[DType.uint64](X, Low, High)
    check[DType.uint64, Multinomial.Model, Multinomial](Multinomial.Model(), "MultinomialNB", X, Low, High)
    check[DType.uint64, Complement.Model, Complement](Complement.Model(), "ComplementNB", X, Low, High)
    check[DType.uint64, Bernoulli.Model, Bernoulli](Bernoulli.Model(), "BernoulliNB", X, Low, High)
    check[DType.uint64, Categorical.Model, Categorical](Categorical.Model(), "CategoricalNB", X, Low, High)

    var y = labels[DType.uint64](High, Low)
    var pipe = make_pipeline(MinMaxScaler(), Multinomial.Model())
    _ = pipe.fit(X, y)
    emit("MultinomialNB", "pipeline", pipe.classes_(), pipe.predict(X),
         pipe.predict_proba(X), Low, High)
