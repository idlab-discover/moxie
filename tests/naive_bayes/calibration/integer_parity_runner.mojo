"""Validate native integer labels through calibration and archive round trips."""

import numojo as nm
from numojo import Item, NDArray
from std.sys import get_defined_int
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import NumericClassifierClasses, clone
from moxie.calibration import (
    CalibratedNumericClassifierCV, adapt_classifier, make_numeric_calibrator,
)
from moxie.calibration_serialization import (
    CalibratedNumericBernoulliNBSchema,
    CalibratedNumericCategoricalNBSchema,
    CalibratedNumericComplementNBSchema,
    CalibratedFrozenNumericGaussianNBSchema,
    CalibratedNumericGaussianNBSchema,
    CalibratedNumericMultinomialNBSchema,
)
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import (
    BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB, NumericDomain,
)
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler
from moxie.serialization import ModelSchema, dumps, loads
from parity_io import Fixture, ResultLine, fixture_lines


def native_labels[dtype: DType](
    codes: NDArray[DType.bool], low: Scalar[dtype], high: Scalar[dtype],
) raises -> NDArray[dtype]:
    var labels = NDArray[dtype](codes.shape)
    for i in range(codes.size):
        labels[Item(i)] = high if codes[Item(i)] else low
    return labels^


def prediction_codes[dtype: DType](
    labels: NDArray[dtype], low: Scalar[dtype], high: Scalar[dtype],
) raises -> NDArray[DType.bool]:
    assert_equal(labels.ndim, 1)
    var codes = NDArray[DType.bool](labels.shape)
    for i in range(labels.size):
        var label = labels[Item(i)]
        assert_equal(label == low or label == high, True)
        codes[Item(i)] = label == high
    return codes^


def check[E: NumericClassifierClasses & Deinitable, //, Schema: ModelSchema](
    estimator: E, name: String, fixture: Fixture,
    low: Scalar[E.ClassLabelDType], high: Scalar[E.ClassLabelDType],
) raises where (
    Schema.Model == CalibratedNumericClassifierCV[E, E.ClassLabelDType]
    and conforms_to(Schema.Model, Deinitable)
    and CalibratedNumericClassifierCV[E, E.ClassLabelDType].Target
        == NDArray[E.ClassLabelDType]
):
    comptime dtype = E.ClassLabelDType
    comptime Model = CalibratedNumericClassifierCV[E, dtype]
    var X = fixture.array[DType.float64]("X")
    var y = native_labels(fixture.array[DType.bool]("y"), low, high)
    var storage = NDArray[dtype](nm.Shape(2 * y.size))
    var column = storage.view_with_layout(
        nm.Shape(y.size, 1), nm.NDArrayStrides(-2, 1), 2 * (y.size - 1),
    )
    for i in range(y.size):
        column[Item(i, 0)] = y[Item(i)]
    var sample_weight = fixture.array[DType.float64]("weights")
    var query = fixture.array[DType.float64]("query")

    for method in ["sigmoid", "isotonic"]:
        var model = make_numeric_calibrator(clone(estimator), method=method, cv=2)
        var blank = dumps(Schema.encode(rebind[Schema.Model](model)))
        var fitted = rebind_var[Model](Schema.decode(loads(blank)))
        assert_false(fitted.__sklearn_is_fitted__())
        with assert_raises(contains="NotFittedError"):
            _ = fitted.get_classes()

        _ = fitted.fit(X, rebind[Model.Target](column), sample_weight=sample_weight)
        var archive = Schema.encode(rebind[Schema.Model](fitted))
        var wire = dumps(archive)
        var restored = rebind_var[Model](Schema.decode(loads(wire)))
        assert_equal(dumps(Schema.encode(rebind[Schema.Model](restored))), wire)
        var classes = rebind_var[NDArray[dtype]](restored.get_classes())
        assert_equal(classes.ndim, 1)
        assert_equal(classes.size, 2)
        assert_equal(classes[Item(0)], low)
        assert_equal(classes[Item(1)], high)
        var predictions = rebind_var[NDArray[dtype]](restored.predict(query))
        var probabilities = restored.predict_proba(query)
        assert_equal(probabilities.tolist(), fitted.predict_proba(query).tolist())
        var result = ResultLine(String(name, "/", dtype, "/", method))
        result.add("predictions", prediction_codes(predictions, low, high))
        result.add("probabilities", probabilities)
        result.scalar("score", restored.score(X, rebind[Model.Target](column), sample_weight.copy()))
        result.emit()

        comptime if dtype == DType.int8 or dtype == DType.uint8:
            # Replace the second 32-bit label with 256, still in sorted wire order.
            archive.payloads[0].data[4] = 0
            archive.payloads[0].data[5] = 1
            with assert_raises(contains="class label out of range"):
                _ = Schema.decode(archive)


def gaussian[dtype: DType](
    fixture: Fixture, low: Scalar[dtype], high: Scalar[dtype],
) raises:
    check[CalibratedNumericGaussianNBSchema[dtype]](
        GaussianNB[NumericDomain[dtype]](), "GaussianNB", fixture, low, high,
    )


def check_float64_adapter(fixture: Fixture) raises:
    var X = fixture.array[DType.float64]("X")
    var y = fixture.array[DType.float64]("y")
    var narrow = adapt_classifier(GaussianNB[NumericDomain[DType.int8]]())
    narrow.fit(X, y)
    y[Item(0)] = 128.0
    with assert_raises(contains="outside the classifier's integer dtype range"):
        narrow.fit(X, y)
    assert_equal(narrow.class_labels().tolist(), List[Float64]([0.0, 1.0]))

    var unsigned = adapt_classifier(GaussianNB[NumericDomain[DType.uint64]]())
    y[Item(0)] = 1.0
    unsigned.fit(X, y)
    y[Item(0)] = -1.0
    with assert_raises(contains="outside the classifier's integer dtype range"):
        unsigned.fit(X, y)
    assert_equal(unsigned.class_labels().tolist(), List[Float64]([0.0, 1.0]))


def check_uint64_composition(fixture: Fixture, low: UInt64, high: UInt64) raises:
    comptime Gaussian = GaussianNB[NumericDomain[DType.uint64]]
    var train = fixture.array[DType.float64]("train")
    var y = native_labels(fixture.array[DType.bool]("train_y"), low, high)
    var base = Gaussian()
    _ = base.fit(train, y)
    var frozen = FrozenEstimator(base^)
    var float_adapter = adapt_classifier(frozen.copy())
    with assert_raises(contains="classification requires integral numeric labels"):
        _ = float_adapter.class_labels()
    check[CalibratedFrozenNumericGaussianNBSchema[DType.uint64]](
        frozen, "FrozenGaussianNB", fixture, low, high,
    )

    var pipeline = make_pipeline(MinMaxScaler(), Gaussian())
    var calibrated = make_numeric_calibrator(pipeline^, method="sigmoid", cv=2)
    var X = fixture.array[DType.float64]("X")
    var target = native_labels(fixture.array[DType.bool]("y"), low, high)
    var weights = fixture.array[DType.float64]("weights")
    var query = fixture.array[DType.float64]("query")
    _ = calibrated.fit(X, target, sample_weight=weights)
    assert_equal(calibrated.get_classes().tolist(), List[UInt64]([low, high]))
    var result = ResultLine("Pipeline/uint64/sigmoid")
    result.add("predictions", prediction_codes(calibrated.predict(query), low, high))
    result.add("probabilities", calibrated.predict_proba(query))
    result.scalar("score", calibrated.score(X, target, weights.copy()))
    result.emit()


def main() raises:
    var lines = fixture_lines()
    assert_equal(len(lines), 1)
    var fixture = Fixture(lines[0])
    comptime case_id = get_defined_int["NB_INTEGER_CALIBRATION_CASE", 0]()
    comptime if case_id == 0:
        gaussian(fixture, Int8(-128), Int8(127))
        gaussian(fixture, Int16(-32768), Int16(32767))
        gaussian(fixture, Int32(-2147483648), Int32(2147483647))
        gaussian(fixture, Int64(9007199254740992), Int64(9007199254740993))
        check_float64_adapter(fixture)
    elif case_id == 1:
        gaussian(fixture, UInt8(0), UInt8(255))
        gaussian(fixture, UInt16(0), UInt16(65535))
        gaussian(fixture, UInt32(0), UInt32(4294967295))
        var high = UInt64(18446744073709551615)
        var low = high - 1
        gaussian(fixture, low, high)
        check_uint64_composition(fixture, low, high)
    else:
        comptime Domain = NumericDomain[DType.uint64]
        var high = UInt64(18446744073709551615)
        var low = high - 1
        check[CalibratedNumericMultinomialNBSchema[DType.uint64]](
            MultinomialNB[Domain](), "MultinomialNB", fixture, low, high,
        )
        check[CalibratedNumericComplementNBSchema[DType.uint64]](
            ComplementNB[Domain](), "ComplementNB", fixture, low, high,
        )
        check[CalibratedNumericBernoulliNBSchema[DType.uint64]](
            BernoulliNB[Domain](), "BernoulliNB", fixture, low, high,
        )
        check[CalibratedNumericCategoricalNBSchema[DType.uint64]](
            CategoricalNB[Domain](), "CategoricalNB", fixture, low, high,
        )
