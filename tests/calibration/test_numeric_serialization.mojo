# SPDX-License-Identifier: BSD-3-Clause
"""Native-class calibration archives and validation."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import ClassifierClasses, clone
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.calibration_serialization import (
    CalibratedFrozenNumericBernoulliNBSchema,
    CalibratedFrozenNumericCategoricalNBSchema,
    CalibratedFrozenNumericComplementNBSchema,
    CalibratedFrozenNumericGaussianNBSchema,
    CalibratedFrozenNumericMultinomialNBSchema,
    CalibratedNumericBernoulliNBSchema,
    CalibratedNumericCategoricalNBSchema,
    CalibratedNumericComplementNBSchema,
    CalibratedNumericGaussianNBSchema,
    CalibratedNumericMultinomialNBSchema,
)
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import (
    BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB, NumericDomain,
)
from moxie.serialization import ModelSchema, dumps, load_model, loads, save_model

comptime Domain = NumericDomain[DType.int64]
comptime Array = nm.NDArray[DType.float64]
comptime Labels = nm.NDArray[DType.int64]
comptime Model = CalibratedNumericClassifierCV[GaussianNB[Domain]]
comptime Schema = CalibratedNumericGaussianNBSchema[]
comptime Wide = Int64(9007199254740992)


def check_round_trip[Archive: ModelSchema, E: ClassifierClasses & Deinitable](
    var estimator: E, X: Array, y: Labels,
) raises where Archive.Model == CalibratedNumericClassifierCV[E]:
    comptime Native = CalibratedNumericClassifierCV[E]
    var model = CalibratedNumericClassifierCV(estimator^, cv=2)
    _ = model.fit(X, rebind[Native.Target](y))
    var data = dumps(Archive.encode(rebind[Archive.Model](model)))
    var restored = rebind_var[type_of(model)](Archive.decode(loads(data)))
    assert_equal(rebind[Labels](restored.classes_)[nm.Item(0)], Wide)
    assert_equal(rebind[Labels](restored.classes_)[nm.Item(1)], Wide + 1)
    var expected = model.predict_proba(X)
    var actual = restored.predict_proba(X)
    for row in range(X.shape[0]):
        for col in range(2):
            assert_equal(actual.item(row, col), expected.item(row, col))
    assert_equal(dumps(Archive.encode(rebind[Archive.Model](restored))), data)
    _ = restored.fit(X, rebind[Native.Target](y))
    assert_equal(rebind[Labels](restored.classes_)[nm.Item(1)], Wide + 1)


def main() raises:
    var x = Array(nm.Shape(12, 2))
    var y = Labels(nm.Shape(12))
    for i in range(y.size):
        y[nm.Item(i)] = Wide + Int64(i % 2)
        x[nm.Item(i, 0)] = Float64(i % 2)
        x[nm.Item(i, 1)] = Float64(1 + i % 3)

    var model = Model(GaussianNB[Domain](), cv=2, method="isotonic")
    var path = String("builds/calibration-numeric-model.moxie")
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_false(restored.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(x)

    # Persist the fitted isotonic state with the next-fit configuration.
    _ = restored.fit(x, y)
    var parameters = restored.get_params()
    parameters.method = "temperature"
    _ = restored.set_params(parameters)
    save_model[Schema](restored, path)
    var fitted = load_model[Schema](path)
    assert_equal(fitted.get_params().method, "temperature")
    assert_equal(fitted.score(x, y), restored.score(x, y))
    assert_false(clone(fitted).__sklearn_is_fitted__())

    var archive = Schema.encode(fitted)
    with assert_raises(contains="dtype or shape mismatch"):
        _ = CalibratedNumericGaussianNBSchema[DType.float64].decode(archive)
    with assert_raises(contains="unsupported estimator type"):
        _ = CalibratedFrozenNumericGaussianNBSchema[].decode(archive)
    var invalid = archive.copy()
    invalid.payloads[0].shape = [1, 2]
    with assert_raises(contains="must be a vector"):
        _ = Schema.decode(invalid)
    invalid = archive.copy()
    for i in range(8):
        invalid.payloads[0].data[i + 8] = invalid.payloads[0].data[i]
    with assert_raises(contains="invalid numeric calibration class order"):
        _ = Schema.decode(invalid)

    var frozen_base = GaussianNB[Domain]()
    _ = frozen_base.fit(x, y)
    var frozen = CalibratedNumericClassifierCV(FrozenEstimator(frozen_base^), cv=2)
    var frozen_restored = CalibratedFrozenNumericGaussianNBSchema[].decode(
        CalibratedFrozenNumericGaussianNBSchema[].encode(frozen)
    )
    assert_false(frozen_restored.__sklearn_is_fitted__())
    _ = frozen_restored.fit(x, y)
    assert_equal(frozen_restored.score(x, y), 1.0)

    comptime FloatSchema = CalibratedNumericGaussianNBSchema[DType.float32, DType.float32]
    var float_model = CalibratedNumericClassifierCV[label_dtype=DType.float32](
        GaussianNB[NumericDomain[DType.float32], DType.float32](), cv=2,
    )
    var x32 = x.astype[DType.float32]()
    var y32 = nm.NDArray[DType.float32](y.shape)
    for i in range(y32.size):
        y32[nm.Item(i)] = Float32(-7 + 10 * (i % 2))
    _ = float_model.fit(x32, y32)
    var float_restored = FloatSchema.decode(loads(dumps(FloatSchema.encode(float_model))))
    assert_equal(float_restored.score(x32, y32), float_model.score(x32, y32))
    assert_equal(float_restored.classes_[nm.Item(0)], Float32(-7))
    assert_equal(float_restored.classes_[nm.Item(1)], Float32(3))

    check_round_trip[CalibratedNumericBernoulliNBSchema[], _](BernoulliNB[Domain](), x, y)
    check_round_trip[CalibratedNumericCategoricalNBSchema[], _](CategoricalNB[Domain](), x, y)
    check_round_trip[CalibratedNumericComplementNBSchema[], _](ComplementNB[Domain](), x, y)
    check_round_trip[CalibratedNumericMultinomialNBSchema[], _](MultinomialNB[Domain](), x, y)

    var bernoulli = BernoulliNB[Domain]()
    var categorical = CategoricalNB[Domain]()
    var complement = ComplementNB[Domain]()
    var multinomial = MultinomialNB[Domain]()
    _ = bernoulli.fit(x, y)
    _ = categorical.fit(x, y)
    _ = complement.fit(x, y)
    _ = multinomial.fit(x, y)
    check_round_trip[CalibratedFrozenNumericBernoulliNBSchema[], _](FrozenEstimator(bernoulli^), x, y)
    check_round_trip[CalibratedFrozenNumericCategoricalNBSchema[], _](FrozenEstimator(categorical^), x, y)
    check_round_trip[CalibratedFrozenNumericComplementNBSchema[], _](FrozenEstimator(complement^), x, y)
    check_round_trip[CalibratedFrozenNumericMultinomialNBSchema[], _](FrozenEstimator(multinomial^), x, y)
