# SPDX-License-Identifier: BSD-3-Clause
"""Native List calibration archives."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.utils._classifier_targets import NumericListTarget
from moxie.base import ClassifierClasses, clone
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.calibration_serialization import (
    CalibratedFrozenListBernoulliNBSchema,
    CalibratedFrozenListCategoricalNBSchema,
    CalibratedFrozenListComplementNBSchema,
    CalibratedFrozenListGaussianNBSchema,
    CalibratedFrozenListMultinomialNBSchema,
    CalibratedFrozenNumericLinearSVCSchema,
    CalibratedFrozenNumericSVCSchema,
    CalibratedListBernoulliNBSchema,
    CalibratedListCategoricalNBSchema,
    CalibratedListComplementNBSchema,
    CalibratedListGaussianNBSchema,
    CalibratedListMultinomialNBSchema,
    CalibratedNumericGaussianNBSchema,
    CalibratedNumericLinearSVCSchema,
    CalibratedNumericSVCSchema,
    CalibratedSVCClassifierCVSchema,
)
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from moxie.serialization import ModelSchema, dumps, load_model, loads, save_model
from moxie.svm import LinearSVC, SVC

comptime Array = nm.NDArray[DType.float64]
comptime Wide = Int64(9007199254740992)


def check_round_trip[
    Schema: ModelSchema, E: ClassifierClasses & Deinitable,
    Label: Copyable & Comparable & Deinitable,
](
    var estimator: E, x: Array, y: List[Label],
) raises:
    comptime dtype = NumericListTarget[List[Label]].dtype
    var model = CalibratedNumericClassifierCV[E, dtype](estimator^, cv=2)
    _ = model.fit(x, rebind[type_of(model).Target](y))
    var data = dumps(Schema.encode(rebind[Schema.Model](model)))
    var restored = rebind_var[type_of(model)](Schema.decode(loads(data)))
    var classes = rebind_var[List[Label]](restored.get_classes())
    assert_equal(len(classes), 2)
    assert_true(classes[0] == y[0] and classes[1] == y[1])
    var expected = model.predict_proba(x)
    var actual = restored.predict_proba(x)
    for row in range(x.shape[0]):
        for col in range(len(classes)):
            assert_equal(actual.item(row, col), expected.item(row, col))
    assert_true(
        rebind_var[List[Label]](restored.predict(x))
        == rebind_var[List[Label]](model.predict(x))
    )
    assert_equal(dumps(Schema.encode(rebind[Schema.Model](restored))), data)
    _ = restored.fit(x, rebind[type_of(restored).Target](y))
    assert_true(rebind_var[List[Label]](restored.get_classes()) == classes)


def check_svc_archives(
    x: Array, ints: List[Int], int64s: List[Int64],
    float32s: List[Float32], float64s: List[Float64],
) raises:
    check_round_trip[CalibratedNumericSVCSchema[Int], _, _](SVC[Int](), x, ints)
    check_round_trip[CalibratedNumericSVCSchema[Int64], _, _](SVC[Int64](), x, int64s)
    check_round_trip[CalibratedNumericSVCSchema[Float32], _, _](SVC[Float32](), x, float32s)
    check_round_trip[CalibratedNumericSVCSchema[], _, _](SVC(), x, float64s)
    var base = SVC[Int64](kernel="linear")
    _ = base.fit(x, int64s)
    check_round_trip[CalibratedFrozenNumericSVCSchema[Int64], _, _](
        FrozenEstimator(base.copy()), x, int64s,
    )

    comptime Schema = CalibratedNumericSVCSchema[Int64]
    var model = Schema.Model(SVC[Int64](kernel="linear"), cv=2)
    var archive = Schema.encode(model)
    var path = String("builds/calibration-list-svc-model.moxie")
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_false(restored.__sklearn_is_fitted__())
    assert_equal(len(restored.classes_), 0)
    with assert_raises(contains="NotFittedError"):
        _ = restored.get_classes()
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(x)
    assert_equal(restored.get_params().estimator.estimator().kernel, "linear")
    with assert_raises(contains="unsupported estimator type"):
        _ = CalibratedSVCClassifierCVSchema.decode(archive)
    with assert_raises(contains="label type"):
        _ = CalibratedNumericSVCSchema[Int].decode(archive)
    _ = restored.fit(x, int64s)
    save_model[Schema](restored, path)
    var fitted = load_model[Schema](path)
    assert_true(fitted.get_classes() == [Wide, Wide + 1])
    assert_true(fitted.predict(x) == int64s)

    comptime FrozenSchema = CalibratedFrozenNumericSVCSchema[Int64]
    var frozen = FrozenSchema.Model(FrozenEstimator(base^), cv=2)
    var restored_frozen = FrozenSchema.decode(loads(dumps(FrozenSchema.encode(frozen))))
    assert_false(restored_frozen.__sklearn_is_fitted__())
    _ = restored_frozen.fit(x, int64s)
    assert_true(restored_frozen.get_classes() == [Wide, Wide + 1])

    var three_classes = List[Int64](capacity=x.shape[0])
    for i in range(x.shape[0]):
        three_classes.append(Wide + Int64(i % 3))
    var ovo = SVC[Int64](decision_function_shape="ovo")
    var bad = CalibratedNumericClassifierCV(ovo.copy(), cv=2)
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = bad.fit(x, three_classes)
    _ = ovo.fit(x, three_classes)
    var bad_frozen = CalibratedNumericClassifierCV(FrozenEstimator(ovo^), cv=2)
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = bad_frozen.fit(x, three_classes)


def main() raises:
    var x = Array(nm.Shape(12, 2))
    var ints = List[Int]()
    var int64s = List[Int64]()
    var float32s = List[Float32]()
    var float64s = List[Float64]()
    for i in range(x.shape[0]):
        ints.append(Int(Wide) + i % 2)
        int64s.append(Wide + Int64(i % 2))
        float32s.append(Float32(16777216 + 2 * (i % 2)))
        float64s.append(Float64(Wide + Int64(2 * (i % 2))))
        x[nm.Item(i, 0)] = Float64(i % 2)
        x[nm.Item(i, 1)] = Float64(1 + i % 3)

    comptime Schema = CalibratedListGaussianNBSchema[]
    var model = CalibratedNumericClassifierCV(GaussianNB(), cv=2, method="isotonic")
    var path = String("builds/calibration-list-model.moxie")
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_false(restored.__sklearn_is_fitted__())
    assert_equal(len(restored.classes_), 0)
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(x)

    _ = restored.fit(x, ints)
    var params = restored.get_params()
    params.method = "temperature"
    _ = restored.set_params(params).set_score_request(sample_weight="evaluation_weight")
    save_model[Schema](restored, path)
    var fitted = load_model[Schema](path)
    assert_equal(fitted.get_params().method, "temperature")
    assert_equal(fitted.get_metadata_routing().score.requested_name().value(), "evaluation_weight")
    assert_equal(fitted.predict(x), ints)
    assert_false(clone(fitted).__sklearn_is_fitted__())
    var archive = Schema.encode(fitted)
    with assert_raises(contains="unsupported estimator type"):
        _ = CalibratedNumericGaussianNBSchema[].decode(archive)
    var corrupt = archive.copy()
    corrupt.payloads[0].shape = [1, 2]
    with assert_raises(contains="must be a vector"):
        _ = Schema.decode(corrupt)
    corrupt = archive.copy()
    for i in range(8):
        corrupt.payloads[0].data[i + 8] = corrupt.payloads[0].data[i]
    with assert_raises(contains="invalid numeric calibration class order"):
        _ = Schema.decode(corrupt)
    # Replace the second outer class while retaining sorted order. The fold
    # classifier still holds the original second class.
    corrupt = archive.copy()
    corrupt.payloads[0].data[8] = 2
    with assert_raises(contains="previously unseen label"):
        _ = Schema.decode(corrupt)

    check_round_trip[CalibratedListGaussianNBSchema[DType.float32], _, _](
        GaussianNB[dtype=DType.float32](), x, ints,
    )
    check_round_trip[CalibratedListBernoulliNBSchema[], _, _](BernoulliNB(), x, ints)
    check_round_trip[CalibratedListCategoricalNBSchema[], _, _](CategoricalNB(), x, ints)
    check_round_trip[CalibratedListComplementNBSchema[], _, _](ComplementNB(), x, ints)
    check_round_trip[CalibratedListMultinomialNBSchema[], _, _](MultinomialNB(), x, ints)

    var gaussian = GaussianNB()
    var bernoulli = BernoulliNB()
    var categorical = CategoricalNB()
    var complement = ComplementNB()
    var multinomial = MultinomialNB()
    _ = gaussian.fit(x, ints)
    _ = bernoulli.fit(x, ints)
    _ = categorical.fit(x, ints)
    _ = complement.fit(x, ints)
    _ = multinomial.fit(x, ints)
    check_round_trip[CalibratedFrozenListGaussianNBSchema[], _, _](FrozenEstimator(gaussian^), x, ints)
    check_round_trip[CalibratedFrozenListBernoulliNBSchema[], _, _](FrozenEstimator(bernoulli^), x, ints)
    check_round_trip[CalibratedFrozenListCategoricalNBSchema[], _, _](FrozenEstimator(categorical^), x, ints)
    check_round_trip[CalibratedFrozenListComplementNBSchema[], _, _](FrozenEstimator(complement^), x, ints)
    check_round_trip[CalibratedFrozenListMultinomialNBSchema[], _, _](FrozenEstimator(multinomial^), x, ints)

    check_round_trip[CalibratedNumericLinearSVCSchema[], _, _](LinearSVC[Int](dual=False), x, ints)
    check_round_trip[CalibratedNumericLinearSVCSchema[Int64], _, _](LinearSVC[Int64](dual=False), x, int64s)
    check_round_trip[CalibratedNumericLinearSVCSchema[Float32], _, _](LinearSVC[Float32](dual=False), x, float32s)
    check_round_trip[CalibratedNumericLinearSVCSchema[Float64], _, _](LinearSVC[Float64](dual=False), x, float64s)
    var svc = LinearSVC[Int64](dual=False)
    _ = svc.fit(x, int64s)
    check_round_trip[CalibratedFrozenNumericLinearSVCSchema[Int64], _, _](FrozenEstimator(svc^), x, int64s)
    check_svc_archives(x, ints, int64s, float32s, float64s)
