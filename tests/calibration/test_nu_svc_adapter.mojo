# SPDX-License-Identifier: BSD-3-Clause
"""Exercise dense NuSVC calibration and decision-column validation."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import clone
from moxie.calibration import CalibratedClassifierCV, adapt_classifier, make_numeric_calibrator
from moxie.calibration_serialization import (
    CalibratedFrozenNumericNuSVCSchema,
    CalibratedNumericNuSVCSchema,
)
from moxie.frozen import FrozenEstimator
from moxie.serialization import ModelArchive, dumps, load_model, loads, save_model
from moxie.svm import NuSVC

comptime Array = nm.NDArray[DType.float64]
comptime WideOffset = Int64(9007199254740992)


def features(start: Int, size: Int, classes: Int) raises -> Array:
    var X = Array(nm.Shape(size, 2))
    for row in range(size):
        var index = start + row
        var code = index % classes
        X[nm.Item(row, 0)] = Float64(8 * code + index % 11) / 4
        X[nm.Item(row, 1)] = Float64(3 * code + index * index % 17) / 4
    return X^


def labels(start: Int, size: Int, classes: Int) raises -> Array:
    var y = Array(nm.Shape(size))
    for row in range(size):
        y[nm.Item(row)] = Float64(7 * ((start + row) % classes) - 3)
    return y^


def wide_labels(start: Int, size: Int) -> List[Int64]:
    var y = List[Int64](capacity=size)
    for row in range(size):
        y.append(WideOffset + Int64((start + row) % 2))
    return y^


def list_labels(y: Array) raises -> List[Float64]:
    var result = List[Float64](capacity=y.size)
    for row in range(y.size):
        result.append(y.item(row))
    return result^


def ordinary() raises:
    var adapter = adapt_classifier(NuSVC(nu=0.3, tol=1e-9))
    assert_false(adapter.uses_probabilities())
    with assert_raises(contains="NotFittedError"):
        _ = adapter.class_labels()

    var X = features(0, 48, 3)
    var y = labels(0, 48, 3)
    var query = features(48, 18, 3)
    var truth = labels(48, 18, 3)
    var model = CalibratedClassifierCV(adapter^, cv=3)
    _ = model.fit(X, y)
    assert_false(clone(model).__sklearn_is_fitted__())
    _ = model.fit(X, y)

    comptime Schema = CalibratedNumericNuSVCSchema[]
    var native = Schema.Model(NuSVC(nu=0.3, tol=1e-9), cv=3)
    var path = String("builds/calibration-nu-svc-model.moxie")
    save_model[Schema](native, path)
    var restored = load_model[Schema](path)
    assert_false(restored.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(query)
    assert_equal(restored.get_params().estimator.estimator().nu, 0.3)
    _ = restored.fit(X, list_labels(y))
    save_model[Schema](restored, path)
    var fitted = load_model[Schema](path)
    var classes = fitted.get_classes()
    var predictions = fitted.predict(query)
    var probabilities = fitted.predict_proba(query)
    assert_true(classes == list_labels(model.get_classes()))
    assert_true(predictions == list_labels(model.predict(query)))
    assert_equal(probabilities.shape, nm.Shape(truth.size, 3))
    var expected = model.predict_proba(query)
    print(
        "ordinary", Int(classes[0]), Int(classes[1]), Int(classes[2]),
        fitted.score(query, list_labels(truth)),
    )
    for row in range(truth.size):
        for column in range(len(classes)):
            assert_equal(probabilities.item(row, column), expected.item(row, column))
        print(
            Int(predictions[row]), probabilities.item(row, 0),
            probabilities.item(row, 1), probabilities.item(row, 2),
        )

    var ovo = make_numeric_calibrator(NuSVC(decision_function_shape="ovo"), cv=3)
    with assert_raises(contains="multiclass NuSVC calibration requires ovr scores"):
        _ = ovo.fit(X, list_labels(y))
    assert_false(ovo.__sklearn_is_fitted__())


def frozen() raises:
    var X = features(0, 48, 2)
    var base = NuSVC[Int64](nu=0.3, tol=1e-9, decision_function_shape="ovo")
    _ = base.fit(X, wide_labels(0, 48))
    comptime Schema = CalibratedFrozenNumericNuSVCSchema[Int64]
    var model = Schema.Model(FrozenEstimator(base^), cv=3)
    var restored_unfitted = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_false(restored_unfitted.__sklearn_is_fitted__())
    assert_true(restored_unfitted.get_params().estimator.estimator().__sklearn_is_fitted__())
    _ = restored_unfitted.fit(features(48, 24, 2), wide_labels(48, 24))
    _ = model.fit(features(48, 24, 2), wide_labels(48, 24))
    var archive = Schema.encode(model)
    comptime OrdinarySchema = CalibratedNumericNuSVCSchema[Int64]
    with assert_raises(contains="unsupported estimator type"):
        _ = OrdinarySchema.decode(archive)
    var data = dumps(archive)
    assert_equal(dumps(Schema.encode(restored_unfitted)), data)
    var restored = Schema.decode(loads(data))
    assert_equal(dumps(Schema.encode(restored)), data)

    var invalid_classes = loads(data)
    var reversed_classes: List[Int64] = [WideOffset + 1, WideOffset]
    var shape: List[Int] = [2]
    var bad_payload = ModelArchive(Schema.TypeId, Schema.StateVersion)
    bad_payload.add_array[DType.int64]("classes_", shape, reversed_classes)
    invalid_classes.payloads[0] = bad_payload.payloads[0].copy()
    with assert_raises(contains="invalid numeric calibration class order"):
        _ = Schema.decode(invalid_classes)

    var query = features(72, 18, 2)
    var truth = wide_labels(72, 18)
    var classes = restored.get_classes()
    var predictions = restored.predict(query)
    var probabilities = restored.predict_proba(query)
    var expected = model.predict_proba(query)
    assert_true(classes == model.get_classes())
    assert_true(predictions == model.predict(query))
    assert_equal(len(classes), 2)
    assert_equal(len(predictions), len(truth))
    assert_equal(probabilities.shape, nm.Shape(len(truth), 2))
    print("frozen", classes[0], classes[1], restored.score(query, truth))
    for row in range(len(truth)):
        for column in range(len(classes)):
            assert_equal(probabilities.item(row, column), expected.item(row, column))
        print(predictions[row], probabilities.item(row, 0), probabilities.item(row, 1))

    var multiclass = NuSVC(decision_function_shape="ovo")
    _ = multiclass.fit(features(0, 48, 3), labels(0, 48, 3))
    var invalid = CalibratedClassifierCV(adapt_classifier(FrozenEstimator(multiclass^)), cv=3)
    with assert_raises(contains="multiclass NuSVC calibration requires ovr scores"):
        _ = invalid.fit(features(48, 24, 3), labels(48, 24, 3))

    var transposed = X.T()
    var precomputed = NuSVC(kernel="precomputed")
    _ = precomputed.fit(X @ transposed, labels(0, 48, 2))
    var invalid_kernel = CalibratedClassifierCV(adapt_classifier(FrozenEstimator(precomputed^)), cv=3)
    var calibration_x = features(48, 24, 2)
    with assert_raises(contains="calibration requires NuSVC feature input"):
        _ = invalid_kernel.fit(calibration_x @ transposed, labels(48, 24, 2))


def main() raises:
    ordinary()
    frozen()
