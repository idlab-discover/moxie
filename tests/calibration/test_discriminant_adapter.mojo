# SPDX-License-Identifier: BSD-3-Clause
"""Float32 discriminant adapters and native integer-label archives."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import ClassifierClasses, clone
from moxie.calibration import (
    CalibratedClassifierCV, CalibratedNumericClassifierCV, CalibrationEstimator, adapt_classifier,
)
from moxie.calibration_serialization import (
    CalibratedFrozenLDASchema,
    CalibratedFrozenListLDASchema,
    CalibratedFrozenListQDASchema,
    CalibratedFrozenQDASchema,
    CalibratedLDASchema,
    CalibratedListLDASchema,
    CalibratedListQDASchema,
    CalibratedQDASchema,
)
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.serialization import ModelSchema, dumps, load_model, loads, save_model

comptime Features = nm.NDArray[DType.float32]
comptime Array = nm.NDArray[DType.float64]
comptime FirstLabel = 9007199254740992


def features(start: Int, count: Int) raises -> Features:
    var X = Features(nm.Shape(count, 2))
    for row in range(count):
        var i = start + row
        var code = i % 3
        X[nm.Item(row, 0)] = Float32(3 * code + i % 11) / 4.0
        X[nm.Item(row, 1)] = Float32(2 * code + (i * i) % 17) / 4.0
    return X^


def labels(start: Int, count: Int) -> List[Int]:
    var result = List[Int](capacity=count)
    for row in range(count):
        result.append(FirstLabel + (start + row) % 3)
    return result^


def check_native[Schema: ModelSchema, E: ClassifierClasses & Deinitable](
    var estimator: E, name: String, train: Features, y: List[Int], query: Features,
    truth: List[Int], ensemble: Bool,
) raises:
    comptime Model = CalibratedNumericClassifierCV[E]
    var model = Model(estimator^, cv=3, ensemble=ensemble)
    ref targets = rebind[Model.Target](y)
    ref query_targets = rebind[Model.Target](truth)
    var path = String("builds/calibration-discriminant-") + name + ".moxie"
    save_model[Schema](rebind[Schema.Model](model), path)
    var unfitted = rebind_var[Model](load_model[Schema](path))
    assert_false(unfitted.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.predict(query)

    _ = unfitted.fit(train, targets)
    assert_false(clone(unfitted).__sklearn_is_fitted__())
    save_model[Schema](rebind[Schema.Model](unfitted), path)
    var fitted = rebind_var[Model](load_model[Schema](path))
    var classes: List[Int] = [FirstLabel, FirstLabel + 1, FirstLabel + 2]
    assert_true(rebind_var[List[Int]](fitted.get_classes()) == classes)
    assert_equal(fitted.n_features_in_, 2)
    var probabilities = fitted.predict_proba(query)
    var expected = unfitted.predict_proba(query)
    assert_equal(probabilities.shape, nm.Shape(len(truth), len(classes)))
    var predictions = rebind_var[List[Int]](fitted.predict(query))
    assert_true(predictions == rebind_var[List[Int]](unfitted.predict(query)))
    assert_equal(
        dumps(Schema.encode(rebind[Schema.Model](fitted))),
        dumps(Schema.encode(rebind[Schema.Model](unfitted))),
    )
    print(name, fitted.score(query, query_targets))
    for label in classes:
        print(label)
    for row in range(len(truth)):
        print(predictions[row])
        for col in range(len(classes)):
            assert_equal(probabilities.item(row, col), expected.item(row, col))
            print(probabilities.item(row, col))


def check_float64_boundary[Schema: ModelSchema, E: CalibrationEstimator](
    var estimator: E, name: String, train: Features, query: Features, ensemble: Bool,
) raises:
    assert_false(estimator.uses_probabilities())
    var y = Array(nm.Shape(train.shape[0]))
    for row in range(y.size):
        y[nm.Item(row)] = Float64(row % 3)
    var model = CalibratedClassifierCV(estimator^, cv=3, ensemble=ensemble)
    _ = model.fit(train, y)
    var restored = rebind_var[CalibratedClassifierCV[E]](
        Schema.decode(loads(dumps(Schema.encode(rebind[Schema.Model](model)))))
    )
    var expected = model.predict_proba(query)
    var actual = restored.predict_proba(query)
    var classes = restored.get_classes()
    var predictions = restored.predict(query)
    var truth = Array(nm.Shape(query.shape[0]))
    for row in range(truth.size):
        truth[nm.Item(row)] = Float64(row % 3)
    print(name, restored.score(query, truth))
    for col in range(3):
        print(Int(classes.item(col)))
    for row in range(query.shape[0]):
        print(Int(predictions.item(row)))
        for col in range(3):
            assert_equal(actual.item(row, col), expected.item(row, col))
            print(actual.item(row, col))


def main() raises:
    var train = features(0, 48)
    var y = labels(0, 48)
    var calibration = features(48, 24)
    var calibration_y = labels(48, 24)
    var query = features(72, 15)
    var truth = labels(72, 15)

    check_native[CalibratedListLDASchema[DType.float32], _](
        LinearDiscriminantAnalysis[DType.float32](), "lda", train, y, query, truth, True,
    )
    check_native[CalibratedListQDASchema[DType.float32], _](
        QuadraticDiscriminantAnalysis[DType.float32](), "qda", train, y, query, truth, False,
    )
    var lda = LinearDiscriminantAnalysis[DType.float32]()
    _ = lda.fit(train, y)
    var qda = QuadraticDiscriminantAnalysis[DType.float32]()
    _ = qda.fit(train, y)
    check_native[CalibratedFrozenListLDASchema[DType.float32], _](
        FrozenEstimator(lda^), "frozen_lda", calibration, calibration_y, query, truth, False,
    )
    check_native[CalibratedFrozenListQDASchema[DType.float32], _](
        FrozenEstimator(qda^), "frozen_qda", calibration, calibration_y, query, truth, False,
    )

    check_float64_boundary[CalibratedLDASchema[DType.float32], _](
        adapt_classifier(LinearDiscriminantAnalysis[DType.float32]()),
        "lda_float64_boundary", train, query, True,
    )
    check_float64_boundary[CalibratedQDASchema[DType.float32], _](
        adapt_classifier(QuadraticDiscriminantAnalysis[DType.float32]()),
        "qda_float64_boundary", train, query, False,
    )
    var narrow_y: List[Int] = []
    for i in range(len(y)):
        narrow_y.append(i % 3)
    var narrow_lda = LinearDiscriminantAnalysis[DType.float32]()
    _ = narrow_lda.fit(train, narrow_y)
    var narrow_qda = QuadraticDiscriminantAnalysis[DType.float32]()
    _ = narrow_qda.fit(train, narrow_y)
    check_float64_boundary[CalibratedFrozenLDASchema[DType.float32], _](
        adapt_classifier(FrozenEstimator(narrow_lda^)),
        "frozen_lda_float64_boundary", calibration, query, False,
    )
    check_float64_boundary[CalibratedFrozenQDASchema[DType.float32], _](
        adapt_classifier(FrozenEstimator(narrow_qda^)),
        "frozen_qda_float64_boundary", calibration, query, False,
    )

    comptime Schema = CalibratedListLDASchema[DType.float32]
    var model = Schema.Model(LinearDiscriminantAnalysis[DType.float32](), cv=3)
    var archive = Schema.encode(model)
    with assert_raises(contains="LDA dtype mismatch"):
        _ = CalibratedListLDASchema[].decode(archive)
    with assert_raises(contains="unsupported estimator type"):
        _ = CalibratedListQDASchema[DType.float32].decode(archive)
