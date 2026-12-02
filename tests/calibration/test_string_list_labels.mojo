# SPDX-License-Identifier: BSD-3-Clause
"""Exercise native string-list children through the public string calibrator."""
import numojo as nm
from std.testing import assert_equal, assert_raises
from moxie.utils.multiclass import StringTarget
from moxie.base import ClassifierClasses, clone
from moxie.calibration import CalibratedStringClassifierCV
from moxie.calibration_serialization import (
    CalibratedFrozenStringLDASchema,
    CalibratedFrozenStringLinearSVCSchema,
    CalibratedFrozenStringQDASchema,
    CalibratedFrozenStringSVCSchema,
    CalibratedStringLDASchema,
    CalibratedStringLinearSVCSchema,
    CalibratedStringQDASchema,
    CalibratedStringSVCSchema,
)
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.serialization import ModelSchema, dumps, load_model, loads, save_model
from moxie.svm import LinearSVC, SVC


def features(start: Int, size: Int) raises -> nm.NDArray[DType.float64]:
    var X = nm.NDArray[DType.float64](nm.Shape(size, 2))
    for row in range(size):
        var i = start + row
        X[nm.Item(row, 0)] = Float64(3 * (i % 3) + i % 11) / 4.0
        X[nm.Item(row, 1)] = Float64(2 * (i % 3) + (i * i) % 17) / 4.0
    return X^


def labels(start: Int, size: Int) -> List[String]:
    var classes = ["éland", "ant", "yak"]
    var target = List[String](capacity=size)
    for i in range(start, start + size):
        target.append(classes[i % 3].copy())
    return target^


def report[E: ClassifierClasses & Deinitable](
    name: String, model: CalibratedStringClassifierCV[E],
    X: nm.NDArray[DType.float64], y: StringTarget,
) raises:
    var classes = model.get_classes()
    assert_equal(classes.values(), ["ant", "yak", "éland"])
    classes.set(0, "other")
    assert_equal(model.get_classes().get(0), "ant")
    assert_equal(clone(model).__sklearn_is_fitted__(), False)
    var proba = model.predict_proba(X)
    var predicted = model.predict(X)
    assert_equal(proba.shape, nm.Shape(y.rows(), 3))
    print(name, model.score(X, y))
    for i in range(X.shape[0]):
        print(predicted.get(i), proba.item(i, 0), proba.item(i, 1), proba.item(i, 2))


def check_archive[Schema: ModelSchema, E: ClassifierClasses & Deinitable](
    model: CalibratedStringClassifierCV[E], X: nm.NDArray[DType.float64],
) raises:
    var data = dumps(Schema.encode(rebind[Schema.Model](model)))
    var restored = rebind_var[type_of(model)](Schema.decode(loads(data)))
    assert_equal(dumps(Schema.encode(rebind[Schema.Model](restored))), data)
    assert_equal(restored.get_classes().values(), model.get_classes().values())
    assert_equal(restored.predict(X).values(), model.predict(X).values())
    assert_equal(clone(restored).__sklearn_is_fitted__(), False)
    var expected = model.predict_proba(X)
    var actual = restored.predict_proba(X)
    assert_equal(actual.shape, expected.shape)
    for row in range(X.shape[0]):
        for col in range(expected.shape[1]):
            assert_equal(actual.item(row, col), expected.item(row, col))


def check_additional_archives(
    X: nm.NDArray[DType.float64], y: StringTarget, query: nm.NDArray[DType.float64],
) raises:
    var base_lda = LinearDiscriminantAnalysis[dtype=DType.float32, L=String]()
    _ = base_lda.fit(X.astype[DType.float32](), y.values())
    var frozen_lda = CalibratedStringClassifierCV(FrozenEstimator(base_lda^), cv=3)
    _ = frozen_lda.fit(X, y)
    check_archive[CalibratedFrozenStringLDASchema[DType.float32], _](frozen_lda, query)

    var qda = CalibratedStringClassifierCV(QuadraticDiscriminantAnalysis[L=String](), cv=3)
    _ = qda.fit(X, y)
    check_archive[CalibratedStringQDASchema[], _](qda, query)

    var base_linear = LinearSVC[String](random_state=0)
    _ = base_linear.fit(X, y.values())
    var frozen_linear = CalibratedStringClassifierCV(FrozenEstimator(base_linear^), cv=3)
    _ = frozen_linear.fit(X, y)
    check_archive[CalibratedFrozenStringLinearSVCSchema, _](frozen_linear, query)

    var base_svc = SVC[String]()
    _ = base_svc.fit(X, y.values())
    var frozen_svc = CalibratedStringClassifierCV(FrozenEstimator(base_svc^), cv=3)
    _ = frozen_svc.fit(X, y)
    check_archive[CalibratedFrozenStringSVCSchema, _](frozen_svc, query)


def check_svc_file(
    X: nm.NDArray[DType.float64], y: StringTarget, query: nm.NDArray[DType.float64],
) raises:
    var path = String("builds/calibration-string-svc-model.moxie")
    comptime Schema = CalibratedStringSVCSchema
    var model = Schema.Model(SVC[String](kernel="linear"), cv=3)
    save_model[Schema](model, path)
    var restored = load_model[Schema](path)
    assert_equal(restored.__sklearn_is_fitted__(), False)
    assert_equal(restored.get_params().estimator.estimator().kernel, "linear")
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(query)
    _ = restored.fit(X, y).set_score_request(sample_weight="evaluation_weights")
    var params = restored.get_params()
    params.method = "temperature"
    _ = restored.set_params(params)
    save_model[Schema](restored, path)
    var fitted = load_model[Schema](path)
    assert_equal(fitted.get_params().method, "temperature")
    assert_equal(
        fitted.get_metadata_routing().score.requested_name().value(), "evaluation_weights",
    )
    assert_equal(fitted._model.calibrated_classifiers_[0].method, "sigmoid")

    var archive = Schema.encode(restored)
    assert_equal(dumps(Schema.encode(fitted)), dumps(archive))
    with assert_raises(contains="unsupported estimator type"):
        _ = CalibratedStringLinearSVCSchema.decode(archive)
    assert_equal(restored.get_classes().get(0), "ant")
    # The manifest starts with the class count and the first label's byte length.
    # Change "ant" to "aat" while preserving UTF-8 and sorted class order.
    archive.manifest[17] = 97
    with assert_raises(contains="previously unseen label"):
        _ = Schema.decode(archive)


def main() raises:
    var X = features(0, 48)
    var y = StringTarget(labels(0, 48))
    var query = features(48, 15)
    var expected = StringTarget(labels(48, 15))

    var lda = CalibratedStringClassifierCV(LinearDiscriminantAnalysis[L=String](), cv=3)
    with assert_raises():
        _ = lda.get_classes()
    _ = lda.fit(X, y)
    var before = lda.predict_proba(query)
    _ = lda.fit(X, StringTarget(labels(0, 48), 48, 1))
    var after = lda.predict_proba(query)
    for i in range(15):
        for j in range(3):
            assert_equal(after.item(i, j), before.item(i, j))
    report("lda", lda, query, expected)
    check_archive[CalibratedStringLDASchema[], _](lda, query)

    var original_predictions = lda.predict(query)
    var renamed = List[String](capacity=y.rows())
    for i in range(y.rows()):
        renamed.append("new " + y.get(i))
    _ = lda.fit(X, StringTarget(renamed))
    assert_equal(lda.get_classes().values(), ["new ant", "new yak", "new éland"])
    var renamed_predictions = lda.predict(query)
    for i in range(query.shape[0]):
        assert_equal(renamed_predictions.get(i), "new " + original_predictions.get(i))

    var base = QuadraticDiscriminantAnalysis[dtype=DType.float32, L=String]()
    _ = base.fit(features(0, 24).astype[DType.float32](), labels(0, 24))
    var qda = CalibratedStringClassifierCV(FrozenEstimator(base^), method="isotonic", cv=3)
    _ = qda.fit(features(24, 24).astype[DType.float32](), StringTarget(labels(24, 24)))
    assert_equal(len(qda._model.calibrated_classifiers_), 1)
    report("qda", qda, query, expected)
    check_archive[CalibratedFrozenStringQDASchema[DType.float32], _](qda, query)

    var weights = nm.NDArray[DType.float64](nm.Shape(48))
    for i in range(48):
        weights[nm.Item(i)] = Float64(1 + i % 5)
    var linear = CalibratedStringClassifierCV(
        LinearSVC[String](random_state=0, tol=1e-10), cv=3, ensemble=False,
    )
    _ = linear.fit(X, y, sample_weight=weights)
    report("linear_svc", linear, query, expected)
    check_archive[CalibratedStringLinearSVCSchema, _](linear, query)

    var svc = CalibratedStringClassifierCV(SVC[String](), method="temperature", cv=3)
    _ = svc.fit(X, y)
    report("svc", svc, query, expected)
    check_archive[CalibratedStringSVCSchema, _](svc, query)
    var ovo = CalibratedStringClassifierCV(SVC[String](decision_function_shape="ovo"), cv=3)
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = ovo.fit(X, y)

    check_additional_archives(X, y, query)
    check_svc_file(X, y, query)
