# SPDX-License-Identifier: BSD-3-Clause
"""Fitted and unfitted native files for built-in calibration adapters."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from std.utils import Variant
from moxie.base import clone
from moxie.compose._table import ColumnTable
from moxie.calibration import (
    CalibratedClassifierCV,
    CalibrationCV,
    CalibrationEstimator,
    CalibrationSplit,
    ClassifierCalibrationAdapter,
    adapt_classifier,
)
from moxie.calibration_serialization import (
    CalibratedBernoulliNBClassifierCVSchema,
    CalibratedCategoricalNBClassifierCVSchema,
    CalibratedClassifierCVSchema,
    CalibratedComplementNBClassifierCVSchema,
    CalibratedFrozenBernoulliNBClassifierCVSchema,
    CalibratedFrozenCategoricalNBClassifierCVSchema,
    CalibratedFrozenComplementNBClassifierCVSchema,
    CalibratedFrozenGaussianNBClassifierCVSchema,
    CalibratedFrozenGaussianNBFloat32ClassifierCVSchema,
    CalibratedFrozenLDAClassifierCVSchema,
    CalibratedFrozenLinearSVCClassifierCVSchema,
    CalibratedFrozenLinearSVCSchema,
    CalibratedFrozenMultinomialNBClassifierCVSchema,
    CalibratedFrozenMultinomialNBFloat32ClassifierCVSchema,
    CalibratedFrozenQDAClassifierCVSchema,
    CalibratedFrozenSVCClassifierCVSchema,
    CalibratedGaussianNBClassifierCVSchema,
    CalibratedGaussianNBFloat32ClassifierCVSchema,
    CalibratedLDAClassifierCVSchema,
    CalibratedLinearSVCSchema,
    CalibratedMultinomialNBClassifierCVSchema,
    CalibratedQDAClassifierCVSchema,
    CalibratedSVCClassifierCVSchema,
)
from moxie.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    NoCovarianceEstimator,
    QuadraticDiscriminantAnalysis,
)
from moxie.frozen import FrozenEstimator
from moxie.model_selection import KFold, LeaveOneOut, StratifiedKFold
from moxie.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from moxie.serialization import (
    ModelArchive, ModelSchema, dumps, loads, load_model, save_model,
)
from moxie.svm import LinearSVC, SVC

comptime Schema = CalibratedClassifierCVSchema
comptime Dense = nm.NDArray[DType.float64]


def assert_bad(archive: ModelArchive, expected: String) raises:
    with assert_raises(contains=expected):
        _ = Schema.decode(loads(dumps(archive)))


def assert_equal_predictions[E: CalibrationEstimator](
    original: CalibratedClassifierCV[E], restored: CalibratedClassifierCV[E],
    X: Dense, y: Dense,
) raises:
    var expected = original.predict_proba(X)
    var actual = restored.predict_proba(X)
    assert_equal(actual.shape[0], expected.shape[0])
    assert_equal(actual.shape[1], expected.shape[1])
    for i in range(expected.shape[0]):
        for j in range(expected.shape[1]):
            assert_equal(actual.item(i, j), expected.item(i, j))
    var actual_labels = restored.predict(X)
    var expected_labels = original.predict(X)
    for i in range(actual_labels.size):
        assert_equal(actual_labels.item(i), expected_labels.item(i))
    assert_equal(restored.score(X, y), original.score(X, y))


def test_svc(X: Dense, y: Dense) raises:
    comptime SVCSchema = CalibratedSVCClassifierCVSchema
    var file = "builds/calibration-svc-model.moxie"
    var model = CalibratedClassifierCV(
        adapt_classifier(SVC(C=0.5, random_state=3)),
        cv=3, method="temperature", ensemble=False,
    )
    save_model[SVCSchema](model, file)
    var unfitted = load_model[SVCSchema](file)
    assert_false(unfitted.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.predict(X)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = load_model[Schema](file)

    _ = model.fit(X, y)
    _ = model.set_params(estimator=adapt_classifier(SVC(C=2.0, random_state=7)))
    save_model[SVCSchema](model, file)
    var restored = load_model[SVCSchema](file)
    assert_equal(restored.estimator.estimator().C, 2.0)
    assert_equal(restored.calibrated_classifiers_[0].estimator.estimator().C, 0.5)
    assert_equal_predictions(model, restored, X, y)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var bad = SVCSchema.encode(restored)
    bad.payloads[len(bad.payloads) - 1].name = "fold/0/estimator/unknown"
    with assert_raises(contains="ModelSchemaError"):
        _ = SVCSchema.decode(loads(dumps(bad)))

    _ = restored.fit(X, y)
    _ = model.fit(X, y)
    assert_equal(restored.calibrated_classifiers_[0].estimator.estimator().C, 2.0)
    assert_equal_predictions(model, restored, X, y)

    var ovo = CalibratedClassifierCV(
        adapt_classifier(SVC(decision_function_shape="ovo")), cv=3,
    )
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = ovo.fit(X, y)


def check_unfitted[E: CalibrationEstimator, //, Schema: ModelSchema](
    model: CalibratedClassifierCV[E], X: Dense,
) raises where Schema.Model == CalibratedClassifierCV[E]:
    var archive = Schema.encode(rebind[Schema.Model](model))
    var restored = rebind_var[CalibratedClassifierCV[E]](
        Schema.decode(loads(dumps(archive)))
    )
    assert_false(restored.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = restored.predict(X)
    assert_equal(dumps(Schema.encode(rebind[Schema.Model](restored))), dumps(archive))


def test_frozen_linear_svc(X: Dense, y: Dense) raises:
    comptime FrozenSchema = CalibratedFrozenLinearSVCClassifierCVSchema
    var model = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(LinearSVC(random_state=0))), cv=3,
    )
    check_unfitted[FrozenSchema](model, X)
    var empty = FrozenSchema.decode(loads(dumps(FrozenSchema.encode(model))))
    assert_true(empty.estimator.is_frozen())
    with assert_raises(contains="NotFittedError"):
        _ = empty.fit(X, y)

    var labels = List[Float64](capacity=y.size)
    for i in range(y.size):
        labels.append(y.item(i))
    var base = LinearSVC(C=0.5, dual=False, random_state=0)
    _ = base.fit(X, labels)
    _ = model.set_params(estimator=adapt_classifier(FrozenEstimator(base^)))
    check_unfitted[FrozenSchema](model, X)
    var prefit = FrozenSchema.decode(loads(dumps(FrozenSchema.encode(model))))
    _ = prefit.fit(X, y)
    _ = model.fit(X, y)
    assert_equal_predictions(model, prefit, X, y)

    var replacement = LinearSVC(C=2.0, dual=False, random_state=0)
    _ = replacement.fit(X, labels)
    _ = model.set_params(
        estimator=adapt_classifier(FrozenEstimator(replacement^)), method="isotonic",
    )
    var file = "builds/calibration-frozen-linear-svc-model.moxie"
    save_model[FrozenSchema](model, file)
    var restored = load_model[FrozenSchema](file)
    assert_equal(restored.method, "isotonic")
    assert_equal(restored.estimator.estimator().estimator().C, 2.0)
    assert_equal(len(restored.calibrated_classifiers_), 1)
    ref pair = restored.calibrated_classifiers_[0]
    assert_equal(pair.method, "sigmoid")
    assert_equal(pair.estimator.estimator().estimator().C, 0.5)
    assert_equal_predictions(model, restored, X, y)

    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_true(cloned.estimator.is_frozen())
    _ = cloned.fit(X, y)
    assert_equal(cloned.calibrated_classifiers_[0].method, "isotonic")
    assert_equal(cloned.calibrated_classifiers_[0].estimator.estimator().estimator().C, 2.0)
    assert_equal_predictions(model, restored, X, y)

    var malformed = FrozenSchema.encode(restored)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = Schema.decode(loads(dumps(malformed)))
    for i in range(len(malformed.payloads)):
        if malformed.payloads[i].name == "fold/0/estimator/coef_":
            malformed.payloads[i].name = "fold/0/estimator/unknown"
            break
    with assert_raises(contains="ModelFormatError: missing array coef_"):
        _ = FrozenSchema.decode(loads(dumps(malformed)))

    def read_classes(model: FrozenEstimator[LinearSVC[]]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(FrozenEstimator(LinearSVC()), read_classes, "LinearSVC")
    )
    with assert_raises(contains="requires the built-in frozen LinearSVC adapter"):
        _ = FrozenSchema.encode(custom)


def test_typed_linear_svc(X: Dense, y: Dense) raises:
    comptime IntSchema = CalibratedLinearSVCSchema[Int]
    comptime FrozenIntSchema = CalibratedFrozenLinearSVCSchema[Int]
    var model = CalibratedClassifierCV(
        adapt_classifier(LinearSVC[Int](C=0.5, dual=False, random_state=0)),
        cv=3,
    )
    check_unfitted[IntSchema](model, X)
    _ = model.fit(X, y)
    var archive = dumps(IntSchema.encode(model))
    var restored = IntSchema.decode(loads(archive))
    assert_equal_predictions(model, restored, X, y)
    assert_equal(restored.calibrated_classifiers_[0].estimator.estimator().classes_, [0, 1, 2])
    with assert_raises(contains="LinearSVC label type mismatch"):
        _ = Schema.decode(loads(archive))

    var frozen = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(
            restored.calibrated_classifiers_[0].estimator.estimator().copy()
        )),
        cv=3,
    )
    check_unfitted[FrozenIntSchema](frozen, X)
    _ = frozen.fit(X, y)
    var frozen_archive = dumps(FrozenIntSchema.encode(frozen))
    var frozen_restored = FrozenIntSchema.decode(loads(frozen_archive))
    assert_equal_predictions(frozen, frozen_restored, X, y)
    assert_equal(dumps(FrozenIntSchema.encode(frozen_restored)), frozen_archive)
    assert_true(clone(frozen_restored).estimator.__sklearn_is_fitted__())
    with assert_raises(contains="LinearSVC label type mismatch"):
        _ = CalibratedFrozenLinearSVCClassifierCVSchema.decode(loads(frozen_archive))


def test_frozen_svc(X: Dense, y: Dense) raises:
    comptime FrozenSchema = CalibratedFrozenSVCClassifierCVSchema
    var model = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(SVC())), cv=3,
    )
    check_unfitted[FrozenSchema](model, X)
    var empty = FrozenSchema.decode(loads(dumps(FrozenSchema.encode(model))))
    assert_true(empty.estimator.is_frozen())
    with assert_raises(contains="NotFittedError"):
        _ = empty.fit(X, y)

    var labels = List[Float64](capacity=y.size)
    for i in range(y.size):
        labels.append(y.item(i))
    var base = SVC(C=0.5)
    _ = base.fit(X, labels)
    _ = model.set_params(estimator=adapt_classifier(FrozenEstimator(base^)))
    check_unfitted[FrozenSchema](model, X)
    var prefit = FrozenSchema.decode(loads(dumps(FrozenSchema.encode(model))))
    assert_true(prefit.estimator.__sklearn_is_fitted__())
    _ = prefit.fit(X, y)
    _ = model.fit(X, y)
    assert_equal_predictions(model, prefit, X, y)

    var replacement = SVC(C=2.0, kernel="linear")
    _ = replacement.fit(X, labels)
    _ = model.set_params(
        estimator=adapt_classifier(FrozenEstimator(replacement^)), method="isotonic",
    )
    var file = "builds/calibration-frozen-svc-model.moxie"
    save_model[FrozenSchema](model, file)
    var restored = load_model[FrozenSchema](file)
    assert_equal(restored.method, "isotonic")
    assert_equal(restored.estimator.estimator().estimator().C, 2.0)
    assert_equal(len(restored.calibrated_classifiers_), 1)
    ref pair = restored.calibrated_classifiers_[0]
    assert_equal(pair.method, "sigmoid")
    assert_equal(pair.estimator.estimator().estimator().C, 0.5)
    assert_equal_predictions(model, restored, X, y)
    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_true(cloned.estimator.__sklearn_is_fitted__())
    _ = cloned.fit(X, y)
    assert_equal(cloned.calibrated_classifiers_[0].method, "isotonic")
    assert_equal(cloned.calibrated_classifiers_[0].estimator.estimator().estimator().C, 2.0)
    assert_equal_predictions(model, restored, X, y)

    var malformed = FrozenSchema.encode(restored)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedSVCClassifierCVSchema.decode(loads(dumps(malformed)))
    malformed.payloads[len(malformed.payloads) - 1].name = "unexpected"
    with assert_raises(contains="unexpected calibration child array"):
        _ = FrozenSchema.decode(loads(dumps(malformed)))

    def custom_classes(estimator: FrozenEstimator[SVC[]]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(FrozenEstimator(SVC()), custom_classes, "SVC")
    )
    with assert_raises(contains="requires the built-in frozen SVC adapter"):
        _ = FrozenSchema.encode(custom)

    var ovo = SVC(decision_function_shape="ovo")
    _ = ovo.fit(X, labels)
    var unsupported = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(ovo^)), cv=3,
    )
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = unsupported.fit(X, y)


def test_discriminant_configuration(X: Dense) raises:
    var lda = CalibratedClassifierCV(
        adapt_classifier(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        method="temperature", cv=3,
    )
    check_unfitted[CalibratedLDAClassifierCVSchema](lda, X)
    var qda = CalibratedClassifierCV(
        adapt_classifier(QuadraticDiscriminantAnalysis(reg_param=0.25, store_covariance=True)),
        method="isotonic", cv=3,
    )
    check_unfitted[CalibratedQDAClassifierCVSchema](qda, X)
    var archive = CalibratedLDAClassifierCVSchema.encode(lda)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedQDAClassifierCVSchema.decode(loads(dumps(archive)))

    var unsupported_lda = CalibratedClassifierCV(
        adapt_classifier(
            LinearDiscriminantAnalysis(covariance_estimator=NoCovarianceEstimator())
        ),
    )
    with assert_raises(contains="requires covariance_estimator=None"):
        _ = CalibratedLDAClassifierCVSchema.encode(unsupported_lda)

    var unsupported_qda = CalibratedClassifierCV(
        adapt_classifier(
            QuadraticDiscriminantAnalysis(covariance_estimator=NoCovarianceEstimator())
        ),
    )
    with assert_raises(contains="requires covariance_estimator=None"):
        _ = CalibratedQDAClassifierCVSchema.encode(unsupported_qda)


def test_frozen_discriminants(X: Dense, y: Dense) raises:
    comptime LDASchema = CalibratedFrozenLDAClassifierCVSchema
    comptime QDASchema = CalibratedFrozenQDAClassifierCVSchema
    var lda = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(LinearDiscriminantAnalysis())),
        cv=3,
    )
    check_unfitted[LDASchema](lda, X)
    var empty = LDASchema.decode(loads(dumps(LDASchema.encode(lda))))
    assert_true(empty.estimator.is_frozen())
    assert_false(empty.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = empty.fit(X, y)

    var labels = List[Int](capacity=y.size)
    for i in range(y.size):
        labels.append(Int(y.item(i)))
    var fitted_lda = LinearDiscriminantAnalysis(store_covariance=True)
    _ = fitted_lda.fit(X, labels)
    _ = lda.set_params(estimator=adapt_classifier(FrozenEstimator(fitted_lda^)))
    var prefit_lda = LDASchema.decode(loads(dumps(LDASchema.encode(lda))))
    assert_false(prefit_lda.__sklearn_is_fitted__())
    assert_true(prefit_lda.estimator.__sklearn_is_fitted__())
    _ = prefit_lda.fit(X, y)
    _ = lda.fit(X, y)
    assert_equal_predictions(lda, prefit_lda, X, y)
    _ = lda.set_params(
        estimator=adapt_classifier(FrozenEstimator(LinearDiscriminantAnalysis())),
        method="isotonic",
    )
    var lda_file = "builds/calibration-frozen-lda-model.moxie"
    save_model[LDASchema](lda, lda_file)
    var restored_lda = load_model[LDASchema](lda_file)
    assert_false(restored_lda.estimator.__sklearn_is_fitted__())
    assert_equal(restored_lda.method, "isotonic")
    assert_equal(len(restored_lda.calibrated_classifiers_), 1)
    ref pair = restored_lda.calibrated_classifiers_[0]
    assert_true(pair.estimator.is_frozen())
    assert_true(pair.estimator.estimator().estimator().store_covariance)
    assert_equal(pair.method, "sigmoid")
    assert_equal_predictions(lda, restored_lda, X, y)

    var malformed = LDASchema.encode(restored_lda)
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = QDASchema.decode(loads(dumps(malformed)))
    malformed.payloads[len(malformed.payloads) - 1].name = "unexpected"
    with assert_raises(contains="unexpected calibration child array"):
        _ = LDASchema.decode(loads(dumps(malformed)))

    var fitted_qda = QuadraticDiscriminantAnalysis(
        reg_param=0.25, store_covariance=True,
    )
    _ = fitted_qda.fit(X, labels)
    var qda = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(fitted_qda^)), method="isotonic", cv=3,
    )
    check_unfitted[QDASchema](qda, X)
    _ = qda.fit(X, y)
    var qda_file = "builds/calibration-frozen-qda-model.moxie"
    save_model[QDASchema](qda, qda_file)
    var restored_qda = load_model[QDASchema](qda_file)
    assert_equal(restored_qda.estimator.estimator().estimator().reg_param, 0.25)
    assert_true(restored_qda.estimator.estimator().estimator().store_covariance)
    assert_equal_predictions(qda, restored_qda, X, y)

    def custom_classes(estimator: FrozenEstimator[QuadraticDiscriminantAnalysis[]]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(
            FrozenEstimator(QuadraticDiscriminantAnalysis()), custom_classes, "QDA",
        )
    )
    with assert_raises(contains="requires the built-in frozen QDA adapter"):
        _ = QDASchema.encode(custom)


def test_frozen_gaussian[dtype: DType, FrozenSchema: ModelSchema](
    X: Dense, y: Dense, file: String,
) raises where FrozenSchema.Model == CalibratedClassifierCV[
    ClassifierCalibrationAdapter[FrozenEstimator[GaussianNB[dtype=dtype]]]
]:
    comptime Base = GaussianNB[dtype=dtype]
    comptime Model = CalibratedClassifierCV[
        ClassifierCalibrationAdapter[FrozenEstimator[Base]]
    ]
    var model = CalibratedClassifierCV(
        adapt_classifier(FrozenEstimator(Base())), method="sigmoid", cv=3,
    )
    check_unfitted[FrozenSchema](model, X)
    var empty = rebind_var[Model](
        FrozenSchema.decode(FrozenSchema.encode(rebind[FrozenSchema.Model](model)))
    )
    assert_true(empty.estimator.is_frozen())
    assert_false(empty.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = empty.fit(X, y)

    var labels = List[Int](capacity=y.size)
    for i in range(y.size):
        labels.append(Int(y.item(i)))
    var features = X.astype[dtype]()
    var prefit = Base(var_smoothing=0.1)
    _ = prefit.fit(features, labels)
    _ = model.set_params(estimator=adapt_classifier(FrozenEstimator(prefit^)))
    check_unfitted[FrozenSchema](model, X)
    var prefit_archive = FrozenSchema.encode(rebind[FrozenSchema.Model](model))
    var restored_prefit = rebind_var[Model](
        FrozenSchema.decode(loads(dumps(prefit_archive)))
    )
    assert_true(restored_prefit.estimator.is_frozen())
    assert_true(restored_prefit.estimator.__sklearn_is_fitted__())
    _ = model.fit(X, y)
    _ = restored_prefit.fit(X, y)
    assert_equal_predictions(model, restored_prefit, X, y)

    var replacement = Base(var_smoothing=0.01)
    _ = replacement.fit(features, labels)
    _ = model.set_params(
        estimator=adapt_classifier(FrozenEstimator(replacement^)),
        method="isotonic",
    )
    save_model[FrozenSchema](rebind[FrozenSchema.Model](model), file)
    var restored = rebind_var[Model](load_model[FrozenSchema](file))
    assert_equal(restored.ensemble[String], "auto")
    assert_equal(restored.method, "isotonic")
    assert_equal(restored.estimator.estimator().estimator().var_smoothing, 0.01)
    assert_equal(len(restored.calibrated_classifiers_), 1)
    ref pair = restored.calibrated_classifiers_[0]
    assert_true(pair.estimator.is_frozen())
    assert_equal(pair.method, "sigmoid")
    assert_equal(pair.estimator.estimator().estimator().var_smoothing, 0.1)
    assert_equal_predictions(model, restored, X, y)

    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_true(cloned.estimator.is_frozen())
    assert_true(cloned.estimator.__sklearn_is_fitted__())
    _ = cloned.fit(X, y)
    assert_equal(len(cloned.calibrated_classifiers_), 1)
    assert_equal(cloned.calibrated_classifiers_[0].method, "isotonic")
    assert_equal(cloned.calibrated_classifiers_[0].estimator.estimator().estimator().var_smoothing, 0.01)
    assert_equal(restored.calibrated_classifiers_[0].method, "sigmoid")

    var archive = FrozenSchema.encode(rebind[FrozenSchema.Model](restored))
    comptime if dtype == DType.float64:
        assert_equal(
            archive.type_id, "moxie.calibration.CalibratedClassifierCV.FrozenGaussianNB"
        )
    with assert_raises(contains="unsupported estimator type or state schema"):
        comptime if dtype == DType.float32:
            _ = CalibratedFrozenGaussianNBClassifierCVSchema.decode(loads(dumps(archive)))
        else:
            _ = CalibratedFrozenGaussianNBFloat32ClassifierCVSchema.decode(loads(dumps(archive)))
    archive.payloads[len(archive.payloads) - 1].name = "fold/0/estimator/unknown"
    with assert_raises(contains="ModelFormatError: missing array var_"):
        _ = rebind_var[Model](FrozenSchema.decode(loads(dumps(archive))))

    def classes(estimator: FrozenEstimator[Base]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(FrozenEstimator(Base()), classes, "GaussianNB")
    )
    with assert_raises(contains="requires the built-in frozen GaussianNB adapter"):
        _ = FrozenSchema.encode(rebind[FrozenSchema.Model](custom))


def check_frozen_count[E: CalibrationEstimator, //, FrozenSchema: ModelSchema](
    empty_adapter: E, prefit_adapter: E, X: Dense, y: Dense, file: String,
) raises where FrozenSchema.Model == CalibratedClassifierCV[E]:
    var model = CalibratedClassifierCV(empty_adapter.copy(), cv=3)
    check_unfitted[FrozenSchema](model, X)
    var empty = rebind_var[CalibratedClassifierCV[E]](
        FrozenSchema.decode(FrozenSchema.encode(rebind[FrozenSchema.Model](model)))
    )
    assert_true(empty.estimator.is_frozen())
    assert_false(empty.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = empty.fit(X, y)

    _ = model.set_params(estimator=prefit_adapter.copy())
    save_model[FrozenSchema](rebind[FrozenSchema.Model](model), file)
    var restored_prefit = rebind_var[CalibratedClassifierCV[E]](
        load_model[FrozenSchema](file)
    )
    assert_false(restored_prefit.__sklearn_is_fitted__())
    assert_true(restored_prefit.estimator.is_frozen())
    assert_true(restored_prefit.estimator.__sklearn_is_fitted__())
    _ = restored_prefit.fit(X, y)
    _ = model.fit(X, y)
    assert_equal_predictions(model, restored_prefit, X, y)

    _ = model.set_params(estimator=empty_adapter.copy(), method="isotonic")
    save_model[FrozenSchema](rebind[FrozenSchema.Model](model), file)
    var restored = rebind_var[CalibratedClassifierCV[E]](
        load_model[FrozenSchema](file)
    )
    assert_true(restored.estimator.is_frozen())
    assert_false(restored.estimator.__sklearn_is_fitted__())
    assert_equal(restored.method, "isotonic")
    assert_equal(len(restored.calibrated_classifiers_), 1)
    ref fold = restored.calibrated_classifiers_[0]
    assert_true(fold.estimator.is_frozen())
    assert_true(fold.estimator.__sklearn_is_fitted__())
    assert_equal(fold.method, "sigmoid")
    assert_equal_predictions(model, restored, X, y)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var malformed = FrozenSchema.encode(rebind[FrozenSchema.Model](restored))
    malformed.payloads[len(malformed.payloads) - 1].name = "unexpected"
    with assert_raises(contains="unexpected calibration child array"):
        _ = rebind_var[CalibratedClassifierCV[E]](
            FrozenSchema.decode(loads(dumps(malformed)))
        )


def test_frozen_counts(X: Dense, y: Dense) raises:
    var labels = List[Int](capacity=y.size)
    var categories = Dense(nm.Shape(y.size, 2))
    for i in range(y.size):
        labels.append(Int(y.item(i)))
        categories[nm.Item(i, 0)] = y.item(i)
        categories[nm.Item(i, 1)] = Float64(i % 2)

    var multinomial = MultinomialNB(alpha=0.25)
    var signed_weights = List[Float64](length=y.size, fill=1.0)
    signed_weights[0] = -0.25
    _ = multinomial.fit(X, labels, sample_weight=signed_weights^)
    check_frozen_count[CalibratedFrozenMultinomialNBClassifierCVSchema](
        adapt_classifier(FrozenEstimator(MultinomialNB())),
        adapt_classifier(FrozenEstimator(multinomial^)),
        X, y, "builds/calibration-frozen-multinomial-model.moxie",
    )
    comptime Float32Multinomial = MultinomialNB[dtype=DType.float32]
    var multinomial32 = Float32Multinomial(alpha=0.25)
    _ = multinomial32.fit(X.astype[DType.float32](), labels)
    check_frozen_count[CalibratedFrozenMultinomialNBFloat32ClassifierCVSchema](
        adapt_classifier(FrozenEstimator(Float32Multinomial())),
        adapt_classifier(FrozenEstimator(multinomial32^)),
        X, y, "builds/calibration-frozen-multinomial-float32-model.moxie",
    )
    var complement = ComplementNB(alpha=0.25, norm=True)
    _ = complement.fit(X, labels)
    check_frozen_count[CalibratedFrozenComplementNBClassifierCVSchema](
        adapt_classifier(FrozenEstimator(ComplementNB())),
        adapt_classifier(FrozenEstimator(complement^)),
        X, y, "builds/calibration-frozen-complement-model.moxie",
    )
    var bernoulli = BernoulliNB(alpha=0.25, binarize=0.75)
    _ = bernoulli.fit(X, labels)
    check_frozen_count[CalibratedFrozenBernoulliNBClassifierCVSchema](
        adapt_classifier(FrozenEstimator(BernoulliNB())),
        adapt_classifier(FrozenEstimator(bernoulli^)),
        X, y, "builds/calibration-frozen-bernoulli-model.moxie",
    )
    var categorical = CategoricalNB(min_categories_values=List[Int]([4, 3]))
    _ = categorical.fit(categories, labels)
    check_frozen_count[CalibratedFrozenCategoricalNBClassifierCVSchema](
        adapt_classifier(FrozenEstimator(CategoricalNB())),
        adapt_classifier(FrozenEstimator(categorical^)),
        categories, y, "builds/calibration-frozen-categorical-model.moxie",
    )

    def read_classes(estimator: FrozenEstimator[MultinomialNB[]]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(
            FrozenEstimator(MultinomialNB()), read_classes, "MultinomialNB",
        )
    )
    with assert_raises(contains="requires the built-in frozen MultinomialNB adapter"):
        _ = CalibratedFrozenMultinomialNBClassifierCVSchema.encode(custom)


def test_gaussian[dtype: DType, GSchema: ModelSchema](
    X: Dense, y: Dense, file: String,
) raises where GSchema.Model == CalibratedClassifierCV[
    ClassifierCalibrationAdapter[GaussianNB[dtype=dtype]]
]:
    comptime Base = GaussianNB[dtype=dtype]
    comptime Model = CalibratedClassifierCV[ClassifierCalibrationAdapter[Base]]
    var priors: List[Float64] = [0.2, 0.3, 0.5]
    var model = CalibratedClassifierCV(
        adapt_classifier(Base(priors=priors^, var_smoothing=0.1)),
        method="sigmoid", cv=3, ensemble=True,
    )
    check_unfitted[GSchema](model, X)
    _ = model.fit(X, y)
    _ = model.set_params(
        estimator=adapt_classifier(Base(var_smoothing=0.01)),
        method="temperature",
    )
    save_model[GSchema](rebind[GSchema.Model](model), file)
    var restored = rebind_var[Model](load_model[GSchema](file))
    with assert_raises(contains="unsupported estimator type or state schema"):
        comptime if dtype == DType.float32:
            _ = load_model[CalibratedGaussianNBClassifierCVSchema](file)
        else:
            _ = load_model[CalibratedGaussianNBFloat32ClassifierCVSchema](file)
    assert_equal(restored.estimator.estimator().var_smoothing, 0.01)
    assert_equal(restored.calibrated_classifiers_[0].estimator.estimator().var_smoothing, 0.1)
    assert_equal(restored.calibrated_classifiers_[0].method, "sigmoid")
    assert_equal_predictions(model, restored, X, y)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var malformed = GSchema.encode(rebind[GSchema.Model](restored))
    for ref payload in malformed.payloads:
        if payload.name == "fold/0/estimator/theta_":
            payload.name = "fold/0/estimator/unknown"
    with assert_raises(contains="theta_"):
        _ = rebind_var[Model](GSchema.decode(loads(dumps(malformed))))

    _ = restored.fit(X, y)
    _ = model.fit(X, y)
    assert_equal(restored.calibrated_classifiers_[0].estimator.estimator().var_smoothing, 0.01)
    assert_equal(restored.calibrated_classifiers_[0].method, "temperature")
    assert_equal_predictions(model, restored, X, y)

    def read_classes(model: Base) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(Base(), read_classes, "GaussianNB")
    )
    with assert_raises(contains="requires the built-in GaussianNB adapter"):
        _ = GSchema.encode(rebind[GSchema.Model](custom))


def test_lda_fold_fit_warnings(X: Dense, y: Dense) raises:
    comptime LdaSchema = CalibratedLDAClassifierCVSchema
    var priors: List[Float64] = [1.0, 1.0, 1.0]
    var model = CalibratedClassifierCV(
        adapt_classifier(LinearDiscriminantAnalysis(solver="lsqr", priors=priors^)),
        method="sigmoid", cv=3, ensemble=True,
    )
    _ = model.fit(X, y)
    var archive = LdaSchema.encode(model)
    var restored = LdaSchema.decode(loads(dumps(archive)))
    assert_equal_predictions(model, restored, X, y)
    assert_equal(len(restored.estimator.estimator().fit_warnings), 0)
    assert_equal(len(restored.calibrated_classifiers_), 3)
    for fold in restored.calibrated_classifiers_:
        ref warnings = fold.estimator.estimator().fit_warnings
        assert_equal(len(warnings), 1)
        assert_equal(warnings[0].category, "UserWarning")
        assert_equal(warnings[0].message, "The priors do not sum to 1. Renormalizing")


def test_multinomial(X: Dense, y: Dense) raises:
    comptime MultinomialSchema = CalibratedMultinomialNBClassifierCVSchema
    var file = "builds/calibration-multinomial-model.moxie"
    var smoothing = nm.zeros[DType.float64](nm.Shape(2))
    smoothing[nm.Item(1)] = 0.75
    var priors: List[Float64] = [0.2, 0.3, 0.5]
    var model = CalibratedClassifierCV(
        adapt_classifier(
            MultinomialNB(
                alpha_values=smoothing^, force_alpha=False, class_prior=priors^,
            )
        ),
        cv=3, method="isotonic", ensemble=True,
    )
    check_unfitted[MultinomialSchema](model, X)
    _ = model.fit(X, y)
    _ = model.set_params(
        estimator=adapt_classifier(MultinomialNB(alpha=2.0)),
        method="sigmoid",
    )
    save_model[MultinomialSchema](model, file)
    var restored = load_model[MultinomialSchema](file)
    assert_equal(restored.estimator.estimator().alpha, 2.0)
    ref fitted = restored.calibrated_classifiers_[0].estimator.estimator()
    assert_equal(fitted.alpha_values.value().item(1), 0.75)
    assert_equal(fitted.class_prior.value()[2], 0.5)
    assert_equal(len(fitted.fit_warnings), 1)
    assert_equal(restored.calibrated_classifiers_[0].method, "isotonic")
    assert_equal_predictions(model, restored, X, y)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var archive = MultinomialSchema.encode(restored)
    assert_equal(dumps(archive), dumps(MultinomialSchema.encode(model)))
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedGaussianNBClassifierCVSchema.decode(archive)
    for ref payload in archive.payloads:
        if payload.name == "fold/0/estimator/feature_log_prob_":
            payload.name = "fold/0/estimator/unknown"
    with assert_raises(contains="feature_log_prob_"):
        _ = MultinomialSchema.decode(loads(dumps(archive)))

    _ = restored.fit(X, y)
    _ = model.fit(X, y)
    assert_equal(restored.calibrated_classifiers_[0].estimator.estimator().alpha, 2.0)
    assert_equal(restored.calibrated_classifiers_[0].method, "sigmoid")
    assert_equal_predictions(model, restored, X, y)

    def read_classes(estimator: MultinomialNB[]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(MultinomialNB(), read_classes, "MultinomialNB")
    )
    with assert_raises(contains="requires the built-in MultinomialNB adapter"):
        _ = MultinomialSchema.encode(custom)


def test_complement(X: Dense, y: Dense) raises:
    comptime ComplementSchema = CalibratedComplementNBClassifierCVSchema
    var file = "builds/calibration-complement-model.moxie"
    var model = CalibratedClassifierCV(
        adapt_classifier(ComplementNB(alpha=0.0, force_alpha=False, norm=True)),
        cv=3, method="sigmoid", ensemble=False,
    )
    check_unfitted[ComplementSchema](model, X)
    _ = model.fit(X, y)
    _ = model.set_params(
        estimator=adapt_classifier(ComplementNB(alpha=2.0, norm=False)),
        method="temperature",
    )
    save_model[ComplementSchema](model, file)
    var restored = load_model[ComplementSchema](file)
    assert_equal(restored.estimator.estimator().alpha, 2.0)
    assert_false(restored.estimator.estimator().norm)
    ref fitted = restored.calibrated_classifiers_[0].estimator.estimator()
    assert_true(fitted.norm)
    assert_equal(len(fitted.fit_warnings), 1)
    assert_equal(restored.calibrated_classifiers_[0].method, "sigmoid")
    assert_equal_predictions(model, restored, X, y)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var archive = ComplementSchema.encode(restored)
    assert_equal(dumps(archive), dumps(ComplementSchema.encode(model)))
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedMultinomialNBClassifierCVSchema.decode(archive)
    for ref payload in archive.payloads:
        if payload.name == "fold/0/estimator/feature_all_":
            payload.name = "fold/0/estimator/unknown"
    with assert_raises(contains="feature_all_"):
        _ = ComplementSchema.decode(loads(dumps(archive)))

    _ = restored.fit(X, y)
    _ = model.fit(X, y)
    assert_false(restored.calibrated_classifiers_[0].estimator.estimator().norm)
    assert_equal(restored.calibrated_classifiers_[0].method, "temperature")
    assert_equal_predictions(model, restored, X, y)

    def read_classes(estimator: ComplementNB[]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(ComplementNB(), read_classes, "ComplementNB")
    )
    with assert_raises(contains="requires the built-in ComplementNB adapter"):
        _ = ComplementSchema.encode(custom)


def test_bernoulli(X: Dense, y: Dense) raises:
    comptime BernoulliSchema = CalibratedBernoulliNBClassifierCVSchema
    var file = "builds/calibration-bernoulli-model.moxie"
    var model = CalibratedClassifierCV(
        adapt_classifier(BernoulliNB(alpha=0.0, force_alpha=False, binarize=0.75)),
        cv=3, method="sigmoid", ensemble=True,
    )
    check_unfitted[BernoulliSchema](model, X)
    _ = model.fit(X, y)
    _ = model.set_params(
        estimator=adapt_classifier(BernoulliNB(alpha=2.0, binarize=0.25)),
        method="temperature",
    )
    save_model[BernoulliSchema](model, file)
    var restored = load_model[BernoulliSchema](file)
    assert_equal(restored.estimator.estimator().alpha, 2.0)
    assert_equal(restored.estimator.estimator().binarize.value(), 0.25)
    for fold in restored.calibrated_classifiers_:
        ref fitted = fold.estimator.estimator()
        assert_equal(fitted.binarize.value(), 0.75)
        assert_equal(len(fitted.fit_warnings), 1)
        assert_equal(fold.method, "sigmoid")
    assert_equal_predictions(model, restored, X, y)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var archive = BernoulliSchema.encode(restored)
    assert_equal(dumps(archive), dumps(BernoulliSchema.encode(model)))
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedComplementNBClassifierCVSchema.decode(archive)
    for ref payload in archive.payloads:
        if payload.name == "fold/0/estimator/feature_log_prob_":
            payload.name = "fold/0/estimator/unknown"
    with assert_raises(contains="feature_log_prob_"):
        _ = BernoulliSchema.decode(loads(dumps(archive)))

    _ = restored.fit(X, y)
    _ = model.fit(X, y)
    assert_equal(
        restored.calibrated_classifiers_[0].estimator.estimator().binarize.value(),
        0.25,
    )
    assert_equal(restored.calibrated_classifiers_[0].method, "temperature")
    assert_equal_predictions(model, restored, X, y)

    def read_classes(estimator: BernoulliNB[]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(BernoulliNB(), read_classes, "BernoulliNB")
    )
    with assert_raises(contains="requires the built-in BernoulliNB adapter"):
        _ = BernoulliSchema.encode(custom)


def test_categorical(y: Dense) raises:
    comptime CategoricalSchema = CalibratedCategoricalNBClassifierCVSchema
    var X = Dense(nm.Shape(y.size, 2))
    for i in range(y.size):
        X[nm.Item(i, 0)] = y.item(i)
        X[nm.Item(i, 1)] = Float64(i % 2)

    var model = CalibratedClassifierCV(
        adapt_classifier(CategoricalNB(
            alpha=0.0, force_alpha=False, min_categories_values=List[Int]([4, 3]),
        )),
        cv=3, method="sigmoid", ensemble=True,
    )
    check_unfitted[CategoricalSchema](model, X)
    _ = model.fit(X, y)
    _ = model.set_params(
        estimator=adapt_classifier(CategoricalNB(alpha=0.5, min_categories=5)),
        method="temperature",
    )
    var file = "builds/calibration-categorical-model.moxie"
    save_model[CategoricalSchema](model, file)
    var restored = load_model[CategoricalSchema](file)
    assert_equal(restored.estimator.estimator().min_categories.or_else(0), 5)
    for fold in restored.calibrated_classifiers_:
        ref fitted = fold.estimator.estimator()
        assert_equal(fold.method, "sigmoid")
        assert_equal(fitted.n_categories_.item(0), Int64(4))
        assert_equal(fitted.n_categories_.item(1), Int64(3))
        assert_equal(len(fitted.fit_warnings), 1)
    assert_equal_predictions(model, restored, X, y)
    assert_false(clone(restored).__sklearn_is_fitted__())

    var archive = CategoricalSchema.encode(restored)
    assert_equal(dumps(archive), dumps(CategoricalSchema.encode(model)))
    with assert_raises(contains="unsupported estimator type or state schema"):
        _ = CalibratedBernoulliNBClassifierCVSchema.decode(archive)
    for ref payload in archive.payloads:
        if payload.name == "fold/0/estimator/feature_log_prob_":
            payload.name = "fold/0/estimator/unknown"
    with assert_raises(contains="feature_log_prob_"):
        _ = CategoricalSchema.decode(loads(dumps(archive)))

    _ = restored.fit(X, y)
    _ = model.fit(X, y)
    assert_equal(restored.calibrated_classifiers_[0].method, "temperature")
    assert_equal(
        restored.calibrated_classifiers_[0].estimator.estimator().n_categories_.item(1),
        Int64(5),
    )
    assert_equal_predictions(model, restored, X, y)

    def read_classes(estimator: CategoricalNB[]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(CategoricalNB(), read_classes, "CategoricalNB")
    )
    with assert_raises(contains="requires the built-in CategoricalNB adapter"):
        _ = CategoricalSchema.encode(custom)


def test_cv_configuration() raises:
    var splits: List[CalibrationSplit] = [
        CalibrationSplit([1, 3, 4], [0, 2]),
        CalibrationSplit([0, 2], [1, 3, 4]),
    ]
    var variants: List[CalibrationCV] = [
        None, 7, splits^, KFold(2, shuffle=True, random_state=63),
        StratifiedKFold(3, shuffle=True, random_state=0), LeaveOneOut(),
    ]
    for i in range(len(variants)):
        var model = CalibratedClassifierCV(cv=variants[i].copy())
        var archive = Schema.encode(model)
        var restored = Schema.decode(loads(dumps(archive)))
        # Verify each configuration tag, splitter setting and index survives.
        var rewritten = Schema.encode(restored)
        assert_equal(archive.manifest, rewritten.manifest)
        assert_false(restored.__sklearn_is_fitted__())
        assert_equal(restored.classes_.size, 0)
    def read_classes(model: LinearSVC[]) raises -> Dense:
        return Dense(nm.Shape(0))

    var custom = CalibratedClassifierCV(
        ClassifierCalibrationAdapter(LinearSVC(), read_classes, "LinearSVC")
    )
    with assert_raises(contains="requires the built-in LinearSVC adapter"):
        _ = Schema.encode(custom)


def main() raises:
    test_cv_configuration()
    var X = Dense(nm.Shape(42, 2))
    var y = Dense(nm.Shape(42))
    for i in range(42):
        var label = Float64(i % 3)
        X[nm.Item(i, 0)] = label + Float64(i % 5) / 7.0
        X[nm.Item(i, 1)] = Float64(i % 11) / 13.0
        y[nm.Item(i)] = label
    test_svc(X, y)
    test_frozen_linear_svc(X, y)
    test_typed_linear_svc(X, y)
    test_frozen_svc(X, y)
    test_discriminant_configuration(X)
    test_frozen_discriminants(X, y)
    test_lda_fold_fit_warnings(X, y)
    test_gaussian[DType.float64, CalibratedGaussianNBClassifierCVSchema](
        X, y, "builds/calibration-gaussian-model.moxie",
    )
    test_gaussian[DType.float32, CalibratedGaussianNBFloat32ClassifierCVSchema](
        X, y, "builds/calibration-gaussian-float32-model.moxie",
    )
    test_frozen_gaussian[DType.float64, CalibratedFrozenGaussianNBClassifierCVSchema](
        X, y, "builds/calibration-frozen-gaussian-model.moxie",
    )
    test_frozen_gaussian[DType.float32, CalibratedFrozenGaussianNBFloat32ClassifierCVSchema](
        X, y, "builds/calibration-frozen-gaussian-float32-model.moxie",
    )
    test_frozen_counts(X, y)
    test_multinomial(X, y)
    test_complement(X, y)
    test_bernoulli(X, y)
    test_categorical(y)
    var file = "builds/calibration-test-model.moxie"
    var model = CalibratedClassifierCV(
        adapt_classifier(LinearSVC(C=0.5, random_state=0)),
        method="isotonic", cv=StratifiedKFold(3, shuffle=True, random_state=42),
        ensemble=True,
    )
    save_model[Schema](model, file)
    var unfitted = load_model[Schema](file)
    assert_false(unfitted.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.predict(X)

    _ = model.fit(X, y)
    _ = model.set_params(
        estimator=adapt_classifier(LinearSVC(C=3.0, random_state=17)),
        method="temperature", cv=CalibrationCV(Int(2)), n_jobs=2,
        ensemble=Variant[Bool, String](False),
    )
    save_model[Schema](model, file)
    var restored = load_model[Schema](file)
    assert_true(restored.__sklearn_is_fitted__())
    assert_equal(restored.n_features_in_, 2)
    assert_equal(restored.method, "temperature")
    assert_equal(restored.cv[Int], 2)
    assert_equal(restored.n_jobs.or_else(0), 2)
    assert_false(restored.ensemble[Bool])
    assert_equal(restored.estimator.estimator().C, 3.0)
    assert_equal(restored.estimator.estimator().random_state, 17)
    assert_equal(len(restored.calibrated_classifiers_), 3)
    assert_equal(restored.calibrated_classifiers_[0].method, "isotonic")
    assert_equal(restored.calibrated_classifiers_[0].estimator.estimator().C, 0.5)
    assert_equal_predictions(model, restored, X, y)

    var archive = Schema.encode(restored)
    var bad = archive.copy()
    bad.schema_version = 99
    assert_bad(bad, "unsupported estimator type or state schema")
    bad = archive.copy()
    bad.payloads[0].name = "unknown"
    assert_bad(bad, "invalid calibration class array")
    bad = archive.copy()
    bad.payloads[1].name = "fold/0/wrong_classes"
    assert_bad(bad, "invalid calibration class array")
    bad = archive.copy()
    _ = bad.manifest.pop()
    assert_bad(bad, "ModelFormatError")
    bad = archive.copy()
    bad.manifest.append(0)
    assert_bad(bad, "trailing data")
    bad = archive.copy()
    bad.add_array[DType.float64]("extra", List[Int]([0]), List[Float64]())
    assert_bad(bad, "unexpected calibration arrays")

    var names = List[String](["masse", "hauteur"])
    var table = ColumnTable(X, names)
    var named_file = "builds/calibration-named-model.moxie"
    var named_model = clone(model)
    _ = named_model.fit(table, y)
    save_model[Schema](named_model, named_file)
    var named = load_model[Schema](named_file)
    assert_equal(named.feature_names_in_.value(), names)
    assert_equal_predictions(named_model, named, X, y)
    assert_equal(named_model.score(table, y), named.score(table, y))
    var reordered = ColumnTable(X, ["hauteur", "masse"])
    with assert_raises(contains="feature names"):
        _ = named.predict(reordered)
    assert_false(Bool(restored.feature_names_in_))
    assert_false(Bool(unfitted.feature_names_in_))
    var named_archive = Schema.encode(named)
    assert_equal(named_archive.schema_version, 2)
    assert_true(named.get_metadata_routing().score.value().isa[NoneType]())
    assert_true(restored.get_metadata_routing().score.value().isa[NoneType]())
    var routing_file = "builds/calibration-routing-model.moxie"
    _ = unfitted.set_score_request(sample_weight=False)
    save_model[Schema](unfitted, routing_file)
    var unfitted_routed = load_model[Schema](routing_file)
    assert_false(unfitted_routed.__sklearn_is_fitted__())
    var request = unfitted_routed.get_metadata_routing().score.value()
    assert_true(request.isa[Bool]())
    assert_false(request[Bool])

    _ = named.set_score_request(sample_weight=String("evaluation_weight"))
    save_model[Schema](named, routing_file)
    var routed = load_model[Schema](routing_file)
    assert_equal(routed.feature_names_in_.value(), names)
    assert_equal(routed.get_metadata_routing().score.requested_name().value(), "evaluation_weight")
    assert_equal_predictions(named, routed, X, y)
    var routed_archive = Schema.encode(routed)
    assert_equal(routed_archive.schema_version, 3)
    _ = routed_archive.manifest.pop()
    assert_bad(routed_archive, "ModelFormatError")

    _ = named_archive.manifest.pop()
    assert_bad(named_archive, "ModelFormatError")
    named.feature_names_in_ = List[String](["same", "same"])
    with assert_raises(contains="duplicate calibration feature name"):
        _ = Schema.encode(named)
    named.feature_names_in_ = List[String](["one"])
    with assert_raises(contains="invalid calibration feature names count"):
        _ = Schema.encode(named)

    var inconsistent = restored.copy()
    inconsistent.n_features_in_ += 1
    with assert_raises(contains="child feature count mismatch"):
        _ = Schema.encode(inconsistent)
    inconsistent = restored.copy()
    inconsistent.calibrated_classifiers_[0].class_indices[0] = 2
    with assert_raises(contains="column order mismatch"):
        _ = Schema.encode(inconsistent)

    var cloned = clone(restored)
    assert_false(cloned.__sklearn_is_fitted__())
    _ = restored.fit(X, y)
    _ = model.fit(X, y)
    assert_equal(restored.calibrated_classifiers_[0].method, "temperature")
    assert_equal(len(restored.calibrated_classifiers_), 1)
    assert_equal_predictions(model, restored, X, y)
    assert_equal(load_model[Schema](file).calibrated_classifiers_[0].method, "isotonic")
    print("PASS: built-in calibration adapter model files and malformed state")
