# SPDX-License-Identifier: BSD-3-Clause
"""Adapters for production dense classifiers."""
import numojo as nm
from ._calibration_algorithms import Array
from ._calibration_estimator import (
    ClassifierCalibrationAdapter,
    MAX_INTEGRAL_LABEL,
    _adapt_linear_svc,
    _check_svc_response,
    _linear_svc_classes,
    validate_integral_labels,
)
from ._classifier_targets import NumericListTarget
from ._naive_bayes_common import _BuiltinNaiveBayesClassifier
from ._naive_bayes_dense import ClassDomain
from .base import ClassifierClasses, NumericClassifierClasses, TransformerMixin
from .discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from .frozen import FrozenEstimator
from .linear_model import LogisticRegression
from .naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)
from .pipeline import Pipeline
from .svm import SVC
from .svm._linear import LinearSVC


def _numeric_classes(labels: List[Int]) raises -> Array:
    var result = Array(nm.Shape(len(labels)))
    for i in range(len(labels)):
        if labels[i] < -MAX_INTEGRAL_LABEL or labels[i] > MAX_INTEGRAL_LABEL:
            raise Error(
                "ValueError: classifier class is outside the supported integral label range"
            )
        result[nm.Item(i)] = Float64(labels[i])
    return result^


def _dense_numeric_classes[Target: Movable](labels: Target) raises -> Array:
    comptime Domain = NumericListTarget[Target]
    var result: Array
    comptime if Target == List[Int]:
        return _numeric_classes(rebind[List[Int]](labels))
    elif Domain.supported:
        ref values = rebind[List[Domain.Label]](labels)
        result = Array(nm.Shape(len(values)))
        for i in range(len(values)):
            result[nm.Item(i)] = Domain.as_float64(values[i])
    else:
        comptime dtype = (
            DType.bool if Target == nm.NDArray[DType.bool] else
            DType.int64 if Target == nm.NDArray[DType.int64] else
            DType.float32 if Target == nm.NDArray[DType.float32] else DType.float64
        )
        comptime ArrayTarget = nm.NDArray[dtype]
        comptime assert Target == ArrayTarget, "Calibration requires numeric class storage"
        ref values = rebind[ArrayTarget](labels)
        if values.ndim != 1:
            raise Error("ValueError: expected a one-dimensional array of classes")
        result = Array(values.shape)
        for i in range(values.size):
            result[nm.Item(i)] = values[nm.Item(i)].cast[DType.float64]()
    validate_integral_labels(result)
    return result^


# Dedicated Naive Bayes and LinearSVC overloads install archive readers.
def adapt_classifier[E: NumericClassifierClasses & Deinitable](
    var estimator: FrozenEstimator[E],
) -> ClassifierCalibrationAdapter[FrozenEstimator[E]] where (
    E != LinearSVC[Int] and E != LinearSVC[Int64]
    and E != LinearSVC[Float32] and E != LinearSVC[Float64]
    and not conforms_to(E, _BuiltinNaiveBayesClassifier)
):
    """Calibrate a fitted dense classifier through its ordered class metadata."""
    comptime Target = E.Target
    comptime Domain = NumericListTarget[Target]
    comptime ArrayTarget = nm.NDArray[E.ClassLabelDType]

    def classes(model: FrozenEstimator[E]) raises -> Array:
        var result: Array
        comptime if Domain.supported:
            var values = rebind_var[List[Domain.Label]](model.get_classes())
            result = Array(nm.Shape(len(values)))
            for i in range(len(values)):
                result[nm.Item(i)] = Domain.as_float64(values[i])
        else:
            comptime assert Target == ArrayTarget and E.ClassLabelDType in (
                DType.bool, DType.int64, DType.float32, DType.float64,
            ), "Calibration requires numeric class storage"
            var values = rebind_var[ArrayTarget](model.get_classes())
            if values.ndim != 1:
                raise Error("ValueError: expected a one-dimensional array of classes")
            result = Array(values.shape)
            for i in range(values.size):
                result[nm.Item(i)] = values[nm.Item(i)].cast[DType.float64]()
        validate_integral_labels(result)
        return result^

    comptime info = reflect[E]
    return ClassifierCalibrationAdapter(
        estimator^, classes, String(info.base_name())
    )


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: GaussianNB[D, dtype],
) -> ClassifierCalibrationAdapter[GaussianNB[D, dtype]]:
    def classes(model: GaussianNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "GaussianNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: FrozenEstimator[GaussianNB[D, dtype]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[GaussianNB[D, dtype]]]:
    def classes(model: FrozenEstimator[GaussianNB[D, dtype]]) raises -> Array:
        return _dense_numeric_classes(model.estimator().classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "GaussianNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: MultinomialNB[D, dtype],
) -> ClassifierCalibrationAdapter[MultinomialNB[D, dtype]]:
    def classes(model: MultinomialNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "MultinomialNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: FrozenEstimator[MultinomialNB[D, dtype]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[MultinomialNB[D, dtype]]]:
    def classes(model: FrozenEstimator[MultinomialNB[D, dtype]]) raises -> Array:
        return _dense_numeric_classes(model.estimator().classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "MultinomialNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: ComplementNB[D, dtype],
) -> ClassifierCalibrationAdapter[ComplementNB[D, dtype]]:
    def classes(model: ComplementNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "ComplementNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: FrozenEstimator[ComplementNB[D, dtype]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[ComplementNB[D, dtype]]]:
    def classes(model: FrozenEstimator[ComplementNB[D, dtype]]) raises -> Array:
        return _dense_numeric_classes(model.estimator().classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "ComplementNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: BernoulliNB[D, dtype],
) -> ClassifierCalibrationAdapter[BernoulliNB[D, dtype]]:
    def classes(model: BernoulliNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "BernoulliNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: FrozenEstimator[BernoulliNB[D, dtype]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[BernoulliNB[D, dtype]]]:
    def classes(model: FrozenEstimator[BernoulliNB[D, dtype]]) raises -> Array:
        return _dense_numeric_classes(model.estimator().classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "BernoulliNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: CategoricalNB[D, dtype],
) -> ClassifierCalibrationAdapter[CategoricalNB[D, dtype]]:
    def classes(model: CategoricalNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "CategoricalNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: FrozenEstimator[CategoricalNB[D, dtype]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[CategoricalNB[D, dtype]]]:
    def classes(model: FrozenEstimator[CategoricalNB[D, dtype]]) raises -> Array:
        return _dense_numeric_classes(model.estimator().classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "CategoricalNB")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier(
    var estimator: LinearDiscriminantAnalysis[],
) -> ClassifierCalibrationAdapter[LinearDiscriminantAnalysis[]]:
    def classes(model: LinearDiscriminantAnalysis[]) raises -> Array:
        return _numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "LinearDiscriminantAnalysis")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier(
    var estimator: FrozenEstimator[LinearDiscriminantAnalysis[]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[LinearDiscriminantAnalysis[]]]:
    def classes(model: FrozenEstimator[LinearDiscriminantAnalysis[]]) raises -> Array:
        return _numeric_classes(model.estimator().classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "LinearDiscriminantAnalysis")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier(
    var estimator: QuadraticDiscriminantAnalysis[],
) -> ClassifierCalibrationAdapter[QuadraticDiscriminantAnalysis[]]:
    def classes(model: QuadraticDiscriminantAnalysis[]) raises -> Array:
        return _numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "QuadraticDiscriminantAnalysis")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier(
    var estimator: FrozenEstimator[QuadraticDiscriminantAnalysis[]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[QuadraticDiscriminantAnalysis[]]]:
    def classes(model: FrozenEstimator[QuadraticDiscriminantAnalysis[]]) raises -> Array:
        return _numeric_classes(model.estimator().classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "QuadraticDiscriminantAnalysis")
    adapter._builtin_reader = True
    return adapter^


def _logistic_classes(model: LogisticRegression[]) raises -> Array:
    var result = Array(model.classes_.shape)
    for i in range(model.classes_.size):
        var label = model.classes_.item(i)
        if label < -MAX_INTEGRAL_LABEL or label > MAX_INTEGRAL_LABEL:
            raise Error(
                "ValueError: classifier class is outside the supported integral label range"
            )
        result[nm.Item(i)] = label.cast[DType.float64]()
    return result^


def adapt_classifier(
    var estimator: LogisticRegression[],
) -> ClassifierCalibrationAdapter[LogisticRegression[]]:
    return ClassifierCalibrationAdapter(estimator^, _logistic_classes, "LogisticRegression")


def adapt_classifier(
    var estimator: FrozenEstimator[LogisticRegression[]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[LogisticRegression[]]]:
    def classes(model: FrozenEstimator[LogisticRegression[]]) raises -> Array:
        return _logistic_classes(model.estimator())

    return ClassifierCalibrationAdapter(estimator^, classes, "LogisticRegression")


def adapt_classifier[Label: Copyable & Comparable & Deinitable](
    var estimator: LinearSVC[Label],
) -> ClassifierCalibrationAdapter[LinearSVC[Label]]:
    return _adapt_linear_svc(estimator^)


def adapt_classifier[Label: Copyable & Comparable & Deinitable](
    var estimator: FrozenEstimator[LinearSVC[Label]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[LinearSVC[Label]]]:
    def classes(model: FrozenEstimator[LinearSVC[Label]]) raises -> Array:
        return _linear_svc_classes(model.estimator())

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "LinearSVC")
    adapter._builtin_reader = True
    return adapter^


def _svc_classes(labels: List[Float64]) raises -> Array:
    var result = Array(nm.Shape(len(labels)))
    for i in range(result.size):
        result[nm.Item(i)] = labels[i]
    validate_integral_labels(result)
    return result^


def _svc_feature_classes(model: SVC[]) raises -> Array:
    _check_svc_response(model)
    return _svc_classes(model.classes_)


def adapt_classifier(var estimator: SVC[]) -> ClassifierCalibrationAdapter[SVC[]]:
    """Calibrate decision scores from an SVC with a built-in feature kernel."""
    var adapter = ClassifierCalibrationAdapter(estimator^, _svc_feature_classes, "SVC")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier(
    var estimator: FrozenEstimator[SVC[]],
) -> ClassifierCalibrationAdapter[FrozenEstimator[SVC[]]]:
    """Calibrate decision scores from a frozen SVC with a built-in feature kernel."""
    def classes(model: FrozenEstimator[SVC[]]) raises -> Array:
        return _svc_feature_classes(model.estimator())

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "SVC")
    adapter._builtin_reader = True
    return adapter^


def adapt_classifier[P: TransformerMixin & Deinitable](
    var estimator: Pipeline[P, SVC[]],
) -> ClassifierCalibrationAdapter[Pipeline[P, SVC[]]]:
    """Calibrate the decision scores of a whole dense SVC pipeline."""
    def classes(model: Pipeline[P, SVC[]]) raises -> Array:
        return _svc_classes(model.estimator.classes_)

    return ClassifierCalibrationAdapter(estimator^, classes, "Pipeline")


def adapt_classifier[P: TransformerMixin & Deinitable, E: ClassifierClasses & Deinitable](
    var estimator: Pipeline[P, E],
) -> ClassifierCalibrationAdapter[Pipeline[P, E]] where (
    E != SVC[] and conforms_to(E.Target, Deinitable)
):
    """Calibrate a dense numeric-label pipeline using its fitted class order."""
    def classes(model: Pipeline[P, E]) raises -> Array:
        return _dense_numeric_classes(model.get_classes())

    return ClassifierCalibrationAdapter(estimator^, classes, "Pipeline")
