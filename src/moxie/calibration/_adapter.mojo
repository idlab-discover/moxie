# SPDX-License-Identifier: BSD-3-Clause
"""Adapters for production dense classifiers."""
import numojo as nm
from moxie.calibration._algorithms import Array
from moxie.calibration._estimator import (
    ClassifierCalibrationAdapter,
    MAX_INTEGRAL_LABEL,
    _IsNumericArray,
    _adapt_linear_svc,
    _linear_svc_classes,
    _numeric_array_dtype,
    validate_integral_labels,
)
from moxie.utils._classifier_targets import NumericListTarget
from moxie.naive_bayes._common import _BuiltinNaiveBayesClassifier
from moxie.naive_bayes._dense import ClassDomain
from moxie.base import ClassifierClasses, NumericClassifierClasses, TransformerMixin
from moxie.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from moxie.frozen import FrozenEstimator, FrozenEstimatorAPI
from moxie.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)
from moxie.pipeline import Pipeline, PipelineEstimator
from moxie.svm import SVC
from moxie.svm._linear import LinearSVC
from moxie.svm._nu_svm import NuSVC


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
        comptime dtype = _numeric_array_dtype[Target]()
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


# Prefer the dedicated archive readers where provided.
def adapt_classifier[E: ClassifierClasses & Deinitable](
    var estimator: FrozenEstimator[E],
) -> ClassifierCalibrationAdapter[FrozenEstimator[E]] where (
    (_IsNumericArray[E.Target]
     or conforms_to(E, NumericClassifierClasses)
     or conforms_to(E, _BuiltinNaiveBayesClassifier))
    and conforms_to(E.Target, Deinitable)
    and E != SVC[]
    and E != LinearSVC[Int] and E != LinearSVC[Int64]
    and E != LinearSVC[Int32] and E != LinearSVC[Scalar[DType.bool]]
    and E != LinearSVC[UInt64]
    and E != LinearSVC[Float32] and E != LinearSVC[Float64]
):
    """Calibrate a fitted dense classifier through its ordered class metadata.

    Naive Bayes and discriminant-analysis estimators keep their dedicated
    archive readers. One generic overload serves them all: Mojo 1.2 treats
    `FrozenEstimator[A[D, dtype]]` and `FrozenEstimator[B[D, dtype]]` overloads
    as identical signatures.
    """
    def classes(model: FrozenEstimator[E]) raises -> Array:
        return _dense_numeric_classes(model.estimator().get_classes())

    comptime info = reflect[E]
    var adapter = ClassifierCalibrationAdapter(
        estimator^, classes, String(info.base_name())
    )
    adapter._builtin_reader = (
        conforms_to(E, _BuiltinNaiveBayesClassifier)
        or E == LinearDiscriminantAnalysis[DType.float32] or E == LinearDiscriminantAnalysis[]
        or E == QuadraticDiscriminantAnalysis[DType.float32] or E == QuadraticDiscriminantAnalysis[]
    )
    return adapter^


def adapt_classifier[dtype: DType, D: ClassDomain](
    var estimator: GaussianNB[D, dtype],
) -> ClassifierCalibrationAdapter[GaussianNB[D, dtype]]:
    def classes(model: GaussianNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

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
    var estimator: ComplementNB[D, dtype],
) -> ClassifierCalibrationAdapter[ComplementNB[D, dtype]]:
    def classes(model: ComplementNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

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
    var estimator: CategoricalNB[D, dtype],
) -> ClassifierCalibrationAdapter[CategoricalNB[D, dtype]]:
    def classes(model: CategoricalNB[D, dtype]) raises -> Array:
        return _dense_numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "CategoricalNB")
    adapter._builtin_reader = True
    return adapter^



def adapt_classifier[dtype: DType](
    var estimator: LinearDiscriminantAnalysis[dtype],
) -> ClassifierCalibrationAdapter[LinearDiscriminantAnalysis[dtype]]:
    def classes(model: LinearDiscriminantAnalysis[dtype]) raises -> Array:
        return _numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "LinearDiscriminantAnalysis")
    adapter._builtin_reader = True
    return adapter^



def adapt_classifier[dtype: DType](
    var estimator: QuadraticDiscriminantAnalysis[dtype],
) -> ClassifierCalibrationAdapter[QuadraticDiscriminantAnalysis[dtype]]:
    def classes(model: QuadraticDiscriminantAnalysis[dtype]) raises -> Array:
        return _numeric_classes(model.classes_)

    var adapter = ClassifierCalibrationAdapter(estimator^, classes, "QuadraticDiscriminantAnalysis")
    adapter._builtin_reader = True
    return adapter^



def adapt_classifier[E: ClassifierClasses & Deinitable](
    var estimator: E,
) -> ClassifierCalibrationAdapter[E] where (
    _IsNumericArray[E.Target]
    and conforms_to(E.Target, Deinitable)
    and not conforms_to(E, _BuiltinNaiveBayesClassifier)
    and not conforms_to(E, FrozenEstimatorAPI)
    and not conforms_to(E, PipelineEstimator)
):
    """Calibrate a dense numeric classifier through its ordered class metadata."""
    def classes(model: E) raises -> Array:
        return _dense_numeric_classes(model.get_classes())

    comptime info = reflect[E]
    return ClassifierCalibrationAdapter(estimator^, classes, String(info.base_name()))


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


def adapt_classifier[Label: Copyable & Comparable & Deinitable](
    var estimator: NuSVC[Label],
) -> ClassifierCalibrationAdapter[NuSVC[Label]]:
    """Calibrate decision scores from a dense NuSVC classifier."""
    comptime assert NumericListTarget[List[Label]].supported, (
        "Calibration requires supported numeric NuSVC List labels"
    )

    def classes(model: NuSVC[Label]) raises -> Array:
        return _dense_numeric_classes(model.get_classes())

    return ClassifierCalibrationAdapter(estimator^, classes, "NuSVC")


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
