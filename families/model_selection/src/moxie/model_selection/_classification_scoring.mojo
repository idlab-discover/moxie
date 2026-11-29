"""Typed adapters for named metrics and fixed classification scores."""
from std.builtin.sort import sort
from std.iter import downcast

from moxie._labels import StringTarget
from moxie.base import ClassifierClasses, DecisionFunction, Predictor, ProbabilityPredictor
from moxie.metrics._brier import brier_score_loss, d2_brier_score
from moxie.metrics._classification import accuracy_score
from moxie.metrics._clustering import adjusted_rand_score, fowlkes_mallows_score, rand_score
from moxie.metrics._clustering_information import (
    adjusted_mutual_info_score, completeness_score, homogeneity_score,
    mutual_info_score, normalized_mutual_info_score, v_measure_score,
)
from moxie.metrics._confusion import (
    _numeric_labels, balanced_accuracy_score, class_likelihood_ratios, matthews_corrcoef,
)
from moxie.metrics._log_loss import d2_log_loss_score, log_loss
from moxie.metrics._precision_recall import f1_score, jaccard_score, precision_score, recall_score
from moxie.metrics._ranking import (
    _binary_classes, average_precision_score, roc_auc_score, top_k_accuracy_score,
)
from moxie.metrics._regression import (
    d2_absolute_error_score, explained_variance_score, max_error, mean_absolute_error,
    mean_absolute_percentage_error, mean_gamma_deviance, mean_poisson_deviance,
    mean_squared_error, mean_squared_log_error, median_absolute_error,
    r2_score, root_mean_squared_error, root_mean_squared_log_error,
)
from moxie.model_selection._evaluation import TypedScorer, _NamedScorer
from numojo import Item, NDArray, Shape, array


def _score_labels[dtype: DType, //, metric: StaticString](
    y: NDArray[dtype], predicted: NDArray[dtype],
    weights: Optional[NDArray[DType.float64]], average: String,
) raises -> Float64:
    comptime if metric == "accuracy":
        return accuracy_score(y, predicted, sample_weight=weights)
    elif metric == "balanced_accuracy":
        return balanced_accuracy_score(y, predicted, sample_weight=weights)
    elif metric == "jaccard":
        return jaccard_score(y, predicted, average=average, sample_weight=weights)
    elif metric == "matthews_corrcoef":
        return matthews_corrcoef(y, predicted, sample_weight=weights)
    elif metric == "positive_likelihood_ratio" or metric == "neg_negative_likelihood_ratio":
        if weights:
            raise Error(t"TypeError: scorer '{metric}' does not accept sample_weight")
        var positive, negative = class_likelihood_ratios(
            y, predicted, replace_undefined_by=(Float64(1), Float64(1)),
        )
        return positive if metric == "positive_likelihood_ratio" else -negative
    elif metric == "precision":
        return precision_score(y, predicted, average=average, sample_weight=weights)
    elif metric == "recall":
        return recall_score(y, predicted, average=average, sample_weight=weights)
    else:
        return f1_score(y, predicted, average=average, sample_weight=weights)


def _score_labels[Label: Hashable & Comparable & Copyable & Deinitable, //, metric: StaticString](
    y: List[Label], predicted: List[Label],
    weights: Optional[NDArray[DType.float64]], average: String,
) raises -> Float64:
    comptime if metric == "accuracy":
        return accuracy_score(y, predicted, sample_weight=weights)
    elif metric == "balanced_accuracy":
        return balanced_accuracy_score(y, predicted, sample_weight=weights)
    elif metric == "jaccard":
        return jaccard_score(y, predicted, average=average, sample_weight=weights)
    elif metric == "matthews_corrcoef":
        return matthews_corrcoef(y, predicted, sample_weight=weights)
    elif metric == "positive_likelihood_ratio" or metric == "neg_negative_likelihood_ratio":
        if weights:
            raise Error(t"TypeError: scorer '{metric}' does not accept sample_weight")
        var positive, negative = class_likelihood_ratios(
            y, predicted, replace_undefined_by=(Float64(1), Float64(1)),
        )
        return positive if metric == "positive_likelihood_ratio" else -negative
    elif metric == "precision":
        return precision_score(y, predicted, average=average, sample_weight=weights)
    elif metric == "recall":
        return recall_score(y, predicted, average=average, sample_weight=weights)
    else:
        return f1_score(y, predicted, average=average, sample_weight=weights)


def _score_labels[metric: StaticString](
    y: StringTarget, predicted: StringTarget,
    weights: Optional[NDArray[DType.float64]], average: String,
) raises -> Float64:
    comptime if metric == "accuracy":
        return accuracy_score(y, predicted, sample_weight=weights)
    elif metric == "balanced_accuracy":
        return balanced_accuracy_score(y, predicted, sample_weight=weights)
    elif metric == "jaccard":
        return jaccard_score(y, predicted, average=average, sample_weight=weights)
    elif metric == "matthews_corrcoef":
        return matthews_corrcoef(y, predicted, sample_weight=weights)
    elif metric == "positive_likelihood_ratio" or metric == "neg_negative_likelihood_ratio":
        if weights:
            raise Error(t"TypeError: scorer '{metric}' does not accept sample_weight")
        var positive, negative = class_likelihood_ratios(
            y, predicted, replace_undefined_by=(Float64(1), Float64(1)),
        )
        return positive if metric == "positive_likelihood_ratio" else -negative
    elif metric == "precision":
        return precision_score(y, predicted, average=average, sample_weight=weights)
    elif metric == "recall":
        return recall_score(y, predicted, average=average, sample_weight=weights)
    else:
        return f1_score(y, predicted, average=average, sample_weight=weights)


def _score_partition[Labels: Movable](
    y: Labels, predicted: Labels, metric: String,
) raises -> Float64:
    comptime if (
        Labels == List[Int] or Labels == List[String] or Labels == StringTarget
        or Labels == NDArray[DType.int64] or Labels == NDArray[DType.float32]
        or Labels == NDArray[DType.float64]
    ):
        if metric == "adjusted_mutual_info_score":
            return adjusted_mutual_info_score(y, predicted)
        if metric == "adjusted_rand_score":
            return adjusted_rand_score(y, predicted)
        if metric == "completeness_score":
            return completeness_score(y, predicted)
        if metric == "fowlkes_mallows_score":
            return fowlkes_mallows_score(y, predicted)
        if metric == "homogeneity_score":
            return homogeneity_score(y, predicted)
        if metric == "mutual_info_score":
            return mutual_info_score(y, predicted)
        if metric == "normalized_mutual_info_score":
            return normalized_mutual_info_score(y, predicted)
        if metric == "rand_score":
            return rand_score(y, predicted)
        if metric == "v_measure_score":
            return v_measure_score(y, predicted)
        raise Error(t"ValueError: unknown partition scorer '{metric}'")
    else:
        comptime for i in range(3):
            comptime dtype = DType.int64 if i == 0 else DType.float32 if i == 1 else DType.float64
            comptime if Labels == List[Scalar[dtype]]:
                ref actual = rebind[List[Scalar[dtype]]](y)
                ref estimates = rebind[List[Scalar[dtype]]](predicted)
                return _score_partition(
                    array[dtype](actual, [len(actual)]),
                    array[dtype](estimates, [len(estimates)]),
                    metric,
                )
        raise Error("ValueError: unsupported clustering target representation")


def _single_label_response[dtype: DType](probabilities: NDArray[dtype]) raises -> NDArray[dtype]:
    if probabilities.shape[1] == 2:
        return probabilities[Slice(0, probabilities.shape[0]), 1]
    return probabilities.view_with_layout(probabilities.shape, probabilities.strides, probabilities.offset)


def _average_precision_binary[
    Label: Hashable & Comparable & Copyable & Deinitable, dtype: DType, //, from_probabilities: Bool,
](
    classes: List[Label], positive_label: Label, response: NDArray[dtype],
) raises -> NDArray[dtype]:
    if len(classes) != 2:
        raise Error("ValueError: average_precision requires two fitted or observed binary classes")
    if classes[0] != positive_label and classes[1] != positive_label:
        raise Error("ValueError: average_precision requires positive label 1")
    var column = 0 if classes[0] == positive_label else 1
    comptime if from_probabilities:
        return response[Slice(0, response.shape[0]), column]
    else:
        if column == 0:
            return -response
        return response.view_with_layout(response.shape, response.strides, response.offset)


def _is_binary_response[from_probabilities: Bool, dtype: DType](response: NDArray[dtype]) raises -> Bool:
    comptime if from_probabilities:
        return response.shape[1] == 2
    return response.ndim == 1 or (response.ndim == 2 and response.shape[1] == 1)


def _score_response_metric[label_dtype: DType, score_dtype: DType](
    y: NDArray[label_dtype], scores: NDArray[score_dtype],
    weights: Optional[NDArray[DType.float64]], metric: String,
) raises -> Float64:
    if metric == "roc_auc":
        return roc_auc_score(y, scores, sample_weight=weights)
    if metric == "top_k_accuracy":
        return top_k_accuracy_score(y, scores, sample_weight=weights)
    if metric.startswith("roc_auc_"):
        var multi_class = "ovr" if metric.startswith("roc_auc_ovr") else "ovo"
        var average = "weighted" if metric.endswith("_weighted") else "macro"
        return roc_auc_score(y, scores, sample_weight=weights, multi_class=multi_class, average=average)
    if metric == "neg_brier_score":
        return -brier_score_loss(y, scores, sample_weight=weights)
    if metric == "d2_brier_score":
        return d2_brier_score(y, scores, sample_weight=weights)
    if metric == "d2_log_loss_score":
        return d2_log_loss_score(y, scores, sample_weight=weights)
    return -log_loss(y, scores, sample_weight=weights)


def _score_response_metric[
    Label: Hashable & Comparable & Copyable & Deinitable, score_dtype: DType,
](
    y: List[Label], scores: NDArray[score_dtype],
    weights: Optional[NDArray[DType.float64]], metric: String,
) raises -> Float64:
    if metric == "roc_auc":
        return roc_auc_score(y, scores, sample_weight=weights)
    if metric == "top_k_accuracy":
        return top_k_accuracy_score(y, scores, sample_weight=weights)
    if metric.startswith("roc_auc_"):
        var multi_class = "ovr" if metric.startswith("roc_auc_ovr") else "ovo"
        var average = "weighted" if metric.endswith("_weighted") else "macro"
        return roc_auc_score(y, scores, sample_weight=weights, multi_class=multi_class, average=average)
    if metric == "neg_brier_score":
        return -brier_score_loss(y, scores, sample_weight=weights)
    if metric == "d2_brier_score":
        return d2_brier_score(y, scores, sample_weight=weights)
    if metric == "d2_log_loss_score":
        return d2_log_loss_score(y, scores, sample_weight=weights)
    return -log_loss(y, scores, sample_weight=weights)


comptime _REGRESSION_METRICS: InlineArray[StaticString, 13] = [
    "d2_absolute_error_score", "explained_variance", "neg_max_error",
    "neg_mean_absolute_error", "neg_mean_absolute_percentage_error",
    "neg_mean_gamma_deviance", "neg_mean_poisson_deviance",
    "neg_mean_squared_error", "neg_mean_squared_log_error",
    "neg_median_absolute_error", "neg_root_mean_squared_error",
    "neg_root_mean_squared_log_error", "r2",
]


def _is_regression_metric(metric: String) -> Bool:
    comptime for name in _REGRESSION_METRICS:
        if metric == name:
            return True
    return False


def _score_regression[dtype: DType](
    metric: String, y: NDArray[dtype], predicted: NDArray[dtype],
    weights: Optional[NDArray[DType.float64]],
) raises -> Float64:
    if metric == "d2_absolute_error_score":
        return d2_absolute_error_score(y, predicted, sample_weight=weights)
    if metric == "explained_variance":
        return explained_variance_score(y, predicted, sample_weight=weights)
    if metric == "neg_max_error":
        if weights:
            raise Error("TypeError: scorer 'neg_max_error' does not accept sample_weight")
        return -max_error(y, predicted)
    if metric == "neg_mean_absolute_error":
        return -mean_absolute_error(y, predicted, sample_weight=weights)
    if metric == "neg_mean_absolute_percentage_error":
        return -mean_absolute_percentage_error(y, predicted, sample_weight=weights)
    if metric == "neg_mean_gamma_deviance":
        return -mean_gamma_deviance(y, predicted, sample_weight=weights)
    if metric == "neg_mean_poisson_deviance":
        return -mean_poisson_deviance(y, predicted, sample_weight=weights)
    if metric == "neg_mean_squared_error":
        return -mean_squared_error(y, predicted, sample_weight=weights)
    if metric == "neg_mean_squared_log_error":
        return -mean_squared_log_error(y, predicted, sample_weight=weights)
    if metric == "neg_median_absolute_error":
        return -median_absolute_error(y, predicted, sample_weight=weights)
    if metric == "neg_root_mean_squared_error":
        return -root_mean_squared_error(y, predicted, sample_weight=weights)
    if metric == "neg_root_mean_squared_log_error":
        return -root_mean_squared_log_error(y, predicted, sample_weight=weights)
    if metric == "r2":
        return r2_score(y, predicted, sample_weight=weights)
    raise Error(t"ValueError: unknown regression scorer '{metric}'")


struct _MetricScorer[
    fixed_metric: StaticString,
    E: Predictor & Deinitable,
    XType: Movable & Deinitable,
    Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
    runtime_name: Bool = False,
](
    TypedScorer, Copyable, Defaultable,
    _NamedScorer where runtime_name,
):
    comptime Estimator = Self.E
    comptime Input = Self.XType
    comptime Target = Self.Y
    comptime Metadata = Optional[NDArray[Self.weight_dtype]]

    var _metric: String
    var _average: String

    def __init__(out self):
        Self._validate_types()
        self._metric = "accuracy" if Self.runtime_name else String(Self.fixed_metric)
        self._average = "macro"

    def __init__(out self, name: String) raises:
        comptime assert Self.runtime_name, "A fixed scorer does not accept a name"
        Self._validate_types()
        self._metric, self._average = _lookup(name)
        comptime if not conforms_to(Self.E, ProbabilityPredictor):
            if _is_probability_metric(self._metric):
                raise Error(t"ValueError: scorer '{name}' requires predict_proba")
            comptime if not conforms_to(Self.E, DecisionFunction):
                if _prefers_decision(self._metric):
                    raise Error(t"ValueError: scorer '{name}' requires decision_function or predict_proba")

    @staticmethod
    def _validate_types():
        comptime assert Self.Input == Self.E.Input, "Input must match the estimator"
        comptime assert Self.Target == Self.E.Prediction, "Target must match predict output"
        comptime assert Self.weight_dtype == DType.float32 or Self.weight_dtype == DType.float64, (
            "Expected Float32 or Float64 sample weights"
        )

    def __init__(out self, *, copy: Self):
        self._metric = copy._metric.copy()
        self._average = copy._average.copy()

    def score(
        self, estimator: Self.Estimator, X: Self.Input,
        y: Self.Target, metadata: Self.Metadata,
    ) raises -> Float64:
        comptime if Self.weight_dtype == DType.float64:
            return self._score(
                estimator, X, y, rebind[Optional[NDArray[DType.float64]]](metadata),
            )
        else:
            var weights: Optional[NDArray[DType.float64]] = None
            if metadata:
                ref source = metadata.value()
                if source.ndim != 1:
                    raise Error("ValueError: sample weights must be a vector")
                var converted = NDArray[DType.float64](Shape(source.shape[0]))
                for row in range(source.shape[0]):
                    converted[Item(row)] = Float64(source[Item(row)])
                weights = converted^
            return self._score(estimator, X, y, weights)

    def _score(
        self, estimator: Self.Estimator, X: Self.Input, y: Self.Target,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if Self.runtime_name and conforms_to(Self.E, DecisionFunction):
            if _prefers_decision(self._metric):
                comptime E = downcast[Self.E, DecisionFunction]
                comptime for i in range(2):
                    comptime dtype = DType.float32 if i == 0 else DType.float64
                    comptime if E.Decision == NDArray[dtype]:
                        var decisions = rebind_var[NDArray[dtype]](
                            rebind[E](estimator).decision_function(rebind[E.Input](X))
                        )
                        return self._score_response[False](estimator, y, decisions, weights)
                raise Error("ValueError: expected Float32 or Float64 dense decisions")
        comptime if Self.runtime_name and conforms_to(Self.E, ProbabilityPredictor):
            if _is_probability_metric(self._metric) or _prefers_decision(self._metric):
                comptime E = downcast[Self.E, ProbabilityPredictor]
                comptime for i in range(2):
                    comptime dtype = DType.float32 if i == 0 else DType.float64
                    comptime if E.Probabilities == NDArray[dtype]:
                        var probabilities = rebind_var[NDArray[dtype]](
                            rebind[E](estimator).predict_proba(rebind[E.Input](X))
                        )
                        return self._score_response[True](estimator, y, probabilities, weights)
                raise Error("ValueError: expected Float32 or Float64 dense probabilities")
        var predicted = rebind_var[Self.Target](estimator.predict(rebind[Self.E.Input](X)))
        comptime if not Self.runtime_name:
            return self._score_metric[Self.fixed_metric](y, predicted, weights)
        else:
            if self._metric == "accuracy":
                return self._score_metric["accuracy"](y, predicted, weights)
            if self._metric == "balanced_accuracy":
                return self._score_metric["balanced_accuracy"](y, predicted, weights)
            if self._metric == "f1":
                return self._score_metric["f1"](y, predicted, weights)
            if self._metric == "jaccard":
                return self._score_metric["jaccard"](y, predicted, weights)
            if self._metric == "matthews_corrcoef":
                return self._score_metric["matthews_corrcoef"](y, predicted, weights)
            if self._metric == "positive_likelihood_ratio":
                return self._score_metric["positive_likelihood_ratio"](y, predicted, weights)
            if self._metric == "neg_negative_likelihood_ratio":
                return self._score_metric["neg_negative_likelihood_ratio"](y, predicted, weights)
            if self._metric == "precision":
                return self._score_metric["precision"](y, predicted, weights)
            if self._metric == "recall":
                return self._score_metric["recall"](y, predicted, weights)
            if _is_regression_metric(self._metric):
                comptime for i in range(3):
                    comptime dtype = DType.float32 if i == 0 else DType.float64 if i == 1 else DType.int64
                    comptime if Self.Target == NDArray[dtype]:
                        return _score_regression(
                            self._metric, rebind[NDArray[dtype]](y),
                            rebind[NDArray[dtype]](predicted), weights,
                        )
                raise Error("ValueError: expected Float32, Float64 or Int64 dense regression targets")
            if weights:
                raise Error(t"TypeError: scorer '{self._metric}' does not accept sample_weight")
            return _score_partition(y, predicted, self._metric)

    def _score_response[from_probabilities: Bool, dtype: DType](
        self, estimator: Self.E, y: Self.Target, response: NDArray[dtype],
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if from_probabilities:
            if response.ndim != 2 or response.shape[1] < 2:
                raise Error("ValueError: predict_proba must return a matrix with at least two columns")
        comptime if Self.Target == List[String]:
            return self._score_single_label_response[from_probabilities](
                estimator, rebind[List[String]](y), response, weights,
            )
        elif Self.Target == List[Int]:
            return self._score_single_label_response[from_probabilities](
                estimator, rebind[List[Int]](y), response, weights,
            )
        elif Self.Target == StringTarget:
            ref target = rebind[StringTarget](y)
            if target.columns() != 1:
                raise Error("ValueError: string targets must have one label per sample")
            return self._score_single_label_response[from_probabilities](
                estimator, target.values(), response, weights,
            )
        else:
            comptime for i in range(4):
                comptime label_dtype = (
                    DType.int64 if i == 0 else DType.float32 if i == 1
                    else DType.float64 if i == 2 else DType.bool
                )
                comptime if Self.Target == NDArray[label_dtype]:
                    return self._score_array_response[from_probabilities](
                        estimator, rebind[NDArray[label_dtype]](y), response, weights,
                    )
                elif Self.Target == List[Scalar[label_dtype]]:
                    ref labels = rebind[List[Scalar[label_dtype]]](y)
                    return self._score_array_response[from_probabilities](
                        estimator, array[label_dtype](labels, [len(labels)]), response, weights,
                    )
            raise Error("ValueError: unsupported classification target representation")

    def _fitted_response_classes(self, estimator: Self.E) raises -> Optional[Self.Target]:
        comptime if conforms_to(Self.E, ClassifierClasses):
            comptime E = downcast[Self.E, ClassifierClasses]
            comptime if E.Target == Self.Target:
                return rebind_var[Self.Target](rebind[E](estimator).get_classes())
        return None

    def _score_array_response[from_probabilities: Bool, label_dtype: DType, dtype: DType](
        self, estimator: Self.E, y: NDArray[label_dtype], response: NDArray[dtype],
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        if self._metric == "average_precision":
            if (y.ndim != 2 or y.shape[1] == 1) and _is_binary_response[from_probabilities](response):
                var fitted = self._fitted_response_classes(estimator)
                var classes: List[Scalar[label_dtype]]
                if fitted:
                    comptime if Self.Target == NDArray[label_dtype]:
                        classes = _numeric_labels(rebind[NDArray[label_dtype]](fitted.value()))
                    elif Self.Target == List[Scalar[label_dtype]]:
                        classes = rebind[List[Scalar[label_dtype]]](fitted.value()).copy()
                    else:
                        raise Error("ValueError: unsupported fitted class representation")
                else:
                    classes = _binary_classes(_numeric_labels(y))
                var scores = _average_precision_binary[from_probabilities](
                    classes, Scalar[label_dtype](1), response,
                )
                return average_precision_score(y, scores, sample_weight=weights)
            return average_precision_score(y, response, sample_weight=weights)
        comptime if from_probabilities:
            # A multilabel indicator already uses one probability column per output.
            if y.ndim != 2 or y.shape[1] == 1:
                return _score_response_metric(y, _single_label_response(response), weights, self._metric)
        return _score_response_metric(y, response, weights, self._metric)

    def _score_single_label_response[
        from_probabilities: Bool, Label: Hashable & Comparable & Copyable & Deinitable, dtype: DType,
    ](
        self, estimator: Self.E, y: List[Label], response: NDArray[dtype], weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        if self._metric == "average_precision":
            if _is_binary_response[from_probabilities](response):
                comptime if Label == Int and Self.Target == List[Int]:
                    var fitted = self._fitted_response_classes(estimator)
                    var classes = (
                        rebind_var[List[Int]](fitted.take()) if fitted
                        else _binary_classes(rebind[List[Int]](y))
                    )
                    var scores = _average_precision_binary[from_probabilities](classes, 1, response)
                    return average_precision_score(y, scores, sample_weight=weights)
                else:
                    raise Error("ValueError: average_precision requires numeric positive label 1")
            return average_precision_score(y, response, sample_weight=weights)
        comptime if from_probabilities:
            return _score_response_metric(y, _single_label_response(response), weights, self._metric)
        else:
            return _score_response_metric(y, response, weights, self._metric)

    def _score_metric[metric: StaticString](
        self, y: Self.Target, predicted: Self.Target,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if Self.Target == List[String]:
            return _score_labels[metric](
                rebind[List[String]](y), rebind[List[String]](predicted),
                weights, self._average,
            )
        elif Self.Target == List[Int]:
            return _score_labels[metric](
                rebind[List[Int]](y), rebind[List[Int]](predicted),
                weights, self._average,
            )
        elif Self.Target == StringTarget:
            return _score_labels[metric](
                rebind[StringTarget](y), rebind[StringTarget](predicted),
                weights, self._average,
            )
        else:
            comptime for i in range(4):
                comptime dtype = (
                    DType.int64 if i == 0 else DType.float32 if i == 1
                    else DType.float64 if i == 2 else DType.bool
                )
                comptime if Self.Target == NDArray[dtype]:
                    return _score_labels[metric](
                        rebind[NDArray[dtype]](y), rebind[NDArray[dtype]](predicted),
                        weights, self._average,
                    )
                elif Self.Target == List[Scalar[dtype]]:
                    ref actual = rebind[List[Scalar[dtype]]](y)
                    ref estimates = rebind[List[Scalar[dtype]]](predicted)
                    return _score_labels[metric](
                        array[dtype](actual, [len(actual)]),
                        array[dtype](estimates, [len(estimates)]), weights, self._average,
                    )
            raise Error("ValueError: unsupported classification target representation")


comptime Accuracy[
    E: Predictor & Deinitable, X: Movable & Deinitable, Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
] = _MetricScorer["accuracy", E, X, Y, weight_dtype]


comptime PrecisionMacro[
    E: Predictor & Deinitable, X: Movable & Deinitable, Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
] = _MetricScorer["precision", E, X, Y, weight_dtype]


comptime RecallMacro[
    E: Predictor & Deinitable, X: Movable & Deinitable, Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
] = _MetricScorer["recall", E, X, Y, weight_dtype]


comptime F1Macro[
    E: Predictor & Deinitable, X: Movable & Deinitable, Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
] = _MetricScorer["f1", E, X, Y, weight_dtype]


def _averaged_metrics() -> List[String]:
    return ["f1", "jaccard", "precision", "recall"]


def _average_suffixes() -> List[String]:
    return ["macro", "micro", "samples", "weighted"]


def _unaveraged_metrics() -> List[String]:
    return [
        "accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision",
        "balanced_accuracy", "completeness_score", "d2_brier_score", "d2_log_loss_score",
        "fowlkes_mallows_score", "homogeneity_score", "matthews_corrcoef", "mutual_info_score",
        "neg_brier_score", "neg_log_loss", "neg_negative_likelihood_ratio",
        "normalized_mutual_info_score", "positive_likelihood_ratio", "rand_score",
        "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted",
        "top_k_accuracy", "v_measure_score",
    ]


def _is_probability_metric(metric: String) -> Bool:
    return metric in (
        "neg_log_loss", "d2_log_loss_score", "neg_brier_score", "d2_brier_score",
    ) or metric.startswith("roc_auc_")


def _prefers_decision(metric: String) -> Bool:
    return metric in ("average_precision", "roc_auc", "top_k_accuracy")


def _lookup(name: String) raises -> Tuple[String, String]:
    if name in _unaveraged_metrics() or _is_regression_metric(name):
        return (name.copy(), "")
    var parts = name.split("_")
    if len(parts) == 1 and String(parts[0]) in _averaged_metrics():
        return (String(parts[0]), "binary")
    if len(parts) == 2:
        var metric = String(parts[0])
        var average = String(parts[1])
        if metric in _averaged_metrics() and average in _average_suffixes():
            return (metric^, average^)
    raise Error(t"ValueError: unknown scorer '{name}'. See get_scorer_names().")


comptime NamedScorer[E: Predictor & Deinitable, weight_dtype: DType = DType.float64] = (
    _MetricScorer[
        "", E, downcast[E.Input, Movable & Deinitable],
        downcast[E.Prediction, Movable & Deinitable], weight_dtype, runtime_name=True,
    ]
)


# Keep the original type name usable by existing CV adapters.
comptime ClassificationScorer[
    E: Predictor & Deinitable, weight_dtype: DType = DType.float64,
] = NamedScorer[E, weight_dtype]


def get_scorer[E: Predictor & Deinitable, weight_dtype: DType = DType.float64](
    name: String,
) raises -> NamedScorer[E, weight_dtype]:
    """Look up a named scorer for predictions, decisions or probabilities."""
    return NamedScorer[E, weight_dtype](name)


def get_scorer_names() -> List[String]:
    """Return the supported dense scorer names in alphabetical order."""
    var names = _unaveraged_metrics()
    comptime for metric in _REGRESSION_METRICS:
        names.append(String(metric))
    var suffixes = _average_suffixes()
    for metric in _averaged_metrics():
        names.append(metric.copy())
        for suffix in suffixes:
            names.append(metric + "_" + suffix)
    sort(Span(names))
    return names^
