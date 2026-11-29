"""Typed adapters for classification metrics."""
from std.builtin.sort import sort
from std.iter import downcast

from moxie._labels import StringTarget
from moxie.base import Predictor, ProbabilityPredictor
from moxie.metrics._classification import accuracy_score
from moxie.metrics._confusion import balanced_accuracy_score, matthews_corrcoef
from moxie.metrics._log_loss import d2_log_loss_score, log_loss
from moxie.metrics._precision_recall import f1_score, jaccard_score, precision_score, recall_score
from moxie.metrics._ranking import roc_auc_score
from moxie.model_selection._evaluation import TypedScorer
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
    elif metric == "precision":
        return precision_score(y, predicted, average=average, sample_weight=weights)
    elif metric == "recall":
        return recall_score(y, predicted, average=average, sample_weight=weights)
    else:
        return f1_score(y, predicted, average=average, sample_weight=weights)


def _single_label_response[dtype: DType](probabilities: NDArray[dtype]) raises -> NDArray[dtype]:
    if probabilities.shape[1] == 2:
        return probabilities[Slice(0, probabilities.shape[0]), 1]
    return probabilities.view_with_layout(probabilities.shape, probabilities.strides, probabilities.offset)


def _score_probability_metric[label_dtype: DType, prob_dtype: DType](
    y: NDArray[label_dtype], probabilities: NDArray[prob_dtype],
    weights: Optional[NDArray[DType.float64]], metric: String,
) raises -> Float64:
    # A multilabel indicator already uses one probability column per output.
    var scores = (
        probabilities.view_with_layout(probabilities.shape, probabilities.strides, probabilities.offset)
        if y.ndim == 2 and y.shape[1] > 1
        else _single_label_response(probabilities)
    )
    if metric.startswith("roc_auc_"):
        var multi_class = "ovr" if metric.startswith("roc_auc_ovr") else "ovo"
        var average = "weighted" if metric.endswith("_weighted") else "macro"
        return roc_auc_score(y, scores, sample_weight=weights, multi_class=multi_class, average=average)
    if metric == "d2_log_loss_score":
        return d2_log_loss_score(y, scores, sample_weight=weights)
    return -log_loss(y, scores, sample_weight=weights)


def _score_probability_metric[
    Label: Hashable & Comparable & Copyable & Deinitable, prob_dtype: DType,
](
    y: List[Label], probabilities: NDArray[prob_dtype],
    weights: Optional[NDArray[DType.float64]], metric: String,
) raises -> Float64:
    var scores = _single_label_response(probabilities)
    if metric.startswith("roc_auc_"):
        var multi_class = "ovr" if metric.startswith("roc_auc_ovr") else "ovo"
        var average = "weighted" if metric.endswith("_weighted") else "macro"
        return roc_auc_score(y, scores, sample_weight=weights, multi_class=multi_class, average=average)
    if metric == "d2_log_loss_score":
        return d2_log_loss_score(y, scores, sample_weight=weights)
    return -log_loss(y, scores, sample_weight=weights)


struct _ClassificationScorer[
    fixed_metric: StaticString,
    E: Predictor & Deinitable,
    XType: Movable & Deinitable,
    Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
](TypedScorer, Copyable, Defaultable):
    comptime Estimator = Self.E
    comptime Input = Self.XType
    comptime Target = Self.Y
    comptime Metadata = Optional[NDArray[Self.weight_dtype]]

    var _metric: String
    var _average: String

    def __init__(out self):
        Self._validate_types()
        self._metric = String(Self.fixed_metric) if Self.fixed_metric != "" else "accuracy"
        self._average = "macro"

    def __init__(out self, name: String) raises:
        comptime assert Self.fixed_metric == "", "A fixed scorer does not accept a name"
        Self._validate_types()
        self._metric, self._average = _lookup(name)
        comptime if not conforms_to(Self.E, ProbabilityPredictor):
            if _is_probability_metric(self._metric):
                raise Error(t"ValueError: scorer '{name}' requires predict_proba")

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
        comptime if Self.fixed_metric == "" and conforms_to(Self.E, ProbabilityPredictor):
            if _is_probability_metric(self._metric):
                comptime E = downcast[Self.E, ProbabilityPredictor]
                comptime for i in range(2):
                    comptime dtype = DType.float32 if i == 0 else DType.float64
                    comptime if E.Probabilities == NDArray[dtype]:
                        var probabilities = rebind_var[NDArray[dtype]](
                            rebind[E](estimator).predict_proba(rebind[E.Input](X))
                        )
                        return self._score_probabilities(y, probabilities, weights)
                raise Error("ValueError: expected Float32 or Float64 dense probabilities")
        var predicted = rebind_var[Self.Target](estimator.predict(rebind[Self.E.Input](X)))
        comptime if Self.fixed_metric != "":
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
            if self._metric == "precision":
                return self._score_metric["precision"](y, predicted, weights)
            return self._score_metric["recall"](y, predicted, weights)

    def _score_probabilities[dtype: DType](
        self, y: Self.Target, probabilities: NDArray[dtype],
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise Error("ValueError: predict_proba must return a matrix with at least two columns")
        comptime if Self.Target == List[String]:
            return _score_probability_metric(rebind[List[String]](y), probabilities, weights, self._metric)
        elif Self.Target == List[Int]:
            return _score_probability_metric(rebind[List[Int]](y), probabilities, weights, self._metric)
        elif Self.Target == StringTarget:
            ref target = rebind[StringTarget](y)
            if target.columns() != 1:
                raise Error("ValueError: string targets must have one label per sample")
            return _score_probability_metric(target.values(), probabilities, weights, self._metric)
        else:
            comptime for i in range(3):
                comptime label_dtype = DType.int64 if i == 0 else DType.float32 if i == 1 else DType.float64
                comptime if Self.Target == NDArray[label_dtype]:
                    return _score_probability_metric(
                        rebind[NDArray[label_dtype]](y), probabilities, weights, self._metric,
                    )
                elif Self.Target == List[Scalar[label_dtype]]:
                    ref target = rebind[List[Scalar[label_dtype]]](y)
                    return _score_probability_metric(
                        array[label_dtype](target, [len(target)]), probabilities, weights, self._metric,
                    )
            raise Error("ValueError: unsupported classification target representation")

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
            comptime for i in range(3):
                comptime dtype = DType.int64 if i == 0 else DType.float32 if i == 1 else DType.float64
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
] = _ClassificationScorer["accuracy", E, X, Y, weight_dtype]


comptime PrecisionMacro[
    E: Predictor & Deinitable, X: Movable & Deinitable, Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
] = _ClassificationScorer["precision", E, X, Y, weight_dtype]


comptime RecallMacro[
    E: Predictor & Deinitable, X: Movable & Deinitable, Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
] = _ClassificationScorer["recall", E, X, Y, weight_dtype]


comptime F1Macro[
    E: Predictor & Deinitable, X: Movable & Deinitable, Y: Movable & Deinitable,
    weight_dtype: DType = DType.float64,
] = _ClassificationScorer["f1", E, X, Y, weight_dtype]


def _averaged_metrics() -> List[String]:
    return ["f1", "jaccard", "precision", "recall"]


def _average_suffixes() -> List[String]:
    return ["macro", "micro", "samples", "weighted"]


def _unaveraged_metrics() -> List[String]:
    return [
        "accuracy", "balanced_accuracy", "d2_log_loss_score", "matthews_corrcoef", "neg_log_loss",
        "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted",
    ]


def _is_probability_metric(metric: String) -> Bool:
    return metric in ("neg_log_loss", "d2_log_loss_score") or metric.startswith("roc_auc_")


def _lookup(name: String) raises -> Tuple[String, String]:
    if name in _unaveraged_metrics():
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


comptime ClassificationScorer[E: Predictor & Deinitable, weight_dtype: DType = DType.float64] = (
    _ClassificationScorer[
        "", E, downcast[E.Input, Movable & Deinitable],
        downcast[E.Prediction, Movable & Deinitable], weight_dtype,
    ]
)


def get_scorer[E: Predictor & Deinitable, weight_dtype: DType = DType.float64](
    name: String,
) raises -> ClassificationScorer[E, weight_dtype]:
    """Look up a named scorer for class labels or dense probabilities."""
    return ClassificationScorer[E, weight_dtype](name)


def get_scorer_names() -> List[String]:
    """Return the supported dense scorer names in alphabetical order."""
    var names = _unaveraged_metrics()
    var suffixes = _average_suffixes()
    for metric in _averaged_metrics():
        names.append(metric.copy())
        for suffix in suffixes:
            names.append(metric + "_" + suffix)
    sort(Span(names))
    return names^
