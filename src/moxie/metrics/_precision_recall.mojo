# Classification semantics from scikit-learn; BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Precision, recall, F-scores and Jaccard on dense classification targets."""
from std.builtin.sort import sort
from std.math import isfinite, isinf, isnan, nan
from std.sys import stderr

from moxie._labels import StringTarget, type_of_target
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._confusion import _Label, _numeric_labels, _validate_weights
from numojo import Item, NDArray, Shape, zeros


@fieldwise_init
struct ClassificationScores(Movable):
    """Per-label scores and support in the requested label order."""

    var precision: List[Float64]
    var recall: List[Float64]
    var fscore: List[Float64]
    var support: List[Float64]


@fieldwise_init
struct AveragedClassificationScores(Copyable, Movable):
    """Scalar scores after applying the requested average."""

    var precision: Float64
    var recall: Float64
    var fscore: Float64


struct _Counts(ImplicitlyCopyable, Movable):
    var true_positive: Float64
    var predicted: Float64
    var actual: Float64

    def __init__(
        out self, true_positive: Float64 = 0, predicted: Float64 = 0, actual: Float64 = 0
    ):
        self.true_positive = true_positive
        self.predicted = predicted
        self.actual = actual

    def add(mut self, actual: Bool, predicted: Bool, weight: Float64):
        if actual:
            self.actual += weight
        if predicted:
            self.predicted += weight
        if actual and predicted:
            self.true_positive += weight

    def merge(mut self, other: Self):
        self.true_positive += other.true_positive
        self.predicted += other.predicted
        self.actual += other.actual

    def union(self) -> Float64:
        return (
            self.true_positive
            + (self.predicted - self.true_positive)
            + (self.actual - self.true_positive)
        )


def _weight(weights: _Weights, row: Int) raises -> Float64:
    return weights.value()[Item(row)] if weights else 1.0


def _single_label_tallies[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    sample_weight: _Weights,
) raises -> Dict[Label, _Counts]:
    _check_rows(len(y_true), len(y_pred))
    _validate_weights(sample_weight, len(y_true))
    var counts = Dict[Label, _Counts]()
    for row in range(len(y_true)):
        ref actual = y_true[row]
        ref predicted = y_pred[row]
        var weight = _weight(sample_weight, row)
        if actual == predicted:
            var tally = counts.get(actual, _Counts())
            tally.add(True, True, weight)
            counts[actual.copy()] = tally
        else:
            var actual_tally = counts.get(actual, _Counts())
            actual_tally.add(True, False, weight)
            counts[actual.copy()] = actual_tally
            var predicted_tally = counts.get(predicted, _Counts())
            predicted_tally.add(False, True, weight)
            counts[predicted.copy()] = predicted_tally
    return counts^


def _sorted_labels[Label: _Label](counts: Dict[Label, _Counts]) -> List[Label]:
    var order = List[Label](capacity=len(counts))
    for label in counts.keys():
        order.append(label.copy())
    sort(Span(order))
    return order^


def _single_label_counts[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    labels: Optional[List[Label]],
    pos_label: Optional[Label],
    average: String,
    sample_weight: _Weights,
) raises -> List[_Counts]:
    if average == "samples":
        _check_rows(len(y_true), len(y_pred))
        raise Error("ValueError: samples averaging requires multilabel targets")
    var counts = _single_label_tallies(y_true, y_pred, sample_weight)

    var result = List[_Counts]()
    if average == "binary":
        if len(counts) > 2:
            raise Error("ValueError: binary averaging requires binary targets")
        var present = pos_label and pos_label.value() in counts
        if not present and len(counts) == 2:
            raise Error("ValueError: pos_label must be one of the observed labels")
        result.append(counts.get(pos_label.value(), _Counts()) if present else _Counts())
    elif labels:
        for label in labels.value():
            result.append(counts.get(label, _Counts()))
    else:
        for label in _sorted_labels(counts):
            result.append(counts.get(label, _Counts()))
    return result^


def _multilabel_counts[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    labels: Optional[List[Scalar[dtype]]],
    average: String,
    sample_weight: _Weights,
) raises -> List[_Counts]:
    if average == "binary":
        raise Error("ValueError: binary averaging requires binary targets")
    var rows = y_true.shape[0]
    var columns = y_true.shape[1]
    _check_rows(rows, y_pred.shape[0])
    if y_pred.shape[1] != columns:
        raise Error("ValueError: multilabel targets must have the same number of columns")
    _validate_weights(sample_weight, rows)
    var selected = List[Int](capacity=columns if not labels else len(labels.value()))
    if labels:
        for label in labels.value():
            var index = Float64(label)
            if (
                not isfinite(index)
                or index < 0
                or index >= Float64(columns)
                or index != Float64(Int(index))
            ):
                raise Error("ValueError: multilabel labels must be valid column indices")
            selected.append(Int(index))
    else:
        for column in range(columns):
            selected.append(column)

    var samplewise = average == "samples"
    var result = List[_Counts](length=rows if samplewise else len(selected), fill=_Counts())
    for row in range(rows):
        var weight = _weight(sample_weight, row)
        if samplewise:
            var tally = _Counts()
            for column in selected:
                tally.add(y_true[Item(row, column)] != 0, y_pred[Item(row, column)] != 0, 1.0)
            result[row] = _Counts(
                tally.true_positive * weight, tally.predicted * weight, tally.actual * weight
            )
        else:
            for i in range(len(selected)):
                var column = selected[i]
                result[i].add(
                    y_true[Item(row, column)] != 0, y_pred[Item(row, column)] != 0, weight
                )
    return result^


def _numeric_counts[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    labels: Optional[List[Scalar[dtype]]],
    pos_label: Scalar[dtype],
    average: String,
    sample_weight: _Weights,
) raises -> List[_Counts]:
    if (y_true.ndim == 2 and y_true.shape[1] > 1) or (
        y_pred.ndim == 2 and y_pred.shape[1] > 1
    ):
        if (
            type_of_target(y_true) != "multilabel-indicator"
            or type_of_target(y_pred) != "multilabel-indicator"
        ):
            raise Error("ValueError: expected matching multilabel indicators")
        return _multilabel_counts(y_true, y_pred, labels, average, sample_weight)
    var order = Optional[List[Scalar[dtype]]]()
    if labels:
        var canonical = List[Scalar[dtype]](capacity=len(labels.value()))
        for label in labels.value():
            canonical.append(0 if label == 0 else label)
        order = canonical^
    var positive = Optional[Scalar[dtype]](0 if pos_label == 0 else pos_label)
    return _single_label_counts(
        _numeric_labels(y_true), _numeric_labels(y_pred), order, positive, average, sample_weight
    )


def _string_counts(
    y_true: StringTarget,
    y_pred: StringTarget,
    labels: Optional[List[String]],
    pos_label: Optional[String],
    average: String,
    sample_weight: _Weights,
) raises -> List[_Counts]:
    if y_true.columns() != 1 or y_pred.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return _single_label_counts(
        y_true.values(), y_pred.values(), labels, pos_label, average, sample_weight
    )


def _list_counts[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    labels: Optional[List[Label]],
    pos_label: Optional[Label],
    average: String,
    sample_weight: _Weights,
) raises -> List[_Counts]:
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    comptime if Label == Int:
        if not pos_label:
            var default_positive = Optional[Label](rebind[Label](Int(1)).copy())
            return _single_label_counts(
                y_true, y_pred, labels, default_positive, average, sample_weight
            )
    return _single_label_counts(y_true, y_pred, labels, pos_label, average, sample_weight)


def _confusion_cells[dtype: DType](
    counts: List[_Counts],
    rows: Int,
    sample_weight: _Weights,
    selected_columns: Optional[Int] = None,
) raises -> NDArray[dtype]:
    if len(counts) > Int.MAX // 32:
        raise Error("ValueError: multilabel confusion matrix dimensions overflow")

    var total = Float64(rows)
    if sample_weight and not selected_columns:
        total = 0
        for row in range(rows):
            total += _weight(sample_weight, row)

    var result = zeros[dtype](Shape(len(counts), 2, 2))
    for i in range(len(counts)):
        if selected_columns:
            total = Float64(selected_columns.value()) * _weight(sample_weight, i)
        ref tally = counts[i]
        var true_positive = tally.true_positive
        var false_positive = tally.predicted - true_positive
        var false_negative = tally.actual - true_positive
        var true_negative = total - true_positive - false_positive - false_negative
        result[Item(i, 0, 0)] = true_negative.cast[dtype]()
        result[Item(i, 0, 1)] = false_positive.cast[dtype]()
        result[Item(i, 1, 0)] = false_negative.cast[dtype]()
        result[Item(i, 1, 1)] = true_positive.cast[dtype]()
    return result^


def _numeric_confusion_cells[dtype: DType, //, out_dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    labels: Optional[List[Scalar[dtype]]],
    samplewise: Bool,
    sample_weight: _Weights,
) raises -> NDArray[out_dtype]:
    var counts = _numeric_counts(
        y_true, y_pred, labels, 1, "samples" if samplewise else "none", sample_weight,
    )
    var selected_columns = Optional[Int]()
    if samplewise:
        selected_columns = y_true.shape[1]
        if labels:
            selected_columns = len(labels.value())
    return _confusion_cells[out_dtype](
        counts, y_true.shape[0], sample_weight, selected_columns,
    )


def multilabel_confusion_matrix[dtype: DType](
    y_true: NDArray[dtype], y_pred: NDArray[dtype], *,
    labels: Optional[List[Scalar[dtype]]] = None,
    samplewise: Bool = False,
) raises -> NDArray[DType.int64]:
    """Count true negatives, false positives, false negatives and true positives."""
    return _numeric_confusion_cells[out_dtype=DType.int64](y_true, y_pred, labels, samplewise, None)


def multilabel_confusion_matrix[dtype: DType](
    y_true: NDArray[dtype], y_pred: NDArray[dtype], *,
    sample_weight: _Weights,
    labels: Optional[List[Scalar[dtype]]] = None,
    samplewise: Bool = False,
) raises -> NDArray[DType.float64]:
    """Sum sample weights in each one-vs-rest or sample-wise confusion cell."""
    return _numeric_confusion_cells[out_dtype=DType.float64](
        y_true, y_pred, labels, samplewise, sample_weight,
    )


def multilabel_confusion_matrix(
    y_true: StringTarget, y_pred: StringTarget, *,
    labels: Optional[List[String]] = None,
    samplewise: Bool = False,
) raises -> NDArray[DType.int64]:
    """Count one-vs-rest confusion cells for string targets."""
    var counts = _string_counts(
        y_true, y_pred, labels, None, "samples" if samplewise else "none", None,
    )
    return _confusion_cells[DType.int64](counts, y_true.rows(), None)


def multilabel_confusion_matrix(
    y_true: StringTarget, y_pred: StringTarget, *,
    sample_weight: _Weights,
    labels: Optional[List[String]] = None,
    samplewise: Bool = False,
) raises -> NDArray[DType.float64]:
    """Sum sample weights in one-vs-rest confusion cells for string targets."""
    var counts = _string_counts(
        y_true, y_pred, labels, None, "samples" if samplewise else "none", sample_weight,
    )
    return _confusion_cells[DType.float64](counts, y_true.rows(), sample_weight)


def multilabel_confusion_matrix[Label: _Label](
    y_true: List[Label], y_pred: List[Label], *,
    labels: Optional[List[Label]] = None,
    samplewise: Bool = False,
) raises -> NDArray[DType.int64]:
    """Count one-vs-rest confusion cells for integer or string label lists."""
    var counts = _list_counts(
        y_true, y_pred, labels, None, "samples" if samplewise else "none", None,
    )
    return _confusion_cells[DType.int64](counts, len(y_true), None)


def multilabel_confusion_matrix[Label: _Label](
    y_true: List[Label], y_pred: List[Label], *,
    sample_weight: _Weights,
    labels: Optional[List[Label]] = None,
    samplewise: Bool = False,
) raises -> NDArray[DType.float64]:
    """Sum sample weights in one-vs-rest confusion cells for label lists."""
    var counts = _list_counts(
        y_true, y_pred, labels, None, "samples" if samplewise else "none", sample_weight,
    )
    return _confusion_cells[DType.float64](counts, len(y_true), sample_weight)


@fieldwise_init
struct _Division:
    var fallback: Float64
    var warn: Bool
    var undefined: Bool

    def divide(mut self, numerator: Float64, denominator: Float64) -> Float64:
        if denominator == 0:
            self.undefined = True
            return self.fallback
        return numerator / denominator

    def report(self, metric: String):
        if self.warn and self.undefined:
            print(
                "UndefinedMetricWarning:", metric,
                "is ill-defined and being set to 0.0", file=stderr,
            )


struct _Ratios:
    var beta: Float64
    var beta_squared: Float64
    var precision: _Division
    var recall: _Division
    var fscore: _Division

    def __init__(out self, beta: Float64, zero_division: Optional[Float64]) raises:
        if isnan(beta) or beta < 0:
            raise Error("ValueError: beta must be nonnegative")
        var fallback = zero_division.value() if zero_division else 0.0
        if fallback != 0 and fallback != 1 and not isnan(fallback):
            raise Error("ValueError: zero_division must be 0, 1, or NaN")
        self.beta = beta
        self.beta_squared = beta * beta
        if isinf(self.beta_squared) and not isinf(beta):
            raise Error("OverflowError: beta squared exceeds Float64 range")
        self.precision = _Division(fallback, not zero_division, False)
        self.recall = _Division(fallback, not zero_division, False)
        self.fscore = _Division(fallback, not zero_division, False)

    def evaluate(mut self, counts: _Counts) -> AveragedClassificationScores:
        var precision = self.precision.divide(counts.true_positive, counts.predicted)
        var recall = self.recall.divide(counts.true_positive, counts.actual)
        var fscore: Float64
        if self.beta == 0:
            fscore = precision
        elif isinf(self.beta_squared):
            fscore = recall
        else:
            fscore = self.fscore.divide(
                (1.0 + self.beta_squared) * counts.true_positive,
                self.beta_squared * counts.actual + counts.predicted,
            )
        return AveragedClassificationScores(precision, recall, fscore)

    def report(self, metric: String):
        if metric == "" or metric == "Precision":
            self.precision.report("Precision")
        if metric == "" or metric == "Recall":
            self.recall.report("Recall")
        if metric == "" or metric == "F-score":
            self.fscore.report("F-score")


struct _Mean:
    var sum: Float64
    var count: Int
    var weighted_sum: Float64
    var total_weight: Float64

    def __init__(out self):
        self.sum = 0
        self.count = 0
        self.weighted_sum = 0
        self.total_weight = 0

    def add(mut self, value: Float64, weight: Float64):
        if not isnan(value):
            self.sum += value
            self.count += 1
            self.weighted_sum += weight * value
            self.total_weight += weight

    def value(self) -> Float64:
        if self.count == 0:
            return nan[DType.float64]()
        # The reference falls back to the unweighted mean if weights cancel.
        if self.total_weight == 0:
            return self.sum / Float64(self.count)
        return self.weighted_sum / self.total_weight


def _per_label_scores(
    counts: List[_Counts], beta: Float64, zero_division: Optional[Float64]
) raises -> ClassificationScores:
    var ratios = _Ratios(beta, zero_division)
    var result = ClassificationScores(
        List[Float64](capacity=len(counts)), List[Float64](capacity=len(counts)),
        List[Float64](capacity=len(counts)), List[Float64](capacity=len(counts)),
    )
    for tally in counts:
        var scores = ratios.evaluate(tally)
        result.precision.append(scores.precision)
        result.recall.append(scores.recall)
        result.fscore.append(scores.fscore)
        result.support.append(tally.actual)
    ratios.report("")
    return result^


def _averaged_scores(
    counts: List[_Counts],
    beta: Float64,
    average: String,
    sample_weight: _Weights,
    zero_division: Optional[Float64],
    metric: String = "",
) raises -> AveragedClassificationScores:
    var ratios = _Ratios(beta, zero_division)
    if average == "binary" or average == "micro":
        var total = _Counts()
        for tally in counts:
            total.merge(tally)
        var result = ratios.evaluate(total)
        ratios.report(metric)
        return result^
    if average != "macro" and average != "weighted" and average != "samples":
        raise Error("ValueError: average must be binary, micro, macro, weighted, or samples")

    var precision = _Mean()
    var recall = _Mean()
    var fscore = _Mean()
    for i in range(len(counts)):
        var tally = counts[i]
        var scores = ratios.evaluate(tally)
        var weight = tally.actual if average == "weighted" else 1.0
        if average == "samples":
            weight = _weight(sample_weight, i)
        precision.add(scores.precision, weight)
        recall.add(scores.recall, weight)
        fscore.add(scores.fscore, weight)
    ratios.report(metric)
    return AveragedClassificationScores(precision.value(), recall.value(), fscore.value())


def _jaccard_division(zero_division: Optional[Float64]) raises -> _Division:
    var fallback = zero_division.or_else(0.0)
    if fallback != 0 and fallback != 1:
        raise Error("ValueError: zero_division must be 0 or 1")
    return _Division(fallback, not zero_division, False)


def _per_label_jaccard(
    counts: List[_Counts], zero_division: Optional[Float64],
) raises -> List[Float64]:
    var division = _jaccard_division(zero_division)
    var result = List[Float64](capacity=len(counts))
    for tally in counts:
        result.append(division.divide(tally.true_positive, tally.union()))
    division.report("Jaccard")
    return result^


def _averaged_jaccard(
    counts: List[_Counts], average: String, sample_weight: _Weights,
    zero_division: Optional[Float64], nondefault_positive: Bool,
) raises -> Float64:
    var division = _jaccard_division(zero_division)
    if average != "binary" and average != "micro" and average != "macro" and (
        average != "weighted" and average != "samples"
    ):
        raise Error("ValueError: average must be binary, micro, macro, weighted, or samples")
    if average != "binary" and nondefault_positive:
        print("UserWarning: pos_label is ignored outside binary averaging", file=stderr)

    if average == "binary" or average == "micro":
        var intersection: Float64 = 0
        var union: Float64 = 0
        for tally in counts:
            intersection += tally.true_positive
            union += tally.union()
        var result = division.divide(intersection, union)
        division.report("Jaccard")
        return result

    var sum: Float64 = 0
    var weighted_sum: Float64 = 0
    var total_weight: Float64 = 0
    var has_support = False
    for i in range(len(counts)):
        var tally = counts[i]
        var weight: Float64 = 1
        if average == "weighted":
            weight = tally.actual
            has_support = has_support or weight != 0
        elif average == "samples":
            weight = _weight(sample_weight, i)
        var score = division.divide(tally.true_positive, tally.union())
        sum += score
        weighted_sum += weight * score
        total_weight += weight
    division.report("Jaccard")
    if has_support or (average == "samples" and sample_weight):
        if total_weight == 0:
            raise Error("ZeroDivisionError: average weights sum to zero")
        return weighted_sum / total_weight
    return sum / Float64(len(counts))


def jaccard_score[dtype: DType](
    y_true: NDArray[dtype], y_pred: NDArray[dtype], *,
    average: String = "binary", labels: Optional[List[Scalar[dtype]]] = None,
    pos_label: Scalar[dtype] = 1, sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return intersection over union for the requested dense label average."""
    var counts = _numeric_counts(y_true, y_pred, labels, pos_label, average, sample_weight)
    return _averaged_jaccard(counts, average, sample_weight, zero_division, pos_label != 1)


def jaccard_score(
    y_true: StringTarget, y_pred: StringTarget, *,
    average: String = "binary", labels: Optional[List[String]] = None,
    pos_label: Optional[String] = None, sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return intersection over union for the requested string label average."""
    var counts = _string_counts(y_true, y_pred, labels, pos_label, average, sample_weight)
    return _averaged_jaccard(counts, average, sample_weight, zero_division, Bool(pos_label))


def jaccard_score[Label: _Label](
    y_true: List[Label], y_pred: List[Label], *,
    average: String = "binary", labels: Optional[List[Label]] = None,
    pos_label: Optional[Label] = None, sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return intersection over union for the requested list label average."""
    var counts = _list_counts(y_true, y_pred, labels, pos_label, average, sample_weight)
    var nondefault_positive = Bool(pos_label)
    comptime if Label == Int:
        nondefault_positive = pos_label and rebind[Int](pos_label.value()) != 1
    return _averaged_jaccard(counts, average, sample_weight, zero_division, nondefault_positive)


def jaccard_score_raw[dtype: DType](
    y_true: NDArray[dtype], y_pred: NDArray[dtype], *,
    labels: Optional[List[Scalar[dtype]]] = None, sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> List[Float64]:
    """Return one Jaccard score per selected label or indicator column."""
    var counts = _numeric_counts(y_true, y_pred, labels, 1, "", sample_weight)
    return _per_label_jaccard(counts, zero_division)


def jaccard_score_raw(
    y_true: StringTarget, y_pred: StringTarget, *,
    labels: Optional[List[String]] = None, sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> List[Float64]:
    """Return one Jaccard score per selected string label."""
    var counts = _string_counts(y_true, y_pred, labels, None, "", sample_weight)
    return _per_label_jaccard(counts, zero_division)


def jaccard_score_raw[Label: _Label](
    y_true: List[Label], y_pred: List[Label], *,
    labels: Optional[List[Label]] = None, sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> List[Float64]:
    """Return one Jaccard score per selected list label."""
    var counts = _list_counts(y_true, y_pred, labels, None, "", sample_weight)
    return _per_label_jaccard(counts, zero_division)


def precision_recall_fscore_support[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    *,
    beta: Float64 = 1.0,
    labels: Optional[List[Scalar[dtype]]] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> ClassificationScores:
    """Return precision, recall, F-beta and support for each selected label."""
    var counts = _numeric_counts(
        y_true, y_pred, labels, 1, "", sample_weight
    )
    return _per_label_scores(counts, beta, zero_division)


def precision_recall_fscore_support[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    *,
    beta: Float64 = 1.0,
    average: String,
    labels: Optional[List[Scalar[dtype]]] = None,
    pos_label: Scalar[dtype] = 1,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> AveragedClassificationScores:
    """Return scalar precision, recall and F-beta for the requested average."""
    var counts = _numeric_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(counts, beta, average, sample_weight, zero_division)


def precision_score[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    *,
    average: String = "binary",
    labels: Optional[List[Scalar[dtype]]] = None,
    pos_label: Scalar[dtype] = 1,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the fraction of predicted positives that are correct."""
    var counts = _numeric_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "Precision"
    ).precision


def recall_score[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    *,
    average: String = "binary",
    labels: Optional[List[Scalar[dtype]]] = None,
    pos_label: Scalar[dtype] = 1,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the fraction of actual positives that were predicted."""
    var counts = _numeric_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "Recall"
    ).recall


def f1_score[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    *,
    average: String = "binary",
    labels: Optional[List[Scalar[dtype]]] = None,
    pos_label: Scalar[dtype] = 1,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the F1 score for the requested average."""
    var counts = _numeric_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "F-score"
    ).fscore


def fbeta_score[dtype: DType](
    y_true: NDArray[dtype],
    y_pred: NDArray[dtype],
    *,
    beta: Float64,
    average: String = "binary",
    labels: Optional[List[Scalar[dtype]]] = None,
    pos_label: Scalar[dtype] = 1,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the F-beta score for the requested average."""
    var counts = _numeric_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, beta, average, sample_weight, zero_division, "F-score"
    ).fscore


def precision_recall_fscore_support(
    y_true: StringTarget,
    y_pred: StringTarget,
    *,
    beta: Float64 = 1.0,
    labels: Optional[List[String]] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> ClassificationScores:
    """Return precision, recall, F-beta and support for each selected label."""
    var counts = _string_counts(
        y_true, y_pred, labels, None, "", sample_weight
    )
    return _per_label_scores(counts, beta, zero_division)


def precision_recall_fscore_support(
    y_true: StringTarget,
    y_pred: StringTarget,
    *,
    beta: Float64 = 1.0,
    average: String,
    labels: Optional[List[String]] = None,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> AveragedClassificationScores:
    """Return scalar precision, recall and F-beta for the requested average."""
    var counts = _string_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(counts, beta, average, sample_weight, zero_division)


def precision_score(
    y_true: StringTarget,
    y_pred: StringTarget,
    *,
    average: String = "binary",
    labels: Optional[List[String]] = None,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the fraction of predicted positives that are correct."""
    var counts = _string_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "Precision"
    ).precision


def recall_score(
    y_true: StringTarget,
    y_pred: StringTarget,
    *,
    average: String = "binary",
    labels: Optional[List[String]] = None,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the fraction of actual positives that were predicted."""
    var counts = _string_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "Recall"
    ).recall


def f1_score(
    y_true: StringTarget,
    y_pred: StringTarget,
    *,
    average: String = "binary",
    labels: Optional[List[String]] = None,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the F1 score for the requested average."""
    var counts = _string_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "F-score"
    ).fscore


def fbeta_score(
    y_true: StringTarget,
    y_pred: StringTarget,
    *,
    beta: Float64,
    average: String = "binary",
    labels: Optional[List[String]] = None,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the F-beta score for the requested average."""
    var counts = _string_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, beta, average, sample_weight, zero_division, "F-score"
    ).fscore


def precision_recall_fscore_support[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    *,
    beta: Float64 = 1.0,
    labels: Optional[List[Label]] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> ClassificationScores:
    """Return precision, recall, F-beta and support for each selected label."""
    var counts = _list_counts(
        y_true, y_pred, labels, None, "", sample_weight
    )
    return _per_label_scores(counts, beta, zero_division)


def precision_recall_fscore_support[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    *,
    beta: Float64 = 1.0,
    average: String,
    labels: Optional[List[Label]] = None,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> AveragedClassificationScores:
    """Return scalar precision, recall and F-beta for the requested average."""
    var counts = _list_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(counts, beta, average, sample_weight, zero_division)


def precision_score[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    *,
    average: String = "binary",
    labels: Optional[List[Label]] = None,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the fraction of predicted positives that are correct."""
    var counts = _list_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "Precision"
    ).precision


def recall_score[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    *,
    average: String = "binary",
    labels: Optional[List[Label]] = None,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the fraction of actual positives that were predicted."""
    var counts = _list_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "Recall"
    ).recall


def f1_score[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    *,
    average: String = "binary",
    labels: Optional[List[Label]] = None,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the F1 score for the requested average."""
    var counts = _list_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, 1.0, average, sample_weight, zero_division, "F-score"
    ).fscore


def fbeta_score[Label: _Label](
    y_true: List[Label],
    y_pred: List[Label],
    *,
    beta: Float64,
    average: String = "binary",
    labels: Optional[List[Label]] = None,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    zero_division: Optional[Float64] = None,
) raises -> Float64:
    """Return the F-beta score for the requested average."""
    var counts = _list_counts(
        y_true, y_pred, labels, pos_label, average, sample_weight
    )
    return _averaged_scores(
        counts, beta, average, sample_weight, zero_division, "F-score"
    ).fscore
