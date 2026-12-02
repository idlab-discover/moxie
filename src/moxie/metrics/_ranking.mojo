# Ranking semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Threshold curves and scalar scores for dense rankings."""

from std.builtin.sort import sort
from std.math import inf, isfinite, isnan, max, min, nan
from std.sys import stderr

from moxie.utils.multiclass import StringTarget, type_of_target
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._confusion import _Label, _numeric_labels, _validate_weights
from numojo import Item, NDArray, Shape, zeros

comptime _Vector = NDArray[DType.float64]


@fieldwise_init
struct RocCurve(Movable):
    """False positive rates, true positive rates and descending thresholds."""

    var fpr: _Vector
    var tpr: _Vector
    var thresholds: _Vector


@fieldwise_init
struct PrecisionRecallCurve(Movable):
    """Precision, recall and ascending thresholds."""

    var precision: _Vector
    var recall: _Vector
    var thresholds: _Vector


@fieldwise_init
struct DetCurve(Movable):
    """False positive rates, false negative rates and ascending thresholds."""

    var fpr: _Vector
    var fnr: _Vector
    var thresholds: _Vector


@fieldwise_init
struct ThresholdConfusionMatrix[score_dtype: DType, count_dtype: DType](Movable):
    """Binary confusion counts for predictions at or above each threshold."""

    var tns: NDArray[Self.count_dtype]
    var fps: NDArray[Self.count_dtype]
    var fns: NDArray[Self.count_dtype]
    var tps: NDArray[Self.count_dtype]
    var thresholds: NDArray[Self.score_dtype]


@fieldwise_init
struct ThresholdMetric[
    score_dtype: DType, Result: Movable & Deinitable
](Movable):
    """One callback result per descending score threshold."""

    var metric_values: List[Self.Result]
    var thresholds: NDArray[Self.score_dtype]


@fieldwise_init
struct _RankedSample(Comparable, Copyable, Movable):
    var score: Float64
    var row: Int

    def __eq__(self, other: Self) -> Bool:
        return self.score == other.score and self.row == other.row

    def __lt__(self, other: Self) -> Bool:
        return self.score > other.score or (
            self.score == other.score and self.row < other.row
        )


@fieldwise_init
struct _Threshold(Copyable, Movable):
    var score: Float64
    var positives: Float64
    var negatives: Float64


def _vector_rows[dtype: DType](values: NDArray[dtype]) raises -> Int:
    if values.ndim != 1 and (values.ndim != 2 or values.shape[1] != 1):
        raise Error("ValueError: expected a vector or a one-column matrix")
    return values.shape[0]


def _vector_value[dtype: DType](values: NDArray[dtype], row: Int) raises -> Float64:
    return Float64(values[Item(row)] if values.ndim == 1 else values[Item(row, 0)])


def auc[x_dtype: DType, y_dtype: DType](
    x: NDArray[x_dtype], y: NDArray[y_dtype]
) raises -> Float64:
    """Integrate y with the trapezoidal rule along monotonic x."""
    comptime assert x_dtype == DType.float32 or x_dtype == DType.float64, (
        "auc requires Float32 or Float64 x coordinates"
    )
    comptime assert y_dtype == DType.float32 or y_dtype == DType.float64, (
        "auc requires Float32 or Float64 y coordinates"
    )
    var rows = _vector_rows(x)
    if _vector_rows(y) != rows or rows < 2:
        raise Error("ValueError: auc requires at least two paired points")
    var increasing = False
    var decreasing = False
    var unordered = False
    var previous_x = _vector_value(x, 0)
    var previous_y = _vector_value(y, 0)
    var area: Float64 = 0
    for row in range(1, rows):
        var next_x = _vector_value(x, row)
        var next_y = _vector_value(y, row)
        var width = next_x - previous_x
        increasing = increasing or width > 0
        unordered = unordered or isnan(width)
        decreasing = decreasing or width < 0
        area += width * (previous_y + next_y) / 2
        previous_x = next_x
        previous_y = next_y
    if decreasing and (increasing or unordered):
        raise Error("ValueError: x must be monotonic")
    return -area if decreasing else area


def _rank_samples[score_dtype: DType](
    rows: Int, y_score: NDArray[score_dtype], weights: _Weights
) raises -> List[_RankedSample]:
    comptime assert score_dtype == DType.float32 or score_dtype == DType.float64, (
        "ranking scores require Float32 or Float64"
    )
    _check_rows(rows, _vector_rows(y_score))
    _validate_weights(weights, rows)
    var ranked = List[_RankedSample](capacity=rows)
    for row in range(rows):
        var score = _vector_value(y_score, row)
        if not isfinite(score):
            raise Error("ValueError: y_score must be finite")
        if not weights or weights.value()[Item(row)] != 0:
            ranked.append(_RankedSample(score, row))
    sort(Span(ranked))
    return ranked^


def _metric_at_thresholds[
    score_dtype: DType,
    prediction_dtype: DType,
    Result: Movable & Deinitable,
    F: def(NDArray[prediction_dtype], _Weights) raises -> Result,
](
    ranked: List[_RankedSample],
    weights: _Weights,
    evaluate: F,
) raises -> ThresholdMetric[score_dtype, Result]:
    # _rank_samples rejects empty inputs and all-zero weights.
    var size = len(ranked)
    var points = 1
    for i in range(1, size):
        points += Int(ranked[i].score != ranked[i - 1].score)
    var thresholds = NDArray[score_dtype](Shape(points))
    var values = List[Result](capacity=points)
    var prediction = zeros[prediction_dtype](Shape(size))
    var sorted_weights: _Weights = None
    if weights:
        var gathered = _Vector(Shape(size))
        for i in range(size):
            gathered[Item(i)] = weights.value()[Item(ranked[i].row)]
        sorted_weights = gathered^
    # Each tied group becomes positive together in the reusable prediction vector.
    for i in range(size):
        prediction[Item(i)] = 1
        var score = ranked[i].score
        if i == size - 1 or ranked[i + 1].score != score:
            thresholds[Item(len(values))] = Scalar[score_dtype](score)
            values.append(evaluate(prediction, sorted_weights))
    return ThresholdMetric(values^, thresholds^)


def _threshold_metric_column_weights(weights: _Weights) raises -> _Weights:
    if weights and weights.value().ndim != 1:
        ref values = weights.value()
        return values.reshape(Shape(_vector_rows(values)))
    return None


def metric_at_thresholds[
    target_dtype: DType, score_dtype: DType, Result: Movable & Deinitable,
    F: def(NDArray[target_dtype], NDArray[target_dtype], _Weights) raises -> Result,
](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    metric_func: F,
    *, sample_weight: _Weights = None,
) raises -> ThresholdMetric[score_dtype, Result]:
    """Evaluate a typed metric at each distinct score using numeric targets."""
    var rows = _vector_rows(y_true)
    comptime if target_dtype.is_floating_point():
        for row in range(rows):
            if not isfinite(_vector_value(y_true, row)):
                raise Error("ValueError: y_true must be finite")
    var column_weights = _threshold_metric_column_weights(sample_weight)
    ref weights = column_weights if column_weights else sample_weight
    var ranked = _rank_samples(rows, y_score, weights)
    var truth = NDArray[target_dtype](Shape(len(ranked)))
    for i in range(len(ranked)):
        var row = ranked[i].row
        truth[Item(i)] = y_true[Item(row)] if y_true.ndim == 1 else y_true[Item(row, 0)]

    def evaluate(
        prediction: NDArray[target_dtype], sorted_weights: _Weights,
    ) raises {imm truth, imm metric_func} -> Result:
        return metric_func(truth, prediction, sorted_weights)

    return _metric_at_thresholds[score_dtype, target_dtype, Result](
        ranked, weights, evaluate,
    )


def metric_at_thresholds[
    Label: _Label, score_dtype: DType, Result: Movable & Deinitable,
    F: def(List[Label], NDArray[DType.int64], _Weights) raises -> Result,
](
    y_true: List[Label], y_score: NDArray[score_dtype],
    metric_func: F,
    *, sample_weight: _Weights = None,
) raises -> ThresholdMetric[score_dtype, Result]:
    """Evaluate a metric with list truth and Int64 binary predictions."""
    comptime assert Label == Int or Label == String, (
        "List targets require Int or String labels"
    )
    var column_weights = _threshold_metric_column_weights(sample_weight)
    ref weights = column_weights if column_weights else sample_weight
    var ranked = _rank_samples(len(y_true), y_score, weights)
    var truth = List[Label](capacity=len(ranked))
    for sample in ranked:
        truth.append(y_true[sample.row].copy())

    def evaluate(
        prediction: NDArray[DType.int64], sorted_weights: _Weights,
    ) raises {imm truth, imm metric_func} -> Result:
        return metric_func(truth, prediction, sorted_weights)

    return _metric_at_thresholds[score_dtype, DType.int64, Result](
        ranked, weights, evaluate,
    )


def metric_at_thresholds[
    score_dtype: DType, Result: Movable & Deinitable,
    F: def(List[String], NDArray[DType.int64], _Weights) raises -> Result,
](
    y_true: StringTarget, y_score: NDArray[score_dtype],
    metric_func: F,
    *, sample_weight: _Weights = None,
) raises -> ThresholdMetric[score_dtype, Result]:
    """Evaluate a metric with string truth and Int64 binary predictions."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return metric_at_thresholds[String, score_dtype, Result, F](
        y_true.values(), y_score, metric_func, sample_weight=sample_weight,
    )


def _thresholds[Label: _Label](
    ranked: List[_RankedSample], y_true: List[Label], pos_label: Optional[Label],
    weights: _Weights, *, include_origin: Bool = False,
) raises -> List[_Threshold]:
    var thresholds = List[_Threshold]()
    if include_origin:
        thresholds.append(_Threshold(inf[DType.float64](), 0, 0))
    var positives: Float64 = 0
    var negatives: Float64 = 0
    for i in range(len(ranked)):
        ref sample = ranked[i]
        var weight = weights.value()[Item(sample.row)] if weights else Float64(1)
        if pos_label and y_true[sample.row] == pos_label.value():
            positives += weight
        else:
            negatives += weight
        if i == len(ranked) - 1 or ranked[i + 1].score != sample.score:
            thresholds.append(_Threshold(sample.score, positives, negatives))
    return thresholds^


def _binary_classes[Label: _Label](y_true: List[Label]) raises -> List[Label]:
    var classes = List[Label](capacity=2)
    for label in y_true:
        if label not in classes:
            if len(classes) == 2:
                raise Error("ValueError: expected binary targets")
            classes.append(label.copy())
    sort(Span(classes))
    return classes^


def _curve_positive[Label: _Label](
    y_true: List[Label], pos_label: Optional[Label], zero: Optional[Label],
    one: Optional[Label], minus_one: Optional[Label],
) raises -> Optional[Label]:
    if pos_label:
        return pos_label.copy()
    var classes = _binary_classes(y_true)
    if one and (
        (len(classes) == 1 and classes[0] == one.value())
        or (zero and classes[0] == zero.value())
        or (minus_one and classes[0] == minus_one.value())
    ):
        if len(classes) == 1 or classes[1] == one.value():
            return one.copy()
    raise Error("ValueError: specify pos_label for this target domain")


def _roc_curve(points: List[_Threshold], drop_intermediate: Bool) raises -> RocCurve:
    var rows = len(points)
    var selected = List[Int](capacity=rows)
    for i in range(rows):
        if drop_intermediate and i > 0 and i < rows - 1:
            ref previous = points[i - 1]
            ref current = points[i]
            ref next = points[i + 1]
            if (
                current.positives - previous.positives == next.positives - current.positives
                and current.negatives - previous.negatives == next.negatives - current.negatives
            ):
                continue
        selected.append(i)

    ref total = points[rows - 1]
    if total.negatives <= 0:
        print(
            "UndefinedMetricWarning: No negative samples in y_true,"
            " false positive value should be meaningless",
            file=stderr,
        )
    if total.positives <= 0:
        print(
            "UndefinedMetricWarning: No positive samples in y_true,"
            " true positive value should be meaningless",
            file=stderr,
        )

    var shape = Shape(len(selected) + 1)
    var fpr = _Vector(shape)
    var tpr = _Vector(shape)
    var thresholds = _Vector(shape)
    fpr[Item(0)] = 0 if total.negatives > 0 else nan[DType.float64]()
    tpr[Item(0)] = 0 if total.positives > 0 else nan[DType.float64]()
    thresholds[Item(0)] = inf[DType.float64]()
    for i in range(len(selected)):
        ref point = points[selected[i]]
        fpr[Item(i + 1)] = (
            point.negatives / total.negatives if total.negatives > 0 else nan[DType.float64]()
        )
        tpr[Item(i + 1)] = (
            point.positives / total.positives if total.positives > 0 else nan[DType.float64]()
        )
        thresholds[Item(i + 1)] = point.score
    return RocCurve(fpr^, tpr^, thresholds^)


def _precision(point: _Threshold) -> Float64:
    var predicted = point.positives + point.negatives
    return point.positives / predicted if predicted != 0 else 0


def _warn_missing_positive():
    print(
        "UserWarning: No positive class found in y_true,"
        " recall is set to one for all thresholds.",
        file=stderr,
    )


def _precision_recall_curve(
    points: List[_Threshold], drop_intermediate: Bool
) raises -> PrecisionRecallCurve:
    var rows = len(points)
    var total = points[rows - 1].positives
    if total == 0:
        _warn_missing_positive()

    var selected = List[Int](capacity=rows)
    for i in range(rows - 1, -1, -1):
        if drop_intermediate and i > 0 and i < rows - 1:
            if (
                points[i - 1].positives == points[i].positives
                and points[i].positives == points[i + 1].positives
            ):
                continue
        selected.append(i)

    var shape = Shape(len(selected) + 1)
    var precision = _Vector(shape)
    var recall = _Vector(shape)
    var thresholds = _Vector(Shape(len(selected)))
    for i in range(len(selected)):
        ref point = points[selected[i]]
        precision[Item(i)] = _precision(point)
        recall[Item(i)] = point.positives / total if total != 0 else 1
        thresholds[Item(i)] = point.score
    precision[Item(len(selected))] = 1
    recall[Item(len(selected))] = 0
    return PrecisionRecallCurve(precision^, recall^, thresholds^)


def _average_precision_score[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], pos_label: Optional[Label],
    sample_weight: _Weights,
) raises -> Float64:
    var ranked = _rank_samples(len(y_true), y_score, sample_weight)
    var classes = _binary_classes(y_true)
    if len(classes) == 2 and (not pos_label or pos_label.value() not in classes):
        raise Error("ValueError: pos_label is absent from the binary target")
    return _average_precision(_thresholds(ranked, y_true, pos_label, sample_weight))


def _average_precision(points: List[_Threshold]) -> Float64:
    var total = points[len(points) - 1].positives
    if total == 0:
        _warn_missing_positive()
        return max(0.0, _precision(points[0]))

    var previous_recall: Float64 = 0
    var area: Float64 = 0
    for point in points:
        var recall = point.positives / total
        area += (recall - previous_recall) * _precision(point)
        previous_recall = recall
    return max(0.0, area)


def _partial_roc_auc(curve: RocCurve, limit: Float64) raises -> Float64:
    var low = 0
    var high = curve.fpr.shape[0]
    while low < high:
        var middle = low + (high - low) // 2
        var x = curve.fpr[Item(middle)]
        if limit < x or isnan(x):
            high = middle
        else:
            low = middle + 1
    var stop = low
    if stop == 0 or stop == curve.fpr.shape[0]:
        raise Error("ValueError: max_fpr could not be interpolated")

    var fpr = _Vector(Shape(stop + 1))
    var tpr = _Vector(Shape(stop + 1))
    for i in range(stop):
        fpr[Item(i)] = curve.fpr[Item(i)]
        tpr[Item(i)] = curve.tpr[Item(i)]
    var previous_x = curve.fpr[Item(stop - 1)]
    var next_x = curve.fpr[Item(stop)]
    var previous_y = curve.tpr[Item(stop - 1)]
    var next_y = curve.tpr[Item(stop)]
    fpr[Item(stop)] = limit
    tpr[Item(stop)] = (
        previous_y + (next_y - previous_y) * (limit - previous_x)
        / (next_x - previous_x)
    )
    var minimum_area = 0.5 * limit * limit
    return 0.5 * (1 + (auc(fpr, tpr) - minimum_area) / (limit - minimum_area))


def _undefined_roc_auc() -> Float64:
    print(
        "UndefinedMetricWarning: Only one class is present in y_true."
        " ROC AUC score is not defined in that case.",
        file=stderr,
    )
    return nan[DType.float64]()


def _binary_roc_auc[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], sample_weight: _Weights,
    max_fpr: Optional[Float64],
) raises -> Float64:
    var limit = _auc_limit(max_fpr)
    var ranked = _rank_samples(len(y_true), y_score, sample_weight)
    var classes = _binary_classes(y_true)
    if len(classes) == 1:
        return _undefined_roc_auc()
    var points = _thresholds(ranked, y_true, Optional(classes[1].copy()), sample_weight)
    return _roc_auc(points, limit)


def _roc_auc(points: List[_Threshold], limit: Float64) raises -> Float64:
    var curve = _roc_curve(points, True)
    if limit == 1:
        return auc(curve.fpr, curve.tpr)
    return _partial_roc_auc(curve, limit)


def _sorted_classes[Label: _Label](
    y_true: List[Label], labels: Optional[List[Label]],
) raises -> List[Label]:
    if labels:
        var classes = labels.value().copy()
        for i in range(1, len(classes)):
            if not classes[i - 1] < classes[i]:
                raise Error("ValueError: labels must be unique and sorted")
        return classes^

    var seen = Dict[Label, Bool]()
    var classes = List[Label]()
    for label in y_true:
        if not seen.get(label, False):
            seen[label.copy()] = True
            classes.append(label.copy())
    sort(Span(classes))
    return classes^


def _canonical_score_labels[dtype: DType](
    labels: Optional[List[Scalar[dtype]]],
) -> Optional[List[Scalar[dtype]]]:
    if not labels:
        return None
    var canonical = List[Scalar[dtype]](capacity=len(labels.value()))
    for label in labels.value():
        canonical.append(0 if label == 0 else label)
    return canonical^


def _multiclass_codes[probabilities: Bool, Label: _Label, dtype: DType](
    y_true: List[Label], y_score: NDArray[dtype], labels: Optional[List[Label]],
) raises -> List[Int]:
    comptime assert dtype == DType.float32 or dtype == DType.float64, (
        "ranking scores require Float32 or Float64"
    )
    if y_score.ndim != 2 or y_score.shape[1] < 3:
        raise Error("ValueError: multiclass ranking requires at least three score columns")
    _check_rows(len(y_true), y_score.shape[0])
    var classes = _sorted_classes(y_true, labels)
    if len(classes) != y_score.shape[1]:
        raise Error("ValueError: y_score must have one column per class")

    var index = Dict[Label, Int]()
    for column in range(len(classes)):
        index[classes[column].copy()] = column
    var codes = List[Int](capacity=len(y_true))
    for row in range(len(y_true)):
        var code = index.get(y_true[row], -1)
        if code < 0:
            raise Error("ValueError: y_true contains labels absent from labels")
        codes.append(code)
        var total: Float64 = 0
        for column in range(len(classes)):
            var score = Float64(y_score[Item(row, column)])
            if not isfinite(score):
                raise Error("ValueError: y_score must be finite")
            comptime if probabilities:
                total += score
        comptime if probabilities:
            if not isfinite(total) or abs(total - 1) > 1e-8 + 1e-5 * abs(total):
                raise Error("ValueError: multiclass scores must sum to one per row")
    return codes^


def _check_ranking_weights(
    sample_weight: _Weights, rows: Int, *, finite: Bool = True,
) raises:
    if sample_weight:
        ref weights = sample_weight.value()
        if weights.ndim != 1 or weights.shape[0] != rows:
            raise Error("ValueError: sample_weight must be a vector with one value per sample")
        if finite:
            for row in range(rows):
                if not isfinite(weights[Item(row)]):
                    raise Error("ValueError: sample_weight must be finite")


def _check_ranking_average(average: String) raises:
    if average not in ("macro", "weighted", "micro", "samples"):
        raise Error("ValueError: average must be macro, weighted, micro or samples")


def _check_roc_multiclass(multi_class: String) raises:
    if multi_class not in ("raise", "ovr", "ovo"):
        raise Error("ValueError: multi_class must be raise, ovr or ovo")


def _auc_limit(max_fpr: Optional[Float64]) raises -> Float64:
    var limit = max_fpr.or_else(1.0)
    if not isfinite(limit) or limit <= 0 or limit > 1:
        raise Error("ValueError: max_fpr must be in (0, 1]")
    return limit


def _is_indicator_matrix[dtype: DType](y: NDArray[dtype]) raises -> Bool:
    return y.ndim == 2 and y.shape[1] > 1


def _check_multilabel_scores[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    sample_weight: _Weights, *, finite_weights: Bool = True,
) raises:
    comptime assert score_dtype in (DType.float32, DType.float64), (
        "ranking scores require Float32 or Float64"
    )
    if not _is_indicator_matrix(y_true) or y_score.ndim != 2:
        raise Error("ValueError: expected rank-two multilabel targets and scores")
    var rows = y_true.shape[0]
    var columns = y_true.shape[1]
    _check_rows(rows, y_score.shape[0])
    if columns != y_score.shape[1]:
        raise Error("ValueError: expected one score column per label")
    _check_ranking_weights(sample_weight, rows, finite=finite_weights)

    var ordinary_indicators = True
    for row in range(rows):
        for column in range(columns):
            var index = Item(row, column)
            var target = y_true[index]
            ordinary_indicators = ordinary_indicators and (target == 0 or target == 1)
            if not isfinite(Float64(y_score[index])):
                raise Error("ValueError: y_score must be finite")
    if not ordinary_indicators and type_of_target(y_true) != "multilabel-indicator":
        raise Error("ValueError: expected multilabel indicator targets")


def _multilabel_binary[roc: Bool, dtype: DType](
    truth: List[Scalar[dtype]], scores: _Vector, weights: _Weights, limit: Float64,
) raises -> Float64:
    var positive = Optional[Scalar[dtype]](1)
    comptime if roc:
        var classes = _binary_classes(truth)
        if len(classes) == 1:
            return _undefined_roc_auc()
        if classes[1] != 1 or (classes[0] != 0 and classes[0] != -1):
            raise Error("ValueError: ROC AUC indicators require {0, 1} or {-1, 1}")

    var ranked = _rank_samples(len(truth), scores, weights)
    var points = _thresholds(ranked, truth, positive, weights)
    comptime if roc:
        return _roc_auc(points, limit)
    else:
        return _average_precision(points)


def _multilabel_micro[roc: Bool, target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    sample_weight: _Weights, limit: Float64,
) raises -> Float64:
    var rows = y_true.shape[0]
    var columns = y_true.shape[1]
    if rows > Int.MAX // 8 // columns:
        raise Error("ValueError: flattened multilabel scores exceed addressable size")
    var cells = rows * columns
    var truth = List[Scalar[target_dtype]](capacity=cells)
    var scores = _Vector(Shape(cells))
    var weights: _Weights = None
    if sample_weight:
        var expanded = _Vector(Shape(cells))
        for row in range(rows):
            var weight = sample_weight.value()[Item(row)]
            for column in range(columns):
                expanded[Item(row * columns + column)] = weight
        weights = expanded^

    for row in range(rows):
        for column in range(columns):
            var index = Item(row, column)
            truth.append(y_true[index])
            scores[Item(row * columns + column)] = Float64(y_score[index])
    return _multilabel_binary[roc](truth, scores, weights, limit)


def _multilabel_axis_scores[roc: Bool, target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    sample_weight: _Weights, limit: Float64, *, by_sample: Bool = False,
) raises -> _Vector:
    var rows = y_true.shape[0]
    var columns = y_true.shape[1]
    var slices = rows if by_sample else columns
    var width = columns if by_sample else rows
    var result = _Vector(Shape(slices))
    var truth = List[Scalar[target_dtype]](length=width, fill=0)
    var scores = _Vector(Shape(width))
    for i in range(slices):
        for j in range(width):
            var index = Item(i, j) if by_sample else Item(j, i)
            truth[j] = y_true[index]
            scores[Item(j)] = Float64(y_score[index])
        if by_sample:
            result[Item(i)] = _multilabel_binary[roc](truth, scores, None, limit)
        else:
            result[Item(i)] = _multilabel_binary[roc](truth, scores, sample_weight, limit)
    return result^


def _multilabel_average[roc: Bool, target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    sample_weight: _Weights, limit: Float64, average: String,
) raises -> Float64:
    var by_sample = average == "samples"
    _check_multilabel_scores(y_true, y_score, sample_weight, finite_weights=not by_sample)
    if average == "micro":
        return _multilabel_micro[roc](y_true, y_score, sample_weight, limit)

    var size = y_true.shape[0] if by_sample else y_true.shape[1]
    var weights: _Weights = None
    var total_weight = Float64(size)
    if average == "weighted":
        var support = _Vector(Shape(size))
        total_weight = 0
        for column in range(size):
            var column_support: Float64 = 0
            for row in range(y_true.shape[0]):
                var weight = sample_weight.value()[Item(row)] if sample_weight else Float64(1)
                column_support += weight * Float64(y_true[Item(row, column)])
            support[Item(column)] = column_support
            total_weight += column_support
        if abs(total_weight) <= 1e-8:
            return 0
        weights = support^

    var scores = _multilabel_axis_scores[roc](
        y_true, y_score, sample_weight, limit, by_sample=by_sample,
    )
    var total: Float64 = 0
    if by_sample and sample_weight:
        total_weight = 0
    for i in range(size):
        var weight: Float64 = 1
        if weights:
            weight = weights.value()[Item(i)]
        elif by_sample and sample_weight:
            weight = sample_weight.value()[Item(i)]
            total_weight += weight
        if weight != 0:
            total += weight * scores[Item(i)]
    if total_weight == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    return total / total_weight


def _ovr_scores[roc: Bool, dtype: DType](
    codes: List[Int], y_score: NDArray[dtype], sample_weight: _Weights,
    *, by_sample: Bool = False,
) raises -> _Vector:
    var rows = len(codes)
    _check_ranking_weights(sample_weight, rows, finite=not by_sample)
    var columns = y_score.shape[1]
    var slices = rows if by_sample else columns
    var width = columns if by_sample else rows
    var result = _Vector(Shape(slices))
    var scores = _Vector(Shape(width))
    var truth = List[Int](length=width, fill=0)
    var unweighted: _Weights = None
    ref ranking_weights = unweighted if by_sample else sample_weight
    for i in range(slices):
        var positives = 0
        for j in range(width):
            var row = i if by_sample else j
            var column = j if by_sample else i
            truth[j] = Int(codes[row] == column)
            scores[Item(j)] = Float64(y_score[Item(row, column)])
            comptime if roc:
                positives += truth[j]
        comptime if roc:
            if positives == 0 or positives == rows:
                result[Item(i)] = _undefined_roc_auc()
            else:
                result[Item(i)] = _binary_roc_auc(truth, scores, sample_weight, None)
        else:
            result[Item(i)] = _multilabel_binary[False](
                truth, scores, ranking_weights, 1,
            )
    return result^


def _micro_ovr_score[roc: Bool, dtype: DType](
    codes: List[Int], y_score: NDArray[dtype], sample_weight: _Weights,
) raises -> Float64:
    var columns = y_score.shape[1]
    if len(codes) > Int.MAX // 8 // columns:
        raise Error("ValueError: flattened multiclass scores exceed addressable size")
    var cells = len(codes) * columns
    var scores = _Vector(Shape(cells))
    var truth = List[Int](capacity=cells)
    var weights: _Weights = None
    if sample_weight:
        var expanded = _Vector(Shape(cells))
        for row in range(len(codes)):
            var weight = sample_weight.value()[Item(row)]
            for column in range(columns):
                expanded[Item(row * columns + column)] = weight
        weights = expanded^
    for row in range(len(codes)):
        for column in range(columns):
            truth.append(Int(codes[row] == column))
            scores[Item(row * columns + column)] = Float64(y_score[Item(row, column)])
    comptime if roc:
        return _binary_roc_auc(truth, scores, weights, None)
    else:
        return _multilabel_binary[False](truth, scores, weights, 1)


def _ovo_auc[dtype: DType](
    codes: List[Int], y_score: NDArray[dtype], weighted: Bool,
) raises -> Float64:
    var groups = List[List[Int]](capacity=y_score.shape[1])
    for _ in range(y_score.shape[1]):
        groups.append(List[Int]())
    for row in range(len(codes)):
        groups[codes[row]].append(row)

    var total: Float64 = 0
    var mass: Float64 = 0
    for a in range(len(groups)):
        if not groups[a]:
            continue
        for b in range(a + 1, len(groups)):
            if not groups[b]:
                continue
            var size = len(groups[a]) + len(groups[b])
            var truth = List[Int](capacity=size)
            var a_scores = _Vector(Shape(size))
            var b_scores = _Vector(Shape(size))
            comptime for side in range(2):
                var column = a if side == 0 else b
                for row in groups[column]:
                    var i = len(truth)
                    truth.append(Int(column == a))
                    a_scores[Item(i)] = Float64(y_score[Item(row, a)])
                    b_scores[Item(i)] = Float64(y_score[Item(row, b)])
            var a_auc = _binary_roc_auc(truth, a_scores, None, None)
            for i in range(size):
                truth[i] = 1 - truth[i]
            var b_auc = _binary_roc_auc(truth, b_scores, None, None)
            var weight = Float64(size if weighted else 1)
            total += weight * (a_auc + b_auc) / 2
            mass += weight
    if mass == 0:
        if weighted:
            raise Error("ZeroDivisionError: no observed class pairs to weight")
        return nan[DType.float64]()
    return total / mass


def _roc_auc_score[Label: _Label, dtype: DType](
    y_true: List[Label], y_score: NDArray[dtype], labels: Optional[List[Label]],
    sample_weight: _Weights, max_fpr: Optional[Float64], multi_class: String,
    average: String,
) raises -> Float64:
    _check_roc_multiclass(multi_class)
    _check_ranking_average(average)
    if y_score.ndim != 2 or y_score.shape[1] <= 2:
        return _binary_roc_auc(y_true, y_score, sample_weight, max_fpr)
    if multi_class == "raise":
        raise Error("ValueError: specify multi_class as ovr or ovo")
    if max_fpr.or_else(1.0) != 1:
        raise Error("ValueError: partial ROC AUC is only available for binary targets")
    if average == "samples" or (average == "micro" and multi_class == "ovo"):
        raise Error("ValueError: invalid average for multiclass ROC AUC")

    var codes = _multiclass_codes[True](y_true, y_score, labels)
    if multi_class == "ovo":
        if sample_weight:
            raise Error("ValueError: sample_weight is unsupported for one-vs-one ROC AUC")
        return _ovo_auc(codes, y_score, average == "weighted")

    return _ovr_average[True](codes, y_score, sample_weight, average)


def _ovr_average[roc: Bool, dtype: DType](
    codes: List[Int], y_score: NDArray[dtype], sample_weight: _Weights,
    average: String,
) raises -> Float64:
    if average == "micro":
        _check_ranking_weights(sample_weight, len(codes))
        return _micro_ovr_score[roc](codes, y_score, sample_weight)

    var by_sample = average == "samples"
    var size = len(codes) if by_sample else y_score.shape[1]
    var support = List[Float64]()
    var total_weight = Float64(size)
    if average == "weighted":
        _check_ranking_weights(sample_weight, len(codes))
        support = List[Float64](length=size, fill=0)
        for row in range(len(codes)):
            var weight = sample_weight.value()[Item(row)] if sample_weight else Float64(1)
            support[codes[row]] += weight
        total_weight = 0
        for weight in support:
            total_weight += weight
        if abs(total_weight) <= 1e-8:
            return 0

    var scores = _ovr_scores[roc](codes, y_score, sample_weight, by_sample=by_sample)
    var total: Float64 = 0
    if by_sample and sample_weight:
        total_weight = 0
    for i in range(size):
        var weight: Float64 = 1
        if by_sample and sample_weight:
            weight = sample_weight.value()[Item(i)]
            total_weight += weight
        elif support:
            weight = support[i]
        if weight != 0:
            total += weight * scores[Item(i)]
    if total_weight == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    return total / total_weight


def _int_default[Label: _Label](value: Int) -> Optional[Label]:
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    comptime if Label == Int:
        return Optional(rebind[Label](value).copy())
    return None


def _confusion_matrix_at_thresholds[
    count_dtype: DType, Label: _Label, score_dtype: DType,
](
    y_true: List[Label], y_score: NDArray[score_dtype],
    positive: Optional[Label], weights: _Weights,
) raises -> ThresholdConfusionMatrix[score_dtype, count_dtype]:
    var ranked = _rank_samples(len(y_true), y_score, weights)
    var points = _thresholds(ranked, y_true, positive, weights)
    var shape = Shape(len(points))
    var tns = NDArray[count_dtype](shape)
    var fps = NDArray[count_dtype](shape)
    var fns = NDArray[count_dtype](shape)
    var tps = NDArray[count_dtype](shape)
    var thresholds = NDArray[score_dtype](shape)
    ref total = points[len(points) - 1]
    # The reference subtracts the final and running counts in the output dtype.
    var positives = Scalar[count_dtype](total.positives)
    var negatives = Scalar[count_dtype](total.negatives)
    for i in range(len(points)):
        ref point = points[i]
        var tp = Scalar[count_dtype](point.positives)
        var fp = Scalar[count_dtype](point.negatives)
        var index = Item(i)
        tns[index] = negatives - fp
        fps[index] = fp
        fns[index] = positives - tp
        tps[index] = tp
        thresholds[index] = Scalar[score_dtype](point.score)
    return ThresholdConfusionMatrix(tns^, fps^, fns^, tps^, thresholds^)


def _numeric_threshold_confusion[
    count_dtype: DType, target_dtype: DType, score_dtype: DType,
](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype],
    pos_label: Optional[Scalar[target_dtype]], sample_weight: _Weights,
) raises -> ThresholdConfusionMatrix[score_dtype, count_dtype]:
    var labels = _numeric_labels(y_true)
    var positive = _curve_positive(
        labels, pos_label, Optional[Scalar[target_dtype]](0),
        Optional[Scalar[target_dtype]](1), Optional[Scalar[target_dtype]](-1),
    )
    return _confusion_matrix_at_thresholds[count_dtype](
        labels, y_score, positive, sample_weight,
    )


def confusion_matrix_at_thresholds[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    pos_label: Optional[Scalar[target_dtype]] = None,
) raises -> ThresholdConfusionMatrix[score_dtype, score_dtype]:
    """Compute unweighted confusion counts at descending distinct scores."""
    return _numeric_threshold_confusion[score_dtype](y_true, y_score, pos_label, None)


def confusion_matrix_at_thresholds[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    pos_label: Optional[Scalar[target_dtype]] = None, sample_weight: _Weights,
) raises -> ThresholdConfusionMatrix[score_dtype, DType.float64]:
    """Compute Float64 confusion counts with optional sample weights."""
    return _numeric_threshold_confusion[DType.float64](
        y_true, y_score, pos_label, sample_weight,
    )


def confusion_matrix_at_thresholds[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], *,
    pos_label: Optional[Label] = None,
) raises -> ThresholdConfusionMatrix[score_dtype, score_dtype]:
    """Compute unweighted confusion counts at descending distinct scores."""
    var positive = _curve_positive(
        y_true, pos_label, _int_default[Label](0), _int_default[Label](1),
        _int_default[Label](-1),
    )
    return _confusion_matrix_at_thresholds[score_dtype](y_true, y_score, positive, None)


def confusion_matrix_at_thresholds[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], *,
    pos_label: Optional[Label] = None, sample_weight: _Weights,
) raises -> ThresholdConfusionMatrix[score_dtype, DType.float64]:
    """Compute Float64 confusion counts with optional sample weights."""
    var positive = _curve_positive(
        y_true, pos_label, _int_default[Label](0), _int_default[Label](1),
        _int_default[Label](-1),
    )
    return _confusion_matrix_at_thresholds[DType.float64](
        y_true, y_score, positive, sample_weight,
    )


def confusion_matrix_at_thresholds[score_dtype: DType](
    y_true: StringTarget, y_score: NDArray[score_dtype], *,
    pos_label: Optional[String] = None,
) raises -> ThresholdConfusionMatrix[score_dtype, score_dtype]:
    """Compute unweighted confusion counts at descending distinct scores."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return confusion_matrix_at_thresholds(y_true.values(), y_score, pos_label=pos_label)


def confusion_matrix_at_thresholds[score_dtype: DType](
    y_true: StringTarget, y_score: NDArray[score_dtype], *,
    pos_label: Optional[String] = None, sample_weight: _Weights,
) raises -> ThresholdConfusionMatrix[score_dtype, DType.float64]:
    """Compute Float64 confusion counts with optional sample weights."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return confusion_matrix_at_thresholds(
        y_true.values(), y_score, pos_label=pos_label, sample_weight=sample_weight,
    )


def _det_endpoint[first: Bool](
    points: List[_Threshold], selected: List[Int], target: Float64
) -> Int:
    var low = 0
    var high = len(selected)
    while low < high:
        var mid = low + (high - low) // 2
        ref point = points[selected[mid]]
        var before = point.negatives <= target if first else point.positives < target
        if before:
            low = mid + 1
        else:
            high = mid
    comptime if first:
        return low - 1
    else:
        return low


def _det_curve[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype],
    pos_label: Optional[Label], zero: Optional[Label], one: Optional[Label],
    minus_one: Optional[Label], weights: _Weights, drop_intermediate: Bool,
) raises -> DetCurve:
    var ranked = _rank_samples(len(y_true), y_score, weights)
    if len(_binary_classes(y_true)) != 2:
        raise Error("ValueError: DET curves require two classes in y_true")
    var positive = _curve_positive(y_true, pos_label, zero, one, minus_one)
    var points = _thresholds(ranked, y_true, positive, weights, include_origin=True)
    var last = len(points) - 1
    var selected = List[Int](capacity=len(points))
    for i in range(len(points)):
        if drop_intermediate and i > 0 and i < last:
            var previous_delta = points[i].positives - points[i - 1].positives
            var next_delta = points[i + 1].positives - points[i].positives
            if previous_delta == 0 and next_delta == 0:
                continue
        selected.append(i)

    ref total = points[last]
    var first = _det_endpoint[True](points, selected, 0)
    # A signed weight can make the counts nonmonotonic. Preserve the
    # reference's binary-search endpoint selection and inclusive slice.
    if first < 0:
        first = 0
    var stop = min(
        _det_endpoint[False](points, selected, total.positives) + 1, len(selected)
    )
    var length = max(stop - first, 0)
    var fpr = _Vector(Shape(length))
    var fnr = _Vector(Shape(length))
    var thresholds = _Vector(Shape(length))
    for i in range(length):
        ref point = points[selected[stop - 1 - i]]
        fpr[Item(i)] = point.negatives / total.negatives
        fnr[Item(i)] = (total.positives - point.positives) / total.positives
        thresholds[Item(i)] = point.score
    return DetCurve(fpr^, fnr^, thresholds^)


def det_curve[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    pos_label: Optional[Scalar[target_dtype]] = None,
    sample_weight: _Weights = None,
    drop_intermediate: Bool = False,
) raises -> DetCurve:
    """Compute false positive and false negative rates at ascending thresholds."""
    return _det_curve(
        _numeric_labels(y_true), y_score, pos_label, Optional[Scalar[target_dtype]](0),
        Optional[Scalar[target_dtype]](1), Optional[Scalar[target_dtype]](-1),
        sample_weight, drop_intermediate,
    )


def det_curve[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], *,
    pos_label: Optional[Label] = None, sample_weight: _Weights = None,
    drop_intermediate: Bool = False,
) raises -> DetCurve:
    """Compute false positive and false negative rates at ascending thresholds."""
    return _det_curve(
        y_true, y_score, pos_label, _int_default[Label](0), _int_default[Label](1),
        _int_default[Label](-1), sample_weight, drop_intermediate,
    )


def det_curve[score_dtype: DType](
    y_true: StringTarget, y_score: NDArray[score_dtype], *,
    pos_label: Optional[String] = None, sample_weight: _Weights = None,
    drop_intermediate: Bool = False,
) raises -> DetCurve:
    """Compute false positive and false negative rates at ascending thresholds."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return det_curve(
        y_true.values(), y_score, pos_label=pos_label, sample_weight=sample_weight,
        drop_intermediate=drop_intermediate,
    )


def _top_k_accuracy_score[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], labels: Optional[List[Label]],
    k: Int, normalize: Bool, sample_weight: _Weights,
) raises -> Float64:
    comptime assert score_dtype == DType.float32 or score_dtype == DType.float64, (
        "ranking scores require Float32 or Float64"
    )
    if k < 1:
        raise Error("ValueError: k must be positive")
    if y_score.ndim != 1 and y_score.ndim != 2:
        raise Error("ValueError: expected a score vector or matrix")
    var rows = len(y_true)
    _check_rows(rows, y_score.shape[0])

    var index = Dict[Label, Int]()
    var classes = _sorted_classes(y_true, labels)
    for i in range(len(classes)):
        index[classes[i].copy()] = i

    var binary = len(classes) <= 2
    if binary:
        _ = _vector_rows(y_score)
        if len(classes) != 2:
            raise Error("ValueError: binary scores require two classes. Supply labels if needed")
    elif y_score.ndim != 2 or y_score.shape[1] != len(classes):
        raise Error("ValueError: y_score must have one column per class")

    if sample_weight:
        ref weights = sample_weight.value()
        if weights.ndim != 1 or weights.shape[0] != rows:
            raise Error("ValueError: sample_weight must have one value per sample")

    var boundary: Float64 = 0.5
    if binary:
        for row in range(rows):
            var score = _vector_value(y_score, row)
            if not isfinite(score):
                raise Error("ValueError: y_score must be finite")
            if score < 0 or score > 1:
                boundary = 0

    var hits: Float64 = 0
    var total: Float64 = 0
    for row in range(rows):
        var actual = index.get(y_true[row], -1)
        if actual < 0:
            raise Error("ValueError: y_true contains labels absent from labels")
        var weight = sample_weight.value()[Item(row)] if sample_weight else Float64(1)
        var hit: Bool
        if binary:
            hit = k >= 2 or Int(_vector_value(y_score, row) > boundary) == actual
        else:
            var true_score = y_score[Item(row, actual)]
            var ahead = 0
            # A class is in the top k precisely when fewer than k classes
            # outrank it. Equal scores favor the greater class index.
            for column in range(len(classes)):
                var score = y_score[Item(row, column)]
                if not isfinite(score):
                    raise Error("ValueError: y_score must be finite")
                ahead += Int(
                    score > true_score or (score == true_score and column > actual)
                )
            hit = ahead < k
        hits += Float64(hit) * weight
        total += weight

    if k >= len(classes):
        print(
            "UndefinedMetricWarning: 'k' (", k,
            ") greater than or equal to 'n_classes' (", len(classes),
            ") will result in a perfect score and is therefore meaningless.",
            sep="", file=stderr,
        )
    if not normalize:
        return hits
    if total == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")
    return hits / total


def top_k_accuracy_score[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    k: Int = 2, normalize: Bool = True, sample_weight: _Weights = None,
    labels: Optional[List[Scalar[target_dtype]]] = None,
) raises -> Float64:
    """Score the weighted fraction or count of labels in the top k classes."""
    return _top_k_accuracy_score(
        _numeric_labels(y_true), y_score, _canonical_score_labels(labels),
        k, normalize, sample_weight,
    )


def top_k_accuracy_score[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], *,
    k: Int = 2, normalize: Bool = True, sample_weight: _Weights = None,
    labels: Optional[List[Label]] = None,
) raises -> Float64:
    """Score the weighted fraction or count of labels in the top k classes."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    return _top_k_accuracy_score(y_true, y_score, labels, k, normalize, sample_weight)


def top_k_accuracy_score[score_dtype: DType](
    y_true: StringTarget, y_score: NDArray[score_dtype], *,
    k: Int = 2, normalize: Bool = True, sample_weight: _Weights = None,
    labels: Optional[List[String]] = None,
) raises -> Float64:
    """Score the weighted fraction or count of labels in the top k classes."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return top_k_accuracy_score(
        y_true.values(), y_score, k=k, normalize=normalize, sample_weight=sample_weight,
        labels=labels,
    )


def roc_curve[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype],
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[Scalar[target_dtype]] = None,
    sample_weight: _Weights = None,
    drop_intermediate: Bool = True,
) raises -> RocCurve:
    """Compute false and true positive rates at descending thresholds."""
    var labels = _numeric_labels(y_true)
    var one = Optional[Scalar[target_dtype]](1)
    var zero = Optional[Scalar[target_dtype]](0)
    var minus_one = Optional[Scalar[target_dtype]](-1)
    var ranked = _rank_samples(len(labels), y_score, sample_weight)
    var positive = _curve_positive(labels, pos_label, zero, one, minus_one)
    return _roc_curve(
        _thresholds(ranked, labels, positive, sample_weight), drop_intermediate
    )


def roc_curve[Label: _Label, score_dtype: DType](
    y_true: List[Label],
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    drop_intermediate: Bool = True,
) raises -> RocCurve:
    """Compute false and true positive rates at descending thresholds."""
    var ranked = _rank_samples(len(y_true), y_score, sample_weight)
    var positive = _curve_positive(
        y_true, pos_label, _int_default[Label](0), _int_default[Label](1),
        _int_default[Label](-1),
    )
    return _roc_curve(
        _thresholds(ranked, y_true, positive, sample_weight), drop_intermediate
    )


def roc_curve[score_dtype: DType](
    y_true: StringTarget,
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    drop_intermediate: Bool = True,
) raises -> RocCurve:
    """Compute false and true positive rates at descending thresholds."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return roc_curve(
        y_true.values(), y_score, pos_label=pos_label, sample_weight=sample_weight,
        drop_intermediate=drop_intermediate,
    )


def precision_recall_curve[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype],
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[Scalar[target_dtype]] = None,
    sample_weight: _Weights = None,
    drop_intermediate: Bool = False,
) raises -> PrecisionRecallCurve:
    """Compute precision and recall at ascending thresholds."""
    var labels = _numeric_labels(y_true)
    var one = Optional[Scalar[target_dtype]](1)
    var zero = Optional[Scalar[target_dtype]](0)
    var minus_one = Optional[Scalar[target_dtype]](-1)
    var ranked = _rank_samples(len(labels), y_score, sample_weight)
    var positive = _curve_positive(labels, pos_label, zero, one, minus_one)
    return _precision_recall_curve(
        _thresholds(ranked, labels, positive, sample_weight), drop_intermediate
    )


def precision_recall_curve[Label: _Label, score_dtype: DType](
    y_true: List[Label],
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    drop_intermediate: Bool = False,
) raises -> PrecisionRecallCurve:
    """Compute precision and recall at ascending thresholds."""
    var ranked = _rank_samples(len(y_true), y_score, sample_weight)
    var positive = _curve_positive(
        y_true, pos_label, _int_default[Label](0), _int_default[Label](1),
        _int_default[Label](-1),
    )
    return _precision_recall_curve(
        _thresholds(ranked, y_true, positive, sample_weight), drop_intermediate
    )


def precision_recall_curve[score_dtype: DType](
    y_true: StringTarget,
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    drop_intermediate: Bool = False,
) raises -> PrecisionRecallCurve:
    """Compute precision and recall at ascending thresholds."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return precision_recall_curve(
        y_true.values(), y_score, pos_label=pos_label, sample_weight=sample_weight,
        drop_intermediate=drop_intermediate,
    )


def average_precision_score[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype],
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[Scalar[target_dtype]] = None,
    sample_weight: _Weights = None,
    average: String = "macro",
) raises -> Float64:
    """Integrate precision over increases in recall for binary, multiclass or multilabel targets."""
    _check_ranking_average(average)
    if _is_indicator_matrix(y_true):
        if pos_label.or_else(1) != 1:
            raise Error("ValueError: multilabel average precision requires pos_label=1")
        return _multilabel_average[False](y_true, y_score, sample_weight, 1, average)
    var labels = _numeric_labels(y_true)
    if y_score.ndim == 2 and y_score.shape[1] > 1:
        if pos_label.or_else(1) != 1:
            raise Error("ValueError: multiclass average precision requires pos_label=1")
        var codes = _multiclass_codes[False](labels, y_score, None)
        return _ovr_average[False](codes, y_score, sample_weight, average)
    var one = Optional[Scalar[target_dtype]](1)
    var positive = pos_label.copy() if pos_label else one^
    return _average_precision_score(labels, y_score, positive, sample_weight)


def average_precision_score[Label: _Label, score_dtype: DType](
    y_true: List[Label],
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
    average: String = "macro",
) raises -> Float64:
    """Integrate precision over increases in recall for binary or multiclass targets."""
    _check_ranking_average(average)
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    if y_score.ndim == 2 and y_score.shape[1] > 1:
        comptime if Label == String:
            if pos_label:
                raise Error("ValueError: omit pos_label for multiclass string targets")
        else:
            if pos_label and rebind[Int](pos_label.value()) != 1:
                raise Error("ValueError: multiclass average precision requires pos_label=1")
        var codes = _multiclass_codes[False](y_true, y_score, None)
        return _ovr_average[False](codes, y_score, sample_weight, average)
    var positive = pos_label.copy() if pos_label else _int_default[Label](1)
    return _average_precision_score(y_true, y_score, positive, sample_weight)


def average_precision_score[score_dtype: DType](
    y_true: StringTarget,
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
    average: String = "macro",
) raises -> Float64:
    """Integrate precision over increases in recall for binary or multiclass targets."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return average_precision_score(
        y_true.values(), y_score, pos_label=pos_label, sample_weight=sample_weight,
        average=average,
    )


def average_precision_score_raw[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    sample_weight: _Weights = None,
) raises -> _Vector:
    """Compute average precision per multilabel or multiclass score column."""
    if _is_indicator_matrix(y_true):
        _check_multilabel_scores(y_true, y_score, sample_weight)
        return _multilabel_axis_scores[False](y_true, y_score, sample_weight, 1)
    var codes = _multiclass_codes[False](_numeric_labels(y_true), y_score, None)
    return _ovr_scores[False](codes, y_score, sample_weight)


def average_precision_score_raw[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], *,
    sample_weight: _Weights = None,
) raises -> _Vector:
    """Compute average precision per class in sorted class order."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    var codes = _multiclass_codes[False](y_true, y_score, None)
    return _ovr_scores[False](codes, y_score, sample_weight)


def average_precision_score_raw[score_dtype: DType](
    y_true: StringTarget, y_score: NDArray[score_dtype], *,
    sample_weight: _Weights = None,
) raises -> _Vector:
    """Compute average precision per class in sorted class order."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return average_precision_score_raw(y_true.values(), y_score, sample_weight=sample_weight)


def roc_auc_score[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype],
    y_score: NDArray[score_dtype],
    *,
    sample_weight: _Weights = None,
    max_fpr: Optional[Float64] = None,
    multi_class: String = "raise",
    average: String = "macro",
    labels: Optional[List[Scalar[target_dtype]]] = None,
) raises -> Float64:
    """Compute binary, multilabel or averaged multiclass ROC AUC."""
    if _is_indicator_matrix(y_true):
        _check_roc_multiclass(multi_class)
        _check_ranking_average(average)
        return _multilabel_average[True](
            y_true, y_score, sample_weight, _auc_limit(max_fpr), average,
        )
    return _roc_auc_score(
        _numeric_labels(y_true), y_score, _canonical_score_labels(labels),
        sample_weight, max_fpr, multi_class, average,
    )


def roc_auc_score[Label: _Label, score_dtype: DType](
    y_true: List[Label],
    y_score: NDArray[score_dtype],
    *,
    sample_weight: _Weights = None,
    max_fpr: Optional[Float64] = None,
    multi_class: String = "raise",
    average: String = "macro",
    labels: Optional[List[Label]] = None,
) raises -> Float64:
    """Compute binary or averaged multiclass ROC AUC."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    return _roc_auc_score(y_true, y_score, labels, sample_weight, max_fpr, multi_class, average)


def roc_auc_score[score_dtype: DType](
    y_true: StringTarget,
    y_score: NDArray[score_dtype],
    *,
    sample_weight: _Weights = None,
    max_fpr: Optional[Float64] = None,
    multi_class: String = "raise",
    average: String = "macro",
    labels: Optional[List[String]] = None,
) raises -> Float64:
    """Compute binary or averaged multiclass ROC AUC."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return roc_auc_score(
        y_true.values(), y_score, sample_weight=sample_weight, max_fpr=max_fpr,
        multi_class=multi_class, average=average, labels=labels,
    )


def roc_auc_score_raw[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype], y_score: NDArray[score_dtype], *,
    sample_weight: _Weights = None, labels: Optional[List[Scalar[target_dtype]]] = None,
    max_fpr: Optional[Float64] = None,
) raises -> _Vector:
    """Compute ROC AUC per multilabel column or multiclass one-vs-rest class."""
    var limit = _auc_limit(max_fpr)
    if _is_indicator_matrix(y_true):
        _check_multilabel_scores(y_true, y_score, sample_weight)
        return _multilabel_axis_scores[True](y_true, y_score, sample_weight, limit)
    if limit != 1:
        raise Error("ValueError: partial ROC AUC is unavailable for multiclass targets")
    var codes = _multiclass_codes[True](
        _numeric_labels(y_true), y_score, _canonical_score_labels(labels),
    )
    return _ovr_scores[True](codes, y_score, sample_weight)


def roc_auc_score_raw[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], *,
    sample_weight: _Weights = None, labels: Optional[List[Label]] = None,
) raises -> _Vector:
    """Compute one-vs-rest ROC AUC per class in score-column order."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    var codes = _multiclass_codes[True](y_true, y_score, labels)
    return _ovr_scores[True](codes, y_score, sample_weight)


def roc_auc_score_raw[score_dtype: DType](
    y_true: StringTarget, y_score: NDArray[score_dtype], *,
    sample_weight: _Weights = None, labels: Optional[List[String]] = None,
) raises -> _Vector:
    """Compute one-vs-rest ROC AUC per class in score-column order."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return roc_auc_score_raw(
        y_true.values(), y_score, sample_weight=sample_weight, labels=labels,
    )
