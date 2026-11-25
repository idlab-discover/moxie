# Ranking semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Threshold curves and scalar scores for dense binary rankings."""

from std.builtin.sort import sort
from std.math import inf, isfinite, isnan, nan
from std.sys import stderr

from moxie._labels import StringTarget
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._confusion import _Label, _numeric_labels, _validate_weights
from numojo import Item, NDArray, Shape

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


def _thresholds[Label: _Label](
    ranked: List[_RankedSample], y_true: List[Label], pos_label: Optional[Label],
    weights: _Weights,
) raises -> List[_Threshold]:
    var thresholds = List[_Threshold]()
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
    var points = _thresholds(ranked, y_true, pos_label, sample_weight)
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


def _roc_auc_score[Label: _Label, score_dtype: DType](
    y_true: List[Label], y_score: NDArray[score_dtype], sample_weight: _Weights,
    max_fpr: Optional[Float64],
) raises -> Float64:
    var limit = max_fpr.or_else(1.0)
    if not isfinite(limit) or limit <= 0 or limit > 1:
        raise Error("ValueError: max_fpr must be in (0, 1]")
    var ranked = _rank_samples(len(y_true), y_score, sample_weight)
    var classes = _binary_classes(y_true)
    if len(classes) == 1:
        print(
            "UndefinedMetricWarning: Only one class is present in y_true."
            " ROC AUC score is not defined in that case.",
            file=stderr,
        )
        return nan[DType.float64]()
    var points = _thresholds(ranked, y_true, Optional(classes[1].copy()), sample_weight)
    var curve = _roc_curve(points, True)
    if limit == 1:
        return auc(curve.fpr, curve.tpr)
    return _partial_roc_auc(curve, limit)


def _int_default[Label: _Label](value: Int) -> Optional[Label]:
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    comptime if Label == Int:
        return Optional(rebind[Label](value).copy())
    return None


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
) raises -> Float64:
    """Integrate precision over increases in recall for binary targets."""
    var labels = _numeric_labels(y_true)
    var one = Optional[Scalar[target_dtype]](1)
    var positive = pos_label.copy() if pos_label else one^
    return _average_precision_score(labels, y_score, positive, sample_weight)


def average_precision_score[Label: _Label, score_dtype: DType](
    y_true: List[Label],
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[Label] = None,
    sample_weight: _Weights = None,
) raises -> Float64:
    """Integrate precision over increases in recall for binary targets."""
    var positive = pos_label.copy() if pos_label else _int_default[Label](1)
    return _average_precision_score(y_true, y_score, positive, sample_weight)


def average_precision_score[score_dtype: DType](
    y_true: StringTarget,
    y_score: NDArray[score_dtype],
    *,
    pos_label: Optional[String] = None,
    sample_weight: _Weights = None,
) raises -> Float64:
    """Integrate precision over increases in recall for binary targets."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return average_precision_score(
        y_true.values(), y_score, pos_label=pos_label, sample_weight=sample_weight,
    )


def roc_auc_score[target_dtype: DType, score_dtype: DType](
    y_true: NDArray[target_dtype],
    y_score: NDArray[score_dtype],
    *,
    sample_weight: _Weights = None,
    max_fpr: Optional[Float64] = None,
) raises -> Float64:
    """Compute binary ROC AUC with the greater label as the positive class."""
    var labels = _numeric_labels(y_true)
    return _roc_auc_score(labels, y_score, sample_weight, max_fpr)


def roc_auc_score[Label: _Label, score_dtype: DType](
    y_true: List[Label],
    y_score: NDArray[score_dtype],
    *,
    sample_weight: _Weights = None,
    max_fpr: Optional[Float64] = None,
) raises -> Float64:
    """Compute binary ROC AUC with the greater label as the positive class."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    return _roc_auc_score(y_true, y_score, sample_weight, max_fpr)


def roc_auc_score[score_dtype: DType](
    y_true: StringTarget,
    y_score: NDArray[score_dtype],
    *,
    sample_weight: _Weights = None,
    max_fpr: Optional[Float64] = None,
) raises -> Float64:
    """Compute binary ROC AUC with the greater label as the positive class."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return roc_auc_score(
        y_true.values(), y_score, sample_weight=sample_weight,
        max_fpr=max_fpr,
    )
