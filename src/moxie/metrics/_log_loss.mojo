# Log loss semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Cross-entropy loss for dense classification probabilities."""
from std.builtin.sort import sort
from std.math import floor, isfinite, nan, sqrt
from std.sys import stderr

from moxie.utils.multiclass import StringTarget, type_of_target
from moxie.metrics._classification import _Weights, _check_rows
from moxie.metrics._confusion import _Label, _numeric_labels, _validate_weights
from std.math import log
from numojo import Item, NDArray, Shape, zeros
from moxie.utils.validation import check_consistent_length


def _loss[
    prob_dtype: DType, TargetValue: def(Int, Int) raises -> Float64, //,
    deviance: Bool = False,
](
    y_proba: NDArray[prob_dtype], rows: Int, classes: Int, target_value: TargetValue,
    normalize: Bool, sample_weight: _Weights,
) raises -> Float64:
    comptime assert prob_dtype == DType.float32 or prob_dtype == DType.float64, (
        "log_loss requires Float32 or Float64 probabilities"
    )
    comptime eps = Float64(
        2.0 ** -23 if prob_dtype == DType.float32 else 2.0 ** -52
    )
    var sum_tolerance = sqrt(eps) + 1e-8
    if y_proba.ndim != 1 and y_proba.ndim != 2:
        raise Error("ValueError: y_proba must be a vector or matrix")
    _check_rows(rows, y_proba.shape[0])
    var columns = 1 if y_proba.ndim == 1 else y_proba.shape[1]
    var binary_vector = columns == 1
    if (2 if binary_vector else columns) != classes:
        raise Error("ValueError: class count does not match y_proba")
    _validate_weights(sample_weight, rows)

    var total: Float64 = 0
    var weight_sum: Float64 = 0
    var unnormalized = False
    var target_mass: Optional[NDArray[DType.float64]] = None
    comptime if deviance:
        target_mass = zeros[DType.float64](Shape(classes))
    for row in range(rows):
        var row_loss: Float64 = 0
        var row_sum: Float64 = 0
        var weight = sample_weight.value()[Item(row)] if sample_weight else Float64(1)
        for column in range(classes):
            var probability: Scalar[prob_dtype]
            if binary_vector:
                var positive = y_proba[Item(row)] if y_proba.ndim == 1 else y_proba[Item(row, 0)]
                probability = Scalar[prob_dtype](1) - positive if column == 0 else positive
            else:
                probability = y_proba[Item(row, column)]
            if not isfinite(probability) or probability < 0 or probability > 1:
                raise Error("ValueError: y_proba values must be finite and in [0, 1]")
            row_sum += Float64(probability)
            var target = target_value(row, column)
            if target != 0:
                row_loss -= target * log(min(1 - eps, max(eps, Float64(probability))))
                comptime if deviance:
                    ref masses = target_mass.value()
                    var index = Item(column)
                    masses[index] = masses[index] + weight * target
        if not binary_vector and abs(Float64(Scalar[prob_dtype](row_sum)) - 1) > sum_tolerance:
            unnormalized = True
        total += weight * row_loss
        weight_sum += weight

    if unnormalized:
        print(
            "UserWarning: The y_prob values do not sum to one."
            " Make sure to pass probabilities.",
            file=stderr,
        )
    comptime if deviance:
        if weight_sum == 0:
            raise Error("ZeroDivisionError: sample weights sum to zero")
        # The null prediction is a Float64 class proportion shared by every row.
        comptime null_eps = Float64(2.0 ** -52)
        var null_loss: Float64 = 0
        for column in range(classes):
            var mass = target_mass.value()[Item(column)]
            var proportion = mass / weight_sum
            null_loss -= mass * log(min(1 - null_eps, max(null_eps, proportion)))
        if null_loss == 0:
            raise Error("ZeroDivisionError: null log loss is zero")
        return 1 - total / null_loss
    else:
        if not normalize:
            return total
        if weight_sum == 0:
            raise Error("ZeroDivisionError: sample weights sum to zero")
        return total / weight_sum


@fieldwise_init
struct _ProbabilityClassCodes(Movable):
    var codes: List[Int]
    var classes: Int


def _probability_class_codes[Label: _Label](
    y_true: List[Label], labels: Optional[List[Label]], metric: StaticString,
) raises -> _ProbabilityClassCodes:
    var index = Dict[Label, Int]()
    var classes = List[Label]()
    var source = Span(labels.value()) if labels else Span(y_true)
    for label in source:
        if index.get(label, -1) == -1:
            index[label.copy()] = 0
            classes.append(label.copy())
    if len(classes) < 2:
        raise Error(t"ValueError: {metric} requires at least two class labels")
    if labels and len(classes) != len(source):
        raise Error("ValueError: labels must be unique")
    sort(Span(classes))
    var ordered = True
    for i in range(len(classes)):
        index[classes[i].copy()] = i
        if labels and source[i] != classes[i]:
            ordered = False
    if not ordered:
        print(t"UserWarning: {metric} assumes labels are ordered lexicographically.", file=stderr)

    var codes = List[Int](capacity=len(y_true))
    for label in y_true:
        var code = index.get(label, -1)
        if code < 0:
            raise Error("ValueError: y_true contains labels absent from labels")
        codes.append(code)

    return _ProbabilityClassCodes(codes^, len(classes))


def _single_target_loss[Label: _Label, prob_dtype: DType, //, deviance: Bool = False](
    y_true: List[Label], y_proba: NDArray[prob_dtype], labels: Optional[List[Label]],
    normalize: Bool, sample_weight: _Weights,
) raises -> Float64:
    var encoding = _probability_class_codes(y_true, labels, "log_loss")

    def target_value(row: Int, column: Int) raises {imm encoding} -> Float64:
        return Float64(encoding.codes[row] == column)

    return _loss[deviance](
        y_proba, len(y_true), encoding.classes, target_value, normalize, sample_weight
    )


def _numeric_probability_labels[target_dtype: DType](
    labels: Optional[List[Scalar[target_dtype]]],
) raises -> Optional[List[Scalar[target_dtype]]]:
    var canonical = Optional[List[Scalar[target_dtype]]]()
    if labels:
        var order = List[Scalar[target_dtype]](capacity=len(labels.value()))
        for label in labels.value():
            comptime if target_dtype.is_floating_point():
                var value = Float64(label)
                if (
                    not isfinite(value) or floor(value) != value
                    or value < -9223372036854775808.0 or value >= 9223372036854775808.0
                ):
                    raise Error("ValueError: class labels must be finite integers")
            order.append(0 if label == 0 else label)
        canonical = order^
    return canonical^


def _numeric_target_loss[target_dtype: DType, prob_dtype: DType, //, deviance: Bool = False](
    y_true: NDArray[target_dtype], y_proba: NDArray[prob_dtype],
    normalize: Bool, sample_weight: _Weights, labels: Optional[List[Scalar[target_dtype]]],
) raises -> Float64:
    if y_true.ndim == 2 and y_true.shape[1] > 1:
        if type_of_target(y_true) != "multilabel-indicator" or labels:
            raise Error("ValueError: expected an indicator target with implicit column labels")

        def target_value(row: Int, column: Int) raises {imm y_true} -> Float64:
            return Float64(y_true[Item(row, column)])

        return _loss[deviance](
            y_proba, y_true.shape[0], y_true.shape[1],
            target_value, normalize, sample_weight,
        )

    var canonical = _numeric_probability_labels(labels)
    return _single_target_loss[deviance](
        _numeric_labels(y_true), y_proba, canonical, normalize, sample_weight
    )


def log_loss[target_dtype: DType, prob_dtype: DType](
    y_true: NDArray[target_dtype], y_proba: NDArray[prob_dtype], *,
    normalize: Bool = True, sample_weight: _Weights = None,
    labels: Optional[List[Scalar[target_dtype]]] = None,
) raises -> Float64:
    """Log loss for dense numeric labels or a multilabel indicator matrix."""
    return _numeric_target_loss(y_true, y_proba, normalize, sample_weight, labels)


def log_loss[prob_dtype: DType](
    y_true: StringTarget, y_proba: NDArray[prob_dtype], *,
    normalize: Bool = True, sample_weight: _Weights = None,
    labels: Optional[List[String]] = None,
) raises -> Float64:
    """Log loss for dense string labels ordered lexicographically."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return _single_target_loss(y_true.values(), y_proba, labels, normalize, sample_weight)


def log_loss[Label: _Label, prob_dtype: DType](
    y_true: List[Label], y_proba: NDArray[prob_dtype], *,
    normalize: Bool = True, sample_weight: _Weights = None,
    labels: Optional[List[Label]] = None,
) raises -> Float64:
    """Log loss for integer or string labels."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    return _single_target_loss(y_true, y_proba, labels, normalize, sample_weight)


def _d2_undefined[prob_dtype: DType](
    rows: Int, y_proba: NDArray[prob_dtype], sample_weight: _Weights,
) raises -> Bool:
    if y_proba.ndim == 0:
        raise Error("ValueError: y_proba must be a vector or matrix")
    if sample_weight and sample_weight.value().ndim == 0:
        raise Error("ValueError: inconsistent numbers of samples")
    if sample_weight:
        check_consistent_length(rows, y_proba.shape[0], sample_weight.value().shape[0])
    else:
        check_consistent_length(rows, y_proba.shape[0])
    if rows >= 2:
        return False
    print(
        "UndefinedMetricWarning: D^2 score is not well-defined with less than two samples.",
        file=stderr,
    )
    return True


def d2_log_loss_score[target_dtype: DType, prob_dtype: DType](
    y_true: NDArray[target_dtype], y_proba: NDArray[prob_dtype], *,
    sample_weight: _Weights = None, labels: Optional[List[Scalar[target_dtype]]] = None,
) raises -> Float64:
    """Fraction of log loss explained for dense labels or multilabel indicators."""
    if y_true.ndim == 0:
        raise Error("ValueError: y_true must be a vector or matrix")
    if _d2_undefined(y_true.shape[0], y_proba, sample_weight):
        return nan[DType.float64]()
    return _numeric_target_loss[True](y_true, y_proba, False, sample_weight, labels)


def d2_log_loss_score[prob_dtype: DType](
    y_true: StringTarget, y_proba: NDArray[prob_dtype], *,
    sample_weight: _Weights = None, labels: Optional[List[String]] = None,
) raises -> Float64:
    """Fraction of log loss explained for a single column of string labels."""
    if y_true.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return d2_log_loss_score(y_true.values(), y_proba, sample_weight=sample_weight, labels=labels)


def d2_log_loss_score[Label: _Label, prob_dtype: DType](
    y_true: List[Label], y_proba: NDArray[prob_dtype], *,
    sample_weight: _Weights = None, labels: Optional[List[Label]] = None,
) raises -> Float64:
    """Fraction of log loss explained for integer or string labels."""
    comptime assert Label == Int or Label == String, "List targets require Int or String labels"
    if _d2_undefined(len(y_true), y_proba, sample_weight):
        return nan[DType.float64]()
    return _single_target_loss[True](y_true, y_proba, labels, False, sample_weight)
