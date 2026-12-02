# Display semantics from scikit-learn; BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""An owned confusion matrix and a native SVG heatmap."""
from std.math import isfinite

from moxie.utils.multiclass import StringTarget
from moxie.base import ClassifierMixin
from moxie.metrics._classification import _Weights
from moxie.metrics._confusion import (
    _Label, _accumulate, _index_pairs, _numeric_labels, _weighted_matrix,
)
from numojo import Item, NDArray


def _xml(value: String) -> String:
    return (
        value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace('"', "&quot;").replace("'", "&apos;")
    )


def _shade(fraction: Float64) -> String:
    var red = 247 - Int(218 * fraction)
    var green = 250 - Int(172 * fraction)
    var blue = 255 - Int(39 * fraction)
    return String(t"rgb({red},{green},{blue})")


struct ConfusionMatrixFigure(Copyable, Movable):
    """Snapshot of the rendered diagram."""

    var _svg: String

    def __init__(out self, var svg: String):
        self._svg = svg^

    def to_svg(self) -> String:
        return self._svg.copy()

    def savefig(self, path: String) raises:
        if not path.endswith(".svg"):
            raise Error("ValueError: native confusion matrix figures support .svg output")
        with open(path, "w") as file:
            file.write(self._svg)


struct ConfusionMatrixDisplay[dtype: DType = DType.int64](Copyable, Movable):
    """Plot integer counts or floating-point confusion values as a heatmap."""

    var confusion_matrix: NDArray[Self.dtype]
    var display_labels: List[String]
    var figure_: Optional[ConfusionMatrixFigure]

    def __init__(
        out self,
        confusion_matrix: NDArray[Self.dtype],
        *,
        display_labels: Optional[List[String]] = None,
    ) raises:
        var classes = Self._class_count(confusion_matrix)
        var labels = List[String]()
        if display_labels:
            labels = display_labels.value().copy()
        else:
            for i in range(classes):
                labels.append(String(i))
        if len(labels) != classes:
            raise Error("ValueError: display_labels must have one name per class")
        self.confusion_matrix = confusion_matrix.copy()
        self.display_labels = labels^
        self.figure_ = None

    @staticmethod
    def _class_count(matrix: NDArray[Self.dtype]) raises -> Int:
        if matrix.ndim != 2 or matrix.shape[0] == 0 or (
            matrix.shape[0] != matrix.shape[1]
        ):
            raise Error("ValueError: confusion_matrix must be a nonempty square matrix")
        return matrix.shape[0]

    def plot(
        mut self, *, include_values: Bool = True, colorbar: Bool = True,
        xticks_rotation: String = "horizontal",
    ) raises:
        """Render a new SVG figure from the display's current matrix and labels."""
        var classes = Self._class_count(self.confusion_matrix)
        if len(self.display_labels) != classes:
            raise Error("ValueError: display_labels must have one name per class")
        if xticks_rotation != "horizontal" and xticks_rotation != "vertical":
            raise Error("ValueError: xticks_rotation must be 'horizontal' or 'vertical'")
        var vertical = xticks_rotation == "vertical"
        var label_width = 0
        for label in self.display_labels:
            label_width = max(label_width, label.count_codepoints() * 10)

        var lower = self.confusion_matrix[Item(0, 0)]
        var upper = lower
        var value_width = 0
        for row in range(classes):
            for column in range(classes):
                var value = self.confusion_matrix[Item(row, column)]
                if not isfinite(value.cast[DType.float64]()):
                    raise Error("ValueError: confusion_matrix must be finite")
                if value < lower:
                    lower = value
                if value > upper:
                    upper = value
                if include_values:
                    value_width = max(value_width, String(value).byte_length() * 8)

        var cell_width = max(56, value_width + 12, 0 if vertical else label_width + 12)
        var left = label_width + 44
        var right = left + classes * cell_width
        var top = 20
        var bottom = top + classes * 44
        var scale_width = max(String(lower).byte_length(), String(upper).byte_length()) * 8 + 55
        var width = right + (scale_width if colorbar else 20)
        var axis_y = bottom + (label_width if vertical else 14) + 34
        var height = axis_y + 22
        var middle_x = (left + right) // 2
        var middle_y = (top + bottom) // 2
        var svg = '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
        svg += String(t'width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
        svg += '<title>Confusion matrix</title><rect width="100%" height="100%" fill="white"/>'
        svg += '<g font-family="sans-serif" font-size="13">'
        svg += String(t'<text x="{middle_x}" y="{axis_y}" text-anchor="middle">Predicted label</text>')
        svg += String(t'<text transform="translate(18 {middle_y}) rotate(-90)" ')
        svg += 'text-anchor="middle">True label</text>'
        var minimum = lower.cast[DType.float64]()
        var maximum = upper.cast[DType.float64]()
        # Scaling mixed-sign extremes keeps the span finite.
        var scale = max(abs(minimum), abs(maximum)) if minimum < 0 and maximum > 0 else Float64(1)
        var span = maximum / scale - minimum / scale
        for row in range(classes):
            var y = top + row * 44
            var label = _xml(self.display_labels[row])
            svg += String(t'<text x="{left - 8}" y="{y + 22}" text-anchor="end" ')
            svg += String(t'dominant-baseline="middle">{label}</text>')
            var x_tick = left + row * cell_width + cell_width // 2
            var tick_y = bottom + 14
            if vertical:
                svg += String(t'<text transform="translate({x_tick} {tick_y}) rotate(-90)" ')
                svg += String(t'text-anchor="end" dominant-baseline="middle">{label}</text>')
            else:
                svg += String(t'<text x="{x_tick}" y="{tick_y}" text-anchor="middle">{label}</text>')

            for column in range(classes):
                var x = left + column * cell_width
                var value = self.confusion_matrix[Item(row, column)]
                var fraction = Float64(0)
                comptime if Self.dtype == DType.int64:
                    # Unsigned differences also cover the full signed Int64 span.
                    var start = lower.cast[DType.uint64]()
                    if upper != lower:
                        fraction = Float64(value.cast[DType.uint64]() - start) / Float64(
                            upper.cast[DType.uint64]() - start
                        )
                else:
                    if span != 0:
                        fraction = (value.cast[DType.float64]() / scale - minimum / scale) / span
                var fill = _shade(fraction)
                svg += String(t'<rect x="{x}" y="{y}" width="{cell_width}" height="44" ')
                svg += String(t'fill="{fill}" stroke="white"/>')
                if include_values:
                    var ink = "white" if fraction > 0.56 else "#172554"
                    svg += String(t'<text x="{x + cell_width // 2}" y="{y + 22}" fill="{ink}" ')
                    svg += String(t'text-anchor="middle" dominant-baseline="middle">{value}</text>')

        if colorbar:
            var low_color = _shade(0)
            var high_color = _shade(0.0 if lower == upper else 1.0)
            svg += '<defs><linearGradient id="confusion-scale" x2="0%" y2="100%">'
            svg += String(t'<stop offset="0%" stop-color="{high_color}"/>')
            svg += String(t'<stop offset="100%" stop-color="{low_color}"/></linearGradient></defs>')
            svg += String(t'<rect x="{right + 16}" y="{top}" width="12" height="{bottom - top}" ')
            svg += 'fill="url(#confusion-scale)"/>'
            svg += String(t'<text x="{right + 34}" y="{top + 10}">{upper}</text>')
            if lower != upper:
                svg += String(t'<text x="{right + 34}" y="{bottom}">{lower}</text>')
        self.figure_ = ConfusionMatrixFigure(svg + "</g></svg>")

    @staticmethod
    def _from_labels[Label: _Label & Writable](
        y_true: List[Label], y_pred: List[Label],
        labels: Optional[List[Label]], display_labels: Optional[List[String]],
        normalize: Optional[String], sample_weight: _Weights,
        include_values: Bool, colorbar: Bool, xticks_rotation: String,
        *, zero: Optional[Label] = None,
    ) raises -> Self:
        var canonical = Optional[List[Label]]()
        if zero and labels:
            var order = List[Label](capacity=len(labels.value()))
            for value in labels.value():
                order.append(zero.value().copy() if value == zero.value() else value.copy())
            canonical = order^
        var observed = List[Label]()
        var pairs = _index_pairs(
            y_true, y_pred, canonical if canonical else labels, observed,
        )
        var names = List[String]()
        if display_labels:
            names = display_labels.value().copy()
        else:
            var order = labels.value().copy() if labels else observed^
            for label in order:
                names.append(String(label))
        var result: Self
        comptime if Self.dtype == DType.int64:
            if normalize or sample_weight:
                raise Error(
                    "ValueError: weights and normalization require ConfusionMatrixDisplay[DType.float64]"
                )
            result = Self(
                rebind[NDArray[Self.dtype]](_accumulate[DType.int64](pairs, None)),
                display_labels=names^,
            )
        elif Self.dtype == DType.float64:
            result = Self(
                rebind[NDArray[Self.dtype]](_weighted_matrix(pairs, sample_weight, normalize)),
                display_labels=names^,
            )
        else:
            comptime assert False, "prediction factories support Int64 or Float64 matrix values"
        result.plot(include_values=include_values, colorbar=colorbar, xticks_rotation=xticks_rotation)
        return result^

    @staticmethod
    def from_predictions[label_dtype: DType](
        y_true: NDArray[label_dtype], y_pred: NDArray[label_dtype], *,
        labels: Optional[List[Scalar[label_dtype]]] = None,
        display_labels: Optional[List[String]] = None,
        normalize: Optional[String] = None, sample_weight: _Weights = None,
        include_values: Bool = True, colorbar: Bool = True,
        xticks_rotation: String = "horizontal",
    ) raises -> Self:
        return Self._from_labels(
            _numeric_labels(y_true), _numeric_labels(y_pred),
            labels, display_labels, normalize, sample_weight,
            include_values, colorbar, xticks_rotation, zero=Scalar[label_dtype](0),
        )

    @staticmethod
    def from_predictions(
        y_true: StringTarget, y_pred: StringTarget, *,
        labels: Optional[List[String]] = None,
        display_labels: Optional[List[String]] = None,
        normalize: Optional[String] = None, sample_weight: _Weights = None,
        include_values: Bool = True, colorbar: Bool = True,
        xticks_rotation: String = "horizontal",
    ) raises -> Self:
        if y_true.columns() != 1 or y_pred.columns() != 1:
            raise Error("ValueError: string targets must have one label per sample")
        return Self.from_predictions(
            y_true.values(), y_pred.values(), labels=labels, display_labels=display_labels,
            normalize=normalize, sample_weight=sample_weight, include_values=include_values,
            colorbar=colorbar, xticks_rotation=xticks_rotation,
        )

    @staticmethod
    def from_predictions[Label: _Label & Writable](
        y_true: List[Label], y_pred: List[Label], *,
        labels: Optional[List[Label]] = None,
        display_labels: Optional[List[String]] = None,
        normalize: Optional[String] = None, sample_weight: _Weights = None,
        include_values: Bool = True, colorbar: Bool = True,
        xticks_rotation: String = "horizontal",
    ) raises -> Self:
        comptime assert Label == Int or Label == String, "List targets require Int or String labels"
        return Self._from_labels(
            y_true, y_pred, labels, display_labels, normalize, sample_weight,
            include_values, colorbar, xticks_rotation,
        )

    @staticmethod
    def from_estimator[E: ClassifierMixin, label_dtype: DType](
        estimator: E, X: E.Input, y: NDArray[label_dtype], *,
        labels: Optional[List[Scalar[label_dtype]]] = None,
        display_labels: Optional[List[String]] = None,
        normalize: Optional[String] = None, sample_weight: _Weights = None,
        include_values: Bool = True, colorbar: Bool = True,
        xticks_rotation: String = "horizontal",
    ) raises -> Self:
        comptime assert E.Prediction == NDArray[label_dtype], "y must match the classifier prediction type"
        return Self.from_predictions(
            y, rebind_var[NDArray[label_dtype]](estimator.predict(X)),
            labels=labels, display_labels=display_labels, normalize=normalize,
            sample_weight=sample_weight, include_values=include_values,
            colorbar=colorbar, xticks_rotation=xticks_rotation,
        )

    @staticmethod
    def from_estimator[E: ClassifierMixin](
        estimator: E, X: E.Input, y: StringTarget, *,
        labels: Optional[List[String]] = None,
        display_labels: Optional[List[String]] = None,
        normalize: Optional[String] = None, sample_weight: _Weights = None,
        include_values: Bool = True, colorbar: Bool = True,
        xticks_rotation: String = "horizontal",
    ) raises -> Self:
        comptime assert E.Prediction == StringTarget, "y must match the classifier prediction type"
        return Self.from_predictions(
            y, rebind_var[StringTarget](estimator.predict(X)),
            labels=labels, display_labels=display_labels, normalize=normalize,
            sample_weight=sample_weight, include_values=include_values,
            colorbar=colorbar, xticks_rotation=xticks_rotation,
        )

    @staticmethod
    def from_estimator[E: ClassifierMixin, Label: _Label & Writable](
        estimator: E, X: E.Input, y: List[Label], *,
        labels: Optional[List[Label]] = None,
        display_labels: Optional[List[String]] = None,
        normalize: Optional[String] = None, sample_weight: _Weights = None,
        include_values: Bool = True, colorbar: Bool = True,
        xticks_rotation: String = "horizontal",
    ) raises -> Self:
        comptime assert E.Prediction == List[Label], "y must match the classifier prediction type"
        return Self.from_predictions(
            y, rebind_var[List[Label]](estimator.predict(X)),
            labels=labels, display_labels=display_labels, normalize=normalize,
            sample_weight=sample_weight, include_values=include_values,
            colorbar=colorbar, xticks_rotation=xticks_rotation,
        )
