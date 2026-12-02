# Display semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Native regression diagnostic plots."""

from std.math import inf, isfinite, max, min
from std.utils import Variant

from moxie.utils._random import RandomState, check_random_state
from moxie.base import RegressorMixin
from moxie.metrics._ranking import _vector_rows, _vector_value
from moxie.metrics._roc_display import _curve_frame
from numojo import Item, NDArray, Shape

comptime _Vector = NDArray[DType.float64]
comptime PredictionErrorSubsample = Variant[Int, Float64, type_of(None)]


@fieldwise_init
struct _AxisRange(TrivialRegisterPassable):
    var low: Float64
    var high: Float64

    def position(self, value: Float64) -> Float64:
        if self.low == self.high:
            return 0.5
        var span = self.high - self.low
        if isfinite(span):
            return (value - self.low) / span
        return (value * 0.5 - self.low * 0.5) / (self.high * 0.5 - self.low * 0.5)

    def tick(self, fraction: Float64) -> Float64:
        if fraction == 0 or self.low == self.high:
            return self.low
        if fraction == 1:
            return self.high
        var span = self.high - self.low
        if isfinite(span):
            return self.low + fraction * span
        return self.low * (1 - fraction) + self.high * fraction


comptime _PredictionDType[E: RegressorMixin] = (
    DType.float32 if E.Prediction == NDArray[DType.float32] else DType.float64
)


def _predict_for_display[E: RegressorMixin](
    estimator: E, X: E.Input,
) raises -> NDArray[_PredictionDType[E]]:
    comptime Output = NDArray[_PredictionDType[E]]
    comptime assert E.Prediction == Output, "expected dense Float32 or Float64 predictions"
    return rebind_var[Output](estimator.predict(X))


def _display_target[dtype: DType](values: NDArray[dtype]) raises -> _Vector:
    comptime assert dtype.is_floating_point() or dtype.is_integral(), (
        "prediction error displays require real numeric targets"
    )
    var rows = _vector_rows(values)
    var result = _Vector(Shape(rows))
    for row in range(rows):
        result[Item(row)] = _vector_value(values, row)
    return result^


struct PredictionErrorFigure(Copyable, Movable):
    """Owned SVG snapshot of a regression diagnostic."""

    var _svg: String

    def __init__(out self, var svg: String):
        self._svg = svg^

    def to_svg(self) -> String:
        return self._svg.copy()

    def savefig(self, path: String) raises:
        if not path.endswith(".svg"):
            raise Error("ValueError: native prediction error figures support .svg output")
        with open(path, "w") as file:
            file.write(self._svg)


struct PredictionErrorDisplay(Copyable, Movable):
    """Plot actual values or residuals against predictions."""

    var y_true: _Vector
    var y_pred: _Vector
    var figure_: Optional[PredictionErrorFigure]

    def __init__[true_dtype: DType, pred_dtype: DType](
        out self, *, y_true: NDArray[true_dtype], y_pred: NDArray[pred_dtype],
    ) raises:
        self.y_true = _display_target(y_true)
        self.y_pred = _display_target(y_pred)
        self.figure_ = None

    def plot(mut self, *, kind: String = "residual_vs_predicted") raises:
        var actual = kind == "actual_vs_predicted"
        if not actual and kind != "residual_vs_predicted":
            raise Error("ValueError: unknown prediction error plot kind: " + kind)
        var rows = _vector_rows(self.y_true)
        if rows == 0 or _vector_rows(self.y_pred) != rows:
            raise Error("ValueError: y_true and y_pred must have the same nonzero length")

        var x_min = inf[DType.float64]()
        var x_max = -inf[DType.float64]()
        var y_min = inf[DType.float64]() if actual else 0.0
        var y_max = -inf[DType.float64]() if actual else 0.0
        for row in range(rows):
            var x = _vector_value(self.y_pred, row)
            var truth = _vector_value(self.y_true, row)
            var y = truth if actual else truth - x
            if not isfinite(x) or not isfinite(y):
                raise Error("ValueError: plotted predictions and responses must be finite")
            x_min = min(x_min, x)
            x_max = max(x_max, x)
            y_min = min(y_min, y)
            y_max = max(y_max, y)

        var x_range = _AxisRange(x_min, x_max)
        var y_range = _AxisRange(y_min, y_max)
        if actual:
            x_range = _AxisRange(min(x_min, y_min), max(x_max, y_max))
            y_range = x_range
        var y_label = "Actual values" if actual else "Residuals (actual - predicted)"
        var svg = _curve_frame(
            "Prediction error", "prediction-error-axes",
            "Predicted values", y_label, None, False,
        )
        for tick in range(5):
            var fraction = Float64(tick) / 4
            var x = 66 + tick * 80
            var y = 344 - tick * 80
            if x_range.low != x_range.high or tick == 2:
                var label = x_range.tick(fraction)
                svg += String(t'<text x="{x}" y="363" text-anchor="middle">{label}</text>')
            if y_range.low != y_range.high or tick == 2:
                var label = y_range.tick(fraction)
                svg += String(t'<text x="58" y="{y + 4}" text-anchor="end">{label}</text>')

        var line_low = x_range.low
        var line_high = x_range.high
        var line_y0 = line_low if actual else 0.0
        var line_y1 = line_high if actual else 0.0
        var x0 = 66 + 320 * x_range.position(line_low)
        var x1 = 66 + 320 * x_range.position(line_high)
        var y0 = 344 - 320 * y_range.position(line_y0)
        var y1 = 344 - 320 * y_range.position(line_y1)
        svg += String(t'<line id="optimal-line" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}"')
        svg += ' stroke="#111827" opacity="0.7" stroke-dasharray="5 4"/>'
        svg += '<g id="prediction-error-scatter" fill="#2563eb" fill-opacity="0.8">'
        for row in range(rows):
            var prediction = _vector_value(self.y_pred, row)
            var truth = _vector_value(self.y_true, row)
            var response = truth if actual else truth - prediction
            var x = 66 + 320 * x_range.position(prediction)
            var y = 344 - 320 * y_range.position(response)
            svg += String(t'<circle cx="{x}" cy="{y}" r="3"/>')
        svg += '</g></g></svg>'
        self.figure_ = PredictionErrorFigure(svg^)

    @staticmethod
    def from_predictions[true_dtype: DType, pred_dtype: DType](
        *, y_true: NDArray[true_dtype], y_pred: NDArray[pred_dtype],
        kind: String = "residual_vs_predicted",
        subsample: PredictionErrorSubsample = 1000,
        random_state: Optional[Int] = None,
    ) raises -> Self:
        var rng = check_random_state(random_state)
        return Self.from_predictions(
            y_true=y_true, y_pred=y_pred, kind=kind, subsample=subsample,
            random_state=rng[],
        )

    @staticmethod
    def from_predictions[true_dtype: DType, pred_dtype: DType](
        *, y_true: NDArray[true_dtype], y_pred: NDArray[pred_dtype],
        kind: String = "residual_vs_predicted",
        subsample: PredictionErrorSubsample = 1000, mut random_state: RandomState,
    ) raises -> Self:
        var rows = _vector_rows(y_true)
        if _vector_rows(y_pred) != rows:
            raise Error("ValueError: y_true and y_pred must have the same length")
        var count = rows
        if subsample.isa[Int]():
            count = subsample[Int]
            if count <= 0:
                raise Error("ValueError: an integer subsample must be positive")
        elif subsample.isa[Float64]():
            var fraction = subsample[Float64]
            if not (fraction > 0 and fraction < 1):
                raise Error("ValueError: a fractional subsample must lie in (0, 1)")
            count = Int(Float64(rows) * fraction)

        if count >= rows:
            var display = Self(y_true=y_true, y_pred=y_pred)
            display.plot(kind=kind)
            return display^

        var indices = random_state.choice(rows, size=count)
        var truth = _Vector(Shape(count))
        var prediction = _Vector(Shape(count))
        for row in range(count):
            var source = Int(indices[Item(row)])
            truth[Item(row)] = _vector_value(y_true, source)
            prediction[Item(row)] = _vector_value(y_pred, source)
        var display = Self(truth^, prediction^)
        display.plot(kind=kind)
        return display^

    @doc_hidden
    def __init__(out self, var truth: _Vector, var prediction: _Vector):
        self.y_true = truth^
        self.y_pred = prediction^
        self.figure_ = None

    @staticmethod
    def from_estimator[E: RegressorMixin, true_dtype: DType](
        estimator: E, X: E.Input, y: NDArray[true_dtype], *,
        kind: String = "residual_vs_predicted",
        subsample: PredictionErrorSubsample = 1000,
        random_state: Optional[Int] = None,
    ) raises -> Self:
        return Self.from_predictions(
            y_true=y, y_pred=_predict_for_display(estimator, X),
            kind=kind, subsample=subsample, random_state=random_state,
        )

    @staticmethod
    def from_estimator[E: RegressorMixin, true_dtype: DType](
        estimator: E, X: E.Input, y: NDArray[true_dtype], *,
        kind: String = "residual_vs_predicted",
        subsample: PredictionErrorSubsample = 1000,
        mut random_state: RandomState,
    ) raises -> Self:
        return Self.from_predictions(
            y_true=y, y_pred=_predict_for_display(estimator, X),
            kind=kind, subsample=subsample, random_state=random_state,
        )
