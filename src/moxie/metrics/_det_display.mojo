# Display semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""An owned binary detection error tradeoff curve and native SVG figure."""

from std.math import erfc, isnan

from moxie._labels import StringTarget
from moxie.base import ClassifierClasses
from moxie.metrics._classification import _Weights
from moxie.metrics._confusion import _Label, _numeric_labels
from moxie.metrics._confusion_display import _xml
from moxie.metrics._ranking import _curve_positive, _det_curve, _int_default, _vector_rows
from moxie.metrics._roc_display import _binary_display_response, _curve_frame, _text_labels
from numax.core.plain import Plain
from numax.core.libm import exp
from numax.special.erf import erfinv
from numojo import Item, NDArray

comptime _Vector = NDArray[DType.float64]
comptime _Scalar = Plain[DType.float64, 1]
comptime _EPSILON = Float64(2.220446049250313e-16)
comptime _PIXELS_PER_UNIT = 320.0 / 6.0
comptime _SQRT_TWO = 1.4142135623730951
comptime _HALF_SQRT_PI = 0.886226925452758


def _normal_quantile(rate: Float64) -> Float64:
    var tail = rate if rate <= 0.5 else 1 - rate
    var twice_tail = 2 * tail
    var inverse = erfinv(_Scalar(1 - twice_tail)).v
    if tail < 1e-6:
        # The subtraction above can round away bits of the original tail.
        # Refine against erfc using the original probability.
        for _ in range(4):
            var residual = erfc(inverse) - twice_tail
            inverse += residual * _HALF_SQRT_PI * exp(inverse * inverse)
    var magnitude = _SQRT_TWO * inverse
    return -magnitude if rate < 0.5 else magnitude


def _clip_rate(mut rates: _Vector, row: Int) raises -> Float64:
    var index = Item(row) if rates.ndim == 1 else Item(row, 0)
    var rate = rates[index]
    if not isnan(rate) and (rate < _EPSILON or rate > 1 - _EPSILON):
        rate = rate.clamp(_EPSILON, 1 - _EPSILON)
        rates[index] = rate
    return rate


struct DetCurveFigure(Copyable, Movable):
    """Snapshot of a rendered detection error tradeoff curve."""

    var _svg: String

    def __init__(out self, var svg: String):
        self._svg = svg^

    def to_svg(self) -> String:
        return self._svg.copy()

    def savefig(self, path: String) raises:
        if not path.endswith(".svg"):
            raise Error("ValueError: native DET figures support .svg output")
        with open(path, "w") as file:
            file.write(self._svg)


struct DetCurveDisplay(Copyable, Movable):
    """Plot the binary false positive and false negative rates on probit axes."""

    var fpr: _Vector
    var fnr: _Vector
    var name: Optional[String]
    var pos_label: Optional[String]
    var figure_: Optional[DetCurveFigure]

    def __init__(
        out self, *, fpr: _Vector, fnr: _Vector,
        name: Optional[String] = None, pos_label: Optional[String] = None,
    ):
        self.fpr = fpr.copy()
        self.fnr = fnr.copy()
        self.name = name.copy()
        self.pos_label = pos_label.copy()
        self.figure_ = None

    def plot(mut self, *, name: Optional[String] = None) raises:
        """Clip rates away from zero and one, then render the curve."""
        var rows = _vector_rows(self.fpr)
        if _vector_rows(self.fnr) != rows:
            raise Error("ValueError: fpr and fnr must contain the same number of points")

        var svg = _curve_frame(
            "Detection error tradeoff curve", "det-axes", "False Positive Rate",
            "False Negative Rate", self.pos_label, False,
        )
        var rates: InlineArray[Float64, 9] = [
            0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999,
        ]
        var labels: InlineArray[String, 9] = [
            "0.1%", "1%", "5%", "20%", "50%", "80%", "95%", "99%", "99.9%",
        ]
        for tick in range(len(rates)):
            var offset = _normal_quantile(rates[tick]) * _PIXELS_PER_UNIT
            svg += String(t'<text x="{226 + offset}" y="363" text-anchor="middle">{labels[tick]}</text>')
            svg += String(t'<text x="58" y="{188 - offset}" text-anchor="end">{labels[tick]}</text>')

        svg += '<g clip-path="url(#det-axes)">'
        svg += '<path id="det-curve" fill="none" stroke="#2563eb" stroke-width="2" d="'
        var connected = False
        for row in range(rows):
            var fpr = _clip_rate(self.fpr, row)
            var fnr = _clip_rate(self.fnr, row)
            if isnan(fpr) or isnan(fnr):
                connected = False
                continue
            var x = 226 + _normal_quantile(fpr) * _PIXELS_PER_UNIT
            var y = 184 - _normal_quantile(fnr) * _PIXELS_PER_UNIT
            var command = "L" if connected else "M"
            svg += String(t'{command}{x} {y} ')
            connected = True
        svg += '"/></g>'

        var legend = name.copy().or_else(self.name.copy().or_else(""))
        if legend != "":
            svg += String(t'<text id="det-legend" x="226" y="407" text-anchor="middle">{_xml(legend)}</text>')
        self.figure_ = DetCurveFigure(svg + "</g></svg>")

    @staticmethod
    def _from_predictions[Label: _Label & Writable, dtype: DType](
        y_true: List[Label], y_score: NDArray[dtype], pos_label: Optional[Label],
        zero: Optional[Label], one: Optional[Label], minus_one: Optional[Label],
        weights: _Weights, drop_intermediate: Bool, name: String,
    ) raises -> Self:
        var curve = _det_curve(
            y_true, y_score, pos_label, zero, one, minus_one, weights, drop_intermediate,
        )
        var positive = _curve_positive(y_true, pos_label, zero, one, minus_one)
        var display = Self(
            fpr=curve.fpr, fnr=curve.fnr, name=name.copy(),
            pos_label=String(positive.value()),
        )
        display.plot()
        return display^

    @staticmethod
    def from_predictions[label_dtype: DType, dtype: DType](
        y_true: NDArray[label_dtype], y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        pos_label: Optional[Scalar[label_dtype]] = None, name: String = "Classifier",
    ) raises -> Self:
        return Self._from_predictions(
            _numeric_labels(y_true), y_score, pos_label, Optional[Scalar[label_dtype]](0),
            Optional[Scalar[label_dtype]](1), Optional[Scalar[label_dtype]](-1),
            sample_weight, drop_intermediate, name,
        )

    @staticmethod
    def from_predictions[Label: _Label & Writable, dtype: DType](
        y_true: List[Label], y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        pos_label: Optional[Label] = None, name: String = "Classifier",
    ) raises -> Self:
        return Self._from_predictions(
            y_true, y_score, pos_label, _int_default[Label](0), _int_default[Label](1),
            _int_default[Label](-1), sample_weight, drop_intermediate, name,
        )

    @staticmethod
    def from_predictions[dtype: DType](
        y_true: StringTarget, y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        pos_label: Optional[String] = None, name: String = "Classifier",
    ) raises -> Self:
        return Self.from_predictions(
            _text_labels(y_true), y_score, sample_weight=sample_weight,
            drop_intermediate=drop_intermediate, pos_label=pos_label, name=name,
        )

    @staticmethod
    def _from_estimator[E: ClassifierClasses, Label: _Label & Writable](
        estimator: E, X: E.Input, y: List[Label], classes: List[Label],
        pos_label: Optional[Label], weights: _Weights, drop_intermediate: Bool,
        response_method: String, name: Optional[String],
    ) raises -> Self:
        var response = _binary_display_response(
            estimator, X, classes, pos_label, response_method, name,
        )
        return Self._from_predictions(
            y, response.scores, Optional(response.positive.copy()), None, None, None, weights,
            drop_intermediate, response.name,
        )

    @staticmethod
    def from_estimator[E: ClassifierClasses, label_dtype: DType](
        estimator: E, X: E.Input, y: NDArray[label_dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        response_method: String = "auto", pos_label: Optional[Scalar[label_dtype]] = None,
        name: Optional[String] = None,
    ) raises -> Self:
        comptime assert E.Target == NDArray[label_dtype], "y must match the classifier target type"
        return Self._from_estimator(
            estimator, X, _numeric_labels(y),
            _numeric_labels(rebind_var[NDArray[label_dtype]](estimator.get_classes())),
            pos_label, sample_weight, drop_intermediate, response_method, name,
        )

    @staticmethod
    def from_estimator[E: ClassifierClasses, Label: _Label & Writable](
        estimator: E, X: E.Input, y: List[Label], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        response_method: String = "auto", pos_label: Optional[Label] = None,
        name: Optional[String] = None,
    ) raises -> Self:
        comptime assert E.Target == List[Label], "y must match the classifier target type"
        return Self._from_estimator(
            estimator, X, y, rebind_var[List[Label]](estimator.get_classes()),
            pos_label, sample_weight, drop_intermediate, response_method, name,
        )

    @staticmethod
    def from_estimator[E: ClassifierClasses](
        estimator: E, X: E.Input, y: StringTarget, *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        response_method: String = "auto", pos_label: Optional[String] = None,
        name: Optional[String] = None,
    ) raises -> Self:
        comptime assert E.Target == StringTarget, "y must match the classifier target type"
        return Self._from_estimator(
            estimator, X, _text_labels(y), _text_labels(rebind_var[StringTarget](estimator.get_classes())),
            pos_label, sample_weight, drop_intermediate, response_method, name,
        )
