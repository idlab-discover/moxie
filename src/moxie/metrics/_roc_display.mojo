# Display semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""An owned binary ROC curve and a native SVG figure."""

from std.iter import downcast
from std.math import isfinite
from std.reflection import reflect

from moxie.utils.multiclass import StringTarget
from moxie.base import ClassifierClasses, DecisionFunction, ProbabilityAvailability, ProbabilityPredictor
from moxie.metrics._classification import _Weights
from moxie.metrics._confusion import _Label, _numeric_labels
from moxie.metrics._confusion_display import _xml
from moxie.metrics._ranking import (
    _binary_classes, _curve_positive, _int_default, _rank_samples, _roc_curve,
    _thresholds, _vector_rows, _vector_value, auc,
)
from numojo import Item, NDArray, Shape

comptime _Vector = NDArray[DType.float64]


def _selected_response[
    R: Movable, probability: Bool,
](var response: R, column: Int) raises -> _Vector:
    comptime dtype = DType.float32 if R == NDArray[DType.float32] else DType.float64
    comptime assert R == NDArray[dtype], "expected a dense Float32 or Float64 response"
    var values = rebind_var[NDArray[dtype]](response^)
    var rows: Int
    comptime if probability:
        if values.ndim != 2 or values.shape[1] != 2:
            raise Error("ValueError: expected two probability columns")
        rows = values.shape[0]
    else:
        rows = _vector_rows(values)
    var selected = _Vector(Shape(rows))
    for row in range(rows):
        comptime if probability:
            selected[Item(row)] = Float64(values[Item(row, column)])
        else:
            var score = _vector_value(values, row)
            selected[Item(row)] = -score if column == 0 else score
    return selected^


def _estimator_response[E: ClassifierClasses](
    estimator: E, X: E.Input, column: Int, method: String,
) raises -> _Vector:
    if method not in ["auto", "predict_proba", "decision_function"]:
        raise Error("ValueError: unknown response_method: " + method)
    comptime if conforms_to(E, ProbabilityPredictor):
        if method != "decision_function":
            var available = True
            comptime if conforms_to(E, ProbabilityAvailability):
                comptime Conditional = downcast[E, ProbabilityAvailability]
                available = rebind[Conditional](estimator).has_predict_proba()
            if available:
                comptime Model = downcast[E, ProbabilityPredictor]
                comptime if Model.Probabilities == NDArray[DType.float32] or (
                    Model.Probabilities == _Vector
                ):
                    return _selected_response[Model.Probabilities, True](
                        rebind[Model](estimator).predict_proba(rebind[Model.Input](X)), column,
                    )
                raise Error("ValueError: expected dense Float32 or Float64 probabilities")
    comptime if conforms_to(E, DecisionFunction):
        if method != "predict_proba":
            comptime Model = downcast[E, DecisionFunction]
            comptime if Model.Decision == NDArray[DType.float32] or Model.Decision == _Vector:
                return _selected_response[Model.Decision, False](
                    rebind[Model](estimator).decision_function(rebind[Model.Input](X)), column,
                )
            raise Error("ValueError: expected dense Float32 or Float64 decision scores")
    raise Error("ValueError: classifier does not expose the requested response method")


def _text_labels(y: StringTarget) raises -> List[String]:
    if y.columns() != 1:
        raise Error("ValueError: string targets must have one label per sample")
    return y.values().copy()


@fieldwise_init
struct _BinaryDisplayResponse[Label: _Label](Movable):
    var scores: _Vector
    var positive: Self.Label
    var name: String


def _binary_display_response[E: ClassifierClasses, Label: _Label](
    estimator: E, X: E.Input, classes: List[Label], pos_label: Optional[Label],
    response_method: String, name: Optional[String],
) raises -> _BinaryDisplayResponse[Label]:
    if len(classes) != 2:
        raise Error("ValueError: expected a fitted binary classifier")
    var positive = pos_label.copy().or_else(classes[1].copy())
    if positive not in classes:
        raise Error("ValueError: pos_label must be a fitted class")
    var column = 0 if positive == classes[0] else 1
    var scores = _estimator_response(estimator, X, column, response_method)
    comptime info = reflect[E]
    return _BinaryDisplayResponse(scores^, positive^, name.copy().or_else(String(info.base_name())))


def _curve_frame(
    title: String, clip_id: String, x_label: String, y_label: String,
    pos_label: Optional[String], despine: Bool,
) -> String:
    var suffix = ""
    if pos_label:
        suffix = " (Positive label: " + _xml(pos_label.value()) + ")"
    var svg = '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
    svg += 'width="440" height="446" viewBox="0 0 440 446">'
    svg += String(t'<title>{title}</title><rect width="100%" height="100%" fill="white"/>')
    svg += String(t'<defs><clipPath id="{clip_id}"><rect x="66" y="24" width="320" height="320"/></clipPath></defs>')
    svg += '<g font-family="sans-serif" font-size="13" fill="#172554">'
    svg += String(t'<text x="226" y="383" text-anchor="middle">{x_label}{suffix}</text>')
    svg += String(t'<text transform="translate(20 184) rotate(-90)" text-anchor="middle">{y_label}{suffix}</text>')
    svg += '<path d="M66 24V344H386" fill="none" stroke="#334155"/>'
    if not despine:
        svg += '<path d="M66 24H386V344" fill="none" stroke="#334155"/>'
    return svg^


def _binary_curve_axes(
    title: String, clip_id: String, x_label: String, y_label: String,
    pos_label: Optional[String], despine: Bool,
) -> String:
    var svg = _curve_frame(title, clip_id, x_label, y_label, pos_label, despine)
    for tick in range(6):
        var x = 66 + tick * 64
        var y = 344 - tick * 64
        var value = Float64(tick) / 5
        svg += String(t'<text x="{x}" y="363" text-anchor="middle">{value}</text>')
        svg += String(t'<text x="58" y="{y + 4}" text-anchor="end">{value}</text>')
    svg += String(t'<g clip-path="url(#{clip_id})">')
    return svg^


struct RocCurveFigure(Copyable, Movable):
    """Snapshot of the rendered ROC curve."""

    var _svg: String

    def __init__(out self, var svg: String):
        self._svg = svg^

    def to_svg(self) -> String:
        return self._svg.copy()

    def savefig(self, path: String) raises:
        if not path.endswith(".svg"):
            raise Error("ValueError: native ROC figures support .svg output")
        with open(path, "w") as file:
            file.write(self._svg)


struct RocCurveDisplay(Copyable, Movable):
    """Plot false and true positive rates for a binary classifier."""

    var fpr: _Vector
    var tpr: _Vector
    var roc_auc: Optional[Float64]
    var name: Optional[String]
    var pos_label: Optional[String]
    var figure_: Optional[RocCurveFigure]

    def __init__(
        out self, *, fpr: _Vector, tpr: _Vector,
        roc_auc: Optional[Float64] = None, name: Optional[String] = None,
        pos_label: Optional[String] = None,
    ):
        self.fpr = fpr.copy()
        self.tpr = tpr.copy()
        self.roc_auc = roc_auc
        self.name = name.copy()
        self.pos_label = pos_label.copy()
        self.figure_ = None

    def plot(
        mut self, *, name: Optional[String] = None,
        plot_chance_level: Bool = False, despine: Bool = False,
    ) raises:
        """Render the display's current rates to a new SVG snapshot."""
        var rows = _vector_rows(self.fpr)
        if rows == 0 or _vector_rows(self.tpr) != rows:
            raise Error("ValueError: fpr and tpr must contain the same nonzero number of points")
        var svg = _binary_curve_axes(
            "ROC curve", "roc-axes", "False Positive Rate", "True Positive Rate",
            self.pos_label, despine,
        )
        if plot_chance_level:
            svg += '<path id="chance-level" d="M66 344L386 24" stroke="#64748b" stroke-dasharray="5 4"/>'

        svg += '<path id="roc-curve" fill="none" stroke="#2563eb" stroke-width="2" d="'
        var connected = False
        for row in range(rows):
            var x = 66 + 320 * _vector_value(self.fpr, row)
            var y = 344 - 320 * _vector_value(self.tpr, row)
            if isfinite(x) and isfinite(y):
                var command = "L" if connected else "M"
                svg += String(t'{command}{x} {y} ')
                connected = True
            else:
                connected = False
        svg += '"/></g>'

        var legend = name.copy().or_else(self.name.copy().or_else(""))
        if self.roc_auc:
            var area = self.roc_auc.value()
            if legend != "":
                legend += "  ·  "
            legend += String(t"AUC = {area}")
        if legend != "":
            svg += String(t'<text id="roc-legend" x="226" y="407" text-anchor="middle">{_xml(legend)}</text>')
        if plot_chance_level:
            svg += '<text x="226" y="427" text-anchor="middle">Chance level (AUC = 0.5)</text>'
        self.figure_ = RocCurveFigure(svg + "</g></svg>")

    @staticmethod
    def _from_predictions[Label: _Label & Writable, dtype: DType](
        y_true: List[Label], y_score: NDArray[dtype], positive: Label,
        weights: _Weights, drop_intermediate: Bool, name: String,
        plot_chance_level: Bool, despine: Bool,
    ) raises -> Self:
        _ = _binary_classes(y_true)
        var ranked = _rank_samples(len(y_true), y_score, weights)
        var curve = _roc_curve(
            _thresholds(ranked, y_true, Optional(positive.copy()), weights), drop_intermediate,
        )
        var display = Self(
            fpr=curve.fpr, tpr=curve.tpr, roc_auc=auc(curve.fpr, curve.tpr),
            name=name.copy(), pos_label=String(positive),
        )
        display.plot(plot_chance_level=plot_chance_level, despine=despine)
        return display^

    @staticmethod
    def from_predictions[label_dtype: DType, dtype: DType](
        y_true: NDArray[label_dtype], y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        pos_label: Optional[Scalar[label_dtype]] = None, name: String = "Classifier",
        plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        var labels = _numeric_labels(y_true)
        if not labels:
            raise Error("ValueError: expected at least one target")
        var positive = _curve_positive(
            labels, pos_label, Optional[Scalar[label_dtype]](0),
            Optional[Scalar[label_dtype]](1), Optional[Scalar[label_dtype]](-1),
        )
        return Self._from_predictions(
            labels, y_score, positive.value(), sample_weight, drop_intermediate,
            name, plot_chance_level, despine,
        )

    @staticmethod
    def from_predictions[Label: _Label & Writable, dtype: DType](
        y_true: List[Label], y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        pos_label: Optional[Label] = None, name: String = "Classifier",
        plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        if not y_true:
            raise Error("ValueError: expected at least one target")
        var positive = _curve_positive(
            y_true, pos_label, _int_default[Label](0), _int_default[Label](1), _int_default[Label](-1),
        )
        return Self._from_predictions(
            y_true, y_score, positive.value(), sample_weight, drop_intermediate,
            name, plot_chance_level, despine,
        )

    @staticmethod
    def from_predictions[dtype: DType](
        y_true: StringTarget, y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        pos_label: Optional[String] = None, name: String = "Classifier",
        plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        return Self.from_predictions(
            _text_labels(y_true), y_score, sample_weight=sample_weight,
            drop_intermediate=drop_intermediate, pos_label=pos_label, name=name,
            plot_chance_level=plot_chance_level, despine=despine,
        )

    @staticmethod
    def _from_estimator[E: ClassifierClasses, Label: _Label & Writable](
        estimator: E, X: E.Input, y: List[Label], classes: List[Label],
        pos_label: Optional[Label], weights: _Weights, drop_intermediate: Bool,
        response_method: String, name: Optional[String], plot_chance_level: Bool,
        despine: Bool,
    ) raises -> Self:
        var response = _binary_display_response(
            estimator, X, classes, pos_label, response_method, name,
        )
        return Self._from_predictions(
            y, response.scores, response.positive, weights, drop_intermediate,
            response.name, plot_chance_level, despine,
        )

    @staticmethod
    def from_estimator[E: ClassifierClasses, label_dtype: DType](
        estimator: E, X: E.Input, y: NDArray[label_dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        response_method: String = "auto", pos_label: Optional[Scalar[label_dtype]] = None,
        name: Optional[String] = None, plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        comptime assert E.Target == NDArray[label_dtype], "y must match the classifier target type"
        return Self._from_estimator(
            estimator, X, _numeric_labels(y),
            _numeric_labels(rebind_var[NDArray[label_dtype]](estimator.get_classes())),
            pos_label, sample_weight, drop_intermediate, response_method, name,
            plot_chance_level, despine,
        )

    @staticmethod
    def from_estimator[E: ClassifierClasses, Label: _Label & Writable](
        estimator: E, X: E.Input, y: List[Label], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        response_method: String = "auto", pos_label: Optional[Label] = None,
        name: Optional[String] = None, plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        comptime assert E.Target == List[Label], "y must match the classifier target type"
        return Self._from_estimator(
            estimator, X, y, rebind_var[List[Label]](estimator.get_classes()),
            pos_label, sample_weight, drop_intermediate, response_method, name,
            plot_chance_level, despine,
        )

    @staticmethod
    def from_estimator[E: ClassifierClasses](
        estimator: E, X: E.Input, y: StringTarget, *,
        sample_weight: _Weights = None, drop_intermediate: Bool = True,
        response_method: String = "auto", pos_label: Optional[String] = None,
        name: Optional[String] = None, plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        comptime assert E.Target == StringTarget, "y must match the classifier target type"
        return Self._from_estimator(
            estimator, X, _text_labels(y), _text_labels(rebind_var[StringTarget](estimator.get_classes())),
            pos_label, sample_weight, drop_intermediate, response_method, name,
            plot_chance_level, despine,
        )
