# Display semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""An owned binary precision-recall curve and a native SVG figure."""

from std.math import isfinite

from moxie.utils.multiclass import StringTarget
from moxie.base import ClassifierClasses
from moxie.metrics._classification import _Weights
from moxie.metrics._confusion import _Label, _numeric_labels
from moxie.metrics._confusion_display import _xml
from moxie.metrics._ranking import (
    _average_precision, _binary_classes, _curve_positive, _int_default,
    _precision_recall_curve, _rank_samples, _thresholds, _vector_rows, _vector_value,
)
from moxie.metrics._roc_display import _binary_curve_axes, _binary_display_response, _text_labels
from numojo import NDArray

comptime _Vector = NDArray[DType.float64]


struct PrecisionRecallFigure(Copyable, Movable):
    """Snapshot of a rendered precision-recall curve."""

    var _svg: String

    def __init__(out self, var svg: String):
        self._svg = svg^

    def to_svg(self) -> String:
        return self._svg.copy()

    def savefig(self, path: String) raises:
        if not path.endswith(".svg"):
            raise Error("ValueError: native precision-recall figures support .svg output")
        with open(path, "w") as file:
            file.write(self._svg)


struct PrecisionRecallDisplay(Copyable, Movable):
    """Plot precision against recall for a binary classifier."""

    var precision: _Vector
    var recall: _Vector
    var average_precision: Optional[Float64]
    var name: Optional[String]
    var pos_label: Optional[String]
    var prevalence_pos_label: Optional[Float64]
    var figure_: Optional[PrecisionRecallFigure]

    def __init__(
        out self, *, precision: _Vector, recall: _Vector,
        average_precision: Optional[Float64] = None, name: Optional[String] = None,
        pos_label: Optional[String] = None, prevalence_pos_label: Optional[Float64] = None,
    ):
        self.precision = precision.copy()
        self.recall = recall.copy()
        self.average_precision = average_precision
        self.name = name.copy()
        self.pos_label = pos_label.copy()
        self.prevalence_pos_label = prevalence_pos_label
        self.figure_ = None

    def plot(
        mut self, *, name: Optional[String] = None,
        plot_chance_level: Bool = False, despine: Bool = False,
    ) raises:
        """Render the current curve with a step after each recall coordinate."""
        var rows = _vector_rows(self.recall)
        if rows == 0 or _vector_rows(self.precision) != rows:
            raise Error("ValueError: precision and recall must contain the same nonzero number of points")
        var chance: Float64 = 0
        if plot_chance_level:
            if not self.prevalence_pos_label:
                raise Error("ValueError: prevalence_pos_label is required to plot chance level")
            chance = self.prevalence_pos_label.value()
            if not isfinite(chance) or chance < 0 or chance > 1:
                raise Error("ValueError: prevalence_pos_label must be finite and in [0, 1]")

        var svg = _binary_curve_axes(
            "Precision-recall curve", "precision-recall-axes", "Recall", "Precision",
            self.pos_label, despine,
        )
        if plot_chance_level:
            var y = 344 - 320 * chance
            svg += String(t'<path id="chance-level" d="M66 {y}H386" stroke="#64748b" stroke-dasharray="5 4"/>')
        svg += '<path id="precision-recall-curve" fill="none" stroke="#2563eb" stroke-width="2" d="'
        var connected = False
        for row in range(rows):
            var x = 66 + 320 * _vector_value(self.recall, row)
            var y = 344 - 320 * _vector_value(self.precision, row)
            if isfinite(x) and isfinite(y):
                if connected:
                    svg += String(t'H{x}V{y} ')
                else:
                    svg += String(t'M{x} {y} ')
                connected = True
            else:
                connected = False
        svg += '"/></g>'

        var legend = name.copy().or_else(self.name.copy().or_else(""))
        if self.average_precision:
            var area = self.average_precision.value()
            if legend != "":
                legend += "  ·  "
            legend += String(t"AP = {area}")
        if legend != "":
            svg += String(t'<text id="precision-recall-legend" x="226" y="407" text-anchor="middle">{_xml(legend)}</text>')
        if plot_chance_level:
            svg += String(t'<text x="226" y="427" text-anchor="middle">Chance level (AP = {chance})</text>')
        self.figure_ = PrecisionRecallFigure(svg + "</g></svg>")

    @staticmethod
    def _from_predictions[Label: _Label & Writable, dtype: DType](
        y_true: List[Label], y_score: NDArray[dtype], pos_label: Optional[Label],
        zero: Optional[Label], one: Optional[Label], minus_one: Optional[Label],
        weights: _Weights, drop_intermediate: Bool, name: String,
        plot_chance_level: Bool, despine: Bool,
    ) raises -> Self:
        var classes = _binary_classes(y_true)
        var ranked = _rank_samples(len(y_true), y_score, weights)
        var positive = _curve_positive(y_true, pos_label, zero, one, minus_one)
        ref label = positive.value()
        if len(classes) == 2 and label not in classes:
            raise Error("ValueError: pos_label is absent from the binary target")
        var points = _thresholds(ranked, y_true, positive, weights)
        var curve = _precision_recall_curve(points, drop_intermediate)
        var positives = 0
        for target in y_true:
            positives += Int(target == label)
        var display = Self(
            precision=curve.precision, recall=curve.recall,
            average_precision=_average_precision(points), name=name.copy(),
            pos_label=String(label),
            prevalence_pos_label=Float64(positives) / Float64(len(y_true)),
        )
        display.plot(plot_chance_level=plot_chance_level, despine=despine)
        return display^

    @staticmethod
    def from_predictions[label_dtype: DType, dtype: DType](
        y_true: NDArray[label_dtype], y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = False,
        pos_label: Optional[Scalar[label_dtype]] = None, name: String = "Classifier",
        plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        return Self._from_predictions(
            _numeric_labels(y_true), y_score, pos_label, Optional[Scalar[label_dtype]](0),
            Optional[Scalar[label_dtype]](1), Optional[Scalar[label_dtype]](-1),
            sample_weight, drop_intermediate, name, plot_chance_level, despine,
        )

    @staticmethod
    def from_predictions[Label: _Label & Writable, dtype: DType](
        y_true: List[Label], y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = False,
        pos_label: Optional[Label] = None, name: String = "Classifier",
        plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        return Self._from_predictions(
            y_true, y_score, pos_label, _int_default[Label](0), _int_default[Label](1),
            _int_default[Label](-1), sample_weight, drop_intermediate, name,
            plot_chance_level, despine,
        )

    @staticmethod
    def from_predictions[dtype: DType](
        y_true: StringTarget, y_score: NDArray[dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = False,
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
            y, response.scores, Optional(response.positive.copy()), None, None, None, weights,
            drop_intermediate, response.name, plot_chance_level, despine,
        )

    @staticmethod
    def from_estimator[E: ClassifierClasses, label_dtype: DType](
        estimator: E, X: E.Input, y: NDArray[label_dtype], *,
        sample_weight: _Weights = None, drop_intermediate: Bool = False,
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
        sample_weight: _Weights = None, drop_intermediate: Bool = False,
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
        sample_weight: _Weights = None, drop_intermediate: Bool = False,
        response_method: String = "auto", pos_label: Optional[String] = None,
        name: Optional[String] = None, plot_chance_level: Bool = False, despine: Bool = False,
    ) raises -> Self:
        comptime assert E.Target == StringTarget, "y must match the classifier target type"
        return Self._from_estimator(
            estimator, X, _text_labels(y), _text_labels(rebind_var[StringTarget](estimator.get_classes())),
            pos_label, sample_weight, drop_intermediate, response_method, name,
            plot_chance_level, despine,
        )
