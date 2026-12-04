# SPDX-License-Identifier: BSD-3-Clause
"""Optional Matplotlib rendering for native calibration displays."""

from std.python import Python, PythonObject

from moxie.calibration._display import CalibrationDisplay


@fieldwise_init
struct MatplotlibCalibrationPlot(Movable):
    """Handles to the Matplotlib artists created by a plot."""

    var line_: PythonObject
    var ax_: PythonObject
    var figure_: PythonObject


def plot_matplotlib(
    display: CalibrationDisplay,
    *,
    ax: Optional[PythonObject] = None,
    name: Optional[String] = None,
    ref_line: Bool = True,
    plot_kwargs: Optional[PythonObject] = None,
) raises -> MatplotlibCalibrationPlot:
    """Draw a native calibration curve on new or existing Matplotlib axes.

    Pass a Python dictionary as plot_kwargs to set Line2D properties.
    """
    display._validate_curve_coordinates()
    var pyplot = Python.import_module("matplotlib.pyplot")
    var axes = ax.value().copy() if ax else pyplot.subplots()[1]
    var style = Python.dict(marker="s", linestyle="-")
    var label = name if name else display.estimator_name
    if label:
        style["label"] = label.value()
    if plot_kwargs:
        var cbook = Python.import_module("matplotlib.cbook")
        var lines = Python.import_module("matplotlib.lines")
        _ = style.update(cbook.normalize_kwargs(plot_kwargs.value(), lines.Line2D))

    var reference_label = "Perfectly calibrated"
    if ref_line and not Bool(
        axes.get_legend_handles_labels()[1].__contains__(reference_label)
    ):
        _ = axes.plot(
            Python.list(0, 1), Python.list(0, 1), "k:", label=reference_label
        )
    var x = Python.list()
    var y = Python.list()
    for i in range(display.prob_pred.size):
        _ = x.append(display.prob_pred.item(i))
        _ = y.append(display.prob_true.item(i))

    # Unpack the caller's mapping in Python. The callable is fixed.
    var plot = Python.evaluate("lambda plot, x, y, kwargs: plot(x, y, **kwargs)")
    var line = plot(axes.plot, x, y, style)[0]
    _ = axes.legend(loc="lower right")
    var suffix = display._axis_label_suffix()
    _ = axes.set(
        xlabel="Mean predicted probability" + suffix,
        ylabel="Fraction of positives" + suffix,
    )
    var figure = axes.figure
    return MatplotlibCalibrationPlot(line^, axes^, figure^)
