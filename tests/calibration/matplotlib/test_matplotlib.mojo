from std.python import Python, PythonObject
from std.testing import assert_raises, assert_true

import numojo as nm
from moxie.calibration import CalibrationDisplay
from moxie.calibration_matplotlib import plot_matplotlib


def main() raises:
    var oracle = Python.import_module("check_matplotlib")
    var y = nm.zeros[DType.float64](nm.Shape(6))
    var p = nm.zeros[DType.float64](nm.Shape(6))
    var probabilities: List[Float64] = [0, 0.125, 0.25, 0.625, 0.75, 1]
    for i in range(6):
        y[nm.Item(i)] = 1 if i >= 3 else 0
        p[nm.Item(i)] = probabilities[i]

    var display = CalibrationDisplay.from_predictions(
        y, p, n_bins=4, name="Native"
    )
    var first = plot_matplotlib(display)
    var style = Python.dict(
        ls=PythonObject("--"),
        lw=PythonObject(3.5),
        marker=Python.tuple(5, 1),
        drawstyle=PythonObject("steps-mid"),
        label=PythonObject("Style label"),
    )
    var second = plot_matplotlib(
        display, ax=first.ax_, name="Override", plot_kwargs=style
    )
    _ = oracle.check_overlay(
        first.ax_,
        first.figure_,
        first.line_,
        second.ax_,
        second.figure_,
        second.line_,
        style,
    )
    assert_true(display.ax_.value().reference_line)
    assert_true(len(display.ax_.value().lines) == 1)

    var bare = CalibrationDisplay(display.prob_true, display.prob_pred, p)
    var unnamed = plot_matplotlib(bare, ref_line=False)
    _ = oracle.check_unnamed(unnamed.ax_, unnamed.line_)

    with assert_raises():
        _ = plot_matplotlib(
            display, ax=unnamed.ax_, plot_kwargs=Python.dict(ls="--", linestyle="-")
        )
    with assert_raises():
        _ = plot_matplotlib(
            CalibrationDisplay(display.prob_true, p, p), ax=unnamed.ax_
        )
    _ = oracle.check_unnamed(unnamed.ax_, unnamed.line_)
    print("PASS: Matplotlib calibration artists and plot kwargs match scikit-learn")
