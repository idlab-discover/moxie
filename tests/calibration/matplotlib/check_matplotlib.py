"""Run the optional Matplotlib contract against the pinned calibration source."""

import os
import subprocess
import sys
import sysconfig
from io import BytesIO
from pathlib import Path

import numpy as np


def check_overlay(axes, figure, first, other_axes, other_figure, second, style):
    from check_parity import reference

    expected = reference().CalibrationDisplay.from_predictions(
        [0, 0, 0, 1, 1, 1], [0, 0.125, 0.25, 0.625, 0.75, 1],
        n_bins=4, name="Native",
    )
    compare_line(first, expected.line_)
    expected.plot(ax=expected.ax_, name="Override", **style)
    compare_line(second, expected.line_)
    assert axes is other_axes and axes.figure is figure is other_figure
    assert axes.lines[1] is first and axes.lines[2] is second
    assert len(axes.lines) == len(expected.ax_.lines) == 3
    compare_line(axes.lines[0], expected.ax_.lines[0])
    assert axes.get_xlabel() == expected.ax_.get_xlabel()
    assert axes.get_ylabel() == expected.ax_.get_ylabel()
    assert [item.get_text() for item in axes.get_legend().get_texts()] == [
        item.get_text() for item in expected.ax_.get_legend().get_texts()
    ]
    assert set(style) == {"ls", "lw", "marker", "drawstyle", "label"}
    image = BytesIO()
    figure.savefig(image, format="png")
    assert image.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


def compare_line(actual, expected):
    np.testing.assert_array_equal(actual.get_xdata(), expected.get_xdata())
    np.testing.assert_array_equal(actual.get_ydata(), expected.get_ydata())
    for property_name in ("label", "color", "marker", "linestyle", "linewidth", "drawstyle"):
        read = f"get_{property_name}"
        assert getattr(actual, read)() == getattr(expected, read)(), property_name


def check_unnamed(axes, line):
    assert axes.lines[0] is line and len(axes.lines) == 1
    assert axes.get_legend_handles_labels()[1] == []
    assert axes.get_xlabel() == "Mean predicted probability "
    assert axes.get_ylabel() == "Fraction of positives "


if __name__ == "__main__":
    output = Path("builds/calibration-matplotlib").resolve()
    Path("builds/calibration-parity").mkdir(parents=True, exist_ok=True)
    python_version = sysconfig.get_python_version()
    library_dir = Path(sysconfig.get_config_var("LIBDIR"))
    library = library_dir / f"libpython{python_version}{sys.abiflags}.so"
    test_dir = Path(__file__).resolve().parent
    search_path = [str(test_dir), str(test_dir.parent), sysconfig.get_path("purelib")]
    subprocess.run(
        [sys.argv[1]],
        env={
            **os.environ,
            "MOJO_PYTHON_LIBRARY": str(library),
            "PYTHONPATH": os.pathsep.join(search_path),
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(output / "mpl"),
        },
        check=True,
    )
