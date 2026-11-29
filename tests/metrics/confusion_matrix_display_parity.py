"""Compare plotted matrix values, class order and display options with sklearn."""

import argparse
from pathlib import Path
import subprocess
import warnings
import xml.etree.ElementTree as ET

from matplotlib import pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.naive_bayes import GaussianNB

from parity import REVISION, ROOT, verify_oracle


plt.switch_backend("Agg")
SVG = "{http://www.w3.org/2000/svg}"


def compare_plot(path, reference):
    svg = ET.parse(path).getroot()
    assert svg.tag == SVG + "svg"
    texts = list(svg.iter(SVG + "text"))
    by_row = [text for text in texts if text.get("text-anchor") == "end" and text.get("x")]
    np.testing.assert_equal([text.text for text in by_row],
                            [tick.get_text() for tick in reference.ax_.get_yticklabels()])
    assert any(text.text == reference.ax_.get_xlabel() for text in texts)
    assert any(text.text == reference.ax_.get_ylabel() for text in texts)

    rects = [rect for rect in svg.iter(SVG + "rect") if rect.get("stroke") == "white"]
    matrix = reference.confusion_matrix
    assert len(rects) == matrix.size
    assert len({rect.get("x") for rect in rects}) == matrix.shape[1]
    assert len({rect.get("y") for rect in rects}) == matrix.shape[0]
    coordinates = [(int(rect.get("y")), int(rect.get("x"))) for rect in rects]
    assert coordinates == sorted(set(coordinates))
    annotations = [text.text for text in texts if text.get("fill")]
    if reference.text_ is None:
        assert annotations == []
    elif np.issubdtype(matrix.dtype, np.integer):
        np.testing.assert_equal([int(value) for value in annotations], matrix.ravel().tolist())
    else:
        np.testing.assert_allclose([float(value) for value in annotations], matrix.ravel(),
                                   rtol=1e-12, atol=1e-15)
    assert bool(list(svg.iter(SVG + "linearGradient"))) == (len(reference.figure_.axes) == 2)
    vertical = reference.ax_.get_xticklabels()[0].get_rotation() == 90
    assert any("rotate(-90)" in text.get("transform", "") for text in texts
               if text.get("text-anchor") == "end" and "transform" in text.attrib) == vertical
    return matrix.size if annotations else 0, len(by_row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_oracle()
    path = "metrics/_plot/confusion_matrix.py"
    pinned = subprocess.check_output(
        ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:sklearn/{path}"]
    )
    assert (Path(sklearn.__file__).parent / path).read_bytes() == pinned

    args.output.mkdir(parents=True, exist_ok=True)
    subprocess.run([args.binary.resolve(), args.output.resolve()], check=True)

    factory = ConfusionMatrixDisplay.from_predictions
    truths, predictions = [2, 0, 2, 2, 0, 1], [0, 0, 2, 2, 0, 2]
    features = np.array([[0], [1], [2], [6], [7], [8]])
    held_out = np.array([[0], [8], [2], [7]])
    labels = [2, 2, 2, 5, 5, 5]
    model = GaussianNB().fit(features, labels)
    string_model = GaussianNB().fit(features, ["two"] * 3 + ["five"] * 3)
    extremes = np.iinfo(np.int64)
    matrix = np.array([[0, extremes.max], [extremes.max - 1, extremes.min]])
    plots = {
        "counts": factory(truths, predictions),
        "weighted": factory(
            truths, predictions, labels=[2, 0, 3, 1],
            display_labels=["dog & cat", "m<ouse>", "🦉", "quote'\""],
            normalize="true", sample_weight=np.array([0.5, 1, 0, 1, 1.5, 3])[::-1],
            xticks_rotation="vertical",
        ),
        "text": factory(np.array(["é", "a", "Ω", "a"])[:, None], ["Ω", "a", "unknown", "Ω"]),
        "strides": factory(
            np.array([3, 99, 0, 99, -0.0], np.float32)[::-2, None],
            np.array([0, 3, 0], np.float32), labels=[3., 0., 1.], normalize="pred",
        ),
        "bools": factory([True, False, True], [False, False, True]),
        "direct": ConfusionMatrixDisplay(matrix).plot(colorbar=False),
        "hidden": ConfusionMatrixDisplay(matrix).plot(include_values=False, colorbar=False),
        "estimator": ConfusionMatrixDisplay.from_estimator(model, held_out, [2, 5, 5, 9]),
        "estimator_text": ConfusionMatrixDisplay.from_estimator(
            string_model, held_out, ["two", "five", "five", "nine"],
        ),
        "estimator_list": ConfusionMatrixDisplay.from_estimator(
            model, held_out, [2, 5, 5, 9], normalize="all",
        ),
    }
    cells = ticks = 0
    for name, plot in plots.items():
        cell_count, tick_count = compare_plot(args.output / f"{name}.svg", plot)
        cells += cell_count
        ticks += tick_count
        plt.close(plot.figure_)

    # The full signed integer range must still distinguish the low and high cells.
    direct = ET.parse(args.output / "direct.svg").getroot()
    fills = [rect.get("fill") for rect in direct.iter(SVG + "rect") if rect.get("stroke") == "white"]
    assert fills[0] != fills[1] and fills[1] == fills[2] and fills[2] != fills[3]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with np.testing.assert_raises(ValueError):
            factory(truths, [0])
        with np.testing.assert_raises(ValueError):
            factory(truths, predictions, labels=[10])
        with np.testing.assert_raises(ValueError):
            factory(truths, predictions, display_labels=["a"])
        with np.testing.assert_raises(ValueError):
            factory(truths, predictions, sample_weight=np.ones((6, 1)))
    plt.close("all")
    print(f"Matched {cells} cell values, {ticks} class labels, and rendering options "
          f"across {len(plots)} SVGs, with 4 shared error cases against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
