"""Compare native DET coordinates and probability ticks with pinned sklearn."""

import argparse
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

from matplotlib import pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import DetCurveDisplay
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from parity import REVISION, ROOT, verify_oracle

SVG = "{http://www.w3.org/2000/svg}"
# The bounds are ±3 normal quantiles in the shared 320-pixel plot frame.
SCALE = 320 / 6
TOLERANCE = 1e-10


def compare_plot(path, reference):
    svg = ET.parse(path).getroot()
    assert svg.tag == SVG + "svg"
    text = list(svg.iter(SVG + "text"))
    labels = {node.text for node in text}
    assert reference.ax_.get_xlabel() in labels, path
    assert reference.ax_.get_ylabel() in labels, path
    assert svg.find(f".//{SVG}text[@id='det-legend']").text == reference.line_.get_label()
    line = svg.find(f".//{SVG}path[@id='det-curve']")
    assert svg.find(f".//{SVG}g[@clip-path='url(#det-axes)']/{SVG}path") == line
    vertices = re.findall(r"([ML])([^ ]+) ([^ ]+)", line.get("d"))
    expected = np.column_stack(reference.line_.get_data())
    finite = np.isfinite(expected).all(axis=1)
    starts = finite & ~np.r_[False, finite[:-1]]
    assert [op for op, _, _ in vertices] == list(np.where(starts[finite], "M", "L"))
    points = np.asarray([(x, y) for _, x, y in vertices], dtype=float).reshape(-1, 2)
    np.testing.assert_allclose(
        (points - [226, 184]) / [SCALE, -SCALE], expected[finite],
        rtol=0, atol=TOLERANCE, err_msg=str(path),
    )
    xticks = [node for node in text if node.get("y") == "363"]
    yticks = [node for node in text if node.get("x") == "58"]
    assert [node.text for node in xticks] == [item.get_text() for item in reference.ax_.get_xticklabels()]
    assert [node.text for node in yticks] == [item.get_text() for item in reference.ax_.get_yticklabels()]
    np.testing.assert_allclose(
        [(float(node.get("x")) - 226) / SCALE for node in xticks],
        reference.ax_.get_xticks(), rtol=0, atol=TOLERANCE,
    )
    np.testing.assert_allclose(
        [(188 - float(node.get("y"))) / SCALE for node in yticks],
        reference.ax_.get_yticks(), rtol=0, atol=TOLERANCE,
    )
    plt.close(reference.figure_)
    return int(finite.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    for path in ("metrics/_plot/det_curve.py", "utils/_plotting.py", "utils/_response.py"):
        pinned = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:sklearn/{path}"]
        )
        assert (Path(sklearn.__file__).parent / path).read_bytes() == pinned, path

    args.output.mkdir(parents=True, exist_ok=True)
    subprocess.run([args.binary.resolve(), args.output.resolve()], check=True)

    y = np.array([0, 0, 0, 1, 1, 0, 1, 1, 0], dtype=np.int64)
    scores = np.array([0.94, 0.85, 0.75, 0.97, 0.70, 0.80, 0.20, 0.10, 0.30], dtype=np.float32)
    labels = np.where(y == 0, "a&b", "é")
    weights = np.array([0.5, 2, 0, 8, 1, 4, 0.25, 3, 5])[::-1]
    X = np.arange(6, dtype=float)[:, None]
    target = np.array([2, 2, 5, 2, 5, 5])
    nb = GaussianNB().fit(X, target)
    text_target = np.where(target == 2, "low", "upper & high")
    text_model = GaussianNB().fit(X, text_target)
    svc = SVC(kernel="linear").fit(X, target)
    direct = DetCurveDisplay(
        fpr=np.array([-0.1, 0.01, 0.4, 0.9, 1.1]),
        fnr=np.array([1, 0.8, np.nan, 0.05, 0]), name="Initial", pos_label="yes",
    ).plot(name="Replacement")
    lower = 3e-16 * np.power(4.0, np.arange(20))
    tails = DetCurveDisplay(fpr=lower, fnr=1 - lower).plot(name="Tails")
    plots = {
        "tails": tails,
        "manual": direct,
        "pruned": DetCurveDisplay.from_predictions(y[:, None], scores),
        "full": DetCurveDisplay.from_predictions(y, scores, drop_intermediate=False),
        "weighted": DetCurveDisplay.from_predictions(
            labels[:, None], scores, sample_weight=weights, pos_label="a&b",
            drop_intermediate=False, name="Test <model>",
        ),
        "list": DetCurveDisplay.from_predictions(labels, scores, pos_label="é"),
        "probability": DetCurveDisplay.from_estimator(nb, X, target),
        "probability_text": DetCurveDisplay.from_estimator(
            text_model, X, text_target, pos_label="low", response_method="predict_proba",
        ),
        "decision_auto": DetCurveDisplay.from_estimator(svc, X, target),
        "decision_low": DetCurveDisplay.from_estimator(
            svc, X, target, pos_label=2, response_method="decision_function",
        ),
    }
    points = sum(compare_plot(args.output / f"{name}.svg", plot) for name, plot in plots.items())
    print(f"Matched {points} finite DET points and percentage ticks across {len(plots)} SVGs against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
