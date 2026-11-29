"""Compare native scatter points and reference lines with pinned sklearn."""

import argparse
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from matplotlib import pyplot as plt
import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import PredictionErrorDisplay

from parity import REVISION, ROOT, verify_oracle


SVG = "{http://www.w3.org/2000/svg}"


def project(values, low, high):
    if low == high:
        return np.full_like(values, 0.5, dtype=float)
    return (values - low) / (high - low)


def compare_plot(path, reference, atol):
    svg = ET.parse(path).getroot()
    assert svg.tag == SVG + "svg"
    texts = [text.text for text in svg.iter(SVG + "text")]
    assert reference.ax_.get_xlabel() in texts
    assert reference.ax_.get_ylabel() in texts

    points = np.asarray(reference.scatter_.get_offsets())
    line = reference.line_.get_xydata()
    lo = np.minimum(points.min(axis=0), line.min(axis=0))
    hi = np.maximum(points.max(axis=0), line.max(axis=0))

    def pixels(coordinates):
        return np.column_stack((
            66 + 320 * project(coordinates[:, 0], lo[0], hi[0]),
            344 - 320 * project(coordinates[:, 1], lo[1], hi[1]),
        ))

    scatter = svg.find(f".//{SVG}g[@id='prediction-error-scatter']")
    circles = [(float(point.get("cx")), float(point.get("cy")))
               for point in scatter.findall(SVG + "circle")]
    optimal = svg.find(f".//{SVG}line[@id='optimal-line']")
    ends = [[float(optimal.get(axis + i)) for axis in "xy"] for i in ("1", "2")]

    # Allow for solver roundoff and decimal SVG serialization at pixel scale.
    np.testing.assert_allclose(circles, pixels(points), rtol=0, atol=atol)
    np.testing.assert_allclose(ends, pixels(line), rtol=0, atol=atol)
    return len(circles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_oracle(regression=True)
    installed = Path(sklearn.__file__).resolve().parent
    for path in ("metrics/_plot/regression.py", "linear_model/_base.py"):
        pinned = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:sklearn/{path}"]
        )
        assert (installed / path).read_bytes() == pinned

    args.output.mkdir(parents=True, exist_ok=True)
    subprocess.run([args.binary.resolve(), args.output.resolve()], check=True)

    truth = np.array([2, 1, 5, 8, 4, 9], dtype=np.float32)
    prediction = np.array([1, 3, 4, 7, 4, 8], dtype=np.float64)
    X = np.arange(6, dtype=np.float64)[:, None]
    model = LinearRegression().fit(X, truth)
    X32 = X.astype(np.float32)
    model32 = LinearRegression().fit(X32, truth)
    factory = PredictionErrorDisplay.from_predictions
    rng = np.random.RandomState(11)
    constant = np.full(2, 3, dtype=np.int32)
    long = np.arange(1005, dtype=np.float64)
    plots = {
        "actual": factory(y_true=truth, y_pred=prediction, kind="actual_vs_predicted"),
        "residual": factory(y_true=truth, y_pred=prediction),
        "sampled": factory(y_true=truth, y_pred=prediction, subsample=4, random_state=7),
        "fraction": factory(
            y_true=truth, y_pred=prediction[::-1, None], subsample=0.5,
            kind="actual_vs_predicted", random_state=rng,
        ),
        "next": factory(
            y_true=truth, y_pred=prediction[::-1], subsample=0.5, random_state=rng,
        ),
        "estimator": PredictionErrorDisplay.from_estimator(model, X, truth, subsample=None),
        "estimator_sample": PredictionErrorDisplay.from_estimator(
            model, X, truth, subsample=4, random_state=7,
        ),
        "estimator_float32": PredictionErrorDisplay.from_estimator(model32, X32, truth),
        "constant": factory(y_true=constant, y_pred=constant),
        "default": factory(y_true=long, y_pred=long, random_state=7),
    }
    points = sum(
        compare_plot(args.output / f"{name}.svg", plot, 2e-4 if name == "estimator_float32" else 1e-9)
        for name, plot in plots.items()
    )
    for plot in plots.values():
        plt.close(plot.figure_)

    # The SVG projector also supports ranges wider than the largest Float64.
    extreme = ET.parse(args.output / "extreme.svg").getroot()
    circles = extreme.findall(f".//{SVG}circle")
    assert [(float(p.get("cx")), float(p.get("cy"))) for p in circles] == [(66, 344), (386, 24)]
    assert all(np.isfinite(float(t.text)) for t in extreme.findall(f".//{SVG}text") if t.get("y") == "363")
    print(f"Prediction error display parity passed ({points} points across {len(plots)} SVGs)")
    print("Native extreme-range SVG coordinates passed")


if __name__ == "__main__":
    main()
