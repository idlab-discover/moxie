"""Compare the native SVG ROC coordinates with the pinned sklearn display."""

import argparse
from pathlib import Path
import re
import subprocess
import warnings
import xml.etree.ElementTree as ET

from matplotlib import pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import RocCurveDisplay
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from parity import REVISION, ROOT, verify_oracle

SVG = "{http://www.w3.org/2000/svg}"
plt.switch_backend("Agg")


def compare_plot(path, reference, *, despine=False):
    svg = ET.parse(path).getroot()
    assert svg.tag == SVG + "svg"
    labels = {text.text for text in svg.iter(SVG + "text")}
    assert reference.ax_.get_xlabel() in labels, path
    assert reference.ax_.get_ylabel() in labels, path
    paths = {node.get("id"): node.get("d") for node in svg.iter(SVG + "path")}
    points = re.findall(r"[ML]([^ ]+) ([^ ]+)", paths["roc-curve"])
    coordinates = np.asarray(points, dtype=float).reshape(-1, 2)
    normalized = (coordinates - [66, 344]) / [320, -320]
    expected = np.column_stack(reference.line_.get_data())
    expected = expected[np.isfinite(expected).all(axis=1)]
    np.testing.assert_allclose(normalized, expected, rtol=0, atol=1e-12, err_msg=str(path))
    assert ("chance-level" in paths) == (reference.chance_level_ is not None), path
    if reference.chance_level_ is not None:
        assert paths["chance-level"] == "M66 344L386 24"
        assert reference.chance_level_.get_label() in labels
    assert ("M66 24H386V344" not in paths.values()) == despine, path
    legend = svg.find(f".//{SVG}text[@id='roc-legend']")
    expected_name = reference.line_.get_label().split(" (AUC =")[0]
    if reference.roc_auc is None:
        assert legend.text == expected_name
    else:
        name, area = legend.text.split("  ·  AUC = ")
        assert name == expected_name
        np.testing.assert_allclose(float(area), reference.roc_auc, rtol=0, atol=1e-12)
    plt.close(reference.figure_)
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    for path in (
        "metrics/_plot/roc_curve.py", "utils/_plotting.py", "utils/_response.py",
        "svm/_base.py", "svm/_classes.py",
    ):
        pinned = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:sklearn/{path}"]
        )
        assert (Path(sklearn.__file__).parent / path).read_bytes() == pinned, path

    args.output.mkdir(parents=True, exist_ok=True)
    native = subprocess.run(
        [args.binary.resolve(), args.output.resolve()], check=True, text=True, capture_output=True,
    )

    truth = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)[:, None]
    scores = np.array([0.1, 0.4, 0.35, 0.8, 0.8, 0.5], dtype=np.float32)
    labels = ["a&b", "a&b", "é", "é", "a&b", "é"]
    weights = np.array([0.5, 2, 0, 8, 1, 4])[::-1]
    X = np.arange(6, dtype=float)[:, None]
    y = [2, 2, 5, 2, 5, 5]
    nb = GaussianNB().fit(X, y)
    text_target = ["low" if label == 2 else "upper & high" for label in y]
    text_model = GaussianNB().fit(X, text_target)
    svc = SVC(kernel="linear").fit(X, y)
    direct = RocCurveDisplay(
        fpr=np.array([0, 0.5, 1]), tpr=np.array([0, 0.75, 1]), name="Initial",
    )
    direct.plot(name="Replacement", plot_chance_level=True)
    plots = {
        "manual": direct,
        "numeric": RocCurveDisplay.from_predictions(truth, scores),
        "weighted": RocCurveDisplay.from_predictions(
            np.asarray(labels)[:, None], scores, sample_weight=weights, pos_label="a&b",
            drop_intermediate=False, name="Test <model>", plot_chance_level=True, despine=True,
        ),
        "list": RocCurveDisplay.from_predictions(labels, scores, pos_label="é"),
        "probability": RocCurveDisplay.from_estimator(nb, X, y),
        "probability_low": RocCurveDisplay.from_estimator(
            nb, X, y, pos_label=2, response_method="predict_proba",
        ),
        "probability_text": RocCurveDisplay.from_estimator(
            text_model, X, text_target, pos_label="low",
        ),
        "decision_auto": RocCurveDisplay.from_estimator(svc, X, y),
        "decision_low": RocCurveDisplay.from_estimator(
            svc, X, y, pos_label=2, response_method="decision_function",
        ),
    }
    with warnings.catch_warnings(record=True) as seen:
        plots["single_class"] = RocCurveDisplay.from_predictions([1, 1], scores[:2])
    assert [w.category.__name__ for w in seen] == ["UndefinedMetricWarning"]
    assert "UndefinedMetricWarning" in native.stderr, native.stderr
    points = sum(
        compare_plot(args.output / f"{name}.svg", plot, despine=name == "weighted")
        for name, plot in plots.items()
    )
    print(f"Matched {points} finite ROC points across {len(plots)} SVGs against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
