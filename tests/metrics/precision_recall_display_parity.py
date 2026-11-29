"""Compare the native SVG precision-recall coordinates with the pinned sklearn display."""

import argparse
from pathlib import Path
import re
import subprocess
import warnings
import xml.etree.ElementTree as ET

from matplotlib import pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from parity import REVISION, ROOT, verify_oracle

SVG = "{http://www.w3.org/2000/svg}"
plt.switch_backend("Agg")


def compare_plot(path, reference, *, despine=False, atol=1e-12):
    svg = ET.parse(path).getroot()
    assert svg.tag == SVG + "svg"
    labels = {text.text for text in svg.iter(SVG + "text")}
    assert reference.ax_.get_xlabel() in labels, path
    assert reference.ax_.get_ylabel() in labels, path
    paths = {node.get("id"): node.get("d") for node in svg.iter(SVG + "path")}
    path_data = paths["precision-recall-curve"].split()
    assert path_data[0].startswith("M"), path
    points = [(float(path_data[0][1:]), float(path_data[1]))]
    for step in path_data[2:]:
        x, y = re.fullmatch(r"H([^V]+)V(.+)", step).groups()
        points.append((float(x), float(y)))
    coordinates = np.asarray(points)
    normalized = (coordinates - [66, 344]) / [320, -320]
    expected = np.column_stack(reference.line_.get_data())
    assert reference.line_.get_drawstyle() == "steps-post"
    np.testing.assert_allclose(normalized, expected, rtol=0, atol=atol, err_msg=str(path))
    assert ("chance-level" in paths) == (reference.chance_level_ is not None), path
    if reference.chance_level_ is not None:
        chance_y = re.fullmatch(r"M66 (.+)H386", paths["chance-level"]).group(1)
        np.testing.assert_allclose(
            (344 - float(chance_y)) / 320, reference.prevalence_pos_label, rtol=0, atol=1e-12,
        )
        chance_label = next(label for label in labels if label.startswith("Chance level (AP = "))
        np.testing.assert_allclose(
            float(chance_label.removeprefix("Chance level (AP = ").removesuffix(")")),
            reference.prevalence_pos_label, rtol=0, atol=1e-12,
        )
    assert ("M66 24H386V344" not in paths.values()) == despine, path
    legend = svg.find(f".//{SVG}text[@id='precision-recall-legend']")
    expected_name = reference.line_.get_label().split(" (AP =")[0]
    if reference.average_precision is None:
        assert legend.text == expected_name
    else:
        name, area = legend.text.split("  ·  AP = ")
        assert name == expected_name
        np.testing.assert_allclose(float(area), reference.average_precision, rtol=0, atol=atol)
    plt.close(reference.figure_)
    return len(expected)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    for path in (
        "metrics/_plot/precision_recall_curve.py", "utils/_plotting.py", "utils/_response.py",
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
    direct = PrecisionRecallDisplay(
        recall=np.array([1, 0.5, 0]), precision=np.array([0.25, 0.75, 1]),
        name="Initial", prevalence_pos_label=0.25,
    )
    direct.plot(name="Replacement", plot_chance_level=True)
    plots = {
        "manual": direct,
        "pruned": PrecisionRecallDisplay.from_predictions(
            [0, 0, 0, 0, 1, 0], np.arange(6, dtype=float), drop_intermediate=True,
        ),
        "numeric": PrecisionRecallDisplay.from_predictions(truth, scores),
        "weighted": PrecisionRecallDisplay.from_predictions(
            np.asarray(labels)[:, None], scores, sample_weight=weights, pos_label="a&b",
            drop_intermediate=False, name="Test <model>", plot_chance_level=True, despine=True,
        ),
        "list": PrecisionRecallDisplay.from_predictions(labels, scores, pos_label="é"),
        "probability": PrecisionRecallDisplay.from_estimator(nb, X, y),
        "probability_low": PrecisionRecallDisplay.from_estimator(
            nb, X, y, pos_label=2, response_method="predict_proba",
        ),
        "probability_text": PrecisionRecallDisplay.from_estimator(
            text_model, X, text_target, pos_label="low",
        ),
        "decision_auto": PrecisionRecallDisplay.from_estimator(svc, X, y),
        "decision_low": PrecisionRecallDisplay.from_estimator(
            svc, X, y, pos_label=2, response_method="decision_function",
        ),
    }
    with warnings.catch_warnings(record=True) as seen:
        plots["single_class"] = PrecisionRecallDisplay.from_predictions(
            [0, 0], np.array([0.1, 0.4]), plot_chance_level=True,
        )
    assert [w.category.__name__ for w in seen] == ["UserWarning", "UserWarning"]
    assert native.stderr.count("UserWarning: No positive class found") == len(seen), native.stderr
    points = sum(
        compare_plot(
            args.output / f"{name}.svg", plot, despine=name == "weighted",
            atol=5e-8 if name in {"numeric", "list"} else 1e-12,
        )
        for name, plot in plots.items()
    )
    print(f"Matched {points} precision-recall points across {len(plots)} SVGs against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
