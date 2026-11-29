"""Compare string class labels in LDA and QDA pipelines with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main():
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        LinearDiscriminantAnalysis: "sklearn/discriminant_analysis.py",
    }
    io.verify_reference(list(sources.values()))
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    X = np.array([
        [-3, 0], [-2, 1], [-4, 1], [-3, 3],
        [0, 0], [2, 1], [1, 2], [0, 3],
        [4, 0], [5, 1], [3, 1], [4, 3],
    ], dtype=np.float64)
    y = np.repeat(["zebra", "ant", "yak"], 4)
    replacement = np.repeat(["dog", "bee", "dog"], 4)
    binary = ROOT / "builds/tests/pipeline/test_discriminant_classes"
    output = io.run(ROOT, binary, capture=True).stdout
    probabilities = io.parse_results(output)
    labels = {}
    for line in output.splitlines():
        if not line.startswith("result|"):
            name, stage, *values = line.split()
            labels.setdefault(name, {})[stage] = values

    estimators = {"lda": LinearDiscriminantAnalysis(), "qda": QuadraticDiscriminantAnalysis()}
    assert labels.keys() == probabilities.keys() == estimators.keys()
    for name, estimator in estimators.items():
        pipe = make_pipeline(StandardScaler(), make_pipeline(StandardScaler(), estimator)).fit(X, y)
        error = io.close(
            probabilities[name]["probabilities"], pipe.predict_proba(X),
            0, 1e-12, f"{name} probability columns",
        )
        expected = {
            "estimator": pipe[-1][-1].classes_,
            "direct": pipe[-1].classes_,
            "nested": pipe.classes_,
            "predictions": pipe.predict(X),
            "clone": clone(pipe).fit(X, replacement).classes_,
            "original": pipe.classes_,
            "refit": pipe.fit(X, replacement).classes_,
        }
        assert labels[name].keys() == expected.keys()
        for stage, classes in expected.items():
            np.testing.assert_array_equal(labels[name][stage], classes, err_msg=f"{name} {stage}")
        print(f"PASS: {name} classes and predictions match exactly. Maximum probability error {error:.3g}.")


if __name__ == "__main__":
    main()
