"""Compare discrete Naive Bayes pipeline classes with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn.base import clone
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main():
    sources = {
        Pipeline: "sklearn/pipeline.py",
        MinMaxScaler: "sklearn/preprocessing/_data.py",
        BernoulliNB: "sklearn/naive_bayes.py",
    }
    io.verify_reference(list(sources.values()))
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    X = np.array([[4, 1], [0, 4], [1, 0], [3, 1], [1, 4], [2, 0]], dtype=np.float64)
    y = ["zebra", "ant", "yak", "zebra", "ant", "yak"]
    replacement = ["cat", "bee", "cat", "cat", "bee", "cat"]
    binary = ROOT / "builds/tests/pipeline/test_naive_bayes_classes"
    output = io.run(ROOT, binary, capture=True).stdout
    probabilities = io.parse_results(output)
    labels = {}
    for line in output.splitlines():
        if not line.startswith("result|"):
            name, stage, *values = line.split()
            labels.setdefault(name, {})[stage] = values

    estimators = {
        "bernoulli": BernoulliNB(),
        "categorical": CategoricalNB(),
        "complement": ComplementNB(),
        "multinomial": MultinomialNB(),
    }
    assert labels.keys() == probabilities.keys() == estimators.keys()
    for name, estimator in estimators.items():
        pipe = make_pipeline(
            MinMaxScaler(), make_pipeline(MinMaxScaler(feature_range=(0, 4)), estimator)
        ).fit(X, y)
        error = io.close(
            probabilities[name]["probabilities"], pipe.predict_proba(X),
            0, 1e-12, f"{name} probability columns",
        )
        expected = {
            "estimator": pipe[-1][-1].classes_,
            "direct": pipe[-1].classes_,
            "nested": pipe.classes_,
            "clone": clone(pipe).fit(X, replacement).classes_,
            "original": pipe.classes_,
            "refit": pipe.fit(X, replacement).classes_,
        }
        assert labels[name].keys() == expected.keys()
        for stage, classes in expected.items():
            np.testing.assert_array_equal(labels[name][stage], classes, err_msg=f"{name} {stage}")
        print(f"PASS: {name} classes match exactly. Maximum probability error {error:.3g}.")


if __name__ == "__main__":
    main()
