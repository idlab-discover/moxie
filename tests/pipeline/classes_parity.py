"""Compare class forwarding to nested pipelines from pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn.base import clone
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, NuSVC, SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main():
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        LogisticRegression: "sklearn/linear_model/_logistic.py",
        SVC: "sklearn/svm/_classes.py",
        NuSVC: "sklearn/svm/_classes.py",
        LinearSVC: "sklearn/svm/_classes.py",
        FrozenEstimator: "sklearn/frozen/_frozen.py",
    }
    io.verify_reference([*sources.values(), "sklearn/svm/_base.py"])
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    X = np.arange(6, dtype=np.float64).reshape(-1, 1)
    y = np.array([7, 7, 7, -2, -2, -2], dtype=np.int64)
    pipe = make_pipeline(
        StandardScaler(), make_pipeline(StandardScaler(), LogisticRegression())
    ).fit(X, y)
    binary = ROOT / "builds/tests/pipeline/test_pipeline_classes"
    output = io.run(ROOT, binary, capture=True).stdout
    actual = io.parse_results(output)["logistic"]
    np.testing.assert_array_equal(actual["classes"], pipe[-1].classes_)
    np.testing.assert_array_equal(actual["nested_classes"], pipe.classes_)
    error = io.close(
        actual["probabilities"], pipe.predict_proba(X), 0, 1e-12, "probability columns"
    )
    fresh = clone(pipe).fit(X, y + 10)
    np.testing.assert_array_equal(actual["clone_classes"], fresh.classes_)
    np.testing.assert_array_equal(actual["original_classes"], pipe.classes_)
    pipe.fit(X, y + 20)
    np.testing.assert_array_equal(actual["refit_classes"], pipe.classes_)
    print("PASS: direct, nested, cloned and refitted pipeline classes match exactly. "
          f"Maximum probability error {error:.3g}.")

    svc = make_pipeline(
        StandardScaler(), make_pipeline(StandardScaler(), SVC(kernel="linear"))
    ).fit(X, ["zebra"] * 3 + ["ant"] * 3)
    frozen = FrozenEstimator(svc)
    expected = {
        "svc_direct": svc[-1].classes_,
        "svc_nested": svc.classes_,
        "svc_predict": svc.predict(X),
        "svc_frozen": frozen.classes_,
        "svc_refit": clone(svc).fit(X, ["bee"] * 3 + ["yak"] * 3).classes_,
    }
    for name, classifier in (
        ("linear_svc", LinearSVC(random_state=0)),
        ("nu_svc", NuSVC(kernel="linear", random_state=0)),
    ):
        pipe = make_pipeline(
            StandardScaler(), make_pipeline(StandardScaler(), classifier)
        ).fit(X, ["zebra"] * 3 + ["ant"] * 3)
        expected[f"{name}_direct"] = pipe[-1].classes_.copy()
        expected[f"{name}_nested"] = pipe.classes_.copy()
        expected[f"{name}_predict"] = pipe.predict(X)
        new_labels = ["bee"] * 3 + ["yak"] * 3
        expected[f"{name}_clone"] = clone(pipe).fit(X, new_labels).classes_
        expected[f"{name}_refit"] = pipe.fit(X, new_labels).classes_
    labels = {}
    for line in output.splitlines():
        if line.startswith(("svc_", "linear_svc_", "nu_svc_")):
            key, *values = line.split()
            labels[key] = values
    assert labels.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_array_equal(labels[key], values, err_msg=key)
    print("PASS: string class order and predictions match exactly for SVC, NuSVC, "
          "and LinearSVC pipelines, including frozen SVC labels.")


if __name__ == "__main__":
    main()
