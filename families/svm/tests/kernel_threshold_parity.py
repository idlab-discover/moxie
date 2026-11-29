"""Compare native fixed thresholds for SVC and NuSVC with pinned sklearn."""

import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.model_selection import FixedThresholdClassifier, _classification_threshold
from sklearn.svm import LinearSVC, NuSVC, SVC, _base, _classes

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main(executable):
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (_classification_threshold, _base, _classes):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"])
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    X = np.array([-4, -3, -2, -0.25, 0.25, 2, 3, 4]).reshape(-1, 1)
    query = np.array([-3, -1, 0, 1, 3]).reshape(-1, 1)
    y = np.repeat([-3, 7], 4)
    truth = np.array([-3, -3, -3, 7, 7])
    weights = np.array([1, 3, 2, 5, 1])
    names = {"svc", "nu-svc", "linear-svc"}
    output = subprocess.check_output([executable], text=True)
    actual = {}
    for line in output.splitlines():
        key, _, value = line.partition(" ")
        if any(key.startswith(name + "-") for name in names):
            actual[key] = ast.literal_eval(value)

    cases = [
        ("svc", FixedThresholdClassifier(
            SVC(kernel="linear", tol=1e-9), threshold=0.6,
            pos_label=-3, response_method="decision_function",
        ), y.astype(np.float64)),
        ("nu-svc", FixedThresholdClassifier(
            NuSVC(kernel="linear", nu=0.5, probability=True, random_state=23, tol=1e-9),
            threshold=0.8,
        ), y),
    ]
    for name, model, labels in cases:
        model.fit(X, labels)
        prediction = model.predict(query)
        assert np.any(prediction != model.estimator_.predict(query)), name
        np.testing.assert_array_equal(actual[f"{name}-classes"], model.classes_)
        assert actual[f"{name}-features"] == model.n_features_in_
        np.testing.assert_array_equal(actual[f"{name}-labels"], prediction)
        np.testing.assert_allclose(
            actual[f"{name}-score"], model.score(query, truth, sample_weight=weights),
            rtol=0, atol=1e-15,
        )

    wider = np.column_stack((X, np.zeros(X.shape[0])))
    svc_threshold = cases[0][1].fit(wider, y)
    assert actual["svc-refit-features"] == svc_threshold.n_features_in_
    linear_threshold = FixedThresholdClassifier(LinearSVC(dual=False, random_state=0))
    assert actual["linear-svc-features"] == linear_threshold.fit(wider, y).n_features_in_

    auto = FixedThresholdClassifier(SVC(kernel="linear", tol=1e-9), threshold=0.6, pos_label=-3)
    np.testing.assert_array_equal(actual["svc-auto-decision"], auto.fit(X, y).predict(query))
    fitted = SVC(kernel="linear").fit(X, y)
    np.testing.assert_array_equal(
        actual["svc-frozen-auto"], FixedThresholdClassifier(fitted).predict(query)
    )

    svc = SVC(kernel="linear")
    assert actual["svc-proba-default"] == hasattr(svc, "predict_proba")
    svc.set_params(probability=False)
    assert actual["svc-proba-explicit-false"] == hasattr(svc, "predict_proba")
    svc.fit(X, y).set_params(probability=True)
    assert actual["svc-proba-enabled-after-fit"] == hasattr(svc, "predict_proba")

    nu_svc = NuSVC(kernel="linear", random_state=23)
    assert actual["nu-svc-proba-default"] == hasattr(nu_svc, "predict_proba")
    nu_svc.set_params(probability=True)
    assert actual["nu-svc-proba-enabled-before-fit"] == hasattr(nu_svc, "predict_proba")
    nu_svc.fit(X, y)
    assert actual["nu-svc-proba-enabled-after-fit"] == hasattr(nu_svc, "predict_proba")
    nu_svc.set_params(probability=False)
    assert actual["nu-svc-proba-disabled-after-fit"] == hasattr(nu_svc, "predict_proba")
    print("PASS pinned sklearn fixed-threshold, feature-count and probability availability parity")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "builds/test_kernel_threshold")
