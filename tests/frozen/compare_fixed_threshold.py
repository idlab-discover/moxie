"""Compare the native FixedThresholdClassifier contract with pinned sklearn."""
import ast
import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal
from sklearn import config_context
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT.parent / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def load_reference(path, name):
    git = ["git", "-C", str(ORACLE)]
    assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == REVISION
    assert not subprocess.check_output([*git, "status", "--porcelain", "--", path], text=True)
    spec = importlib.util.spec_from_file_location(name, ORACLE / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected(FixedThresholdClassifier, GaussianNB, LinearSVC):
    for dtype in ("float32", "float64"):
        X = np.array([-4, -3, -2, -1, 1, 2, 3, 4], dtype=dtype)[:, None]
        y = np.array([-3] * 4 + [7] * 4, dtype=np.int64)
        test = np.array([-3, -1, 0, 1, 3], dtype=dtype)[:, None]
        truth = np.array([-3, -3, -3, 7, 7], dtype=np.int64)
        weights = np.array([1, 1, 5, 2, 1], dtype=dtype)
        model = FixedThresholdClassifier(FrozenEstimator(
            LogisticRegression(fit_intercept=False).fit(X, y)
        ))
        yield "default", dtype, model.predict(test)
        yield "weighted-score", dtype, model.score(test, truth, sample_weight=weights)
        strided = np.empty(10, dtype=dtype)[::-2]
        strided[:] = weights
        yield "strided-score", dtype, model.score(test, truth, sample_weight=strided)
        model.set_params(threshold=0.9)
        yield "probability", dtype, model.predict(test)
        model.set_params(pos_label=-3, response_method="predict_proba")
        yield "first-probability", dtype, model.predict(test)
        model.set_params(threshold=1.2, response_method="decision_function")
        yield "first-decision", dtype, model.predict(test)
        model.set_params(threshold="auto")
        yield "first-decision-auto", dtype, model.predict(test)
        fitted = model.fit(X, y[::-1])
        yield "frozen-refit", dtype, fitted.predict(test)
        yield "frozen-clone", dtype, clone(fitted).predict(test)

    X = np.array([-3, -2, -1, 1, 2, 3], dtype=np.float64)[:, None]
    y = np.array([-3, -3, -3, 7, 7, 7], dtype=np.int64)
    weights = np.array([2, 1, 3, 2, 1, 4], dtype=np.float64)
    estimator = LogisticRegression(fit_intercept=False)
    model = FixedThresholdClassifier(estimator, threshold=0.78)
    with config_context(enable_metadata_routing=True):
        estimator.set_fit_request(sample_weight=True)
        model.fit(X, y, sample_weight=weights)
        yield "weighted-fit", "float64", model.predict(X)
        model.fit(X, y[::-1], sample_weight=weights)
        yield "repeat-fit", "float64", model.predict(X)
    lda = FixedThresholdClassifier(
        FrozenEstimator(LinearDiscriminantAnalysis().fit(X, y)), threshold=0.9,
    )
    yield "lda-threshold", "float64", lda.predict(X)
    yield "lda-score", "float64", lda.score(X, y)

    test = np.array([-3, -1, 0, 1, 3], dtype=np.float64)[:, None]
    y = np.array(["zebra"] * 3 + ["ant"] * 3)
    truth = np.array(["zebra", "zebra", "ant", "ant", "ant"])
    weights = np.array([1, 1, 5, 2, 1], dtype=np.float64)
    model = FixedThresholdClassifier(LinearDiscriminantAnalysis()).fit(X, y)
    yield "string-classes", "float64", model.classes_
    yield "string-auto", "float64", model.predict(test)
    yield "string-score", "float64", model.score(test, truth, sample_weight=weights)
    model.set_params(pos_label="ant", threshold=0.8)
    yield "string-first-probability", "float64", model.predict(test)
    model.set_params(response_method="decision_function", threshold=1.0)
    yield "string-first-decision", "float64", model.predict(test)
    model.fit(X, y[::-1])
    yield "string-refit", "float64", model.predict(test)
    frozen = FixedThresholdClassifier(FrozenEstimator(model.estimator_), pos_label="ant", threshold=0.8)
    frozen.fit(X, y)
    yield "string-frozen", "float64", clone(frozen).predict(test)

    for dtype in ("float32", "float64"):
        X = np.array([-3, -2, -1, 1, 2, 3], dtype=dtype)[:, None]
        test = np.array([-3, -1, -0.025, 1, 3], dtype=dtype)[:, None]
        y = np.array(["zebra"] * 3 + ["ant"] * 3)
        truth = np.array(["zebra", "zebra", "zebra", "ant", "ant"])
        fit_weights = np.array([1, 1, 1, 2, 2, 2], dtype=np.float64)
        score_weights = np.array([1, 1, 5, 2, 1], dtype=np.float64)
        estimator = GaussianNB()
        model = FixedThresholdClassifier(estimator).fit(X, y)
        yield "gaussian-auto", dtype, model.predict(test)
        with config_context(enable_metadata_routing=True):
            estimator.set_fit_request(sample_weight=True)
            model.fit(X, y, sample_weight=fit_weights)
        yield "gaussian-classes", dtype, model.classes_
        yield "gaussian-weighted-fit", dtype, model.predict(test)
        yield "gaussian-weighted-score", dtype, model.score(test, truth, sample_weight=score_weights)
        with config_context(enable_metadata_routing=True):
            estimator.set_fit_request(sample_weight="training_weight")
            model.fit(X, y, training_weight=fit_weights)
        yield "gaussian-routed-fit", dtype, model.predict(test)
        model.set_params(pos_label="ant", threshold=0.8)
        yield "gaussian-first-probability", dtype, model.predict(test)
        model.fit(X, y[::-1])
        yield "gaussian-repeat-fit", dtype, model.predict(test)
        frozen = FixedThresholdClassifier(FrozenEstimator(model.estimator_), pos_label="ant", threshold=0.8)
        yield "gaussian-frozen", dtype, clone(frozen.fit(X, y)).predict(test)

    X = np.array([-3, -2, -1, 1, 2, 3], dtype=np.float64)[:, None]
    test = np.array([-3, -1, 0, 1, 3], dtype=np.float64)[:, None]
    y = np.array([-3, -3, -3, 7, 7, 7], dtype=np.float64)
    truth = np.array([-3, -3, -3, 7, 7], dtype=np.float64)
    weights = np.array([1, 1, 5, 2, 1], dtype=np.float64)
    model = FixedThresholdClassifier(LinearSVC(fit_intercept=False)).fit(X, y)
    yield "linear-svc-classes", "float64", model.classes_
    yield "linear-svc-auto", "float64", model.predict(test)
    yield "linear-svc-weighted-score", "float64", model.score(test, truth, sample_weight=weights)
    model.set_params(pos_label=-3.0, response_method="decision_function")
    yield "linear-svc-first-auto", "float64", model.predict(test)
    model.set_params(threshold=0.9)
    yield "linear-svc-first-cutoff", "float64", model.predict(test)
    model.set_params(response_method="auto").fit(X, y[::-1])
    yield "linear-svc-refit", "float64", model.predict(test)
    frozen = FixedThresholdClassifier(FrozenEstimator(model.estimator_), pos_label=-3.0, threshold=0.9)
    yield "linear-svc-frozen", "float64", clone(frozen.fit(X, y)).predict(test)


def main():
    binary = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "builds/tests/frozen/test_fixed_threshold"
    output = subprocess.check_output([binary], text=True)
    actual = {}
    for line in output.splitlines():
        case, dtype, value = line.split(maxsplit=2)
        if case.startswith(("string-", "gaussian-")) and not case.endswith("-score"):
            actual[case, dtype] = value.split()
        else:
            actual[case, dtype] = ast.literal_eval(value)

    threshold = load_reference(
        "sklearn/model_selection/_classification_threshold.py",
        "sklearn.model_selection._moxie_threshold",
    )
    naive_bayes = load_reference("sklearn/naive_bayes.py", "sklearn._moxie_naive_bayes")
    svm_base = load_reference("sklearn/svm/_base.py", "sklearn.svm._moxie_base")
    with patch.dict(sys.modules, {"sklearn.svm._base": svm_base}):
        svm = load_reference("sklearn/svm/_classes.py", "sklearn.svm._moxie_classes")
    oracle = {
        (case, dtype): value
        for case, dtype, value in expected(
            threshold.FixedThresholdClassifier, naive_bayes.GaussianNB, svm.LinearSVC,
        )
    }
    assert actual.keys() == oracle.keys(), (actual.keys(), oracle.keys())
    for key, value in oracle.items():
        assert_array_equal(actual[key], value, err_msg=str(key))
    print(f"PASS {len(oracle)} exact fixed-threshold sklearn comparisons")


if __name__ == "__main__":
    main()
