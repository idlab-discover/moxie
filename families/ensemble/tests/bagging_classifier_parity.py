"""Compare dense BaggingClassifier with the source-built pinned oracle."""

from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.tree import DecisionTreeClassifier

DRIVER = Path(__file__).resolve().parents[1] / "builds/bagging_classifier_driver"
EXACT = {"classes", "features", "rows", "seed", "next", "predict"}


def reference(mode):
    i, j = np.arange(48)[:, None], np.arange(4)[None, :]
    X = (((i + 1) * (j + 7) * (i + j + 3) + j * 17) % 131) / 8
    i = i[:, 0]
    y = 10 * ((i * i * 17 + 3 * i + 1) % 53 % 3) - 7
    weights = i % 5
    if mode == "ridge":
        y = np.where(X[:, 0] > 7, 10, -4)
        model = BaggingClassifier(
            RidgeClassifier(solver="svd"), 5, random_state=37, max_samples=0.75,
        ).fit(X, y)
        with np.errstate(divide="ignore"):
            return {
                "decision": [model.decision_function(X)],
                "predict": [model.predict(X)],
                "proba": [model.predict_proba(X).ravel()],
                "log_proba": [model.predict_log_proba(X).ravel()],
            }
    if mode == "single":
        y[:] = -7
    rng = np.random.RandomState(37)
    model = BaggingClassifier(
        DecisionTreeClassifier(max_depth=3, min_samples_leaf=2),
        n_estimators=1 if mode == "missing_oob" else 7,
        random_state=rng if mode == "borrowed" else 37,
        max_samples=0.65,
        max_features=0.75,
        bootstrap=mode != "pasting",
        bootstrap_features=mode == "weighted",
        warm_start=mode == "warm",
        oob_score=mode in ("oob", "weighted", "missing_oob"),
    )
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.filterwarnings("ignore", message="Some inputs do not have OOB scores.")
        model.fit(X, y, sample_weight=weights if mode == "weighted" else None)
        if mode == "warm":
            model.set_params(n_estimators=12).fit(X, y)
    with np.errstate(divide="ignore"):
        log_proba = model.predict_log_proba(X).ravel()
    expected = {
        "classes": [model.classes_],
        "seed": [[member.random_state] for member in model.estimators_],
        "features": model.estimators_features_,
        "rows": model.estimators_samples_,
        "predict": [model.predict(X)],
        "proba": [model.predict_proba(X).ravel()],
        "log_proba": [log_proba],
        "score": [[model.score(X, y, sample_weight=weights)]],
    }
    if model.oob_score:
        expected["oob"] = [model.oob_decision_function_.ravel()]
        expected["oob_score"] = [[model.oob_score_]]
    if mode == "borrowed":
        expected["next"] = [[rng.randint(0, 2147483647)]]
    return expected


def check(mode):
    expected = reference(mode)
    actual = {}
    output = subprocess.run([DRIVER, mode], check=True, capture_output=True, text=True)
    if mode == "missing_oob":
        assert "Some inputs do not have OOB scores." in output.stderr
    for line in output.stdout.splitlines():
        name, _, value = line.partition(" ")
        parse = int if name in EXACT else float
        actual.setdefault(name, []).append([parse(item) for item in value.split()])
    assert actual.keys() == expected.keys(), (mode, actual.keys(), expected.keys())
    maximum = 0.0
    for key, values in expected.items():
        for received, wanted in zip(actual[key], values, strict=True):
            if key in EXACT:
                np.testing.assert_array_equal(received, wanted, err_msg=f"{mode}/{key}")
            else:
                np.testing.assert_allclose(
                    received, wanted, rtol=1e-12, atol=1e-12, err_msg=f"{mode}/{key}",
                )
                finite = np.isfinite(wanted)
                if np.any(finite):
                    difference = np.asarray(received)[finite] - np.asarray(wanted)[finite]
                    maximum = max(maximum, float(np.max(np.abs(difference))))
    return maximum


if __name__ == "__main__":
    modes = ("default", "pasting", "weighted", "oob", "missing_oob", "warm", "single", "borrowed", "ridge")
    errors = [check(mode) for mode in modes]
    print(f"PASS: {len(modes)} BaggingClassifier fixtures, maximum absolute error {max(errors):.3g}")
