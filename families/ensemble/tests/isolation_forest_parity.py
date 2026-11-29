"""Compare dense IsolationForest with the source-built pinned oracle."""

from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn.ensemble import IsolationForest

DRIVER = Path(__file__).resolve().parents[1] / "builds/isolation_forest_driver"
FLOATS = {"scores", "decision", "offset"}


def check(mode):
    n = 311 if mode == "auto" else 1 if mode == "single" else 48
    i, j = np.arange(n)[:, None], np.arange(4)[None, :]
    X = (((i + 1) * (j + 7) * (i + j + 3) + j * 17) % 131) / 8
    if mode == "missing":
        X[(i + j * 2) % 11 == 0] = np.nan
    rng = np.random.RandomState(37)
    borrowed = mode in ("borrowed", "warm-borrowed")
    subset = mode in ("weighted", "features", "missing")
    model = IsolationForest(
        n_estimators=7,
        random_state=rng if borrowed else 37,
        max_samples=0.65 if subset else 999 if mode == "clip" else "auto",
        max_features=0.5 if mode in ("features", "missing") else 1.0,
        contamination=0.17 if subset else "auto",
        bootstrap=mode == "weighted",
        warm_start=mode in ("warm", "warm-offset", "warm-borrowed"),
    )
    weights = i[:, 0] % 5 if mode == "weighted" else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.fit(X, sample_weight=weights)
        if mode in ("warm", "warm-borrowed"):
            model.set_params(n_estimators=12).fit(X)
        if mode == "warm-offset":
            model.set_params(contamination=0.33).fit(X)

    expected = {
        "seed": [[member.random_state] for member in model.estimators_],
        "depth": [[member.get_depth()] for member in model.estimators_],
        "features": model.estimators_features_,
        "rows": model.estimators_samples_,
        "max_samples": [[model.max_samples_]],
        "offset": [[model.offset_]],
        "scores": [model.score_samples(X)],
        "decision": [model.decision_function(X)],
        "predict": [model.predict(X)],
    }
    if borrowed:
        expected["next"] = [[rng.randint(0, 2147483647)]]

    actual = {}
    output = subprocess.check_output([DRIVER, mode], text=True)
    for line in output.splitlines():
        name, _, value = line.partition(" ")
        parse = float if name in FLOATS else int
        actual.setdefault(name, []).append([parse(item) for item in value.split()])

    assert actual.keys() == expected.keys(), (mode, actual.keys(), expected.keys())
    maximum = 0.0
    for key, values in expected.items():
        assert len(actual[key]) == len(values), (mode, key)
        for received, wanted in zip(actual[key], values, strict=True):
            if key in FLOATS:
                np.testing.assert_allclose(
                    received, wanted, rtol=1e-12, atol=1e-12, err_msg=f"{mode}/{key}",
                )
                maximum = max(maximum, float(np.max(np.abs(np.subtract(received, wanted)))))
            else:
                np.testing.assert_array_equal(received, wanted, err_msg=f"{mode}/{key}")
    return maximum


if __name__ == "__main__":
    modes = (
        "auto", "single", "weighted", "features", "missing", "clip", "warm",
        "warm-offset", "borrowed", "warm-borrowed",
    )
    maximum = max(check(mode) for mode in modes)
    print(f"PASS: IsolationForest {len(modes)} fixtures, maximum absolute error {maximum:.3g}")
