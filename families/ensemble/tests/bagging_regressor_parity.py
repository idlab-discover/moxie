"""Compare dense BaggingRegressor with the source-built pinned oracle."""

from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor

DRIVER = Path(__file__).resolve().parents[1] / "builds/bagging_regressor_driver"


def check(mode):
    i, j = np.arange(48)[:, None], np.arange(4)[None, :]
    X = (((i + 1) * (j + 7) * (i + j + 3) + j * 17) % 131) / 8
    i = i[:, 0]
    y = (i * i * 17 + 3 * i + 1) % 53 / 4
    if mode == "multi":
        y = np.column_stack((y, (i * 29 + 13) % 71 / 16))
    rng = np.random.RandomState(37)
    model = BaggingRegressor(
        DecisionTreeRegressor(max_depth=3, min_samples_leaf=2),
        n_estimators=7,
        random_state=rng if mode == "borrowed" else 37,
        max_samples=0.65,
        max_features=0.75,
        bootstrap=mode != "pasting",
        bootstrap_features=mode == "weighted",
        warm_start=mode == "warm",
        oob_score=mode in ("oob", "weighted"),
    )
    weights = i % 5 if mode == "weighted" else None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Some inputs do not have OOB scores.")
        model.fit(X, y, sample_weight=weights)
        if mode == "warm":
            model.set_params(n_estimators=12).fit(X, y)
    expected = {
        "seed": [member.random_state for member in model.estimators_],
        "features": model.estimators_features_,
        "rows": model.estimators_samples_,
        "predict": [model.predict(X).ravel()],
        "score": [model.score(X, y)],
    }
    if model.oob_score:
        expected["oob"] = [model.oob_prediction_]
        expected["oob_score"] = [model.oob_score_]
    if mode == "borrowed":
        expected["next"] = [rng.randint(0, 2147483647)]

    actual = {}
    output = subprocess.check_output([DRIVER, mode], text=True)
    for line in output.splitlines():
        name, _, value = line.partition(" ")
        parse = int if name in ("features", "rows", "seed", "next") else float
        values = [parse(item) for item in value.split()]
        result = values[0] if name in ("score", "oob_score", "seed", "next") else values
        actual.setdefault(name, []).append(result)
    assert actual.keys() == expected.keys(), (mode, actual.keys(), expected.keys())
    maximum = 0.0
    for key, values in expected.items():
        assert len(actual[key]) == len(values), (mode, key)
        for received, wanted in zip(actual[key], values, strict=True):
            if key in ("features", "rows", "seed", "next"):
                np.testing.assert_array_equal(received, wanted, err_msg=f"{mode}/{key}")
            else:
                np.testing.assert_allclose(received, wanted, rtol=1e-12, atol=1e-12,
                                           err_msg=f"{mode}/{key}")
                maximum = max(maximum, float(np.max(np.abs(received - wanted))))
    return maximum


if __name__ == "__main__":
    modes = ("default", "pasting", "weighted", "oob", "warm", "multi", "borrowed")
    errors = [check(mode) for mode in modes]
    print(f"PASS: {len(modes)} BaggingRegressor fixtures, maximum absolute error {max(errors):.3g}")
