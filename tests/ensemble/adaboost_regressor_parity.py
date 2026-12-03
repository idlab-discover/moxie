"""Compare fitted and staged dense AdaBoost.R2 responses to pinned scikit-learn."""

from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor


BUILDS = Path(__file__).resolve().parents[1] / "builds"


def compare(name, X, y, *, loss="linear", limit=20, seed=17, depth=0, rate=1.0,
            fit_weight=None, normal_draws=0, expected_stages=None):
    score_weight = 1 + (np.arange(len(y)) % 9) / 8
    weight = score_weight if fit_weight is None else fit_weight
    fields = [
        *X.shape, limit, seed, depth, np.float64(rate).view(np.int64),
        int(fit_weight is not None), normal_draws, loss,
    ]
    for values in (X, y, weight):
        fields.extend(np.asarray(values, dtype=np.float64).ravel().view(np.int64))
    fixture = BUILDS / "adaboost_regressor.txt"
    fixture.write_text(" ".join(map(str, fields)) + "\n")
    lines = iter(subprocess.check_output(
        [BUILDS / "adaboost_regressor_driver", fixture], text=True,
    ).splitlines())

    template = DecisionTreeRegressor(max_depth=depth, random_state=3) if depth else None
    random_state = seed
    if normal_draws:
        random_state = np.random.RandomState(seed)
        random_state.standard_normal(normal_draws)
    model = AdaBoostRegressor(
        template, n_estimators=limit, learning_rate=rate, loss=loss,
        random_state=random_state,
    ).fit(X, y, sample_weight=fit_weight)
    if expected_stages is not None:
        assert len(model.estimators_) == expected_stages, name
    if normal_draws:
        assert int(next(lines)) == random_state.randint(2147483647), name
    assert list(map(int, next(lines).split())) == [
        len(model.estimators_), model.n_features_in_, 0,
    ], name
    assert [int(next(lines)) for _ in model.estimators_] == [
        member.random_state for member in model.estimators_
    ], name
    with warnings.catch_warnings():
        # The first-rejected estimator has zero weight, hence NaN importance.
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value")
        feature_importances = model.feature_importances_
    expected_outputs = [
        ("estimator weights", model.estimator_weights_),
        ("estimator errors", model.estimator_errors_),
        ("feature importances", feature_importances),
        ("prediction", model.predict(X)),
        ("score", np.asarray(model.score(X, y, sample_weight=weight))),
        ("staged prediction", np.asarray(list(model.staged_predict(X)))),
        ("staged score", np.asarray(list(model.staged_score(X, y, sample_weight=weight)))),
    ]
    count = 0
    maximum = 0.0
    for response, expected in expected_outputs:
        bits = np.fromiter((int(next(lines)) for _ in range(expected.size)), dtype=np.int64)
        actual = bits.view(np.float64).reshape(expected.shape)
        np.testing.assert_allclose(
            actual, expected, rtol=1e-12, atol=1e-12, err_msg=f"{name}, {response}",
        )
        count += expected.size
        finite = np.isfinite(expected)
        if finite.any():
            maximum = max(maximum, float(np.max(np.abs(actual[finite] - expected[finite]))))
    assert next(lines, None) is None
    print(f"PASS: {name}, {len(model.estimators_)} fitted stages, "
          f"{count} floating-point values, max absolute error {maximum:.3g}")


def main():
    X, y = load_diabetes(return_X_y=True)
    compare("Diabetes linear", X, y, loss="linear")
    weights = 1 + (np.arange(len(y)) % 9) / 8
    weights[::11] = 0
    compare("Diabetes weighted square", X, y, loss="square", rate=0.3, fit_weight=weights)
    compare("Diabetes exponential", X, y, loss="exponential", limit=17)
    compare("Perfect constant target", X[:10], np.full(10, 3.0), limit=5)
    compare("First learner rejected", np.zeros((4, 1)), np.array([0., 0., 1., 1.]),
            seed=0, expected_stages=1)
    compare("Later learner rejected", X, y, limit=100, seed=0, depth=1, expected_stages=26)
    x = np.linspace(0, 6, 100)
    rng = np.random.RandomState(1)
    y = np.sin(x) + np.sin(6 * x) + rng.normal(0, 0.1, x.size)
    compare("Regression gallery", x[:, None], y, limit=300, seed=1, depth=4, normal_draws=x.size)


if __name__ == "__main__":
    main()
