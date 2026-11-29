"""Compare dense native voting with the pinned sklearn on diabetes data."""
from pathlib import Path
import subprocess

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor


builds = Path(__file__).resolve().parents[1] / "builds"
X, y = load_diabetes(return_X_y=True)
sample_weight = 1 + (np.arange(y.size) % 9) / 8
fixture = builds / "voting_regressor_diabetes.txt"
bits = np.concatenate((X.ravel(), y, sample_weight)).view(np.int64)
fixture.write_text(f"{X.shape[0]} {X.shape[1]} " + " ".join(map(str, bits)) + "\n")
lines = iter(subprocess.check_output(
    [builds / "test_voting_regressor", fixture], text=True,
).splitlines())
maximum = 0.0
comparisons = 0

for weights, weighted, drop in [
    (None, False, False),
    ([2, 5], True, False),
    ([-2, 5], True, False),
    ([91, 2], True, True),
]:
    model = VotingRegressor([
        ("linear", "drop" if drop else LinearRegression()),
        ("tree", DecisionTreeRegressor(max_depth=2, random_state=17)),
    ], weights=weights)
    kwargs = {"sample_weight": sample_weight} if weighted else {}
    model.fit(X, y, **kwargs)
    for expected in (
        model.transform(X),
        model.predict(X),
        np.asarray(model.score(X, y, sample_weight=sample_weight)),
    ):
        raw = np.fromiter((int(next(lines)) for _ in range(expected.size)), dtype=np.int64)
        actual = raw.view(np.float64).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        comparisons += expected.size
    names = model.get_feature_names_out().tolist()
    assert [next(lines) for _ in names] == names

assert next(lines, None) is None
print(f"PASS: diabetes voting in 4 configurations, {comparisons} values and 7 names; max absolute error {maximum:.3g}")
