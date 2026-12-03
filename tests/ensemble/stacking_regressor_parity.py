"""Compare dense native stacking with the pinned sklearn on diabetes data."""
from pathlib import Path
import subprocess

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor


builds = Path(__file__).resolve().parents[1] / "builds"
X, y = load_diabetes(return_X_y=True)
sample_weight = 1 + (np.arange(y.size) % 9) / 8
fixture = builds / "stacking_regressor_diabetes.txt"
bits = np.concatenate((X.ravel(), y, sample_weight)).view(np.int64)
fixture.write_text(f"{X.shape[0]} {X.shape[1]} " + " ".join(map(str, bits)) + "\n")
lines = iter(subprocess.check_output(
    [builds / "test_stacking_regressor", fixture], text=True,
).splitlines())
maximum = 0.0
comparisons = 0
name_count = 0
method_count = 0

for cv, passthrough, weighted, drop in [
    (None, False, False, False),
    (KFold(4, shuffle=True, random_state=17), True, True, False),
    (3, False, False, True),
    ("prefit", False, False, False),
]:
    linear = LinearRegression()
    tree = DecisionTreeRegressor(max_depth=2, random_state=17)
    if cv == "prefit":
        linear.fit(X, y, sample_weight=sample_weight)
        tree.fit(X, y, sample_weight=sample_weight)
    model = StackingRegressor(
        [("linear", "drop" if drop else linear), ("tree", tree)],
        cv=cv, passthrough=passthrough,
    )
    kwargs = {"sample_weight": sample_weight} if weighted else {}
    transformed = model.fit_transform(X, y, **kwargs)
    for expected in (
        transformed,
        model.predict(X),
        model.final_estimator_.coef_,
        np.asarray(model.score(X, y, sample_weight=sample_weight)),
    ):
        raw = np.fromiter((int(next(lines)) for _ in range(expected.size)), dtype=np.int64)
        actual = raw.view(np.float64).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-8)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        comparisons += expected.size
    names = model.get_feature_names_out().tolist()
    assert [next(lines) for _ in names] == names
    assert [next(lines) for _ in model.stack_method_] == model.stack_method_
    name_count += len(names)
    method_count += len(model.stack_method_)

assert next(lines, None) is None
print(
    f"PASS: diabetes stacking in 4 configurations, {comparisons} values, "
    f"{name_count} names and {method_count} methods; max absolute error {maximum:.3g}"
)
