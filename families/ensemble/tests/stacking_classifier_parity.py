"""Compare native classification stacking against the pinned sklearn build."""

from pathlib import Path
import subprocess

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


builds = Path(__file__).resolve().parents[1] / "builds"
iris_X, iris_y = load_iris(return_X_y=True)
maximum = 0.0
numeric_count = integer_count = name_count = method_count = 0

for mode in range(5):
    X, y = iris_X, iris_y + 5
    cv = None
    stack_method = "auto"
    linear = LogisticRegression(tol=1e-9, max_iter=500)
    tree = DecisionTreeClassifier(max_depth=2, random_state=17)
    members = [("linear", linear), ("tree", tree)]
    if mode == 1:
        X, y = X[:100], y[:100]
        cv = StratifiedKFold(4, shuffle=True, random_state=17)
    elif mode == 2:
        X, y = X[:100], y[:100]
        members = [("tree", tree), ("svc", SVC(kernel="linear", tol=1e-8))]
    elif mode == 3:
        cv = "prefit"
        stack_method = "predict"
        linear.fit(X, y)
        tree.fit(X, y)
    elif mode == 4:
        X, y = X[:101], y[:101]
        cv = 3
        members = [("linear", linear), ("tree", "drop")]

    weights = 1 + (np.arange(y.size) % 9) / 8
    fixture = builds / "stacking_classifier_iris.txt"
    raw = np.concatenate((X.ravel().view(np.int64), y, weights.view(np.int64)))
    fixture.write_text(f"{X.shape[0]} {X.shape[1]} {mode} " + " ".join(map(str, raw)) + "\n")
    lines = iter(subprocess.check_output(
        [builds / "test_stacking_classifier", fixture], text=True,
    ).splitlines())

    model = StackingClassifier(
        members,
        final_estimator=LogisticRegression(tol=1e-9, max_iter=500),
        cv=cv,
        stack_method=stack_method,
        passthrough=mode == 1,
    )
    kwargs = {"sample_weight": weights} if mode == 1 else {}
    transformed = model.fit_transform(X, y, **kwargs)
    predicted = model.predict(X)
    for response, expected in (
        ("transform", transformed),
        ("predict", predicted),
        ("predict_proba", model.predict_proba(X)),
        ("decision_function", model.decision_function(X)),
        ("score", np.asarray(model.score(X, y, sample_weight=weights))),
    ):
        bits = np.fromiter((int(next(lines)) for _ in range(expected.size)), dtype=np.int64)
        if response == "predict":
            np.testing.assert_array_equal(
                bits.reshape(expected.shape), expected, err_msg=f"mode={mode}",
            )
            integer_count += expected.size
        else:
            actual = bits.view(np.float64).reshape(expected.shape)
            np.testing.assert_allclose(
                actual, expected, rtol=2e-5, atol=2e-5, err_msg=f"{response}, mode={mode}",
            )
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
            numeric_count += expected.size

    names = model.get_feature_names_out().tolist()
    methods = model.stack_method_
    assert [next(lines) for _ in names] == names
    assert [next(lines) for _ in methods] == methods
    assert next(lines, None) is None
    name_count += len(names)
    method_count += len(methods)

print(
    f"PASS: Iris stacking in 5 configurations, {integer_count} predictions, "
    f"{numeric_count} floating-point values, {name_count} names and {method_count} methods; "
    f"max absolute error {maximum:.3g}"
)
