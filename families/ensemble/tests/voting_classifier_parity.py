"""Compare dense native voting with the pinned scikit-learn on Iris."""
from pathlib import Path
import subprocess

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier


builds = Path(__file__).resolve().parents[1] / "builds"
X, categories = load_iris(return_X_y=True)
y = np.array([-10, 7, 100], dtype=np.int64)[categories]
sample_weight = 1 + (np.arange(y.size) % 9) / 8
fixture = builds / "voting_classifier_iris.txt"
values = np.concatenate((X.ravel().view(np.int64), y, sample_weight.view(np.int64)))
fixture.write_text(f"{X.shape[0]} {X.shape[1]} " + " ".join(map(str, values)) + "\n")
lines = iter(subprocess.check_output(
    [builds / "test_voting_classifier", fixture], text=True,
).splitlines())


def read(expected, *, floating=False):
    actual = np.fromiter((int(next(lines)) for _ in range(expected.size)), dtype=np.int64)
    if floating:
        actual = actual.view(np.float64)
    return actual.reshape(expected.shape)


maximum = 0.0
integers = floats = names_checked = 0
for voting, weights, weighted, drop, flatten in [
    ("hard", None, False, False, True),
    ("soft", [2, 5], True, False, True),
    ("soft", [2, 5], True, False, False),
    ("hard", [-3, -2], True, False, True),
    ("soft", [91, 2], True, True, True),
]:
    model = VotingClassifier([
        ("tree", "drop" if drop else DecisionTreeClassifier(max_depth=1, random_state=17)),
        ("forest", RandomForestClassifier(n_estimators=9, max_depth=3, random_state=21)),
    ], voting=voting, weights=weights, flatten_transform=flatten)
    kwargs = {"sample_weight": sample_weight} if weighted else {}
    model.fit(X, y, **kwargs)
    for expected in (model.classes_, model.predict(X)):
        np.testing.assert_array_equal(read(expected), expected)
        integers += expected.size

    continuous = [np.asarray(model.score(X, y, sample_weight=sample_weight))]
    if voting == "soft":
        continuous.extend((model.predict_proba(X), model.transform(X)))
    for expected in continuous:
        actual = read(expected, floating=True)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        floats += expected.size
    if voting == "hard":
        expected = model.transform(X)
        np.testing.assert_array_equal(read(expected), expected)
        integers += expected.size
    if flatten:
        names = model.get_feature_names_out().tolist()
        assert [next(lines) for _ in names] == names
        names_checked += len(names)

assert next(lines, None) is None
print(
    f"PASS: 5 Iris voting configurations, {integers} exact integers, "
    f"{floats} floats and {names_checked} exact names; max absolute error {maximum:.3g}"
)
