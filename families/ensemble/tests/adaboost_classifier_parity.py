"""Compare dense SAMME fits with the pinned scikit-learn implementation."""

from pathlib import Path
import subprocess
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_iris, make_gaussian_quantiles
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier


BUILDS = Path(__file__).resolve().parents[1] / "builds"
assert Path(sklearn.__file__).resolve().is_relative_to(BUILDS / "oracle-env")


def compare(name, X, y, *, limit=20, seed=17, depth=0, rate=1.0, weight=None, tied_petals=False):
    score_weight = 1 + (np.arange(len(y)) % 9) / 8
    fit_weight = weight
    if weight is None:
        weight = score_weight
    fields = [
        *X.shape, limit, seed, depth, np.float64(rate).view(np.int64),
        int(fit_weight is not None),
    ]
    for values in (X, y, weight):
        fields.extend(np.asarray(values, dtype=np.float64).ravel().view(np.int64))
    fixture = BUILDS / "adaboost_classifier.txt"
    fixture.write_text(" ".join(map(str, fields)) + "\n")
    lines = iter(subprocess.check_output(
        [BUILDS / "adaboost_classifier_driver", fixture], text=True,
    ).splitlines())

    template = DecisionTreeClassifier(max_depth=depth, random_state=3) if depth else None
    model = AdaBoostClassifier(
        template, n_estimators=limit, learning_rate=rate, random_state=seed,
    )
    X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y, sample_weight=fit_weight)
    overflow_warnings = [item for item in caught if "causing overflow" in str(item.message)]
    assert list(map(int, next(lines).split())) == [
        len(model.estimators_), model.n_features_in_, model.n_classes_, len(overflow_warnings),
    ], name
    assert [next(lines) for _ in X.columns] == model.feature_names_in_.tolist(), name
    with np.testing.assert_raises_regex(ValueError, "feature names"):
        model.predict(X[X.columns[::-1]])
    assert [int(next(lines)) for _ in model.estimators_] == [
        member.random_state for member in model.estimators_
    ], name
    expected_outputs = [
        ("classes", model.classes_),
        ("estimator weights", model.estimator_weights_),
        ("estimator errors", model.estimator_errors_),
        ("feature importances", model.feature_importances_),
        ("prediction", model.predict(X)),
        ("decision", model.decision_function(X)),
        ("probability", model.predict_proba(X)),
        ("log probability", model.predict_log_proba(X)),
        ("weighted score", np.asarray(model.score(X, y, sample_weight=weight))),
    ]
    if model.n_classes_ > 1:
        # These sklearn methods pass the validated frame on as an unnamed array.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names, but AdaBoostClassifier was fitted with feature names",
            )
            staged_predictions = list(model.staged_predict(X))
            staged_scores = list(model.staged_score(X, y, sample_weight=weight))
        expected_outputs += [
            ("staged prediction", np.asarray(staged_predictions)),
            ("staged decision", np.asarray(list(model.staged_decision_function(X)))),
            ("staged probability", np.asarray(list(model.staged_predict_proba(X)))),
            ("staged score", np.asarray(staged_scores)),
        ]
    exact = numeric = 0
    maximum = 0.0
    for response, expected in expected_outputs:
        bits = np.fromiter((int(next(lines)) for _ in range(expected.size)), dtype=np.int64)
        actual = bits.view(np.float64).reshape(expected.shape)
        if response in {"classes", "prediction", "staged prediction"}:
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}, {response}")
            exact += expected.size
        elif response == "feature importances" and tied_petals:
            # On this fixture the weak trees can choose different petal splits.
            # Check the two unaffected columns and the combined petal mass.
            np.testing.assert_allclose(actual[:2], expected[:2], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(actual[2:].sum(), expected[2:].sum(), rtol=1e-12, atol=1e-12)
            print(f"{name}: combined petal importance matches, "
                  f"individual max difference {np.max(np.abs(actual - expected)):.3g}")
            numeric += 3
        else:
            np.testing.assert_allclose(
                actual, expected, rtol=1e-12, atol=1e-12, err_msg=f"{name}, {response}",
            )
            numeric += expected.size
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    assert next(lines, None) is None
    print(f"PASS: {name}, {len(model.estimators_)} fitted stages, {exact} exact labels, "
          f"{numeric} floating-point values, max absolute error {maximum:.3g}")


X, y = load_iris(return_X_y=True)
compare("Iris multiclass", X, y + 4, limit=17)
weights = 1 + (np.arange(len(y)) % 9) / 8
weights[::11] = 0
compare(
    "Iris weighted depth-three trees", X, y, limit=12, depth=3, rate=0.3,
    weight=weights, tied_petals=True,
)
compare("Iris single class", X[:10], y[:10], limit=5)
compare("Iris overflow stopping", X, y, limit=30, rate=23.0)
X1, y1 = make_gaussian_quantiles(cov=2.0, n_samples=200, n_features=2, n_classes=2, random_state=1)
X2, y2 = make_gaussian_quantiles(
    mean=(3, 3), cov=1.5, n_samples=300, n_features=2, n_classes=2, random_state=1,
)
gallery_X = np.concatenate([X1, X2])
gallery_y = np.concatenate([y1, 1 - y2])
compare("Two-class gallery data", gallery_X, gallery_y, limit=200)
weights = 1 + (np.arange(len(gallery_y)) % 9) / 8
weights[::11] = 0
compare("Weighted two-class gallery data", gallery_X, gallery_y, limit=12, rate=0.3, weight=weights)
