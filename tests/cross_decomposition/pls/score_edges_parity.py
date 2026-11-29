"""Compare PLS and CCA score validation with the pinned estimator and metric."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.exceptions import UndefinedMetricWarning

from parity import REFERENCE, load_reference, verify_reference


def load_pinned(name, path):
    modified = subprocess.check_output(
        ["git", "-C", REFERENCE, "status", "--porcelain", "--", path], text=True
    )
    assert not modified, f"reference source modified: {path}"
    spec = importlib.util.spec_from_file_location(name, REFERENCE / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(runner):
    verify_reference()
    estimators = load_reference()
    metrics = load_pinned("sklearn.metrics._pinned_regression", "sklearn/metrics/_regression.py")
    validation = load_pinned("sklearn.utils._pinned_validation", "sklearn/utils/validation.py")

    records = {}
    for line in subprocess.check_output([runner.resolve()], text=True).splitlines():
        name, case, value = line.split("|", 2)
        assert (name, case) not in records
        records[name, case] = value
    count = len(records)

    X = np.array([[-1.0], [0.0], [1.0]])
    y = 4 * X[:, 0]
    constant_query = np.zeros_like(X)
    large_target = np.array([1e200, -1.0, 1.0])
    cases = [
        ("all_zero", X, y, [0.0, -0.0, 0.0]),
        ("cancelling", X, y, [-1.0, 0.0, 1.0]),
        ("signed", X, y + [1.0, -1.0, 0.0], [-1.0, 2.0, 1.0]),
        ("square_underflow", constant_query, np.array([1e-200, 2e-200, 3e-200]), [1e200] * 3),
        ("square_overflow", constant_query, large_target, [1e-200, 1.0, 1.0]),
        ("zero_weight_square_overflow", constant_query, large_target, [0.0, 1.0, 1.0]),
        ("single_zero", X[1:2], y[1:2], [0.0]),
        ("single", X[1:2], y[1:2], None),
        ("overflow", np.array([[1e308]]), y[1:2], None),
    ]
    # RegressorMixin imports the wheel's public metric at call time.
    # Substitute the pinned metric and the validators used for these cases.
    with (
        patch("sklearn.metrics.r2_score", metrics.r2_score),
        patch.object(metrics, "check_array", validation.check_array),
        patch.object(metrics, "_check_sample_weight", validation._check_sample_weight),
        np.errstate(over="ignore", under="ignore", invalid="ignore"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        for name in ("PLSRegression", "PLSCanonical", "CCA"):
            model = getattr(estimators, name)(n_components=1).fit(X, y)
            assert model.score.__func__ is RegressorMixin.score
            for case, features, target, weights in cases:
                actual = records.pop((name, case))
                try:
                    expected = model.score(features, target, sample_weight=weights)
                except (ValueError, ZeroDivisionError) as error:
                    assert actual == f"{type(error).__name__}: {error}", (name, case, actual)
                else:
                    np.testing.assert_allclose(float(actual), expected, rtol=1e-12, atol=1e-12)
    assert not records, records
    print(f"{count} PLS/CCA score edge cases matched pinned scikit-learn")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
