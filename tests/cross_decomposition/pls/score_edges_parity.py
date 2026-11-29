"""Compare PLS and CCA score validation with the pinned estimator and metric."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.exceptions import NotFittedError, UndefinedMetricWarning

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


def check_mixed_score(estimator, name, records):
    rows = np.arange(4)
    for x_dtype, y_dtype in ((np.float32, np.float64), (np.float64, np.float32)):
        X = (rows - 1).astype(x_dtype).reshape(-1, 1)
        y = np.column_stack((0.7 * rows, rows**2 / 3.0)).astype(y_dtype)
        model = estimator(n_components=1).fit(X, y)
        y[0, 0], y[1, 1] = 0.2, -0.5
        features = pd.DataFrame(X, columns=["x"])
        targets = pd.DataFrame(y.copy(), columns=["one", "two"])
        weights = np.arange(1.0, 5.0)
        weights32 = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        for case, query, target, weight in (
            ("array", X, y, None),
            ("tables", features, targets, weights),
            ("target_table", X, targets, None),
            ("feature_table", features, y, weights),
            ("array_f32_weights", X, y, weights32),
            ("tables_f32_weights", features, targets, weights32),
            ("target_table_f32_weights", X, targets, weights32),
            ("feature_table_f32_weights", features, y, weights32),
        ):
            actual = float(records.pop((name, f"{x_dtype.__name__}_{case}")))
            expected = model.score(query, target, sample_weight=weight)
            # Both implementations score in Float64. Allow for reduction order.
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        y[0, 0] = np.nan
        actual = records.pop((name, f"{x_dtype.__name__}_invalid_target"))
        try:
            model.score(X, y)
        except ValueError as error:
            assert actual == f"ValueError: {error}", (name, actual)
        else:
            raise AssertionError(f"{name}.score accepted a NaN target")


def main(runner):
    verify_reference()
    estimators = load_reference()
    metrics = load_pinned("sklearn.metrics._pinned_regression", "sklearn/metrics/_regression.py")
    validation = load_pinned("sklearn.utils._pinned_validation", "sklearn/utils/validation.py")

    records = {}
    for line in subprocess.check_output([runner.resolve()], text=True).splitlines():
        name, case, value = line.split("|", 2)
        assert (name, case) not in records
        records[name, case] = value.replace(r"\n", "\n")
    count = len(records)

    X = np.array([[-1.0], [0.0], [1.0]])
    y = 4 * X[:, 0]
    constant_query = np.zeros_like(X)
    large_target = np.array([1e200, -1.0, 1.0])
    invalid_target = np.array([np.nan, 0.0, 4.0])
    short_target = np.array([np.nan, 0.0])
    two_outputs = np.zeros((3, 2))
    named_x = pd.DataFrame(X, columns=["x"])
    named_y = pd.DataFrame(y, columns=["y"])
    text = pd.DataFrame({"y": ["bad"] * 3})
    cases = [
        ("invalid_target", X, invalid_target, None),
        ("short_target", X, short_target, None),
        ("short_weights", X, invalid_target, short_target.reshape(2, 1)),
        ("both_short", X, short_target, short_target.reshape(2, 1)),
        ("column_weights", X, y, y.reshape(3, 1)),
        ("nonfinite_column_weights", X, y, invalid_target.reshape(3, 1)),
        ("rank_three_weights", X, y, y.reshape(3, 1, 1)),
        ("rank_three_target", X, y.reshape(3, 1, 1), None),
        ("empty_target_features", X, np.empty((3, 0)), None),
        ("empty_weight_features", X, y, np.empty((3, 0))),
        ("scalar_target", X, np.array(0.0), None),
        ("scalar_weights", X, y, np.array(0.0)),
        ("wrong_outputs", X, two_outputs, None),
        ("wrong_outputs_zero_weights", X, two_outputs, [0.0] * 3),
        ("all_zero", X, y, [0.0, -0.0, 0.0]),
        ("cancelling", X, y, [-1.0, 0.0, 1.0]),
        ("signed", X, y + [1.0, -1.0, 0.0], [-1.0, 2.0, 1.0]),
        ("square_underflow", constant_query, np.array([1e-200, 2e-200, 3e-200]), [1e200] * 3),
        ("square_overflow", constant_query, large_target, [1e-200, 1.0, 1.0]),
        ("zero_weight_square_overflow", constant_query, large_target, [0.0, 1.0, 1.0]),
        ("single_zero", X[1:2], y[1:2], [0.0]),
        ("single", X[1:2], y[1:2], None),
        ("overflow", np.array([[1e308]]), y[1:2], None),
        ("f32_scalar", X, y, np.array(0.0, dtype=np.float32)),
        ("f32_short", X, y, np.array([-1.0, 0.0], dtype=np.float32)),
        ("f32_column", X, y, np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)),
        ("f32_nonfinite", X, y, np.array([-1.0, np.inf, 1.0], dtype=np.float32)),
        ("f32_all_zero", X, y, np.zeros(3, dtype=np.float32)),
        ("f32_cancelling", X, y, np.array([-1.0, 0.0, 1.0], dtype=np.float32)),
    ]
    named_cases = [
        ("renamed_features_text_target", named_x.rename(columns={"x": "other"}), text, None),
        ("short_text_target", named_x, text.iloc[:2], None),
        ("short_weights_text_target", named_x, text, [1.0, 1.0]),
        ("text_target", named_x, text, None),
        ("numeric_named_target", named_x, named_y, None),
    ]
    # RegressorMixin imports the wheel's public metric at call time.
    # Substitute the pinned metric and the validators used for these cases.
    with (
        patch("sklearn.metrics.r2_score", metrics.r2_score),
        patch.object(metrics, "check_array", validation.check_array),
        patch.object(metrics, "check_consistent_length", validation.check_consistent_length),
        patch.object(metrics, "_check_sample_weight", validation._check_sample_weight),
        np.errstate(over="ignore", under="ignore", invalid="ignore"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        warnings.filterwarnings("ignore", message="X has feature names, but .* was fitted")
        for name in ("PLSRegression", "PLSCanonical", "CCA"):
            estimator = getattr(estimators, name)
            check_mixed_score(estimator, name, records)
            model = estimator(n_components=1)
            for case, features, target in [
                ("unfitted_invalid_target", X, invalid_target),
                ("unfitted_named_target", X, text),
                ("unfitted_named_both", named_x, text),
            ]:
                actual = records.pop((name, case))
                try:
                    model.score(features, target)
                except NotFittedError as error:
                    assert actual == f"NotFittedError: {error}", (name, case, actual)
                else:
                    raise AssertionError(f"{name}.score unexpectedly succeeded before fit")
            assert model.score.__func__ is RegressorMixin.score
            for fit_X, fit_y, score_cases in ((X, y, cases), (named_x, named_y, named_cases)):
                model.fit(fit_X, fit_y)
                for case, features, target, weights in score_cases:
                    actual = records.pop((name, case))
                    try:
                        expected = model.score(features, target, sample_weight=weights)
                    except (TypeError, ValueError, ZeroDivisionError) as error:
                        expected_error = f"{type(error).__name__}: {error}"
                        if case == "text_target":
                            assert isinstance(error, ValueError) and "could not convert string" in str(error)
                            assert actual.startswith("TypeError: column 'y' requires numeric storage"), (
                                name, case, actual
                            )
                            continue
                        if case in {"scalar_target", "scalar_weights", "f32_scalar"}:
                            prefix, suffix = expected_error.split(", got scalar ", 1)
                            assert suffix.endswith("instead.")
                            expected_error = prefix + "."
                        assert actual == expected_error, (name, case, actual)
                    else:
                        np.testing.assert_allclose(float(actual), expected, rtol=1e-12, atol=1e-12)
    assert not records, records
    print(f"{count} PLS/CCA score edge cases matched pinned scikit-learn")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
