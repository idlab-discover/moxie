"""Pinned sklearn cases for the dense Mojo regression metrics."""
import warnings

import numpy as np
from sklearn import config_context
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    d2_absolute_error_score,
    d2_pinball_score,
    d2_tweedie_score,
    explained_variance_score,
    make_scorer,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_gamma_deviance,
    mean_pinball_loss,
    mean_poisson_deviance,
    mean_squared_error,
    mean_squared_log_error,
    mean_tweedie_deviance,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import KFold, cross_val_score


METRICS = {
    "mae": mean_absolute_error,
    "median": median_absolute_error,
    "mse": mean_squared_error,
    "rmse": root_mean_squared_error,
    "r2": r2_score,
    "ev": explained_variance_score,
}


def additional_loss_cases():
    truth = np.array([[-0.5, 2], [1, 6], [3, 18], [4, 10]])[::-1, ::-1]
    pred = np.array([[9, 2], [20, 6], [3, 1], [0, -0.25]], dtype=np.float32)
    weight = np.array([0, 1, 0, 1], dtype=np.float64)
    output = np.array([0.25, 0.75])
    metrics = {
        "d2": d2_absolute_error_score,
        "mape": mean_absolute_percentage_error,
        "msle": mean_squared_log_error,
        "rmsle": root_mean_squared_log_error,
    }
    expected = {
        f"mixed_loss_{name}": metric(truth, pred, sample_weight=weight, multioutput="raw_values")
        for name, metric in metrics.items()
    }
    expected["mixed_loss_aggregate"] = [
        metric(truth, pred, sample_weight=weight, multioutput=output)
        for metric in metrics.values()
    ]
    small, zeros = [1e-20, -1e-20], [0.0, 0.0]
    counts = np.array([2, 0, 1, 4], dtype=np.int64)
    rates = [[0.5], [0.5], [2.0], [2.0]]
    singleton = [[1.0, 2.0]]
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always", UndefinedMetricWarning)
        expected.update({
            "loss_tiny_msle_scaled": [mean_squared_log_error(small, zeros) / 1e-40],
            "loss_mape_zero": [mean_absolute_percentage_error(counts, rates)],
            "loss_poisson": [mean_poisson_deviance(counts, rates)],
            "loss_gamma": [mean_gamma_deviance([2.0, 0.5, 1.0, 4.0], rates, sample_weight=weight)],
            "loss_d2_constant": [d2_absolute_error_score(zeros, zeros), d2_absolute_error_score(zeros, small)],
            "loss_d2_singleton": [d2_absolute_error_score(singleton, singleton)],
            "loss_d2_singleton_raw": np.broadcast_to(
                d2_absolute_error_score(singleton, singleton, multioutput="raw_values"), (2,),
            ),
        })
    return expected, [f"{entry.category.__name__}: {entry.message}" for entry in log]


def regression_cases():
    truth = np.array([[1.0, 8.0], [2.0, 8.0], [4.0, 8.0], [6.0, 8.0]])
    pred = np.array([[1.0, 7.0], [3.0, 5.0], [2.0, 7.0], [8.0, 4.0]])
    weights = np.array([1.0, 0.0, 1.0, 2.0])
    outputs = np.array([0.25, 0.75])
    cases = [
        ("vector", [3.0, -0.5, 2.0, 7.0], [[2.5], [0.0], [2.0], [8.0]], None, None, True),
        ("multi", truth, pred, weights, outputs, True),
        ("strided", truth[::-1, ::-1], pred, weights[::-1], outputs[::-1], True),
        ("signed", truth, pred, [-1.0, 2.0, 0.5, 3.0], None, True),
        ("constant_perfect", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], None, None, False),
        ("constant_shifted", [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], None, None, False),
        ("constant_multi", truth, pred, None, None, False),
        ("all_constant", [[1.0, 4.0]] * 3, [[1.0, 3.0], [1.0, 4.0], [1.0, 5.0]], None, None, True),
        ("singleton", [[1.0, 2.0]], [[2.0, 2.0]], None, None, True),
        ("float32", np.array([0.2, 1.7, 2.1], np.float32), np.array([0.1, 1.2, 2.6], np.float32), None, None, True),
        ("mixed", np.array([0, 1, 2], np.int64), np.array([0.1, 1.2, 2.6], np.float32), None, None, True),
        ("integral", np.array([0, 1, 2], np.int64), np.array([2, -1, 4], np.int64), None, None, True),
    ]
    expected = {}
    with warnings.catch_warnings(record=True) as log, np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("always", UndefinedMetricWarning)
        for name, y_true, y_pred, sample_weight, output_weight, force_finite in cases:
            columns = np.shape(y_true)[1] if np.ndim(y_true) == 2 else 1
            aggregate = []
            variance_weighted = []
            for key, metric in METRICS.items():
                kwargs = {"sample_weight": sample_weight}
                if key in ("r2", "ev"):
                    kwargs["force_finite"] = force_finite
                mode = "uniform_average" if output_weight is None else output_weight
                aggregate.append(metric(y_true, y_pred, multioutput=mode, **kwargs))
                raw = metric(y_true, y_pred, multioutput="raw_values", **kwargs)
                # The native raw API always returns a rank-1 array, including undefined R².
                expected[f"{name}_{key}"] = np.broadcast_to(raw, (columns,))
                if columns > 1 and key in ("r2", "ev"):
                    variance_weighted.append(
                        metric(y_true, y_pred, multioutput="variance_weighted", **kwargs)
                    )
            expected[f"{name}_aggregate"] = aggregate
            if columns > 1:
                expected[f"{name}_variance"] = variance_weighted
            else:
                expected[f"{name}_max"] = [max_error(y_true, y_pred)]
    for name, sw in [
        ("gap", [1, 0, 1, 0]),
        ("leading", [0, 1, 0, 1]),
        ("zero_total", [0, 2, 1, -3]),
    ]:
        expected[f"median_{name}"] = [
            median_absolute_error([0.0] * 4, [1.0, 2.0, 3.0, 4.0], sample_weight=sw)
        ]
    emitted = [f"{entry.category.__name__}: {entry.message}" for entry in log]
    additional, additional_warnings = additional_loss_cases()
    pinball, pinball_warnings = pinball_cases()
    tweedie, tweedie_warnings = tweedie_cases()
    return (
        expected | additional | pinball | tweedie,
        emitted + additional_warnings + pinball_warnings + tweedie_warnings,
    )


def pinball_cases():
    truth = np.array([[2.0, 0.0], [2.0, 2.0], [5.0, 4.0], [8.0, 8.0]])[::-1, ::-1]
    pred = np.array([[3.0, 4.0], [9.0, 2.0], [1.0, 5.0], [-1.0, 4.0]], dtype=np.float32)
    weights = np.array([0.0, 1.0, 0.0, 3.0])[::-1]
    outputs = [0.25, 0.75]
    expected = {}
    for i, alpha in enumerate([0.0, 0.25, 0.5, 0.6, 0.75, 1.0]):
        expected[f"mixed_pinball_{i}"] = [
            mean_pinball_loss(truth, pred, sample_weight=weights, alpha=alpha, multioutput=outputs),
            d2_pinball_score(truth, pred, sample_weight=weights, alpha=alpha, multioutput=outputs),
            mean_pinball_loss(truth, pred, alpha=alpha),
            d2_pinball_score(truth, pred, alpha=alpha),
        ]
        for name, metric in [("loss", mean_pinball_loss), ("d2", d2_pinball_score)]:
            expected[f"mixed_pinball_{name}_raw_{i}"] = metric(
                truth, pred, sample_weight=weights, alpha=alpha, multioutput="raw_values"
            )
    signed_truth, signed_pred, signed = [0, 2, 4, 8], [3, 1, 2, 7], [-1, 2, 1, 3]
    expected["pinball_defaults"] = [
        mean_pinball_loss(signed_truth, signed_pred),
        d2_pinball_score(signed_truth, signed_pred),
        d2_absolute_error_score(signed_truth, signed_pred),
        mean_pinball_loss(signed_truth, signed_pred, sample_weight=signed, alpha=0.4),
        d2_pinball_score(signed_truth, signed_pred, sample_weight=signed, alpha=0.4),
        d2_pinball_score([2, 2], [2, 2], alpha=0.9),
        d2_pinball_score([2, 2], [1, 4], alpha=0.9),
    ]
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always", UndefinedMetricWarning)
        expected["pinball_singleton_raw"] = np.broadcast_to(
            d2_pinball_score([[1, 2]], [[1, 2]], alpha=0.2, multioutput="raw_values"), (2,)
        )
    return expected, [f"{entry.category.__name__}: {entry.message}" for entry in log]


def tweedie_cases():
    truth = np.array([8, 4, 2, 1], dtype=np.int64)[::-1]
    pred = np.array([[0.5], [3.0], [2.0], [7.0]], dtype=np.float32)
    weights = np.array([3.0, 1.0, 0.0, 2.0])[::-1]
    expected = {}
    for i, power in enumerate([-2.5, -1e-10, 0.0, 1.0, 1.5, 2.0, 3.0, 4.5]):
        expected[f"mixed_tweedie_{i}"] = [
            metric(truth, pred, power=power, sample_weight=weight)
            for metric in [mean_tweedie_deviance, d2_tweedie_score]
            for weight in [None, weights]
        ]
    signed, counts = [-1.0, 0.0, 2.0, 4.0], [0.0, 0.0, 2.0, 4.0]
    positive = pred.ravel().astype(np.float64)
    expected["tweedie_domains"] = [
        mean_tweedie_deviance(signed, counts),
        d2_tweedie_score(signed, counts),
        mean_tweedie_deviance(signed, positive, power=-1.5),
        d2_tweedie_score(signed, positive, sample_weight=[-1, 2, 1, 3], power=-1.5),
        mean_tweedie_deviance(counts, positive, power=1.5),
        d2_tweedie_score(counts, positive, power=1.5),
    ]
    expected["tweedie_near_limits"] = [
        mean_tweedie_deviance(truth, positive, power=power)
        for power in [1 + 1e-10, 2 - 1e-10, 2 + 1e-10]
    ]
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always", UndefinedMetricWarning)
        expected["tweedie_singleton"] = [d2_tweedie_score([[1.0]], [0.0], power=1)]
    return expected, [f"{entry.category.__name__}: {entry.message}" for entry in log]


def regression_errors():
    vector = [3.0, -0.5, 2.0, 7.0]
    matrix = [[1.0, 8.0], [2.0, 8.0], [4.0, 8.0], [6.0, 8.0]]
    zeros, unit, minus_one = [0.0, 0.0], [1.0, 1.0], [-1.0, 0.0]
    cases = [
        (mean_absolute_error, vector, [0.0, 1.0], {}, ValueError),
        (mean_squared_error, vector, np.zeros((4, 1, 1)), {}, ValueError),
        (r2_score, vector, matrix, {}, ValueError),
        (explained_variance_score, vector, [0, 1, 2, np.nan], {}, ValueError),
        (max_error, matrix, matrix, {}, ValueError),
        (median_absolute_error, [], [], {}, ValueError),
        (mean_absolute_error, np.empty((4, 0)), np.empty((4, 0)), {}, ValueError),
        (mean_absolute_error, vector, vector, {"sample_weight": [0, 1]}, ValueError),
        (mean_absolute_error, vector, vector, {"sample_weight": [0, 1, 2, np.inf]}, ValueError),
        (mean_absolute_error, vector, vector, {"sample_weight": np.arange(4)[:, None]}, ValueError),
        (median_absolute_error, vector, vector, {"sample_weight": [0, 0, 0, 0]}, ValueError),
        (mean_absolute_error, vector, vector, {"sample_weight": [1, -1, 0, 0]}, ZeroDivisionError),
        (mean_absolute_error, vector, vector, {"multioutput": [0, 1]}, ValueError),
        (mean_absolute_error, matrix, matrix, {"multioutput": vector}, ValueError),
        (mean_squared_error, matrix, matrix, {"multioutput": [1, -1]}, ZeroDivisionError),
        (r2_score, matrix, matrix, {"multioutput": "invalid"}, ValueError),
        (mean_squared_log_error, minus_one, zeros, {}, ValueError),
        (root_mean_squared_log_error, zeros, minus_one, {}, ValueError),
        (mean_poisson_deviance, minus_one, unit, {}, ValueError),
        (mean_poisson_deviance, zeros, zeros, {}, ValueError),
        (mean_gamma_deviance, zeros, unit, {}, ValueError),
        (mean_gamma_deviance, unit, zeros, {}, ValueError),
        (mean_poisson_deviance, matrix, matrix, {}, ValueError),
        (mean_gamma_deviance, matrix, matrix, {}, ValueError),
        (d2_absolute_error_score, unit, zeros, {"sample_weight": [1.0, -1.0]}, ZeroDivisionError),
        (d2_pinball_score, matrix, matrix, {"sample_weight": unit}, ValueError),
        (mean_pinball_loss, unit, zeros, {"sample_weight": [1.0, -1.0]}, ZeroDivisionError),
        (d2_pinball_score, matrix, matrix, {"multioutput": [1.0, -1.0]}, ZeroDivisionError),
        (mean_pinball_loss, matrix, matrix, {"multioutput": vector}, ValueError),
        (mean_tweedie_deviance, unit, zeros, {"power": -1}, ValueError),
        (mean_tweedie_deviance, minus_one, unit, {"power": 1.5}, ValueError),
        (d2_tweedie_score, zeros, unit, {"power": 3}, ValueError),
        (d2_tweedie_score, [2, 2], [2, 2], {}, ZeroDivisionError),
        (d2_tweedie_score, zeros, unit, {"power": 1}, ZeroDivisionError),
        (d2_tweedie_score, unit, unit, {"sample_weight": [1, -1]}, ZeroDivisionError),
        (mean_tweedie_deviance, unit, unit, {"sample_weight": zeros}, ValueError),
        (d2_tweedie_score, [[1]], [np.nan], {"power": 1}, ValueError),
        (mean_tweedie_deviance, matrix, matrix, {}, ValueError),
        (d2_tweedie_score, matrix, matrix, {}, ValueError),
    ]
    cases.extend(
        (metric, unit, zeros, {"alpha": alpha}, ValueError)
        for metric in [mean_pinball_loss, d2_pinball_score]
        for alpha in [-0.1, 1.1, np.nan, np.inf]
    )
    cases.extend(
        (metric, unit, unit, {"power": power}, ValueError)
        for metric in [mean_tweedie_deviance, d2_tweedie_score]
        for power in [0.5, np.nan, np.inf, -np.inf]
    )
    with np.errstate(invalid="ignore"):
        for metric, truth, pred, kwargs, error in cases:
            with np.testing.assert_raises(error):
                metric(truth, pred, **kwargs)
    return len(cases)


def regression_cv_scores():
    sample = np.arange(12)
    X = sample[:, None].astype(np.float64)
    y = ((sample * sample + sample) % 13).astype(np.float64)
    weights = (sample % 5 + 1).astype(np.float64)
    with config_context(enable_metadata_routing=True):
        estimator = DummyRegressor().set_fit_request(sample_weight=True)
        return {
            name: cross_val_score(
                estimator,
                X,
                y,
                scoring=make_scorer(
                    metric, greater_is_better=not name.startswith("neg_"), **kwargs
                ).set_score_request(sample_weight=True),
                cv=KFold(3),
                params={"sample_weight": weights},
                error_score="raise",
            )
            for name, metric, kwargs in [
                ("r2", r2_score, {}),
                ("neg_rmse", root_mean_squared_error, {}),
                ("neg_pinball90", mean_pinball_loss, {"alpha": 0.9}),
                ("d2_pinball90", d2_pinball_score, {"alpha": 0.9}),
                ("neg_tweedie", mean_tweedie_deviance, {"power": 1.5}),
                ("d2_tweedie", d2_tweedie_score, {"power": 1.5}),
            ]
        }
