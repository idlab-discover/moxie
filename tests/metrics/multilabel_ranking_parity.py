"""Compare dense sample-wise ranking and weighted CV with pinned sklearn."""

import argparse
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn import config_context
from sklearn.metrics import (
    average_precision_score,
    coverage_error,
    label_ranking_average_precision_score,
    label_ranking_loss,
    make_scorer,
    ndcg_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.multioutput import ClassifierChain
from sklearn.naive_bayes import GaussianNB

from parity import REVISION, ROOT, compare, native_output, verify_oracle


METRICS = (coverage_error, label_ranking_average_precision_score, label_ranking_loss)
LRAP = label_ranking_average_precision_score


def metric_values(y, scores, weights=None):
    return [metric(y, scores, sample_weight=weights) for metric in METRICS]


def metric_cases():
    row, column = np.indices((7, 5))
    y = ((row == 1) | ((row > 1) & ((row * 3 + column * 4) % 7 < 3))).astype(np.int64)
    scores = ((row + column**2) % 4 - 2).astype(np.float32)
    weights = np.arange(7, dtype=np.float64) - 1
    tied = np.zeros((7, 5))
    tied[2, 0] = -0.0
    single = np.array([[0], [-1]])
    zeros = np.zeros(7)
    cancel = zeros.copy()
    cancel[[0, 2]] = [1, -1]
    nonfinite = cancel.copy()
    nonfinite[0] = np.inf
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        values = {
            "mixed": metric_values(y, scores),
            "weighted": metric_values(y, scores, weights),
            "strided": metric_values(y[::-1, ::-1], scores[::-1, ::-1], weights[::-1]),
            "all_tied": metric_values(y, tied),
            "other_indicators": metric_values(-2 * y.astype(np.float32), scores),
            "single": [LRAP(single, np.zeros((2, 1)))],
            "zero_lrap": [LRAP(y, scores, sample_weight=zeros)],
            "cancel_lrap": [LRAP(y, scores, sample_weight=cancel)],
            "nonfinite_weight": metric_values(y, scores, nonfinite),
        }
        for i in range(len(y)):
            values[f"row_{i}"] = metric_values(y[i:i + 1], scores[i:i + 1].astype(np.float64))
    assert seen and all(item.category is RuntimeWarning for item in seen)

    invalid = y.copy()
    invalid[0, 1] = 2
    bad_score = tied.copy()
    bad_score[0, 0] = np.nan
    errors = 0
    for metric in METRICS:
        for truth, score, weight in (
            (y, np.zeros(7), None),
            (y, np.zeros((6, 5)), None),
            (y, np.zeros((7, 4)), None),
            (np.zeros((0, 5)), np.zeros((0, 5)), None),
            (np.zeros((7, 0)), np.zeros((7, 0)), None),
            (y, tied, np.zeros(6)),
            (y, bad_score, None),
            (invalid, tied, None),
        ):
            with np.testing.assert_raises(ValueError):
                metric(truth, score, sample_weight=weight)
            errors += 1
        if metric is not LRAP:
            with np.testing.assert_raises(ValueError):
                metric(single, np.zeros((2, 1)))
            with np.testing.assert_raises(ZeroDivisionError):
                metric(y, tied, sample_weight=cancel)
            errors += 2
    return values, errors, len(seen)


def average_cases():
    row, column = np.indices((6, 3))
    y = ((row + column) % 3 <= row % 2).astype(np.int64)
    scores = ((2 * row + column**2) % 5 - 2).astype(np.float32)
    weights = np.arange(6, dtype=np.float64)
    values = {}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for name, truth, score, weight in (
            ("averages", y, scores, None),
            ("weighted_averages", y, scores, weights),
            ("strided_averages", y.astype(np.float64)[::-1, ::-1], scores[::-1, ::-1], weights[::-1]),
            ("alternate_averages", 2 * y.astype(np.float64) - 1, scores, None),
        ):
            for average in ("macro", "weighted", "micro", "samples"):
                kwargs = {"sample_weight": weight, "average": average}
                values[f"{name}_{average}"] = [
                    average_precision_score(truth, score, **kwargs),
                    roc_auc_score(truth, score, **kwargs),
                    roc_auc_score(truth, score, max_fpr=0.4, **kwargs),
                ]
            kwargs = {"sample_weight": weight, "average": None}
            values[f"{name}_ap"] = average_precision_score(truth, score, **kwargs)
            values[f"{name}_auc"] = roc_auc_score(truth, score, **kwargs)
            values[f"{name}_partial"] = roc_auc_score(truth, score, max_fpr=0.4, **kwargs)

        values["binary_average"] = [
            average_precision_score([0, 1], np.zeros(2), average="samples")
        ]
        with np.testing.assert_raises(ValueError):
            average_precision_score(y, scores, sample_weight=np.zeros(6))
        with np.testing.assert_raises(ValueError):
            average_precision_score(y, scores, pos_label=0)
        with np.testing.assert_raises(ZeroDivisionError):
            roc_auc_score(y, scores, sample_weight=(-1.0) ** np.arange(6), average="samples")
        with np.testing.assert_raises(ValueError):
            average_precision_score(y, scores, average="invalid")

        bad_scores = scores.copy()
        bad_scores[0, 0] = np.nan
        bad_targets = y.copy()
        bad_targets[0, 0] = 2
        nonfinite = weights.copy()
        nonfinite[0] = np.inf
        values["nonfinite_samples"] = []
        for metric in (average_precision_score, roc_auc_score):
            values["nonfinite_samples"].append(
                metric(y, scores, average="samples", sample_weight=nonfinite)
            )
            with np.testing.assert_raises(ValueError):
                metric(y, bad_scores)
            with np.testing.assert_raises(ValueError):
                metric(bad_targets, scores)
            with np.testing.assert_raises(ValueError):
                metric(y, scores, sample_weight=nonfinite)
        with np.testing.assert_raises(ValueError):
            average_precision_score(y, np.zeros(6))

        y[:, 2] = 0
        values["empty_label_ap"] = average_precision_score(y, scores, average=None)
        values["empty_label_auc"] = roc_auc_score(y, scores, average=None)
        values["empty_label_weighted"] = [roc_auc_score(y, scores, average="weighted")]
        values["empty_label_macro"] = [roc_auc_score(y, scores)]
        y[:] = 0
        values["zero_support"] = [
            metric(y, scores, average="weighted", sample_weight=np.zeros(6))
            for metric in (average_precision_score, roc_auc_score)
        ]
    return values, [
        f"{item.category.__name__}: {item.message}"
        for item in seen if item.category is not RuntimeWarning
    ]


def cv_cases():
    row = np.arange(12)
    X = row[:, None].astype(np.float64)
    y = np.column_stack((row % 2, (row // 2) % 2, row % 3 == 0))
    weights = (row + 1).astype(np.float64)
    scores = {}
    with config_context(enable_metadata_routing=True):
        model = ClassifierChain(GaussianNB().set_fit_request(sample_weight=False))
        metrics = [(metric, {}) for metric in METRICS] + [
            (average_precision_score, {"average": "micro"}),
            (roc_auc_score, {"average": "weighted"}),
            (ndcg_score, {"k": 2}),
        ]
        for i, (metric, kwargs) in enumerate(metrics):
            scorer = make_scorer(metric, response_method="predict_proba", **kwargs)
            scorer.set_score_request(sample_weight=True)
            scores[f"cv_{i}"] = cross_val_score(
                model, X, y, scoring=scorer, cv=KFold(3),
                params={"sample_weight": weights}, error_score="raise",
            )
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    chain_source = subprocess.check_output([
        "git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:sklearn/multioutput.py",
    ])
    assert (Path(sklearn.__file__).parent / "multioutput.py").read_bytes() == chain_source
    values, errors, warning_count = metric_cases()
    averages, rank_warnings = average_cases()
    cv = cv_cases()
    actual = native_output(args.driver, rank_warnings)
    mixed = ("mixed", "weighted", "strided", "other_indicators")
    for name in mixed:
        np.testing.assert_allclose(actual[name][1], values[name][1], atol=5e-8, rtol=0)
        actual[name][1] = values[name][1]
    for name, expected in averages.items():
        # Unweighted Float32 precision/recall use the oracle's Float32 division.
        if name in ("averages_ap", "alternate_averages_ap", "empty_label_ap") or (
            name.startswith(("averages_", "alternate_averages_"))
            and name.endswith(("_macro", "_weighted", "_micro", "_samples"))
        ) or name.endswith("_averages_samples"):
            actual_ap = actual[name] if name.endswith("_ap") else actual[name][:1]
            expected_ap = expected if name.endswith("_ap") else expected[:1]
            np.testing.assert_allclose(actual_ap, expected_ap, atol=5e-8, rtol=0, err_msg=name)
            if name.endswith("_ap"):
                actual[name] = expected
            else:
                actual[name][0] = expected[0]
    compare(actual, values | averages | cv)
    print(
        f"Matched {sum(map(len, values.values()))} multilabel metric values, "
        f"{sum(map(len, averages.values()))} averaged and raw ranking values, "
        f"{errors + 11} shared error cases, 5 native shape checks, "
        f"{len(rank_warnings)} shared ranking warnings "
        f"and {sum(map(len, cv.values()))} weighted CV scores "
        f"against sklearn {REVISION}. Checked {warning_count} oracle-only IEEE warnings."
    )


if __name__ == "__main__":
    main()
