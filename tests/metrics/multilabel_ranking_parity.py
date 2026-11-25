"""Compare dense sample-wise ranking and weighted CV with pinned sklearn."""

import argparse
from pathlib import Path
import subprocess
import warnings

import numpy as np
import sklearn
from sklearn import config_context
from sklearn.metrics import (
    coverage_error,
    label_ranking_average_precision_score,
    label_ranking_loss,
    make_scorer,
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


def cv_cases():
    row = np.arange(12)
    X = row[:, None].astype(np.float64)
    y = np.column_stack((row % 2, (row // 2) % 2, row % 3 == 0))
    weights = (row + 1).astype(np.float64)
    scores = {}
    with config_context(enable_metadata_routing=True):
        model = ClassifierChain(GaussianNB().set_fit_request(sample_weight=False))
        for i, metric in enumerate(METRICS):
            scorer = make_scorer(metric, response_method="predict_proba")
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
    cv = cv_cases()
    actual = native_output(args.driver, [])
    mixed = ("mixed", "weighted", "strided", "other_indicators")
    for name in mixed:
        np.testing.assert_allclose(actual[name][1], values[name][1], atol=5e-8, rtol=0)
        actual[name][1] = values[name][1]
    compare(actual, values | cv)
    print(
        f"Matched {sum(map(len, values.values()))} multilabel metric values, "
        f"{errors} shared error cases, 3 native weight-shape checks "
        f"and {sum(map(len, cv.values()))} weighted CV scores "
        f"against sklearn {REVISION}. Checked {warning_count} oracle-only IEEE warnings."
    )


if __name__ == "__main__":
    main()
