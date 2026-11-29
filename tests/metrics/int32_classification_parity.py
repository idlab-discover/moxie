"""Compare Int32 dense metrics and model-selection scoring with pinned sklearn."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    get_scorer,
    hamming_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
    zero_one_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from parity import REVISION, ROOT, compare, native_output, verify_oracle


def metric_cases():
    truth = np.array([16777217, -2147483648, 16777216, 16777217], dtype=np.int32)[::-1, None]
    prediction = np.array([16777217, 16777217, -2147483648, 16777216], dtype=np.int32)
    weights = np.arange(1, 5, dtype=np.float64)
    indicator = np.array([[1, 0], [0, 1], [1, 1], [0, 1]], dtype=np.int32)
    estimated = np.array([[1, 0], [1, 0], [1, 1], [1, 1]], dtype=np.int32)
    scores = np.array([[0.6, 0.4], [0.2, 0.8], [0.4, 0.6], [0.5, 0.5]])
    return {
        "accuracy": [accuracy_score(truth, prediction, sample_weight=weights)],
        "balanced": [balanced_accuracy_score(truth, prediction, sample_weight=weights)],
        "f1": [f1_score(truth, prediction, average="macro", sample_weight=weights)],
        "matthews": [matthews_corrcoef(truth, prediction, sample_weight=weights)],
        "confusion": confusion_matrix(truth, prediction).ravel(),
        "subset": [accuracy_score(indicator, estimated, sample_weight=weights)],
        "hamming": [hamming_loss(indicator, estimated, sample_weight=weights)],
        "zero_one": [zero_one_loss(indicator, estimated, sample_weight=weights)],
        "multilabel_ap": [average_precision_score(indicator, scores, sample_weight=weights)],
        "multilabel_auc": [roc_auc_score(indicator, scores, sample_weight=weights)],
        "multilabel_log_loss": [log_loss(indicator, scores, sample_weight=weights)],
    }


def cv_cases():
    X = np.array([
        2.2, -3.1, 1.23, 0.31, -2.4, -1.28, 3.3, 1.08, -2.2, 2.4, -1.18, -0.23,
    ])[:, None]
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.int32)
    weights = np.array([2, 1, 3, 1, 2, 3, 4, 2, 1, 5, 2, 1], dtype=np.float64)
    cv = StratifiedKFold(3)
    cases = {}
    for prefix, estimator, names in (
        (
            "svc",
            SVC(kernel="linear", tol=1e-8),
            ("f1", "roc_auc", "average_precision", "adjusted_rand_score"),
        ),
        ("logistic", LogisticRegression(tol=1e-10), ("balanced_accuracy", "neg_log_loss", "neg_brier_score")),
    ):
        for name in names:
            scorer = get_scorer(name)
            values = []
            for train, test in cv.split(X, y):
                model = clone(estimator).fit(X[train], y[train], sample_weight=weights[train])
                metadata = {"sample_weight": weights[test]} if prefix == "logistic" else {}
                values.append(scorer(model, X[test], y[test], **metadata))
            cases[f"{prefix}_{name}"] = values
        cases[f"{prefix}_predict"] = cross_val_predict(estimator, X, y, cv=cv)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle(scoring=True, ranking=True, log_loss=True)
    for path in ("svm/_base.py", "svm/_classes.py"):
        committed = subprocess.check_output(
            ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:sklearn/{path}"]
        )
        if (Path(sklearn.__file__).resolve().parent / path).read_bytes() != committed:
            raise RuntimeError(f"Oracle {path} differs from local sklearn {REVISION}")

    reference = metric_cases() | cv_cases()
    actual = native_output(args.executable, expected_warnings=[])
    for name in ("confusion", "svc_predict", "logistic_predict"):
        np.testing.assert_array_equal(actual[name], reference[name], err_msg=name)
    count = len(reference)
    for loss in ("neg_log_loss", "neg_brier_score"):
        name = f"logistic_{loss}"
        # The independently fitted LBFGS models can terminate at different iterates.
        np.testing.assert_allclose(
            actual.pop(name), reference.pop(name), atol=1e-7, rtol=0, err_msg=name,
        )
    compare(actual, reference)
    print(f"Matched {count} Int32 metric and CV cases against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
