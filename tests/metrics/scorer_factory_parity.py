"""Compare native scorer construction and weighted CV to pinned scikit-learn."""

import argparse
from pathlib import Path

import numpy as np
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    check_scoring,
    cohen_kappa_score,
    d2_log_loss_score,
    fbeta_score,
    hinge_loss,
    log_loss,
    make_scorer,
    metric_at_thresholds,
    multilabel_confusion_matrix,
)
from sklearn.model_selection import KFold, cross_validate

from parity import REVISION, compare, native_output, verify_oracle


def false_positive_rate(y, predicted, sample_weight=None):
    cells = multilabel_confusion_matrix(y, predicted, labels=[1], sample_weight=sample_weight)
    true_negatives, false_positives = cells[0, 0]
    negatives = true_negatives + false_positives
    return false_positives / negatives if negatives else 0.0


def accuracy_at_zero(y, decision, sample_weight=None):
    return accuracy_score(y, decision >= 0, sample_weight=sample_weight)


def mean_threshold_accuracy(y, decision, sample_weight=None):
    values, _ = metric_at_thresholds(y, decision, accuracy_score, sample_weight=sample_weight)
    return np.mean(values)


def expected_scores():
    X = np.array([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1])
    weights = np.arange(1, len(y) + 1, dtype=float)
    kappa = make_scorer(cohen_kappa_score, weights="quadratic")
    fbeta = make_scorer(fbeta_score, beta=2)
    negative_fpr = make_scorer(false_positive_rate, greater_is_better=False)
    margin_loss = make_scorer(
        hinge_loss, response_method="decision_function", greater_is_better=False,
    )
    threshold_accuracy = make_scorer(accuracy_at_zero, response_method="decision_function")
    threshold_mean = make_scorer(mean_threshold_accuracy, response_method="decision_function")
    loss = make_scorer(
        log_loss, response_method="predict_proba", greater_is_better=False,
        labels=[0, 1],
    )
    d2 = make_scorer(d2_log_loss_score, response_method="predict_proba", labels=[0, 1])
    model = LogisticRegression()
    with config_context(enable_metadata_routing=True):
        model.set_fit_request(sample_weight=False)
        result = cross_validate(
            model, X, y, cv=KFold(3), error_score="raise",
            scoring={
                "kappa": kappa.set_score_request(sample_weight=True),
                "fbeta": fbeta.set_score_request(sample_weight=True),
                "negative_fpr": negative_fpr.set_score_request(sample_weight=True),
                "hinge": margin_loss.set_score_request(sample_weight=True),
                "accuracy_at_zero": threshold_accuracy.set_score_request(sample_weight=True),
                "mean_threshold_accuracy": threshold_mean.set_score_request(sample_weight=True),
                "log_loss": loss.set_score_request(sample_weight=True),
                "d2_log_loss": d2.set_score_request(sample_weight=True),
            },
            params={"sample_weight": weights},
        )
    assert not hasattr(model, "classes_")
    with np.testing.assert_raises(ValueError):
        check_scoring(model, scoring="missing")
    with np.testing.assert_raises(AttributeError):
        loss(model, X, y)
    model.fit(X, y)
    return {
        "cv_kappa": result["test_kappa"],
        "cv_fbeta": result["test_fbeta"],
        "cv_negative_fpr": result["test_negative_fpr"],
        "cv_hinge": result["test_hinge"],
        "cv_accuracy_at_zero": result["test_accuracy_at_zero"],
        "cv_mean_threshold_accuracy": result["test_mean_threshold_accuracy"],
        "cv_log_loss": result["test_log_loss"],
        "cv_d2_log_loss": result["test_d2_log_loss"],
        "checked_custom": [check_scoring(model, fbeta)(model, X, y, sample_weight=weights)],
        "checked_kappa": [kappa(model, X, y, sample_weight=weights)],
        "checked_negative_fpr": [negative_fpr(model, X, y, sample_weight=weights)],
        "checked_hinge": [margin_loss(model, X, y, sample_weight=weights)],
        "checked_accuracy_at_zero": [threshold_accuracy(model, X, y, sample_weight=weights)],
        "checked_mean_threshold_accuracy": [threshold_mean(model, X, y, sample_weight=weights)],
        "checked_name": [check_scoring(model, "balanced_accuracy")(model, X, y)],
        "checked_default": [check_scoring(model)(model, X, y, sample_weight=weights)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(scoring=True, log_loss=True, ranking=True)

    actual = native_output(args.native, expected_warnings=[])
    expected = expected_scores()
    # Probability and decision scores use independently fitted logistic models.
    for key in ("cv_log_loss", "cv_d2_log_loss", "cv_hinge", "checked_hinge"):
        np.testing.assert_allclose(actual.pop(key), expected.pop(key), atol=1e-9, rtol=0)
    compare(actual, expected)
    print(
        f"Matched 8 direct scores and 24 weighted CV scores "
        f"against sklearn {REVISION}. Unknown-name, unfitted, loss sign, cloning and metric-error assertions passed."
    )


if __name__ == "__main__":
    main()
