"""Compare dense binary ranking with the pinned scikit-learn oracle."""

import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn import config_context
from sklearn.metrics import (
    auc,
    average_precision_score,
    make_scorer,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.naive_bayes import GaussianNB

from parity import REVISION, compare, native_output, verify_oracle


TOY = np.array([0.1, 0.4, 0.35, 0.8])
TRUTH = [0, 0, 1, 1]
STRINGS = ["no", "no", "yes", "yes"]
CONSTANT = np.full(4, 0.3)


def curve_cases():
    output = {}

    def roc(name, *args, **kwargs):
        for part, values in zip(("fpr", "tpr", "thresholds"), roc_curve(*args, **kwargs)):
            output[f"{name}_{part}"] = values

    def pr(name, *args, **kwargs):
        for part, values in zip(
            ("precision", "recall", "thresholds"), precision_recall_curve(*args, **kwargs)
        ):
            output[f"{name}_{part}"] = values

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        roc("toy_roc", TRUTH, TOY)
        pr("toy_pr", TRUTH, TOY)
        fpr, tpr, _ = roc_curve(TRUTH, TOY)
        output["toy_scalar"] = [
            auc(fpr, tpr),
            roc_auc_score(TRUTH, TOY),
            roc_auc_score(TRUTH, TOY, max_fpr=0.25),
            roc_auc_score(TRUTH, TOY, max_fpr=0.5),
            average_precision_score(TRUTH, TOY),
        ]
        ties = np.array([0.8, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2])[:, None]
        binary = np.array([1, 0, -0.0, 0, 0, 1, 1], dtype=np.float32)
        weights = np.array([1.5, 0.5, 1, 1, 1, 2, 0])
        roc("weighted_roc", binary, ties, sample_weight=weights)
        roc("weighted_roc_full", binary, ties, sample_weight=weights, drop_intermediate=False)
        pr("weighted_pr", binary, ties, sample_weight=weights, drop_intermediate=True)
        pr("weighted_pr_full", binary, ties, sample_weight=weights)
        output["weighted_scalar"] = [
            roc_auc_score(binary, ties, sample_weight=weights),
            average_precision_score(binary, ties, sample_weight=weights),
        ]
        roc("strings_roc", STRINGS, TOY, pos_label="no")
        pr("strings_pr", STRINGS, TOY, pos_label="yes")
        output["strings_scalar"] = [
            roc_auc_score(STRINGS, TOY),
            average_precision_score(STRINGS, TOY, pos_label="yes"),
        ]
        strided = np.array([0.2, 0.2, 0.1, 0.7], dtype=np.float32)[::-1]
        labels = np.array([2**63 - 2, 2**63 - 1] * 2, dtype=np.int64)[:, None]
        pr("strided_pr", labels, strided, pos_label=2**63 - 1)
        output["strided_auc"] = [roc_auc_score(labels, strided)]
        x = np.array([2, 1, 1, 0], dtype=np.float32)[:, None]
        output["descending_auc"] = [auc(x, TOY)]
        roc("no_negatives", [1] * 4, TOY)
        roc("no_positives", [0] * 4, TOY)
        pr("missing_label_pr", TRUTH, TOY, pos_label=2)
        output["one_class_auc"] = [roc_auc_score(["a"] * 4, TOY)]
        output["one_class_ap"] = [average_precision_score([0] * 4, TOY)]
        output["column_scores"] = [roc_auc_score(TRUTH, x), average_precision_score(TRUTH, x)]
        roc("constant_roc", TRUTH, CONSTANT)
        pr("constant_pr", TRUTH, CONSTANT)
        output["constant_scores"] = [
            roc_auc_score(TRUTH, CONSTANT), average_precision_score(TRUTH, CONSTANT)
        ]
        roc("explicit_multiclass", [0, 1, 2, 2], TOY, pos_label=2)
        pr("implicit_minus_one", [-1, -1, 1, 1], TOY)
        output["signed_ap"] = [
            average_precision_score(TRUTH, TOY, sample_weight=[2, 2, -1, 1])
        ]
    return output, [f"{w.category.__name__}: {w.message}" for w in seen]


def reference_errors():
    cases = [
        lambda: auc(TOY, [1, 2, 3]),
        lambda: auc(TOY, TOY.reshape(4, 1, 1)),
        lambda: auc(TOY, [1]),
        lambda: auc([0, 1, 0, 1], TOY),
        lambda: roc_curve(STRINGS, TOY),
        lambda: roc_curve(TRUTH, [0, 1, np.nan, 0.5]),
        lambda: roc_curve(TRUTH, [0, 1, np.inf, 0.5]),
        lambda: precision_recall_curve([0, 1], TOY),
        lambda: precision_recall_curve(TRUTH, TOY, sample_weight=np.ones((2, 2))),
        lambda: precision_recall_curve(TRUTH, TOY, sample_weight=np.zeros(4)),
        lambda: average_precision_score(TRUTH, TOY, pos_label=2),
        lambda: average_precision_score([0, 1.2, 0, 1], TOY),
        lambda: roc_auc_score(TRUTH, TOY, max_fpr=0),
        lambda: roc_auc_score([0, 1, 2, 2], TOY),
    ]
    for case in cases:
        try:
            case()
        except ValueError:
            continue
        raise AssertionError(f"Reference accepted invalid case on line {case.__code__.co_firstlineno}")
    return len(cases)


def cv_cases():
    X = np.array([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5])[:, None]
    y = np.array([0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1])
    weights = np.arange(1, len(y) + 1, dtype=float)
    with config_context(enable_metadata_routing=True):
        return {
            name: cross_val_score(
                GaussianNB().set_fit_request(sample_weight=False), X, y, cv=KFold(3), error_score="raise",
                scoring=make_scorer(metric, response_method="predict_proba").set_score_request(
                    sample_weight=True
                ),
                params={"sample_weight": weights},
            )
            for name, metric in (("cv_auc", roc_auc_score), ("cv_ap", average_precision_score))
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    expected, expected_warnings = curve_cases()
    actual = native_output(args.ranking, expected_warnings)
    count = sum(map(len, expected.values()))
    for name in ("strided_pr_precision", "strided_pr_recall", "column_scores"):
        # The unweighted sklearn Float32 path divides its counts and integrates AP in Float32.
        np.testing.assert_allclose(actual.pop(name), expected.pop(name), atol=5e-8, rtol=0)
    compare(actual, expected)
    errors = reference_errors()
    scores = cv_cases()
    compare(native_output(args.scorer, []), scores)
    print(
        f"Matched {count} ranking values, {errors} errors, "
        f"{len(expected_warnings)} warnings, and {sum(map(len, scores.values()))} "
        f"weighted CV scores against sklearn {REVISION}"
    )


if __name__ == "__main__":
    main()
