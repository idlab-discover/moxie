"""Compare dense ranking with the pinned scikit-learn oracle."""

import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn import config_context
from sklearn.metrics import (
    auc,
    average_precision_score,
    det_curve,
    make_scorer,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.naive_bayes import GaussianNB

from parity import REVISION, compare, native_output, verify_oracle


TOY = np.array([0.1, 0.4, 0.35, 0.8])
TRUTH = [0, 0, 1, 1]
STRINGS = ["no", "no", "yes", "yes"]
CONSTANT = np.full(4, 0.3)
MATRIX = np.array(
    [[0.4, 0.4, 0.4], [0.3, 0.4, 0.3], [0.1, 0.4, 0.4], [0.7, 0.2, 0.1]],
    dtype=np.float32,
)
MULTI = np.array([[0], [1], [2], [2]], dtype=np.int64)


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


def det_and_top_k_cases():
    output = {}

    def det(name, *args, **kwargs):
        for part, values in zip(("fpr", "fnr", "thresholds"), det_curve(*args, **kwargs)):
            output[f"{name}_{part}"] = values

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        det("toy_det", TRUTH, TOY)
        det("constant_det", TRUTH, np.full(4, 0.25, dtype=np.float32))
        det("perfect_det", TRUTH, np.asarray(TRUTH, dtype=float))
        det("strings_det", STRINGS, TOY, pos_label="no")
        ties = np.array([0.8, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2])[:, None]
        binary = np.array([1, 0, -0.0, 0, 0, 1, 1], dtype=np.float32)
        weights = [1.5, 0.5, 1, 2, 1, 2, 0]
        det("weighted_det", binary, ties, sample_weight=weights)
        det("pruned_det", binary, ties, sample_weight=weights, drop_intermediate=True)
        det("signed_det", TRUTH, TOY, sample_weight=[2, 2, -1, 2])
        det("empty_det", TRUTH, TOY, sample_weight=[-1] * 4)
        # The native API produces the same IEEE result without NumPy's
        # floating-point warning machinery.
        with warnings.catch_warnings(record=True) as divide:
            det("zero_class_det", TRUTH, TOY, sample_weight=[1, 1, 0, 0])
        assert [w.category for w in divide] == [RuntimeWarning]

        boundaries = np.array([0.5, 0.6, 0.5, 1.0], dtype=np.float32)[:, None]
        decisions = [0.0, -0.6, 0.0, 1.0]
        output["top_binary"] = [
            top_k_accuracy_score(TRUTH, boundaries, k=1),
            top_k_accuracy_score(TRUTH, decisions, k=1),
        ]
        output["top_binary_all"] = [top_k_accuracy_score(TRUTH, boundaries)]
        output["top_known_binary"] = [
            top_k_accuracy_score([0] * 4, boundaries, k=1, labels=[0, 1])
        ]
        output["top_nan_weight"] = [
            top_k_accuracy_score(
                TRUTH, boundaries, k=1, normalize=normalize, sample_weight=[1, np.nan, 1, 1]
            )
            for normalize in (True, False)
        ]
        weights = [1, 2, 3, 4]
        output["top_multi"] = [
            top_k_accuracy_score(MULTI, MATRIX, k=1),
            top_k_accuracy_score(MULTI, MATRIX),
            top_k_accuracy_score(MULTI, MATRIX[:, ::-1], sample_weight=weights),
            top_k_accuracy_score(MULTI, MATRIX, normalize=False, sample_weight=weights),
            top_k_accuracy_score(MULTI, MATRIX, normalize=False, sample_weight=np.zeros(4)),
        ]
        output["top_multi_all"] = [top_k_accuracy_score(MULTI, MATRIX, k=4)]
        output["top_missing_string"] = [
            top_k_accuracy_score(
                STRINGS, MATRIX[:, ::-1], labels=["maybe", "no", "yes"], sample_weight=weights
            )
        ]
        output["top_signed_zero_labels"] = [
            top_k_accuracy_score([-0.0, 1.0, 1.0, 0.0], MATRIX, labels=[-0.0, 1.0, 2.0])
        ]
    return output, [f"{w.category.__name__}: {w.message}" for w in seen]


def multiclass_auc_cases():
    scores = np.array(
        [[0.5, 0.25, 0.25], [0.5, 0.25, 0.25], [0.25, 0.5, 0.25],
         [0.125, 0.75, 0.125], [0.25, 0.5, 0.25], [0.125, 0.375, 0.5]],
        dtype=np.float32,
    )
    target = np.array([10, 10, 20, 30, 20, 10], dtype=np.int64)
    weights = np.array([1.0, 0, 3, 4, 3, 5])
    strings = ["a", "a", "c", "c", "c", "a"]
    names = ["a", "b", "c"]
    zeros = np.zeros(len(target))
    output = {}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        output["multi_auc"] = [
            roc_auc_score(target, scores, multi_class=mode, average=average)
            for mode, average in (
                ("ovr", "macro"), ("ovr", "weighted"), ("ovr", "micro"),
                ("ovo", "macro"), ("ovo", "weighted"),
            )
        ] + [roc_auc_score(target, scores[:, ::-1], multi_class="ovo", max_fpr=1)]
        output["multi_auc_raw"] = roc_auc_score(target, scores, multi_class="ovr", average=None)
        output["multi_auc_weighted"] = [
            roc_auc_score(target, scores, multi_class="ovr", average=average, sample_weight=weights)
            for average in ("macro", "weighted", "micro")
        ]
        output["multi_auc_zero_support"] = [
            roc_auc_score(target, scores, multi_class="ovr", average="weighted", sample_weight=zeros)
        ]
        output["multi_auc_missing_raw"] = roc_auc_score(
            strings, scores, labels=names, multi_class="ovr", average=None, sample_weight=weights
        )
        output["multi_auc_missing"] = [
            roc_auc_score(strings, scores, labels=names, multi_class="ovr"),
            roc_auc_score(
                strings, scores, labels=names, multi_class="ovr",
                average="weighted", sample_weight=weights,
            ),
            roc_auc_score(strings, scores, labels=names, multi_class="ovr", average="micro"),
            roc_auc_score(strings, scores, labels=names, multi_class="ovo"),
        ]
        output["multi_auc_zero_labels"] = roc_auc_score(
            [-0.0, 0.0, 1.0, 2.0, 1.0, 0.0], scores, labels=[-0.0, 1.0, 2.0],
            multi_class="ovr", average=None,
        )
        output["multi_auc_list"] = roc_auc_score(
            target.tolist(), scores, multi_class="ovr", average=None
        )

    # The native empty-pair result does not need NumPy's empty reduction warnings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        output["multi_auc_no_pairs"] = [
            roc_auc_score(["a"] * len(target), scores, labels=names, multi_class="ovo")
        ]
    try:
        roc_auc_score(["a"] * len(target), scores, labels=names, multi_class="ovo", average="weighted")
    except ZeroDivisionError:
        no_pair_errors = 1
    else:
        raise AssertionError("Reference accepted weighted AUC with no observed class pairs")

    errors = [
        lambda: roc_auc_score(target, scores),
        lambda: roc_auc_score(target, scores, multi_class="ovr", max_fpr=0.5),
        lambda: roc_auc_score(target, scores, multi_class="ovo", sample_weight=weights),
        lambda: roc_auc_score(target, scores, multi_class="ovo", average="micro"),
        lambda: roc_auc_score(target, scores, multi_class="ovr", average="samples"),
        lambda: roc_auc_score(strings, scores, multi_class="ovr"),
        lambda: roc_auc_score(target, scores, labels=[20, 10, 30], multi_class="ovr"),
        lambda: roc_auc_score(target, scores, labels=[10, 20, 20], multi_class="ovr"),
        lambda: roc_auc_score(target, scores, labels=[10, 20, 40], multi_class="ovr"),
        lambda: roc_auc_score([10, 20, 30], scores, multi_class="ovr"),
        lambda: roc_auc_score(target, 2 * scores, multi_class="ovr"),
        lambda: roc_auc_score(target, np.where(scores == 0.75, np.inf, scores), multi_class="ovr"),
        lambda: roc_auc_score(target, scores, multi_class="ovr", sample_weight=zeros),
        lambda: roc_auc_score(target, scores, multi_class="ovr", sample_weight=zeros[:-1]),
    ]
    for case in errors:
        try:
            case()
        except ValueError:
            continue
        raise AssertionError(f"Reference accepted invalid case on line {case.__code__.co_firstlineno}")
    return output, [f"{w.category.__name__}: {w.message}" for w in seen], len(errors) + no_pair_errors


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
        lambda: det_curve([0] * 4, TOY),
        lambda: det_curve([0, 1, 2, 2], TOY, pos_label=2),
        lambda: det_curve(STRINGS, TOY),
        lambda: det_curve(TRUTH, TOY, sample_weight=np.zeros(4)),
        lambda: top_k_accuracy_score(TRUTH, TOY, k=0),
        lambda: top_k_accuracy_score([0] * 4, TOY, k=1),
        lambda: top_k_accuracy_score(TRUTH, MATRIX),
        lambda: top_k_accuracy_score(MULTI, MATRIX, labels=[0, 2, 1]),
        lambda: top_k_accuracy_score(MULTI, MATRIX, labels=[0, 0, 2]),
        lambda: top_k_accuracy_score(MULTI, MATRIX, labels=[0, 1, 3]),
        lambda: top_k_accuracy_score([0, 1], TOY, k=1),
        lambda: top_k_accuracy_score(TRUTH, TOY, sample_weight=np.ones(7)),
        lambda: top_k_accuracy_score(MULTI, np.where(MATRIX == 0.7, np.nan, MATRIX)),
    ]
    for case in cases:
        try:
            case()
        except ValueError:
            continue
        raise AssertionError(f"Reference accepted invalid case on line {case.__code__.co_firstlineno}")
    try:
        top_k_accuracy_score(TRUTH, TOY, k=1, sample_weight=np.zeros(4))
    except ZeroDivisionError:
        return len(cases) + 1
    raise AssertionError("Reference accepted zero total weight for normalized top-k accuracy")


def multiclass_ap_cases():
    backing = np.array([
        [2, 2, -3, 99], [1, 1, 0, 99], [-5, 3, 3, 99],
        [2, -4, 3, 99], [5, 4, 3, 99],
    ], dtype=np.float32)
    scores = backing[::-1, :3]
    truth = np.array([4, -3, 4, 8, -3], dtype=np.int64)
    strings = ["oak", "elm", "oak", "pine", "elm"]
    weights = [1.0, 0.5, 4, 3, 0]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        output = {
            "multiclass_ap_averages": [
                average_precision_score(labels, scores, average=average, sample_weight=weights)
                for labels, average in (
                    (truth[:, None], "macro"), (truth.tolist(), "weighted"),
                    (strings, "micro"), (strings, "samples"),
                )
            ],
            "multiclass_ap_raw": average_precision_score(truth[:, None], scores, average=None),
            "multiclass_ap_list_raw": average_precision_score(truth.tolist(), scores, average=None),
            "multiclass_ap_strings_raw": average_precision_score(strings, scores, average=None),
            "multiclass_ap_weighted_raw": average_precision_score(
                strings, scores, average=None, sample_weight=weights,
            ),
            "multiclass_ap_zero_support": [average_precision_score(
                truth, scores, average="weighted", sample_weight=[1.0, 1, 1, 0, 1],
            )],
        }
    cases = [
        (ValueError, lambda: average_precision_score(truth, scores, pos_label=4)),
        (ValueError, lambda: average_precision_score(strings, scores, pos_label="elm")),
        (ValueError, lambda: average_precision_score([4, -3, 4, 4, -3], scores)),
        (ValueError, lambda: average_precision_score(truth, backing, average=None)),
        (ValueError, lambda: average_precision_score([4, -3, 8], scores, average=None)),
        (ValueError, lambda: average_precision_score(truth, scores, average="binary")),
        (ValueError, lambda: average_precision_score(truth, scores, sample_weight=[1.0])),
        (ValueError, lambda: average_precision_score(
            [0, 1, 2], [[1.0, 0, 0], [0, np.nan, 0], [0, 0, 1]], average=None,
        )),
        (ZeroDivisionError, lambda: average_precision_score(
            truth, scores, average="samples", sample_weight=[1.0, -1, 0, 0, 0],
        )),
    ]
    for error, case in cases:
        try:
            case()
        except error:
            continue
        raise AssertionError(f"Reference accepted invalid case on line {case.__code__.co_firstlineno}")
    return output, [f"{w.category.__name__}: {w.message}" for w in seen], len(cases)


def cv_cases():
    X = np.array([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5])[:, None]
    y = np.array([0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1])
    weights = np.arange(1, len(y) + 1, dtype=float)
    y_multi = np.array([1, 0, 1, 0, 0, 2, 1, 2, 2, 0, 2, 1])
    y_complete = np.array([1, 0, 2, 0, 0, 2, 1, 2, 2, 0, 2, 1])
    with config_context(enable_metadata_routing=True):
        return {
            name: cross_val_score(
                GaussianNB().set_fit_request(sample_weight=False), X, target,
                cv=KFold(3), error_score="raise",
                scoring=make_scorer(
                    metric, response_method="predict_proba", **kwargs
                ).set_score_request(sample_weight=True),
                params={"sample_weight": weights},
            )
            for name, metric, target, kwargs in (
                ("cv_auc", roc_auc_score, y, {}),
                ("cv_ap", average_precision_score, y, {}),
                ("cv_multiclass_ap", average_precision_score, y_complete, {"average": "macro"}),
                ("cv_top_k", top_k_accuracy_score, y_multi, {"labels": [0, 1, 2]}),
                (
                    "cv_ovr_auc", roc_auc_score, y_multi,
                    {"labels": [0, 1, 2], "multi_class": "ovr", "average": "weighted"},
                ),
            )
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    expected, expected_warnings = curve_cases()
    extra, extra_warnings = det_and_top_k_cases()
    expected.update(extra)
    expected_warnings.extend(extra_warnings)
    multiclass, multiclass_warnings, multiclass_errors = multiclass_auc_cases()
    expected.update(multiclass)
    expected_warnings.extend(multiclass_warnings)
    multiclass_ap, ap_warnings, ap_errors = multiclass_ap_cases()
    expected.update(multiclass_ap)
    expected_warnings.extend(ap_warnings)
    actual = native_output(args.ranking, expected_warnings)
    count = sum(map(len, expected.values()))
    for name in (
        "strided_pr_precision", "strided_pr_recall", "column_scores",
        "multiclass_ap_averages", "multiclass_ap_raw", "multiclass_ap_list_raw",
        "multiclass_ap_strings_raw",
    ):
        # The unweighted sklearn Float32 path divides its counts and integrates AP in Float32.
        np.testing.assert_allclose(actual.pop(name), expected.pop(name), atol=5e-8, rtol=0)
    compare(actual, expected)
    errors = reference_errors() + multiclass_errors + ap_errors
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        scores = cv_cases()
    cv_warnings = [f"{w.category.__name__}: {w.message}" for w in seen]
    compare(native_output(args.scorer, cv_warnings), scores)
    print(
        f"Matched {count} ranking values, {errors} errors, "
        f"{len(expected_warnings) + len(cv_warnings)} warnings, and {sum(map(len, scores.values()))} "
        f"weighted CV scores against sklearn {REVISION}"
    )


if __name__ == "__main__":
    main()
