"""Compare native scorer lookup and classification CV to pinned scikit-learn."""

import argparse
from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer, get_scorer_names, hamming_loss, zero_one_loss
from sklearn.model_selection import KFold, cross_val_score, cross_validate

from parity import REVISION, compare, native_output, verify_oracle

PROBABILITY_NAMES = {"neg_log_loss", "d2_log_loss_score"}
BRIER_NAMES = {"neg_brier_score", "d2_brier_score"}
DECISION_NAMES = {"average_precision", "roc_auc", "top_k_accuracy"}
ROC_NAMES = {"roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted"}
LIKELIHOOD_NAMES = {"positive_likelihood_ratio", "neg_negative_likelihood_ratio"}
PARTITION_NAMES = (
    "adjusted_mutual_info_score", "adjusted_rand_score", "completeness_score",
    "fowlkes_mallows_score", "homogeneity_score", "mutual_info_score",
    "normalized_mutual_info_score", "rand_score", "v_measure_score",
)


class FixedPrediction(ClassifierMixin, BaseEstimator):
    def __init__(self, prediction):
        self.prediction = prediction
        self.classes_ = np.unique(prediction)

    def predict(self, X):
        return self.prediction


class FixedProbabilities(ClassifierMixin, BaseEstimator):
    def __init__(self, prediction, classes):
        self.prediction = prediction
        self.classes_ = np.asarray(classes)

    def predict_proba(self, X):
        return self.prediction


class FixedDecisions(ClassifierMixin, BaseEstimator):
    def __init__(self, decisions, classes):
        self.decisions = decisions
        self.classes_ = np.asarray(classes)

    def decision_function(self, X):
        return self.decisions


class FixedDecisionsAndProbabilities(FixedDecisions):
    def __init__(self, decisions, classes, prediction):
        super().__init__(decisions, classes)
        self.prediction = prediction

    def predict_proba(self, X):
        return self.prediction


def named_scores(names):
    truth = [0, 0, 1, 1]
    binary = FixedPrediction([0, 1, 1, 0])
    weights = np.array([4, 3, 2, 1], dtype=np.float32)[::-1]
    multilabel = FixedPrediction([[1, 0], [1, 1], [0, 1], [0, 1]])
    matrix = [[1, 0], [1, 0], [0, 1], [1, 1]]
    expected = {"default_accuracy": [get_scorer("accuracy")(binary, None, truth)]}
    for name in names:
        if name in PARTITION_NAMES:
            continue
        scorer = get_scorer(name)
        if name in PROBABILITY_NAMES | BRIER_NAMES | ROC_NAMES | DECISION_NAMES:
            with np.testing.assert_raises(AttributeError):
                scorer(binary, None, truth)
            continue
        if name in LIKELIHOOD_NAMES:
            expected["binary_" + name] = [scorer(binary, None, truth)]
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                expected["perfect_" + name] = [scorer(FixedPrediction(truth), None, truth)]
            assert [warning.category for warning in recorded] == [UndefinedMetricWarning]
            with np.testing.assert_raises(TypeError):
                scorer(binary, None, truth, sample_weight=weights)
        elif name.endswith("_samples"):
            with np.testing.assert_raises(ValueError):
                scorer(binary, None, truth)
            expected["multilabel_" + name] = [scorer(multilabel, None, matrix)]
        else:
            expected["binary_" + name] = [scorer(binary, None, truth, sample_weight=weights)]

    text = FixedPrediction(["cat", "dog", "dog", "cat"])
    text_truth = ["cat", "cat", "dog", "dog"]
    expected["string_f1_macro"] = [get_scorer("f1_macro")(text, None, text_truth)]
    matthews = get_scorer("matthews_corrcoef")
    expected["string_matthews_corrcoef"] = [matthews(text, None, text_truth)]
    with np.testing.assert_raises(ValueError):
        get_scorer("f1")(text, None, text_truth)
    with np.testing.assert_raises(ValueError):
        matthews(multilabel, None, matrix)
    for name in ["", "unknown", "Accuracy", "f1_binary", "precision_macro_extra"]:
        with np.testing.assert_raises(ValueError):
            get_scorer(name)
    return expected


def partition_scores():
    truth = [-4, 7, 13, 7, 7, 7]
    numeric = FixedPrediction([8, 20, 8, 20, 20, 8])
    words = ["ant", "elm", "zebra", "elm", "elm", "elm"]
    text = FixedPrediction(["one", "two", "one", "two", "two", "one"])
    matrix = [[1, 0], [0, 1]]
    multilabel = FixedPrediction(matrix)
    expected = {}
    for name in PARTITION_NAMES:
        scorer = get_scorer(name)
        expected[f"partition_{name}"] = [scorer(numeric, None, truth)]
        expected[f"partition_strings_{name}"] = [scorer(text, None, words)]
        with np.testing.assert_raises(TypeError):
            scorer(numeric, None, truth, sample_weight=np.arange(1, 7))
        with np.testing.assert_raises(ValueError):
            scorer(numeric, None, [7])
        with np.testing.assert_raises(ValueError):
            scorer(multilabel, None, matrix)
    return expected


def probability_scores():
    binary = FixedProbabilities(
        np.array([[0.875, 0.125], [0.25, 0.75], [0.1875, 0.8125], [0.625, 0.375]],
                 dtype=np.float32),
        ["ant", "zebra"],
    )
    multiclass = FixedProbabilities(
        np.array([[0.75, 0.125, 0.125], [0.25, 0.25, 0.5],
                  [0.125, 0.125, 0.75], [0.25, 0.5, 0.25]]),
        [-4, 7, 13],
    )
    multilabel = FixedProbabilities(
        np.array([[0.8, 0.2], [0.7, 0.3], [0.4, 0.6], [0.2, 0.8]]),
        [[0, 1], [0, 1]],
    )
    expected = {}
    for name in PROBABILITY_NAMES:
        scorer = get_scorer(name)
        expected[f"probability_binary_{name}"] = [
            scorer(binary, None, ["ant", "ant", "zebra", "zebra"],
                   sample_weight=np.arange(4, 0, -1, dtype=np.float32))
        ]
        expected[f"probability_multiclass_{name}"] = [
            scorer(multiclass, None, [-4, 7, 13, 7])
        ]
        expected[f"probability_multilabel_{name}"] = [
            scorer(multilabel, None, [[1, 0], [0, 1], [1, 1], [0, 1]])
        ]
        with np.testing.assert_raises(ValueError):
            scorer(binary, None, ["ant"] * 4)
        with np.testing.assert_raises(ValueError):
            scorer(FixedProbabilities(np.ones((4, 1)), ["ant"]), None, ["ant"] * 4)
    for name in BRIER_NAMES:
        scorer = get_scorer(name)
        expected[f"probability_binary_{name}"] = [
            scorer(FixedProbabilities(binary.prediction, [0, 1]), None, [0, 0, 1, 1],
                   sample_weight=np.arange(4, 0, -1, dtype=np.float32))
        ]
        expected[f"probability_multiclass_{name}"] = [
            scorer(multiclass, None, [-4, 7, 13, 7])
        ]
        expected[f"probability_multilabel_{name}"] = [
            scorer(multilabel, None, [[1, 0], [0, 1], [1, 1], [0, 1]])
        ]
        with np.testing.assert_raises(ValueError):
            scorer(binary, None, ["ant", "ant", "zebra", "zebra"])
    return expected


def roc_auc_scores():
    binary = FixedProbabilities(
        np.array([[0.875, 0.125], [0.25, 0.75], [0.1875, 0.8125], [0.625, 0.375]],
                 dtype=np.float32),
        ["ant", "zebra"],
    )
    multiclass = FixedProbabilities(
        np.array([[0.5, 0.375, 0.125], [0.25, 0.25, 0.5], [0.75, 0.125, 0.125],
                  [0.25, 0.5, 0.25], [0.25, 0.125, 0.625]]),
        [-4, 7, 13],
    )
    positive = np.array([[0.8, 0.2], [0.7, 0.3], [0.4, 0.6], [0.2, 0.8]])
    multilabel = FixedProbabilities(
        [np.column_stack([1 - column, column]) for column in positive.T],
        [[0, 1], [0, 1]],
    )
    expected = {}
    for name in ROC_NAMES:
        scorer = get_scorer(name)
        expected[f"roc_binary_{name}"] = [
            scorer(binary, None, ["ant", "ant", "zebra", "zebra"],
                   sample_weight=np.arange(4, 0, -1, dtype=np.float32))
        ]
        expected[f"roc_multilabel_{name}"] = [
            scorer(multilabel, None, [[1, 0], [0, 1], [1, 1], [0, 1]])
        ]
        truth = [-4, 7, 13, 7, 7]
        expected[f"roc_multiclass_{name}"] = [scorer(multiclass, None, truth)]
        with np.testing.assert_raises(ValueError):
            scorer(multiclass, None, [-4, 7, 7, 7, 7])
        weights = np.arange(1, len(truth) + 1)
        if name.startswith("roc_auc_ovo"):
            with np.testing.assert_raises(ValueError):
                scorer(multiclass, None, truth, sample_weight=weights)
        else:
            expected[f"roc_weighted_{name}"] = [
                scorer(multiclass, None, truth, sample_weight=weights)
            ]
    return expected


def decision_ranking_scores():
    labels = [-4, -4, 7, 7]
    weights = [4, 3, 2, 1]
    margins = np.array([-1, 3, 2, -3], dtype=np.float32)[::-1]
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]], dtype=np.float32)
    only = FixedDecisions(margins, [-4, 7])
    both = FixedDecisionsAndProbabilities(margins, [-4, 7], probabilities)
    fallback = FixedProbabilities(probabilities, ["ant", "zebra"])
    auc = get_scorer("roc_auc")
    top_k = get_scorer("top_k_accuracy")
    multiclass = [-4, 7, 13, 7]
    ranker = FixedDecisions(
        np.array([[3, 3, 3], [-4, 2, 1], [2, 0, -1], [0, 0, -4]], dtype=np.float32),
        [-4, 7, 13],
    )
    proba_ranker = FixedProbabilities(
        np.array([[0.5, 0.25, 0.25], [0.125, 0.5, 0.375],
                  [0.375, 0.5, 0.125], [0.125, 0.25, 0.625]]),
        [-4, 7, 13],
    )
    indicators = [[1, 0], [0, 1], [1, 1], [0, 1]]
    multilabel = FixedDecisions(
        np.array([[3, -1], [2, 1], [1, 2], [-1, 3]], dtype=np.float32),
        [[0, 1], [0, 1]],
    )
    with np.testing.assert_raises(AttributeError):
        get_scorer("roc_auc_ovr")(only, None, labels)
    with np.testing.assert_raises(ValueError):
        auc(ranker, None, multiclass)
    with np.testing.assert_raises(ValueError):
        top_k(ranker, None, labels)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        binary_top_k = top_k(only, None, labels, sample_weight=weights)
    np.testing.assert_equal(len(recorded), 1)
    ap = get_scorer("average_precision")
    positives_first = [1, 1, 7, 7]
    decision_both = FixedDecisionsAndProbabilities(margins, [1, 7], probabilities)
    with np.testing.assert_raises(ValueError):
        ap(both, None, labels)
    with np.testing.assert_raises(ValueError):
        ap(fallback, None, ["ant", "ant", "zebra", "zebra"])

    X = np.array([0, 1, 7, 8])[:, None]
    fitted_y = [1, 1, 2, 2]
    fitted = LogisticRegression().fit(X, fitted_y)
    with np.testing.assert_raises(ValueError):
        ap(LogisticRegression().fit(X, [2, 2, 3, 3]), X, [2] * 4)
    with warnings.catch_warnings(record=True) as ap_warnings:
        warnings.simplefilter("always")
        no_positives = ap(fitted, X, [2] * 4)
    np.testing.assert_equal(len(ap_warnings), 1)
    recorded.extend(ap_warnings)

    return {
        "ap_decision_first_class": [
            ap(decision_both, None, positives_first, sample_weight=weights)
        ],
        "ap_decision_second_class": [
            ap(FixedDecisionsAndProbabilities(margins, [-4, 1], probabilities),
               None, [-4, -4, 1, 1], sample_weight=weights)
        ],
        "ap_probability_first_class": [
            ap(FixedProbabilities(probabilities, [1, 7]), None, positives_first, sample_weight=weights)
        ],
        "ap_multilabel_decision": [ap(multilabel, None, indicators, sample_weight=weights)],
        "ap_multilabel_probability": [
            ap(FixedProbabilities(probabilities, [[0, 1], [0, 1]]),
               None, indicators, sample_weight=weights)
        ],
        "ap_multiclass_decision": [ap(ranker, None, multiclass, sample_weight=weights)],
        "ap_multiclass_strings": [
            ap(FixedProbabilities(proba_ranker.prediction, ["ant", "elm", "zebra"]),
               None, ["ant", "elm", "zebra", "elm"], sample_weight=weights)
        ],
        "ap_fitted_first_class": [ap(fitted, X, fitted_y)],
        "ap_fitted_no_positives": [no_positives],
        "decision_preferred_roc_auc": [auc(both, None, labels, sample_weight=weights)],
        "decision_only_roc_auc": [auc(only, None, labels, sample_weight=weights)],
        "probability_fallback_roc_auc": [
            auc(fallback, None, ["ant", "ant", "zebra", "zebra"], sample_weight=weights)
        ],
        "decision_multilabel_roc_auc": [
            auc(multilabel, None, indicators, sample_weight=weights)
        ],
        "decision_top_k_accuracy": [top_k(ranker, None, multiclass, sample_weight=weights)],
        "binary_top_k_accuracy": [binary_top_k],
        "probability_fallback_top_k_accuracy": [
            top_k(proba_ranker, None, multiclass, sample_weight=weights)
        ],
    }, [f"{w.category.__name__}: {w.message}" for w in recorded]


def cv_scores():
    X = np.array([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1])
    scoring = {
        name: get_scorer(name)
        for name in (
            "accuracy", "balanced_accuracy", "f1_weighted", "jaccard_weighted",
            "matthews_corrcoef", "neg_log_loss", "d2_log_loss_score", "roc_auc_ovo", "roc_auc_ovr_weighted",
            "average_precision", "roc_auc", "neg_brier_score", "d2_brier_score",
        )
    }
    with config_context(enable_metadata_routing=True):
        for scorer in scoring.values():
            scorer.set_score_request(sample_weight=True)
        result = cross_validate(
            LogisticRegression().set_fit_request(sample_weight=False),
            X, y, cv=KFold(3), scoring=scoring,
            params={"sample_weight": np.arange(1, len(y) + 1)},
            error_score="raise",
        )
    return {f"cv_{name}": result[f"test_{name}"] for name in scoring}


def likelihood_cv_scores():
    X = np.tile([0, 1, 8, 1, 7, 8], 3)[:, None]
    y = np.tile([0, 0, 0, 1, 1, 1], 3)
    return {
        f"cv_{name}": cross_val_score(
            LogisticRegression(), X, y, cv=KFold(3), scoring=name, error_score="raise"
        )
        for name in LIKELIHOOD_NAMES
    }


def multiclass_cv_scores():
    X = np.array([0, 2, 4, 3, 1, 2, 3, 5, 0, 1, 3, 4])[:, None]
    y = np.array([-4, 7, 13, 7, -4, 7, 13, 13, -4, 7, 13, 7])
    names = ("average_precision", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy")
    with config_context(enable_metadata_routing=True):
        result = cross_validate(
            LogisticRegression().set_fit_request(sample_weight=False),
            X, y, cv=KFold(3), error_score="raise",
            scoring={name: get_scorer(name).set_score_request(sample_weight=True) for name in names},
            params={"sample_weight": np.arange(1, len(y) + 1)},
        )
    return {f"cv_multiclass_{name}": result[f"test_{name}"] for name in names}


def partition_cv_scores():
    X = np.array([0, 2, 4, 3, 1, 2, 3, 5, 0, 1, 3, 4])[:, None]
    y = np.array([-4, 7, 13, 7, -4, 7, 13, 13, -4, 7, 13, 7])
    result = cross_validate(
        LogisticRegression(), X, y, cv=KFold(3),
        scoring=PARTITION_NAMES, error_score="raise",
    )
    return {f"cv_partition_{name}": result[f"test_{name}"] for name in PARTITION_NAMES}


def boolean_scores():
    truth = np.array([True, True, False, False, False, False])[::-1]
    prediction = FixedPrediction(np.array([False, True, False, False, False, True]))
    weights = np.array([1.0, 4.0, 2.0, 3.0, 5.0, 2.0])
    names = (
        "accuracy", "balanced_accuracy", "f1", "precision", "recall", "jaccard",
        "matthews_corrcoef", "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
    )
    scores = {}
    for name in names:
        scorer = get_scorer(name)
        if name in LIKELIHOOD_NAMES:
            score = scorer(prediction, None, truth)
        else:
            score = scorer(prediction, None, truth, sample_weight=weights)
        scores["bool_" + name] = [score]
    indicators = np.array([[True, False], [False, True], [True, True], [False, True]])
    predicted = np.array([[True, True], [False, True], [True, False], [False, False]])
    model = FixedPrediction(predicted)
    for name in ("accuracy", "f1_samples", "precision_micro", "recall_weighted", "jaccard_samples"):
        scores["bool_multilabel_" + name] = [
            get_scorer(name)(model, None, indicators, sample_weight=weights[:4])
        ]
    for loss in (hamming_loss, zero_one_loss):
        scores["bool_multilabel_" + loss.__name__] = [
            loss(indicators, predicted, sample_weight=weights[:4])
        ]
    with np.testing.assert_raises(ValueError):
        get_scorer("f1")(model, None, indicators)
    with np.testing.assert_raises(ValueError):
        get_scorer("accuracy")(prediction, None, np.array([True]))
    return scores


def boolean_response_scores():
    truth = np.array([True, False, True, False])[::-1]
    weights = np.arange(4, 0, -1, dtype=np.float64)
    probabilities = np.array([
        [0.875, 0.125], [0.625, 0.375], [0.125, 0.875], [0.25, 0.75],
    ])
    classes = [False, True]
    binary = FixedProbabilities(probabilities, classes)
    multilabel = FixedProbabilities(probabilities, [classes, classes])
    indicators = np.array([[True, False], [False, True], [True, True], [False, True]])
    decisions = FixedDecisions(np.array([-3, 2, 3, -1], dtype=np.float32), classes)
    scores = {}
    for name in PROBABILITY_NAMES | BRIER_NAMES | ROC_NAMES | {"roc_auc", "average_precision"}:
        scorer = get_scorer(name)
        scores[f"bool_probability_{name}"] = [
            scorer(binary, None, truth[:, None], sample_weight=weights)
        ]
        scores[f"bool_indicator_{name}"] = [
            scorer(multilabel, None, indicators, sample_weight=weights)
        ]
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        for name in DECISION_NAMES:
            scores[f"bool_decision_{name}"] = [
                get_scorer(name)(decisions, None, truth[:, None], sample_weight=weights)
            ]
    np.testing.assert_equal([w.category for w in recorded], [UndefinedMetricWarning])
    for name in ("neg_log_loss", "average_precision"):
        scores[f"bool_list_response_{name}"] = [
            get_scorer(name)(binary, None, truth.tolist(), sample_weight=weights)
        ]
    with np.testing.assert_raises(ValueError):
        get_scorer("neg_log_loss")(binary, None, [False, True])
    with np.testing.assert_raises(ValueError):
        get_scorer("roc_auc")(decisions, None, indicators)
    return scores, [f"{w.category.__name__}: {w.message}" for w in recorded]


def check_existing_aliases(executable):
    result = subprocess.run([executable.resolve()], text=True, capture_output=True, check=True)
    truth = [0, 1, 2, 0, 2, 1]
    model = FixedPrediction([1, 1, 0, 0, 0, 1])
    weights = np.array([4, 2, 1, 3, 8, 1], dtype=np.float32)[::-1]
    representations = {"ints", "strings", "string_target"} | {
        f"{dtype}_{storage}"
        for dtype in ("int64", "float32", "float64")
        for storage in ("list", "array")
    }
    names = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        expected = {
            f"{representation}_{name}": [
                get_scorer(name)(model, None, truth, sample_weight=weights)
            ]
            for name in names
            for representation in representations
        }
        bool_truth = np.array([False, True, False, False, True, True])
        bool_model = FixedPrediction(np.array([True, True, False, False, False, True]))
        expected.update({
            f"bool_{storage}_{name}": [
                get_scorer(name)(bool_model, None, bool_truth, sample_weight=weights)
            ]
            for storage in ("list", "array")
            for name in names
        })
    np.testing.assert_equal(
        [line.partition(":")[0] for line in result.stderr.splitlines()],
        [warning.category.__name__ for warning in recorded],
    )
    actual = {}
    for line in result.stdout.splitlines():
        representation, name, score = line.split()
        actual[f"{representation}_{name}"] = [float(score)]
    compare(actual, expected)
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("aliases", type=Path)
    args = parser.parse_args()
    verify_oracle(scoring=True, log_loss=True, ranking=True)
    verify_oracle(clustering=True)
    verify_oracle(regression=True)

    expected_names = [
        name for name in get_scorer_names()
        if name in {"accuracy", "balanced_accuracy", "matthews_corrcoef"}
        or name in PARTITION_NAMES
        or name in PROBABILITY_NAMES | BRIER_NAMES | ROC_NAMES | DECISION_NAMES | LIKELIHOOD_NAMES
        or name.split("_")[0] in {"f1", "jaccard", "precision", "recall"}
    ]
    expected_registry = get_scorer_names()
    decision_scores, expected_warnings = decision_ranking_scores()
    boolean_responses, boolean_warnings = boolean_response_scores()
    likelihood_warnings = ["UndefinedMetricWarning: positive_likelihood_ratio is ill-defined."] * 2
    actual = native_output(
        args.registry, expected_warnings=likelihood_warnings + expected_warnings + boolean_warnings,
    )
    actual_names = [key.removeprefix("name_") for key in actual if key.startswith("name_")]
    np.testing.assert_equal(actual_names, expected_registry)
    scores = {key: value for key, value in actual.items() if not key.startswith("name_")}
    expected = (
        named_scores(expected_names) | probability_scores() | roc_auc_scores()
        | decision_scores | partition_scores() | boolean_scores() | boolean_responses
    )
    expected["int64_neg_mean_squared_error"] = [
        get_scorer("neg_mean_squared_error")(
            FixedPrediction(np.array([3, -1, 4, 1], dtype=np.int64)),
            None, np.array([2, -1, 3, 0], dtype=np.int64),
            sample_weight=np.arange(1, 5, dtype=np.float32),
        ),
    ]
    cv = cv_scores() | multiclass_cv_scores()
    partition_cv = partition_cv_scores()
    probability_keys = {
        f"{prefix}_{name}"
        for prefix in ("probability_binary", "cv")
        for name in PROBABILITY_NAMES | BRIER_NAMES
    }
    likelihood_cv = likelihood_cv_scores()
    values = expected | cv | likelihood_cv | partition_cv
    for key in probability_keys:
        # Float32 metric arithmetic and independently fitted logistic models.
        tolerance = 2e-7 if key.startswith("probability_binary") else 1e-9
        np.testing.assert_allclose(scores.pop(key), values.pop(key), atol=tolerance, rtol=0)
    compare(scores, values)
    aliases = check_existing_aliases(args.aliases)
    print(
        f"Matched {len(expected_registry)} registry names, {len(expected)} direct scores, "
        f"{sum(map(len, cv.values()))} weighted CV scores, "
        f"{sum(map(len, likelihood_cv.values()))} unweighted likelihood-ratio CV scores, "
        f"{sum(map(len, partition_cv.values()))} unweighted partition CV scores, "
        f"{46 + 3 * len(PARTITION_NAMES)} shared error cases, "
        f"and {aliases} existing alias scores against sklearn {REVISION}. "
        "Native unfitted and alias validation assertions also passed."
    )


if __name__ == "__main__":
    main()
