"""Compare native label scorer lookup and weighted CV to pinned scikit-learn."""

import argparse
from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn import config_context
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer, get_scorer_names
from sklearn.model_selection import KFold, cross_validate

from parity import REVISION, compare, native_output, verify_oracle


class FixedPrediction(ClassifierMixin, BaseEstimator):
    def __init__(self, prediction):
        self.prediction = prediction
        self.classes_ = np.unique(prediction)

    def predict(self, X):
        return self.prediction


def named_scores(names):
    truth = [0, 0, 1, 1]
    binary = FixedPrediction([0, 1, 1, 0])
    weights = np.array([4, 3, 2, 1], dtype=np.float32)[::-1]
    multilabel = FixedPrediction([[1, 0], [1, 1], [0, 1], [0, 1]])
    matrix = [[1, 0], [1, 0], [0, 1], [1, 1]]
    expected = {"default_accuracy": [get_scorer("accuracy")(binary, None, truth)]}
    for name in names:
        scorer = get_scorer(name)
        if name.endswith("_samples"):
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


def cv_scores():
    X = np.array([0, 1, 7, 8, 2, 3, 6, 9, 0.5, 2.5, 7.5, 9.5])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1])
    scoring = {
        name: get_scorer(name)
        for name in (
            "accuracy", "balanced_accuracy", "f1_weighted", "jaccard_weighted",
            "matthews_corrcoef",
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
    verify_oracle(scoring=True)

    expected_names = [
        name for name in get_scorer_names()
        if name in {"accuracy", "balanced_accuracy", "matthews_corrcoef"}
        or name.split("_")[0] in {"f1", "jaccard", "precision", "recall"}
    ]
    actual = native_output(args.registry, expected_warnings=[])
    actual_names = [key.removeprefix("name_") for key in actual if key.startswith("name_")]
    np.testing.assert_equal(actual_names, expected_names)
    scores = {key: value for key, value in actual.items() if not key.startswith("name_")}
    expected = named_scores(expected_names)
    cv = cv_scores()
    compare(scores, expected | cv)
    aliases = check_existing_aliases(args.aliases)
    print(
        f"Matched {len(expected_names)} registry names, {len(expected)} direct scores, "
        f"{sum(map(len, cv.values()))} weighted CV scores, 11 shared error cases, "
        f"and {aliases} existing alias scores against sklearn {REVISION}. "
        "Native unfitted and alias validation assertions also passed."
    )


if __name__ == "__main__":
    main()
