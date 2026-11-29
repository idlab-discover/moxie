"""Compare callback evaluation at score thresholds to pinned scikit-learn."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, metric_at_thresholds

from parity import REVISION, compare, native_output, verify_oracle


def ordered_values(truth, prediction, sample_weight):
    label_code = 0.0
    for label in truth:
        label_code = 10 * label_code + label
    return label_code, np.dot(prediction, sample_weight)


def string_accuracy(truth, prediction, sample_weight=None):
    return accuracy_score(truth == "β", prediction, sample_weight=sample_weight)


def fail(truth, prediction, sample_weight=None):
    raise RuntimeError("callback failed")


def reference_cases():
    output = {}

    def record(name, truth, scores, metric=accuracy_score, **kwargs):
        values, thresholds = metric_at_thresholds(truth, scores, metric, **kwargs)
        assert values.shape[0] == len(thresholds)
        assert thresholds.ndim == 1
        assert thresholds.dtype == np.asarray(scores).dtype
        output[f"{name}_thresholds"] = thresholds
        output[f"{name}_values"] = values.ravel()

    truth = np.array([0, 0, 1, 1, 1])[:, None]
    scores = [0.1, 0.6, 0.4, 0.9, 0.4]
    weights = [1, 2, 1, 0, 2]

    record("accuracy", truth, scores)
    record("count", truth, scores, sample_weight=weights, metric_params={"normalize": False})
    record(
        "ordered",
        np.array([4.5, 3, 2, 1, 0])[::-1, None],
        np.array([0.25, 0.5, 0.5, 1, 0.75], dtype=np.float32)[::-1, None],
        ordered_values,
        sample_weight=np.array([1, -0.5, 2, 0, 1])[::-1, None],
    )
    names = np.array(["a", "a", "β", "β", "β"])
    record("strings", names, scores, string_accuracy)
    record("string_target", names[:, None], scores, string_accuracy, sample_weight=weights)
    record("list", truth.ravel().tolist(), scores, lambda y, prediction: prediction.sum())
    record("single", [1], [0.5])
    return output


def check_errors():
    truth = [0, 0, 1, 1, 1]
    scores = [0.1, 0.6, 0.4, 0.9, 0.4]
    cases = [
        (truth, scores, fail, {}, RuntimeError),
        ([0], scores, accuracy_score, {}, ValueError),
        ([], [], accuracy_score, {}, IndexError),
        (truth, np.zeros((5, 2)), accuracy_score, {}, ValueError),
        (truth, [0, 1, np.nan, 1, 0], accuracy_score, {}, ValueError),
        ([0, np.inf, 1, 1, 0], scores, ordered_values, {}, ValueError),
        (truth, scores, accuracy_score, {"sample_weight": [0, 1, np.inf, 1, 0]}, ValueError),
        (truth, scores, accuracy_score, {"sample_weight": np.zeros((5, 1))}, ValueError),
        (truth, scores, accuracy_score, {"sample_weight": [1]}, ValueError),
        (np.full((5, 2), "a"), scores, string_accuracy, {}, ValueError),
    ]
    for target, response, metric, kwargs, error in cases:
        with np.testing.assert_raises(error):
            metric_at_thresholds(target, response, metric, **kwargs)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    expected = reference_cases()
    compare(native_output(args.native, expected_warnings=[]), expected)
    print(
        f"Matched {len(expected)} threshold and metric vectors and {sum(map(len, expected.values()))} "
        f"values against sklearn {REVISION}. Checked {check_errors()} error cases."
    )


if __name__ == "__main__":
    main()
