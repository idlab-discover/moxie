"""Compare dense Jaccard scores and error categories with pinned sklearn."""

import argparse
from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn.metrics import jaccard_score

from parity import REVISION, compare, native_output, verify_oracle


def expected_scores():
    truth = [0, 1, 2, 2, 0, 3]
    predicted = [0, 2, 1, 0, 0, 2]
    labels = [3, 0, 4, 2, 0]
    weights = np.array([-0.25, 0, 4.25, 2, 1, 0.5])[::-1]
    selection = dict(labels=labels, sample_weight=weights, zero_division=1)
    expected = {
        "selected": jaccard_score(truth, predicted, average=None, **selection),
        "ordered": jaccard_score(truth, predicted, average=None),
        "empty": jaccard_score(truth, predicted, average=None, labels=[]),
    }
    for average in ("micro", "macro", "weighted"):
        expected["selected_" + average] = [
            jaccard_score(truth, predicted, average=average, **selection)
        ]
    binary = [0, 1, 1, 0, 1, 1]
    estimates = [0, 0, 1, 1, 1, 0]
    expected["binary"] = [jaccard_score(binary, estimates, sample_weight=weights)]
    expected["positive_zero"] = [
        jaccard_score(binary, estimates, pos_label=0, labels=[99], sample_weight=weights)
    ]
    expected["ignored_positive"] = [jaccard_score(binary, estimates, average="micro", pos_label=0)]
    expected["undefined_binary"] = [jaccard_score([0, 0], [0, 0])]
    expected["fallback_binary"] = [jaccard_score([0, 0], [0, 0], zero_division=1)]
    left, right = ["Ω", "cat", "Ω", "cat"], ["cat", "cat", "Ω", "Ω"]
    column = np.array(left)[:, None]
    expected["strings_binary"] = [jaccard_score(column, right, pos_label="Ω")]
    expected["strings_weighted"] = [jaccard_score(left, right, average="weighted")]
    expected["strings_selected"] = jaccard_score(
        column, right, labels=["Ω", "absent", "cat"], average=None, zero_division=1
    )
    expected["strings_ordered"] = jaccard_score(left, right, average=None)
    expected["numeric_column"] = [
        jaccard_score(
            np.array([[0], [1], [2], [0]], np.float32),
            np.array([0, 1, 0, 2], np.float32),
            average="macro",
        )
    ]

    matrix = [[1, 0, 1], [0, 0, 0], [0, 1, 0], [1, 1, 0]]
    estimates = [[1, 0, 0], [0, 0, 0], [1, 1, 0], [0, 1, 1]]
    for average in ("micro", "macro", "weighted", "samples"):
        expected["multilabel_" + average] = [
            jaccard_score(matrix, estimates, average=average, sample_weight=[2, 1, 0, 3],
                          zero_division=1)
        ]
    expected["multilabel_selected"] = jaccard_score(
        matrix, estimates, labels=[2, 0], average=None, sample_weight=[2, 1, 0, 3]
    )
    expected["samples_selected"] = [
        jaccard_score(matrix, estimates, average="samples", labels=[2, 0])
    ]
    zeros = [[0, 0], [0, 0]]
    expected["zero_support"] = [jaccard_score(zeros, zeros, average="weighted", zero_division=1)]
    return expected


def check_errors():
    matrix = [[1, 0], [0, 1]]
    for truth, predicted, kwargs, error in [
        ([0, 1, 2], [0, 1, 2], {}, ValueError),
        ([0, 1], [0, 1], {"pos_label": 2}, ValueError),
        ([0, 1], [0, 1], {"average": "samples"}, ValueError),
        ([0, 1], [0, 1], {"average": "invalid"}, ValueError),
        ([0, 1], [0, 1], {"zero_division": np.nan}, ValueError),
        ([0, 1], [1, 1], {"average": "weighted", "sample_weight": [1, -1],
                          "zero_division": 1}, ZeroDivisionError),
        (matrix, matrix, {}, ValueError),
        (matrix, matrix, {"average": None, "labels": [3]}, ValueError),
        (matrix, matrix, {"average": "samples", "sample_weight": [1, -1]}, ZeroDivisionError),
        (matrix, matrix, {"average": None, "sample_weight": [0, 0]}, ValueError),
    ]:
        with np.testing.assert_raises(error):
            jaccard_score(truth, predicted, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        expected = expected_scores()
    check_errors()
    result = subprocess.run([args.native.resolve()], text=True, capture_output=True, check=True)
    np.testing.assert_equal(
        [line.partition(":")[0] for line in result.stderr.splitlines()],
        [warning.category.__name__ for warning in recorded],
    )
    compare(native_output(args.native), expected)
    print(
        f"Matched {len(expected)} Jaccard cases, {len(recorded)} warning categories and "
        f"10 error cases against sklearn {REVISION}."
    )


if __name__ == "__main__":
    main()
