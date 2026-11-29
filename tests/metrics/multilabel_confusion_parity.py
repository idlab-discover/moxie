"""Compare dense multilabel confusion matrices with pinned scikit-learn."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import multilabel_confusion_matrix

from parity import REVISION, compare, native_output, verify_oracle


def expected_matrices():
    truth = [0, 1, 2, 0, 1, 2]
    predicted = [0, 0, 1, 2, 1, 2]
    order = [2, 9, 0, 2]
    weights = np.array([4, 0, 1.5, 2, -1, 3])
    left = ["é", "a", "β", "é", "a", "β"]
    right = ["é", "é", "a", "β", "a", "β"]
    column = np.array(left)[:, None]
    large = [2**63 - 2, 2**63 - 1]
    matrix = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]])
    estimates = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]])
    selection = dict(labels=[2, 0, 2], sample_weight=[2.5, -0.5, 0])
    cases = {
        "multiclass": (truth, predicted, {}),
        "selected": (truth, predicted, dict(labels=order)),
        "weighted": (truth, predicted, dict(labels=order, sample_weight=weights[::-1])),
        "no_matches": ([0, 1], [1, 0], {}),
        "absent_only": (truth, predicted, dict(labels=[9])),
        "empty_labels": (truth, predicted, dict(labels=[])),
        "explicit_none": (truth, predicted, dict(sample_weight=None)),
        "strings": (left, right, {}),
        "string_target": (column, right, {}),
        "weighted_strings": (
            column, right, dict(labels=["β", "a", "absent"], sample_weight=weights),
        ),
        "int64_labels": (large, [large[0], large[0]], {}),
        "float_column": (
            np.array([0, 1, 2, -0.0, 1, 2], np.float32)[:, None],
            np.array(predicted, np.float32),
            dict(labels=[2, -0.0]),
        ),
        "indicators": (matrix, estimates, {}),
        "samplewise": (matrix, estimates, dict(samplewise=True)),
        "weighted_indicators": (matrix[::-1, ::-1], estimates, selection),
        "weighted_samplewise": (matrix[::-1, ::-1], estimates, dict(samplewise=True, **selection)),
        "no_columns": (matrix, estimates, dict(labels=[])),
        "empty_samplewise": (matrix, estimates, dict(labels=[], samplewise=True)),
    }
    results = {}
    for name, (actual, guess, options) in cases.items():
        result = multilabel_confusion_matrix(actual, guess, **options)
        assert result.shape[1:] == (2, 2)
        results[name] = [len(result), *result.ravel()]
    return results


def reference_errors():
    matrix = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]])
    cases = [
        ([], [], {}),
        ([0, 1, 2], [0, 1], {}),
        ([0, 1], [0, 1], dict(samplewise=True)),
        (matrix, [0, 1, 0], {}),
        (matrix, matrix[:, :2], {}),
        (matrix, matrix, dict(labels=[-1])),
        (matrix, matrix, dict(labels=[3])),
        (matrix, matrix, dict(sample_weight=[1, 2])),
        (matrix, matrix, dict(sample_weight=[[1], [2], [3]])),
        (matrix, matrix, dict(sample_weight=[0, 0, 0])),
        (matrix, matrix, dict(sample_weight=[1, np.nan, 2])),
        ([0.5, 1.5], [0.5, 1.5], {}),
    ]
    for truth, predicted, kwargs in cases:
        with np.testing.assert_raises(ValueError):
            multilabel_confusion_matrix(truth, predicted, **kwargs)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(log_loss=True)  # Also checks the shared LabelEncoder source.
    matrices = expected_matrices()
    compare(native_output(args.native, expected_warnings=[]), matrices)
    cells = sum(len(values) - 1 for values in matrices.values())
    print(
        f"Matched {len(matrices)} output shapes, {cells} cells and {reference_errors()} "
        f"rejection cases against sklearn {REVISION}."
    )


if __name__ == "__main__":
    main()
