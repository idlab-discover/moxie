"""Compare dense Matthews correlation to the pinned scikit-learn implementation."""

import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn.metrics import matthews_corrcoef

from parity import REVISION, compare, native_output, verify_oracle


def reference_scores():
    truth = [0, 0, 1, 1, 2, 2, 3]
    predicted = [2, 2, 0, 0, 1, 1, 3]
    weights = np.array([0, 2.5, 1, 2, 2, 1, 4])[::-1]
    text = ["a", "Ω", "é", "Ω"]
    estimates = ["é", "Ω", "", "Ω"]
    column = np.array([-0.0, 3, 0.0], dtype=np.float32)[:, None]
    strided = np.array([3, 99, -0.0, 99, 0.0], dtype=np.float32)[::-2]
    extremes = np.array([2**63 - 2, 2**63 - 1], dtype=np.int64)
    rows = np.arange(70000)
    cases = {
        "multiclass": (truth, predicted, None),
        "weighted": (truth, predicted, weights),
        "inverse": ([0, 0, 1, 1], [1, 1, 0, 0], None),
        "constant_prediction": ([0, 0, 1, 1], [0, 0, 0, 0], None),
        "single_class": ([2, 2], [2, 2], None),
        "zero_weight_class": ([0, 1, 2], [1, 0, 2], [1.0, 1.0, 0.0]),
        "signed_zero_total": ([0, 1], [0, 1], [1.0, -1.0]),
        "signed_negative_variance": ([0, 0, 1], [0, 1, 0], [2.0, -1.0, 1.0]),
        "string_list": (text, estimates, None),
        "string_column": (np.array(text)[:, None], estimates, None),
        "float32_strided_column": (column, strided, None),
        "int64_labels": (extremes, extremes[::-1], None),
        "large_counts": (rows % 2, (rows + (rows % 7 == 0)) % 2, None),
    }
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        expected = {
            name: [matthews_corrcoef(y, pred, sample_weight=weight)]
            for name, (y, pred, weight) in cases.items()
        }
    np.testing.assert_equal(
        [warning.category.__name__ for warning in recorded], ["UserWarning", "RuntimeWarning"]
    )
    return expected


def check_errors():
    truth, predicted = [0, 1], [1, 0]
    multilabel = [[1, 0], [1, 1]]
    continuous = [0.5, 1.5]
    cases = [
        ([], [], None),
        (truth, [1], None),
        (truth, predicted, [[1.0], [1.0]]),
        (truth, predicted, [1.0]),
        (truth, predicted, [0.0, 0.0]),
        (truth, predicted, [1.0, np.inf]),
        (multilabel, multilabel, None),
        (continuous, continuous, None),
    ]
    for y, pred, weight in cases:
        with np.testing.assert_raises(ValueError):
            matthews_corrcoef(y, pred, sample_weight=weight)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle(log_loss=True)
    expected = reference_scores()
    compare(
        native_output(args.executable, ["UserWarning: a single label was found in y_true and y_pred"]),
        expected,
    )
    print(
        f"Matched {len(expected)} Matthews coefficients, {check_errors()} error cases, "
        f"and the single-label warning category against scikit-learn {REVISION}. "
        "Native high-cardinality check passed."
    )


if __name__ == "__main__":
    main()
