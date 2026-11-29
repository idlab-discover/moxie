"""Compare dense D² log loss to the pinned scikit-learn implementation."""
import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn.metrics import d2_log_loss_score

from parity import REVISION, native_output, verify_oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(log_loss=True)

    score = d2_log_loss_score
    truth = [0, 1, 0]
    binary = np.array([0.1, 0.7, 0.2])
    column = binary[:, None]
    weights = np.array([0.5, 2.0, 1.0])
    multiclass = np.array([[0.2, 0.7, 0.1], [0.6, 0.2, 0.2], [0.6, 0.1, 0.3]])
    zeros = np.zeros(3)
    zeros32 = zeros.astype(np.float32)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        expected = {
            "binary": [score(truth, binary), score(truth, column)],
            "weighted": [score(truth, binary, sample_weight=weights)],
            "baseline": [score(truth, [4 / 7] * 3, sample_weight=weights)],
            "perfect": [score(truth, [0.0, 1.0, 0.0])],
            "signed": [score([0, 1, 1], binary, sample_weight=[-2.0, 1.0, 2.0])],
            "strings": [score(["z", "a", "z"], binary)],
            "string_target": [score(np.array(["a", "z", "a"])[:, None], column)],
            "float32": [score(truth, zeros32)],
            "one_class": [score([0, 0, 0], zeros, labels=[0, 1])],
            "one_class32": [score([0, 0, 0], zeros32, labels=[0, 1])],
            "missing_class": [score(truth, multiclass, labels=[0, 2, 1])],
            "strided": [score([2, 1, 0], multiclass[::-1, ::-1], sample_weight=weights[::-1])],
            "indicator": [score([[1, 1], [0, 0], [0, 1]], column, sample_weight=weights)],
            "unnormalized": [score(truth, [[0.2, 0.6], [0.3, 0.6], [0.1, 0.1]])],
            "single": [score([0], [0.5])],
            "empty": [score([], [])],
        }
    undefined = "UndefinedMetricWarning: D^2 score is not well-defined with less than two samples."
    actual = native_output(
        args.native,
        [
            "UserWarning: log_loss assumes labels are ordered lexicographically.",
            "UserWarning: The y_prob values do not sum to one. Make sure to pass probabilities.",
            undefined,
            undefined,
        ],
    )
    assert [item.category.__name__ for item in recorded] == [
        "UserWarning", "UserWarning", "UndefinedMetricWarning", "UndefinedMetricWarning",
    ]
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        # Float32 clipping is exact but its reference logarithm is rounded to Float32.
        rtol = 2e-7 if "32" in key else 0
        np.testing.assert_allclose(actual[key], values, rtol=rtol, atol=1e-14, err_msg=key)

    errors = [
        (ValueError, [0, 0, 0], binary, {}),
        (ValueError, truth, multiclass, {}),
        (ValueError, truth, binary, {"labels": [0, 2]}),
        (ValueError, [0, 1], binary, {}),
        (ValueError, truth, [0.0, 0.5, np.nan], {}),
        (ValueError, truth, binary, {"sample_weight": column}),
        (ValueError, truth, binary, {"sample_weight": zeros}),
        (ZeroDivisionError, truth, binary, {"sample_weight": [1.0, -1.0, 0.0]}),
        (ZeroDivisionError, np.zeros((3, 2), dtype=int), binary, {}),
    ]
    for error, y, p, kwargs in errors:
        with np.testing.assert_raises(error):
            score(y, p, **kwargs)
    print(
        f"Matched {sum(map(len, expected.values()))} D² log loss values, "
        f"{len(errors)} errors and {len(recorded)} warnings against sklearn {REVISION}."
    )


if __name__ == "__main__":
    main()
