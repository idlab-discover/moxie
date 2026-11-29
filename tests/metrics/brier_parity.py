"""Compare dense Brier loss and skill score to the pinned scikit-learn checkout."""
import argparse
from pathlib import Path
import warnings

import numpy as np
from sklearn.metrics import brier_score_loss as brier, d2_brier_score as d2

from parity import REVISION, native_output, verify_oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(log_loss=True)

    truth = [0, 1, 0]
    binary = np.array([0.1, 0.7, 0.2])
    column = binary[:, None]
    weights = np.array([0.5, 2, 1])
    matrix = np.array([[0.2, 0.7, 0.1], [0.6, 0.2, 0.2], [0.6, 0.1, 0.3]])
    multiclass = [1, 0, 2]
    indicator = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0]])
    binary32 = binary.astype(np.float32)
    strings = np.array(["ant", "zebra", "ant"])[:, None]
    unnormalized = [[0.2, 0.6], [0.3, 0.6], [0.1, 0.1]]
    zeros = np.zeros(3)
    signed = [-0.5, 2, 1]
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        expected = {
            "binary": [
                brier(truth, binary), brier(truth, column, scale_by_half=False),
                d2(truth, column),
            ],
            "nonstandard": [
                brier([-2, 0, -2], binary),
                d2([7, 8, 7], binary, pos_label=7, labels=[1]),
            ],
            "multiclass": [
                brier(multiclass, matrix, sample_weight=weights),
                brier(multiclass, matrix, scale_by_half=True),
                d2(multiclass, matrix, sample_weight=weights),
            ],
            "explicit": [
                brier(np.array([-0.0, 1, 0])[:, None], matrix, labels=[-0.0, 2, 1], pos_label=2)
            ],
            "strings": [
                brier(strings, binary, pos_label="ant"), d2(strings, binary, pos_label="zebra"),
                d2(["elm", "ant", "zebra"], matrix),
            ],
            "strided": [
                brier([2, 0, 1], matrix[::-1, ::-1], sample_weight=weights[::-1]),
                d2([2, 0, 1], matrix[::-1, ::-1], sample_weight=weights[::-1]),
            ],
            "indicator": [brier(indicator, matrix), d2(indicator, matrix)],
            "float32": [brier(truth, binary32), d2(truth, binary32)],
            "signed": [brier(truth, binary, sample_weight=signed), d2(truth, binary, sample_weight=signed)],
            "baseline": [d2(truth, [4 / 7] * 3, sample_weight=weights)],
            "unnormalized": [brier(truth, unnormalized), d2(truth, unnormalized)],
            "constant": [d2([0] * 3, binary), d2([0] * 3, zeros)],
            "undefined": [d2([1], [0.5]), d2([], [])],
        }
    expected_warnings = [f"{w.category.__name__}: {w.message}" for w in recorded]
    assert len(expected_warnings) == 7, expected_warnings
    assert "ordered lexicographically" in expected_warnings[0]
    expected_warnings[0] = "UserWarning: Brier loss assumes labels are ordered lexicographically."
    actual = native_output(args.native, expected_warnings)
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        # Float32 complements use input precision. The native reductions widen to Float64.
        atol = 2e-7 if key == "float32" else 1e-14
        np.testing.assert_allclose(actual[key], values, rtol=0, atol=atol, err_msg=key)

    errors = [
        (brier, ["ant", "zebra", "ant"], binary, {}),
        (d2, multiclass, column, {}),
        (brier, truth, matrix, {}),
        (d2, [0] * 3, unnormalized, {}),
        (brier, truth, matrix, {"labels": [0, 2, 2]}),
        (brier, truth, matrix, {"labels": [0, 2, 3]}),
        (d2, indicator, matrix, {"labels": [0, 1, 2]}),
        (brier, [0.1, 1, 0], binary, {}),
        (brier, truth, [0, 0.5, 1.01], {}),
        (brier, truth, [0, 0.5, -0.01], {}),
        (d2, truth, [0, 0.5, np.nan], {}),
        (d2, truth, [0, 0.5, np.inf], {}),
        (d2, [0, 1], binary, {}),
        (brier, truth, binary, {"sample_weight": column}),
        (brier, truth, binary, {"sample_weight": zeros}),
        (d2, truth, binary, {"sample_weight": [1, -1, 0]}),
    ]
    for index, (metric, target, prediction, kwargs) in enumerate(errors):
        error = ZeroDivisionError if index == len(errors) - 1 else ValueError
        with np.testing.assert_raises(error):
            metric(target, prediction, **kwargs)
    print(
        f"Matched {sum(map(len, expected.values()))} Brier outputs, "
        f"{len(errors)} errors and {len(recorded)} warnings against sklearn {REVISION}."
    )


if __name__ == "__main__":
    main()
