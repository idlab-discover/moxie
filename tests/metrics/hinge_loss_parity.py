"""Compare dense hinge loss and validation to pinned scikit-learn."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import hinge_loss

from parity import REVISION, compare, native_output, verify_oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(log_loss=True)

    binary = [0, 2, 2, 0]
    decision = np.array([-8.5, 0.5, 1.5, -0.3])
    weights = np.array([1, 2, 0, 4], dtype=float)
    scores = np.array([[1, 0, -1], [2, 3, 4], [1, 1, 1], [3, 0, -1]], np.float32)
    multiclass = np.array([-0.0, 4, 2, 0])[:, None]
    extreme = np.array([2**63 - 2, 2**63 - 1, 2**63 - 1, 2**63 - 2])[:, None]
    backing = np.array([[1, 2, 1, 3], [0, 3, 1, 0], [-1, 4, 1, -1]], dtype=float)
    large_decisions = np.array([[2**53, 2**53 + 1, 0], [1, 1, 1], [0, 0, 1]])
    expected = {
        "binary": [hinge_loss(binary, decision)],
        "weighted": [hinge_loss(binary, decision, sample_weight=weights)],
        "string_column": [hinge_loss(["no", "yes", "yes", "no"], decision.astype(np.float32)[:, None])],
        "int64_labels": [hinge_loss(extreme, decision)],
        "singleton": [hinge_loss([2] * 4, decision, labels=[0, 2])],
        "integer_decisions": [hinge_loss(binary, [-3, 1, 0, 1])],
        "integer_margin": [hinge_loss([0, 1, 2], large_decisions)],
        "multiclass_f32": [hinge_loss(multiclass, scores)],
        "explicit_labels": [hinge_loss([-0.0, 4, 4, 0], scores, labels=[4, 0, 2, 4], sample_weight=weights)],
        "strided": [hinge_loss(["é", "a", "β", "a"], backing.T[::-1], sample_weight=weights[::-1])],
        "signed": [hinge_loss(binary, decision, sample_weight=[1, -2, 0, 4])],
    }
    invalid = [
        ([0], decision, {}),
        ([], [], {}),
        (binary, np.zeros((4, 1, 1)), {}),
        (multiclass, decision, {}),
        (binary, scores, {}),
        (binary, scores, {"labels": [0, 1, 3]}),
        (binary, [0, np.inf, 0, 0], {}),
        (multiclass, np.full((4, 3), np.nan), {}),
        (binary, decision, {"sample_weight": np.zeros((4, 1))}),
        (binary, decision, {"sample_weight": [1, -1, 0, 0]}),
        (binary, decision, {"sample_weight": [0, 0, 0, 0]}),
    ]
    for truth, values, options in invalid:
        with np.testing.assert_raises((ValueError, TypeError, ZeroDivisionError)):
            hinge_loss(truth, values, **options)
    compare(native_output(args.native, expected_warnings=[]), expected)
    print(f"Matched {len(expected)} hinge losses and {len(invalid)} rejection cases against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
