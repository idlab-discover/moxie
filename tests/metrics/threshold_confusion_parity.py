"""Compare native threshold confusion counts with the pinned sklearn oracle."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix_at_thresholds

from parity import REVISION, compare, native_output, verify_oracle


def reference_cases():
    output = {}

    def record(name, target, scores, **kwargs):
        arrays = confusion_matrix_at_thresholds(target, scores, **kwargs)
        count_dtype = np.float64 if "sample_weight" in kwargs else scores.dtype
        for field, values in zip(("tns", "fps", "fns", "tps", "thresholds"), arrays):
            assert values.ndim == 1
            assert values.dtype == (scores.dtype if field == "thresholds" else count_dtype)
            output[f"{name}_{field}"] = values

    truth = np.array([0, 0, 1, 1])[:, None]
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    record("binary", truth, scores)
    record("one_class", [-1] * 4, scores)
    record("absent_label", truth.ravel(), scores, pos_label=2)
    record("multiclass", [0, 2, 1, 2], scores, pos_label=2)
    backing = np.array([0.1, 0.4, 0.4, 0.8], dtype=np.float32)
    weights = np.array([0, 2.25, -0.5, 1.25])
    labels = np.array(["a", "β", "a", "β"])
    record("float32", labels, backing[::-1, None], pos_label="β")
    record(
        "weighted_float32", labels, backing[::-1, None], pos_label="β",
        sample_weight=weights[::-1],
    )
    record("string_target", labels[:, None], scores, pos_label="a")
    record("weighted_string_target", labels[:, None], scores, pos_label="a", sample_weight=weights)
    # Explicit None selects the native Float64 count overload. This small
    # input has counts that are representable in both dtypes.
    record("explicit_none", truth, backing)
    record(
        "stable_ties", [0, 1, 1, 1, 0], np.array([0.9, 0.8, 0.8, 0.8, 0.1]),
        sample_weight=[1, 1e16, -1e16, 1, 3],
    )
    return output


def check_rejections():
    truth = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]
    cases = [
        ([0, 2, 1, 2], scores, {}, ValueError),
        (["a", "β", "a", "β"], scores, {}, ValueError),
        ([0, 1], scores, {}, ValueError),
        (truth, [[0, 0], [0, 0]], {}, ValueError),
        (truth, [0, 1, np.nan, 1], {}, ValueError),
        (truth, scores, {"sample_weight": [0] * 4}, ValueError),
        (truth, scores, {"sample_weight": [1] * 3}, ValueError),
        (truth, scores, {"sample_weight": [1, 1, np.inf, 1]}, ValueError),
        ([0, 0.5, 1, 2], scores, {"pos_label": 1}, ValueError),
        ([], [], {"pos_label": 1}, IndexError),
        ([["a", "b"], ["a", "b"]], scores, {"pos_label": "a"}, ValueError),
    ]
    for target, response, kwargs, error in cases:
        with np.testing.assert_raises(error):
            confusion_matrix_at_thresholds(target, response, **kwargs)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    verify_oracle(ranking=True)
    expected = reference_cases()
    compare(native_output(args.native, expected_warnings=[]), expected)
    print(
        f"Matched {len(expected)} threshold vectors and {sum(map(len, expected.values()))} "
        f"values against sklearn {REVISION}. Checked {check_rejections()} rejection cases."
    )


if __name__ == "__main__":
    main()
