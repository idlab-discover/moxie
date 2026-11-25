"""Compare dense cluster contingency and pair scores with pinned sklearn."""

import argparse
from pathlib import Path
import warnings

import numpy as np
import sklearn
from sklearn.metrics.cluster import (
    adjusted_rand_score,
    contingency_matrix,
    fowlkes_mallows_score,
    pair_confusion_matrix,
    rand_score,
)

from parity import REVISION, compare, cv_scores, native_output, verify_oracle

PAIR_METRICS = (pair_confusion_matrix, rand_score, adjusted_rand_score, fowlkes_mallows_score)


def cases():
    single = [-2]
    distinct = [40, 30, 20, 10]
    joined = [9, 9, 9, 9]
    names = ["z", "a", "z", "é"]
    clusters = [17, -3, -3, -3]
    rows = np.arange(100_000)
    labels = {
        "merge": ([0, 0, 1, 2], [0, 0, 1, 1]),
        "split": ([0, 0, 1, 1], [0, 0, 1, 2]),
        "separate": (distinct, distinct),
        "joined": (joined, joined),
        "opposite": (joined, distinct),
        "negative_ari": ([0, 0, 1, 1], [0, 1, 0, 1]),
        "single": (single, single),
        "empty": ([], []),
        "mixed": (names, clusters),
        "string_target": (names, names),
        "strided": (
            np.array([0, 2.5, 0, -0.0, 0, 0, 0, 2.5], dtype=np.float32)[7::-2],
            np.array([0, 0, 0.25, 0, 0, 0, 0.25, 0, 0])[2::2],
        ),
        "large": (rows % 2, (rows // 3) % 2),
        "many_clusters": (rows, rows),
    }
    result = {}
    for name, (truth, prediction) in labels.items():
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            values = [metric(truth, prediction) for metric in PAIR_METRICS]
        if name == "strided":
            assert len(recorded) == 4
            assert all("expects discrete values" in str(w.message) for w in recorded)
        else:
            assert not recorded
        result[name] = [*values[0].ravel(), *values[1:]]
    for prefix, matrix in (
        ("counts", contingency_matrix(names, clusters)),
        ("shifted", contingency_matrix(names, clusters, eps=0.125)),
    ):
        for i, row in enumerate(matrix):
            result[f"{prefix}_{i}"] = row
    result["empty_counts"] = contingency_matrix([], []).shape
    result["empty_shifted"] = contingency_matrix([], [], eps=0.125).shape
    return result


def error_checks():
    matrix = np.zeros((4, 1), dtype=np.int64)
    truth = [0, 0, 1, 2]
    prediction = [0, 0, 1, 1]
    invalid_calls = [
        (metric, args, {})
        for metric in PAIR_METRICS
        for args in ((truth, [-2]), (matrix, prediction), (truth, matrix), ([np.nan], [-2]))
    ]
    invalid_calls.extend(
        (
            (adjusted_rand_score, ([-2], [np.inf]), {}),
            (adjusted_rand_score, (np.array([["z"], ["a"], ["z"], ["é"]]), truth), {}),
            (contingency_matrix, (truth, [-2]), {}),
            (contingency_matrix, (truth, truth), {"eps": -0.125}),
            (contingency_matrix, (truth, truth), {"eps": np.nan}),
        )
    )
    for metric, args, kwargs in invalid_calls:
        try:
            metric(*args, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"Oracle accepted invalid input for {metric.__name__}")
    return len(invalid_calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    verify_oracle(clustering=True)
    expected = cases()
    actual = native_output(args.executable, expected_warnings=[])
    np.testing.assert_equal(actual.pop("error_checks"), [24])
    compare(actual, expected)
    for name in actual:
        if name in ("empty_counts", "empty_shifted") or name.startswith("counts_"):
            np.testing.assert_array_equal(actual[name], expected[name])
        elif len(actual[name]) == 7:
            np.testing.assert_array_equal(actual[name][:4], expected[name][:4])
    scored = native_output(args.scorer, expected_warnings=[])["cv_ari"]
    compare({"cv_ari": scored}, {"cv_ari": cv_scores(adjusted_rand_score, weighted=False)})
    print(
        f"sklearn {sklearn.__version__} ({REVISION}): "
        f"{sum(map(len, expected.values()))} values, "
        f"{error_checks()} shared errors, 3 native contingency label-validation checks, "
        "4 oracle-only warnings and 3 typed CV scores"
    )


if __name__ == "__main__":
    main()
