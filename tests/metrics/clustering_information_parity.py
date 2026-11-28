"""Compare dense clustering information metrics with the pinned sklearn build."""

import argparse
from pathlib import Path
import warnings

import numpy as np
import sklearn
from sklearn.metrics.cluster import (
    adjusted_mutual_info_score,
    contingency_matrix,
    entropy,
    expected_mutual_information,
    homogeneity_completeness_v_measure,
    mutual_info_score,
    normalized_mutual_info_score,
    v_measure_score,
)

from parity import REVISION, compare, cv_scores, native_output, verify_oracle


def cases():
    a = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    b = [1, 1, 1, 1, 2, 1, 2, 2, 2, 2, 3, 1, 3, 3, 3, 2, 2]
    joined = [0, 0, 0, 0]
    half = [0, 0, 1, 1]
    independent = [0, 1, 0, 1]
    distinct = [0, 1, 2, 3]
    labels = {
        "reference": (a, b),
        "reverse": (b, a),
        "empty": ([], []),
        "joined": (joined, joined),
        "constant": (joined, half),
        "independent": (half, independent),
        "same": (half, half),
        "distinct": (distinct, distinct),
        "mixed": (["é", "a", "a", "z", "z", "z", "z"], [50, 50, 50, 50, -4, -4, -4]),
        "split": ([0, 0, 0, 1, 1, 1], [0, 0, 1, 2, 2, 3]),
        "skewed": ([0, 0, 0, 0, 0, 0, 0, 1], [2, 2, 2, 2, 2, 2, 3, 2]),
        "repeated": (np.tile(a, 110), np.tile(b, 110)),
        "strided": (np.tile(a, 110).astype(np.float32), np.tile(b, 110)),
    }
    result = {}
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        for name, (truth, prediction) in labels.items():
            result[name] = [
                entropy(truth),
                entropy(prediction),
                *homogeneity_completeness_v_measure(truth, prediction, beta=2.5),
                v_measure_score(truth, prediction),
            ]
            if name != "empty":
                result[f"{name}_mi"] = [mutual_info_score(truth, prediction)]
            for method in ("min", "geometric", "arithmetic", "max"):
                result[f"{name}_{method}"] = [
                    normalized_mutual_info_score(truth, prediction, average_method=method),
                    adjusted_mutual_info_score(truth, prediction, average_method=method),
                ]
    assert len(recorded) == 2 * len(labels)
    assert all("entropy" in str(w.message) and w.category is FutureWarning for w in recorded)

    matrices = {
        "matrix": contingency_matrix(a, b),
        "strided_matrix": np.array([[12, 0, 1], [2, 0, 3]], dtype=np.int64),
        "constant_matrix": contingency_matrix(joined, independent),
        "overflow_reference": np.array([[70_000]], dtype=np.int64),
    }
    for name, matrix in matrices.items():
        # The Cython reference takes log(0) for zero-count margins.
        with np.errstate(divide="ignore"):
            result[name] = [
                mutual_info_score(None, None, contingency=matrix),
                expected_mutual_information(matrix, matrix.sum()),
            ]
    result["beta_zero"] = [v_measure_score(a, b, beta=0.0)]
    rows = np.arange(100_000)
    for name, prediction in (("many_clusters", rows % 2), ("dispersed", rows)):
        result[name] = [
            mutual_info_score(rows, prediction),
            normalized_mutual_info_score(rows, prediction),
        ]
    return result, len(recorded)


def check_errors():
    checks = [
        (ValueError, lambda: mutual_info_score([], [])),
        (ValueError, lambda: mutual_info_score([0, 0], [])),
        (ValueError, lambda: adjusted_mutual_info_score([np.nan], [0])),
        (ValueError, lambda: normalized_mutual_info_score([0], [0], average_method="mean")),
        (ValueError, lambda: v_measure_score([0], [0], beta=np.inf)),
        (ZeroDivisionError, lambda: v_measure_score([0, 0], [0, 1], beta=0.0)),
        (ValueError, lambda: mutual_info_score(None, None, contingency=np.array([0]))),
    ]
    for error, operation in checks:
        with np.testing.assert_raises(error):
            operation()
    return len(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    verify_oracle()
    verify_oracle(clustering=True)
    expected, warnings_count = cases()
    actual = native_output(args.executable, expected_warnings=[])
    np.testing.assert_equal(actual.pop("error_checks"), [10])
    np.testing.assert_equal(set(actual), set(expected))
    for name, values in expected.items():
        # The reference's log-factorial subtraction loses extra precision as
        # counts grow. Give that calculation room on the repeated fixture.
        atol = 5e-12 if name.startswith(("repeated", "strided_")) or name == "strided" else 1e-13
        np.testing.assert_allclose(actual[name], values, atol=atol, rtol=0, err_msg=name)

    scored = native_output(args.scorer, expected_warnings=[])["cv_ami"]
    compare({"cv_ami": scored}, {"cv_ami": cv_scores(adjusted_mutual_info_score, weighted=False)})
    print(
        f"sklearn {sklearn.__version__} ({REVISION}): "
        f"{sum(map(len, expected.values()))} values, {check_errors()} shared errors, "
        f"4 native contingency checks, {warnings_count} oracle-only deprecations, "
        "and 3 typed CV scores"
    )


if __name__ == "__main__":
    main()
