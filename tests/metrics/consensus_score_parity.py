"""Compare native dense consensus scores with pinned scikit-learn."""

import argparse
from inspect import getfile, unwrap
from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn.cluster import SpectralCoclustering
from sklearn.metrics import consensus_score

from parity import REVISION, ROOT, native_output


def verify_oracle():
    reference = ROOT.parent / "scikit-learn"
    for path, function in (
        ("metrics/cluster/_bicluster.py", consensus_score),
        ("cluster/_bicluster.py", SpectralCoclustering),
    ):
        pinned = subprocess.check_output(
            ["git", "-C", reference, "show", f"{REVISION}:sklearn/{path}"]
        )
        assert Path(getfile(unwrap(function))).read_bytes() == pinned, path


def score_matrix(scores):
    # Supply a row identifier per bicluster so the callback can address the score.
    a = (np.arange(scores.shape[0])[:, None], np.ones((scores.shape[0], 1)))
    b = (np.arange(scores.shape[1])[:, None], np.ones((scores.shape[1], 1)))
    return consensus_score(a, b, similarity=lambda ar, ac, br, bc: scores[ar[0], br[0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle()
    actual = native_output(args.executable, expected_warnings=[])

    rows = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]], dtype=bool)
    columns = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 1]], dtype=bool)
    a = (rows, columns)
    subset = (rows[:0:-1], columns[:0:-1])
    mixed = (
        np.array([[1, 0, 0, 0], [0, 1, 1, 1]], dtype=np.int32),
        np.array([[0, 1, 0], [0, 1, 1]], dtype=np.float32),
    )
    empty_bicluster = (np.zeros((1, 4), dtype=bool), np.zeros((1, 3), dtype=bool))
    expected = {
        "self": consensus_score(a, a),
        "subset": consensus_score(a, subset),
        "subset_reversed": consensus_score(subset, a),
        "strides": consensus_score((rows[:, ::-1], columns[:, ::-1]), mixed),
        "mixed": consensus_score(a, mixed),
        "mixed_reverse": consensus_score(mixed, a),
        "greedy_trap": score_matrix(np.array([[9.0, 8.0], [8.0, 0.0]])),
        "extreme_cost_range": score_matrix(np.array([[1e308, -1e308], [1e308, -1e308]])),
        "forbidden_edges": score_matrix(np.array([[1.0, -np.inf], [-np.inf, 4.0]])),
        "empty_overlap": consensus_score(a, empty_bicluster),
    }
    for a_count in range(1, 9):
        for b_count in range(1, 10):
            i, j = np.indices((a_count, b_count))
            code = 67 * (i + 1) + 151 * (j + 1) + 131 * a_count + 37 * b_count
            scores = (code**3 % 1009 - 500) / 127.0
            expected[f"assignment_{a_count}_{b_count}"] = score_matrix(scores)

    X = [[8, 9, 1, 1], [10, 8, 1, 2], [1, 1, 9, 10], [2, 1, 8, 9]]
    truth = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
    fitted = SpectralCoclustering(n_clusters=2, random_state=0).fit(X)
    expected["fitted"] = consensus_score(fitted.biclusters_, (truth, truth))
    assert expected["fitted"] == 1.0

    # Scalar Float64 accumulation and assignment tie order can affect rounding.
    for name, value in expected.items():
        tolerance = 2e-8 if name in {"mixed", "mixed_reverse", "strides"} else 1e-14
        np.testing.assert_allclose(actual.pop(name), [value], rtol=tolerance, atol=tolerance,
                                   err_msg=name)

    invalid = [
        (a, a, {"similarity": "unknown"}),
        (a, (subset[0], columns), {}),
        (a, (columns, columns), {}),
        (a, (rows[:0], columns[:0]), {}),
        (a, (mixed[0], [[0, 1, 0], [0, np.nan, 1]]), {}),
        (empty_bicluster, empty_bicluster, {}),
    ]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "invalid value encountered in scalar divide",
                                category=RuntimeWarning)
        for a_invalid, b_invalid, options in invalid:
            with np.testing.assert_raises(ValueError):
                consensus_score(a_invalid, b_invalid, **options)
    for bad in (-np.inf, np.inf, np.nan):
        with np.testing.assert_raises(ValueError):
            score_matrix(np.array([[1.0, -np.inf], [-np.inf, bad]]))
    # The native API also rejects rank-one membership matrices.
    assert actual.pop("error_checks") == [len(invalid) + 3 + 1]
    assert not actual
    print(f"Matched {len(expected)} scores and {len(invalid) + 3} errors against sklearn "
          f"{REVISION}. Passed the native rank-two contract.")


if __name__ == "__main__":
    main()
