"""Compare the native precomputed hierarchy to the scikit-learn HDBSCAN kernels."""

import json
from pathlib import Path
import platform
import subprocess
import sys
import warnings

import numpy as np
import scipy
from scipy.spatial.distance import cdist
import sklearn
from sklearn.cluster._hdbscan.hdbscan import _hdbscan_brute


FAMILY = Path(__file__).resolve().parent
BUILD = FAMILY / "builds"
DRIVER = BUILD / "hdbscan_hierarchy_driver"


def run_native(distances, min_samples, alpha, layout):
    command = [
        DRIVER, distances.dtype.itemsize * 8, *distances.shape, min_samples,
        alpha, layout, *distances.ravel(),
    ]
    return subprocess.run(list(map(str, command)), capture_output=True, text=True)


def main():
    rng = np.random.default_rng(26)
    samples = rng.normal(size=(19, 3))
    tied = np.arange(37, dtype=float)[rng.permutation(37)] % 13
    missing = np.array([[0, 1, np.inf, np.inf], [1, 0, np.inf, np.inf],
                        [np.inf, np.inf, 0, 2], [np.inf, np.inf, 2, 0]])
    large = rng.integers(0, 40, size=259)
    cases = {
        "two": np.array([[0, 5], [5, 0]]),
        "euclidean": cdist(samples, samples),
        "tied": abs(tied[:, None] - tied),
        "duplicates": np.zeros((7, 7)),
        "missing_pairs": missing,
        "near_symmetric": np.array([[0, 1, 7], [1 + 5e-8, 0, 2], [7, 2, 0]]),
        "large_ties": abs(large[:, None] - large),
    }
    checked = []
    for dtype in (np.float32, np.float64):
        for case, data in cases.items():
            matrix = data.astype(dtype)
            for min_samples in sorted({1, min(3, len(matrix)), len(matrix)}):
                for alpha in (0.75, 1.0, 2.5):
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="The minimum spanning tree contains")
                        expected = _hdbscan_brute(
                            matrix.astype(np.float64), min_samples, alpha,
                            metric="precomputed", copy=True, metric_params={},
                        )
                    layouts = ("contiguous", "strided") if case != "large_ties" else ("contiguous",)
                    for layout in layouts:
                        result = run_native(matrix, min_samples, alpha, layout)
                        context = (dtype.__name__, case, min_samples, alpha, layout)
                        if result.returncode:
                            raise AssertionError((context, result.stderr))
                        actual = np.loadtxt(result.stdout.splitlines(), ndmin=2)
                        np.testing.assert_array_equal(actual[:, 0], expected["left_node"], err_msg=str(context))
                        np.testing.assert_array_equal(actual[:, 1], expected["right_node"], err_msg=str(context))
                        np.testing.assert_allclose(
                            actual[:, 2], expected["value"], rtol=2e-12, atol=0, err_msg=str(context)
                        )
                        checked.append(context)

    invalid = (
        (np.zeros((2, 3)), 1, 1, "contiguous", "square"),
        (np.zeros((2, 2)), 1, 1, "flat", "rank-2"),
        (np.zeros((0, 0)), 1, 1, "contiguous", "nonempty"),
        (np.zeros((1, 1)), 1, 1, "contiguous", "more than one sample"),
        (np.zeros((2, 2)), 0, 1, "contiguous", "min_samples"),
        (np.zeros((2, 2)), 3, 1, "contiguous", "min_samples"),
        (np.zeros((2, 2)), 1, 0, "contiguous", "alpha"),
        (np.zeros((2, 2)), 1, np.inf, "contiguous", "alpha"),
        (np.array([[0, np.nan], [np.nan, 0]]), 1, 1, "contiguous", "NaN"),
        (np.array([[0, np.inf], [0, 0]]), 1, 1, "contiguous", "symmetric"),
        (np.array([[0, 1], [2, 0]]), 1, 1, "contiguous", "symmetric"),
    )
    for dtype in (np.float32, np.float64):
        for matrix, min_samples, alpha, layout, error in invalid:
            result = run_native(matrix.astype(dtype), min_samples, alpha, layout)
            output = result.stdout + result.stderr
            if not result.returncode or "ValueError:" not in output or error not in output:
                raise AssertionError((dtype, error, result.returncode, output))

    receipt = {
        "sklearn": sklearn.__version__,
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "seed": 26,
        "flags": ["-O3", "--fp-mode=contract=off"],
        "cases": checked,
        "invalid_cases": 2 * len(invalid),
    }
    (BUILD / "hdbscan-hierarchy-parity.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PASS: {len(checked)} sklearn hierarchy comparisons and {2 * len(invalid)} rejection cases")


if __name__ == "__main__":
    main()
