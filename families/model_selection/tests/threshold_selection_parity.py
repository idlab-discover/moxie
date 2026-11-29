"""Check threshold selection against the pinned scikit-learn reducer."""

from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
import sklearn
from sklearn.model_selection._classification_threshold import _mean_interpolated_score

ROOT = Path(__file__).resolve().parents[3]
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main(executable):
    module = "sklearn/model_selection/_classification_threshold.py"
    reference = subprocess.check_output(
        ["git", "-C", ROOT.parent / "scikit-learn", "show", f"{REVISION}:{module}"]
    )
    assert (Path(sklearn.__file__).parent.parent / module).read_bytes() == reference

    actual = defaultdict(list)
    for line in subprocess.check_output([executable], text=True).splitlines():
        key, index, value = line.split()
        assert int(index) == len(actual[key])
        actual[key].append(float(value))

    expected = {}
    for dtype in (np.float32, np.float64):
        folds = [
            np.linspace(dtype(-0.23), dtype(1.06), 4),
            np.linspace(dtype(0.12), dtype(1.35), 4),
            np.array([0.75, 0.875, 0.875, 1.5], dtype=dtype),
        ]
        grid = np.linspace(min(f.min() for f in folds), max(f.max() for f in folds), 17)
        scores = _mean_interpolated_score(
            grid, folds, [[0.7, 0.9, 0.8, 0.4], [0.75, 0.79, 0.93, 0.55], [0.25, 0.375, 0.5, 1]]
        )
        np.testing.assert_array_equal(np.asarray(actual[f"{dtype.__name__}_grid"], dtype=dtype), grid)
        expected[f"{dtype.__name__}_grid"] = grid
        expected[f"{dtype.__name__}_scores"] = scores
        expected[f"{dtype.__name__}_best"] = [np.argmax(scores)]

    for name, upper in (("mixed_narrow_bounds", 1.0), ("mixed_wide_bound", 1.35)):
        folds = [np.linspace(np.float32(-0.23), np.float32(1.06), 4), np.linspace(0.12, upper, 4)]
        grid = np.linspace(min(f.min() for f in folds), max(f.max() for f in folds), 17)
        scores = _mean_interpolated_score(grid, folds, [[0.7, 0.9, 0.8, 0.4], [0.75, 0.79, 0.93, 0.55]])
        np.testing.assert_allclose(actual[f"{name}_grid"], grid, rtol=0, atol=1e-15)
        expected[f"{name}_grid"] = grid
        expected[f"{name}_scores"] = scores
        expected[f"{name}_best"] = [np.argmax(scores)]

    nonfinite = _mean_interpolated_score(
        np.linspace(-0.25, 1.25, 7),
        [np.linspace(-0.25, 1.25, 4)],
        [[0, np.inf, np.inf, np.nan]],
    )
    expected["nonfinite_scores"] = nonfinite
    expected["nonfinite_best"] = [np.argmax(nonfinite)]
    explicit = np.array([-1, 0.25, 0.5, 0.75, 2])
    explicit_scores = _mean_interpolated_score(
        explicit, [np.linspace(-0.25, 1.25, 4)], [[0, 1, 1, 0]]
    )
    np.testing.assert_array_equal(actual["explicit_grid"], explicit)
    expected["explicit_grid"] = explicit
    expected["explicit_scores"] = explicit_scores
    expected["explicit_best"] = [np.argmax(explicit_scores)]
    assert set(actual) == set(expected)
    for key, values in expected.items():
        if not key.endswith("_grid"):
            np.testing.assert_allclose(actual[key], values, rtol=0, atol=1e-15, err_msg=key)
    print(f"Matched {sum(map(len, expected.values()))} threshold grid, score and selection values against sklearn {REVISION}")


if __name__ == "__main__":
    main(sys.argv[1])
