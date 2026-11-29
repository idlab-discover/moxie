"""Compare native callable SVM array-target fits and scores with pinned sklearn."""

from pathlib import Path
import subprocess

import numpy as np
from sklearn.svm import NuSVC, NuSVR, SVC, SVR, _base, _classes


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def linear_kernel(features, training):
    # The native provider evaluates in Float64 for either feature dtype.
    return features.astype(np.float64) @ training.astype(np.float64).T


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (_base, _classes):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(
            ["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"]
        )
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    rows = np.arange(8)
    position = rows - 3.5
    group = rows % 2
    labels = np.full(16, -99, dtype=np.int32)[1::2]
    labels[:] = np.where(rows >= 4, 3, -2)
    targets = np.full(16, np.nan, dtype=np.float32)[1::2]
    targets[:] = 2 * position + group * 0.25
    adjusted = labels.copy()
    adjusted[[1, 5]] = [3, -2]
    weights = rows + 1.0
    output = subprocess.check_output(
        [ROOT / "builds/test_callable_array_targets"], text=True
    ).splitlines()
    models = (
        (SVC(kernel=linear_kernel, random_state=0, tol=1e-9), labels, adjusted),
        (NuSVC(kernel=linear_kernel, nu=0.25, random_state=0, tol=1e-9), labels, adjusted),
        (SVR(kernel=linear_kernel, tol=1e-9), targets, labels),
        (NuSVR(kernel=linear_kernel, nu=0.25, tol=1e-9), targets, labels),
    )
    block_size = len(models) + len(rows)
    assert len(output) == 2 * block_size
    for block, dtype in enumerate((np.float64, np.float32)):
        start = block * block_size
        X = np.column_stack((position, group)).astype(dtype)
        predictions = np.loadtxt(output[start + len(models) : start + block_size])
        for column, (estimator, y, weighted_y) in enumerate(models):
            name, *scores = output[start + column].split()
            assert name == type(estimator).__name__
            estimator.fit(X, y, sample_weight=weights)
            expected_scores = [
                estimator.score(X, y),
                estimator.score(X, weighted_y, sample_weight=weights),
            ]
            prediction = estimator.predict(X)
            if isinstance(estimator, (SVC, NuSVC)):
                np.testing.assert_array_equal(predictions[:, column], prediction)
                np.testing.assert_allclose(
                    np.asarray(scores, dtype=float), expected_scores, rtol=0, atol=1e-15
                )
            else:
                # Allow solver stopping and floating-point reduction differences.
                np.testing.assert_allclose(
                    predictions[:, column], prediction, rtol=2e-7, atol=2e-8
                )
                np.testing.assert_allclose(
                    np.asarray(scores, dtype=float), expected_scores, rtol=2e-7, atol=2e-8
                )
    print("PASS pinned sklearn callable array targets on SVC, NuSVC, SVR, and NuSVR")


if __name__ == "__main__":
    main()
