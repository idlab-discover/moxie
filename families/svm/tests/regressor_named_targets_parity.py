"""Compare named SVM regression predictions and R² with pinned sklearn."""

from pathlib import Path
import subprocess

import numpy as np
from pandas import DataFrame
from sklearn import base
from sklearn.svm import LinearSVR, NuSVR, SVR, _base, _classes


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (base, _base, _classes):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(
            ["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"]
        )
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    position = np.arange(6, dtype=np.float32) - 2.5
    counts = np.arange(6) % 2
    X = DataFrame({"position": position, "count": counts})
    y = (2 * position + counts * 0.25).astype(np.float32)
    weights = np.arange(1.0, 7.0)
    models = (
        SVR(kernel="linear", tol=1e-10),
        NuSVR(kernel="linear", tol=1e-10),
        LinearSVR(
            dual=False, loss="squared_epsilon_insensitive", random_state=0, tol=1e-10
        ),
    )

    output = subprocess.check_output(
        [ROOT / "builds/test_regressor_named_targets"], text=True
    ).splitlines()
    assert len(output) == len(models) * (len(X) + 1)
    for index, estimator in enumerate(models):
        offset = index * (len(X) + 1)
        name, *scores = output[offset].split()
        assert name == type(estimator).__name__
        estimator.fit(X, y, sample_weight=weights)
        np.testing.assert_array_equal(estimator.feature_names_in_, ["position", "count"])
        prediction = np.array(output[offset + 1 : offset + 1 + len(X)], dtype=np.float64)
        expected = [
            estimator.score(X, y),
            estimator.score(X, y, sample_weight=weights),
            estimator.score(X, counts, sample_weight=weights),
        ]
        # Solver stopping and Float64 reduction order may differ.
        np.testing.assert_allclose(prediction, estimator.predict(X), rtol=2e-7, atol=2e-8)
        np.testing.assert_allclose(np.asarray(scores, dtype=float), expected, rtol=2e-7, atol=2e-8)
        with np.testing.assert_raises_regex(ValueError, "same order"):
            estimator.score(X[["count", "position"]], y)
    print("PASS pinned sklearn named numeric targets on SVR, NuSVR, and LinearSVR")


if __name__ == "__main__":
    main()
