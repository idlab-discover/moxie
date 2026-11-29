"""Check direct SVM scores with numeric arrays against the pinned sklearn."""

from pathlib import Path
import subprocess

import numpy as np
from pandas import DataFrame
from sklearn.svm import LinearSVC, NuSVC, SVC, _base, _classes
from sklearn.utils import validation


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (_base, _classes, validation):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(
            ["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"]
        )
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    X = np.array([-4, -3, -2, -0.25, 0.25, 2, 3, 4]).reshape(-1, 1)
    X32 = X.astype(np.float32)
    y = np.repeat([-3, 7], 4)
    truth = np.array([-3, -3, -3, 7, 7, 7, 7, 11], dtype=np.float32)
    weights = np.arange(1.0, 9.0)
    frame64 = DataFrame({"position": X[:, 0], "bias": np.zeros(len(X))})
    frame32 = DataFrame({"position": X32[:, 0], "bias": np.zeros(len(X), dtype=np.float32)})
    mixed = frame32.astype({"bias": np.int64})
    output = subprocess.check_output(
        [ROOT / "builds/test_classifier_array_targets"], text=True
    )
    scores = {}
    for line in output.splitlines():
        name, ordinary, weighted = line.split()
        scores[name] = [float(ordinary), float(weighted)]

    cases = (
        ("svc", SVC(kernel="linear"), (X, X, X32), (frame64, mixed, frame64)),
        ("nu-svc", NuSVC(kernel="linear"), (X32, X32, X), (mixed, frame64, mixed)),
        (
            "linear-svc",
            LinearSVC(dual=False, random_state=0),
            (X32, X, X32),
            (frame32, mixed, frame32),
        ),
    )
    for name, estimator, (train, plain, weighted), named_inputs in cases:
        estimator.fit(train, y)
        expected = [
            estimator.score(plain, truth),
            estimator.score(weighted, truth, sample_weight=weights),
        ]
        # These scores are ratios of integer counts or integer weight sums.
        np.testing.assert_allclose(scores[name], expected, rtol=0, atol=1e-15)

        named_train, named_plain, named_weighted = named_inputs
        estimator.fit(named_train, y, sample_weight=weights)
        np.testing.assert_array_equal(estimator.feature_names_in_, ["position", "bias"])
        expected_named = [
            estimator.score(named_plain, truth),
            estimator.score(named_weighted, truth, sample_weight=weights),
        ]
        np.testing.assert_allclose(scores[name + "-named"], expected_named, rtol=0, atol=1e-15)
        with np.testing.assert_raises_regex(ValueError, "same order"):
            estimator.score(named_plain[["bias", "position"]], truth)
    print("PASS pinned sklearn array targets on named and unnamed input for all three SVM classifiers")


if __name__ == "__main__":
    main()
