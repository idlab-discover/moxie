"""Check direct SVM scores with numeric arrays against the pinned sklearn."""

from pathlib import Path
import subprocess

import numpy as np
from sklearn.svm import LinearSVC, NuSVC, SVC, _base, _classes


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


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

    X = np.array([-4, -3, -2, -0.25, 0.25, 2, 3, 4]).reshape(-1, 1)
    X32 = X.astype(np.float32)
    y = np.repeat([-3, 7], 4)
    truth = np.array([-3, -3, -3, 7, 7, 7, 7, 11], dtype=np.float32)
    weights = np.arange(1.0, 9.0)
    output = subprocess.check_output(
        [ROOT / "builds/test_classifier_array_targets"], text=True
    )
    scores = {}
    for line in output.splitlines():
        name, ordinary, weighted = line.split()
        scores[name] = [float(ordinary), float(weighted)]

    cases = (
        ("svc", SVC(kernel="linear"), X, X, X32),
        ("nu-svc", NuSVC(kernel="linear"), X32, X32, X),
        ("linear-svc", LinearSVC(dual=False, random_state=0), X32, X, X32),
    )
    for name, estimator, train, plain, weighted in cases:
        estimator.fit(train, y)
        expected = [
            estimator.score(plain, truth),
            estimator.score(weighted, truth, sample_weight=weights),
        ]
        # These scores are ratios of integer counts or integer weight sums.
        np.testing.assert_allclose(scores[name], expected, rtol=0, atol=1e-15)
    print("PASS pinned sklearn numeric-array targets for all three SVM classifiers")


if __name__ == "__main__":
    main()
