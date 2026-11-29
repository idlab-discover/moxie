"""Compare weighted Boolean-label Naive Bayes calibration with pinned sklearn."""

from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

NB = "sklearn/naive_bayes.py"
CALIBRATION = "sklearn/calibration.py"
FROZEN = "sklearn/frozen/_frozen.py"
io.verify_reference([NB, CALIBRATION, FROZEN])
nb = io.load_pinned(NB)
calibration = io.load_pinned(CALIBRATION)
frozen = io.load_pinned(FROZEN)
calibration.FrozenEstimator = frozen.FrozenEstimator
io.pinned_code(calibration.CalibratedClassifierCV.fit, CALIBRATION)
io.pinned_code(frozen.FrozenEstimator.fit, FROZEN)

rng = np.random.default_rng(1137)


def samples(size):
    y = np.arange(size) % 2 == 0
    X = rng.integers(0, 4, size=(size, 4))
    X[:, 0] = (rng.integers(0, 4, size=size) + y) // 2
    X[:, 1] = (X[:, 1] + y) // 2
    return X.astype(np.float64), y


train, train_y = samples(100)
X, y = samples(80)
query, _ = samples(24)
weights = (1 + np.arange(y.size) % 7) / 4
binary = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(dir=binary.parent) as temporary:
    fixture = Path(temporary) / "boolean.txt"
    fixture.write_text(io.case_line("weighted", 64, {}, {
        "train": train, "train_y": train_y, "X": X, "y": y,
        "query": query, "weights": weights,
    }) + "\n")
    result = subprocess.run([binary, fixture], text=True, stdout=subprocess.PIPE, check=True)
actual = io.parse_results(result.stdout)

for name in (
    "GaussianNB", "MultinomialNB", "ComplementNB", "BernoulliNB", "CategoricalNB", "FrozenGaussianNB",
):
    estimator_type = getattr(nb, name.removeprefix("Frozen"))
    io.pinned_code(estimator_type.fit, NB)
    for method in ("sigmoid", "isotonic"):
        estimator = estimator_type()
        if name.startswith("Frozen"):
            estimator = frozen.FrozenEstimator(estimator.fit(train, train_y))
        model = calibration.CalibratedClassifierCV(estimator, method=method, cv=2)
        model.fit(X, y, sample_weight=weights)
        case = f"{name}/{method}"
        native = actual.pop(case)
        assert model.classes_.dtype == np.bool_
        prediction = model.predict(query)
        assert prediction.dtype == np.bool_
        io.close(native["classes"], model.classes_, 0, 0, case)
        io.close(native["predictions"], prediction, 0, 0, case)
        # The native Newton and sklearn L-BFGS solvers stop at different iterates.
        tolerance = 1e-7 if method == "sigmoid" else 1e-12
        error = io.close(native["probabilities"], model.predict_proba(query), 0, tolerance, case)
        print(f"PASS {case} (max probability error {error:.3g})")
assert not actual, actual.keys()
