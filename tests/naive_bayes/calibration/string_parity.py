"""Check native string-label calibration against the pinned scikit-learn."""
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
vocabulary = np.array(["éclair", "ant", "zebra"])
label_ids = {label: index for index, label in enumerate(vocabulary)}
models = {
    "GaussianNB": np.float64,
    "MultinomialNB": np.float64,
    "ComplementNB": np.float32,
    "BernoulliNB": np.float64,
    "CategoricalNB": np.float32,
}


def samples(size, classes):
    y = np.arange(size) % classes
    X = rng.integers(0, 4, size=(size, 4))
    X[:, 0] = (X[:, 0] + y) // 2
    X[:, 1] = (X[:, 1] + y) // 2
    return X, y


fixtures = {}
for case, classes in [("binary", 2), ("multiclass", 3)]:
    train, train_y = samples(120, classes)
    X, y = samples(90, classes)
    query, query_y = samples(30, classes)
    fixtures[case] = {
        "train": train, "train_y": train_y, "X": X, "y": y,
        "query": query, "query_y": query_y,
        "weights": (1 + np.arange(y.size) % 7) / 4,
        "query_weights": (1 + np.arange(query_y.size) % 7) / 4,
    }

binary = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(dir=binary.parent) as temp:
    fixture = Path(temp) / "calibration.txt"
    fixture.write_text("".join(
        io.case_line(case, 64, {}, arrays) + "\n" for case, arrays in fixtures.items()
    ))
    result = subprocess.run([binary, fixture], check=True, text=True, stdout=subprocess.PIPE)
actual = io.parse_results(result.stdout)

for name, dtype in models.items():
    classifier = getattr(nb, name)
    io.pinned_code(classifier.fit, NB)
    for case, arrays in fixtures.items():
        X = arrays["X"].astype(dtype)
        y = vocabulary[arrays["y"]]
        query = arrays["query"].astype(dtype)
        query_y = vocabulary[arrays["query_y"]]
        base = classifier().fit(arrays["train"].astype(dtype), vocabulary[arrays["train_y"]])
        for method in ["sigmoid", "isotonic", "temperature"]:
            for suffix, estimator in [("", classifier()), ("/frozen", frozen.FrozenEstimator(base))]:
                key = f"{name}/{case}/{method}{suffix}"
                reference = calibration.CalibratedClassifierCV(estimator, method=method, cv=2)
                # The pinned pooled and temperature paths require vectors here.
                target = y if suffix or method == "temperature" else y[:, None]
                reference.fit(X, target, sample_weight=arrays["weights"])
                native = actual.pop(key)
                io.close(native["classes"], [label_ids[v] for v in reference.classes_], 0, 0, key)
                io.close(native["predictions"], [label_ids[v] for v in reference.predict(query)], 0, 0, key)
                io.close(native["score"], reference.score(query, query_y[:, None], sample_weight=arrays["query_weights"]), 0, 0, key)
                # Sigmoid and temperature allow optimizer rounding.
                # Isotonic only allows reduction and interpolation rounding.
                tolerance = 1e-12 if method == "isotonic" else 1e-7
                error = io.close(native["probabilities"], reference.predict_proba(query), 0, tolerance, key)
                print(f"PASS {key} (max probability error {error:.3g})")
assert not actual, actual.keys()
