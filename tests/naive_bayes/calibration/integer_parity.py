"""Compare weighted integer-label Naive Bayes calibration with pinned sklearn."""

from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from sklearn import config_context

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

NB = "sklearn/naive_bayes.py"
CALIBRATION = "sklearn/calibration.py"
FROZEN = "sklearn/frozen/_frozen.py"
PIPELINE = "sklearn/pipeline.py"
SCALERS = "sklearn/preprocessing/_data.py"


def main(binaries):
    io.verify_reference([NB, CALIBRATION, FROZEN, PIPELINE, SCALERS])
    nb = io.load_pinned(NB)
    calibration = io.load_pinned(CALIBRATION)
    frozen = io.load_pinned(FROZEN)
    pipeline = io.load_pinned(PIPELINE)
    scalers = io.load_pinned(SCALERS)
    calibration.FrozenEstimator = frozen.FrozenEstimator
    io.pinned_code(calibration.CalibratedClassifierCV.fit, CALIBRATION)
    io.pinned_code(frozen.FrozenEstimator.fit, FROZEN)
    io.pinned_code(pipeline.Pipeline.fit, PIPELINE)
    io.pinned_code(scalers.MinMaxScaler.fit, SCALERS)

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

    with tempfile.TemporaryDirectory(dir=binaries[0].parent) as temporary:
        fixture = Path(temporary) / "integers.txt"
        fixture.write_text(io.case_line("weighted", 64, {}, {
            "train": train, "train_y": train_y, "X": X, "y": y,
            "query": query, "weights": weights,
        }) + "\n")
        actual = {}
        for binary in binaries:
            result = subprocess.run([binary, fixture], text=True, stdout=subprocess.PIPE, check=True)
            cases = io.parse_results(result.stdout)
            assert not (actual.keys() & cases.keys())
            actual.update(cases)

    expected_cases = [
        ("GaussianNB", f"{kind}{bits}", method)
        for kind in ("int", "uint")
        for bits in (8, 16, 32, 64)
        for method in ("sigmoid", "isotonic")
    ] + [
        (name, "uint64", method)
        for name in ("MultinomialNB", "ComplementNB", "BernoulliNB", "CategoricalNB", "FrozenGaussianNB")
        for method in ("sigmoid", "isotonic")
    ] + [("Pipeline", "uint64", "sigmoid")]
    for name, dtype, method in expected_cases:
        bounds = np.iinfo(dtype)
        labels = {
            "uint64": (bounds.max - 1, bounds.max),
            "int64": (2**53, 2**53 + 1),
        }.get(dtype, (bounds.min, bounds.max))
        classes = np.array(labels, dtype=dtype)
        target = classes[y.astype(np.intp)]
        if name == "Pipeline":
            estimator = pipeline.make_pipeline(scalers.MinMaxScaler(), nb.GaussianNB())
        else:
            estimator_type = getattr(nb, name.removeprefix("Frozen"))
            io.pinned_code(estimator_type.fit, NB)
            estimator = estimator_type()
            if name.startswith("Frozen"):
                estimator = frozen.FrozenEstimator(estimator.fit(train, classes[train_y.astype(np.intp)]))
        model = calibration.CalibratedClassifierCV(estimator, method=method, cv=2)
        if name == "Pipeline":
            with config_context(enable_metadata_routing=True):
                estimator[-1].set_fit_request(sample_weight=True)
                model.fit(X, target, sample_weight=weights)
        else:
            # Pooled cross_val_predict misinterprets column targets in the reference.
            model.fit(X, target if name.startswith("Frozen") else target[:, None], sample_weight=weights)

        case = f"{name}/{dtype}/{method}"
        native = actual.pop(case)
        assert model.classes_.dtype == classes.dtype
        np.testing.assert_array_equal(model.classes_, classes)
        prediction = model.predict(query)
        assert prediction.dtype == classes.dtype
        io.close(native["predictions"], prediction == classes[1], 0, 0, case)
        # The native Newton and sklearn L-BFGS solvers stop at different iterates.
        tolerance = 1e-7 if method == "sigmoid" else 1e-12
        error = io.close(native["probabilities"], model.predict_proba(query), 0, tolerance, case)
        io.close(native["score"], model.score(X, target[:, None], sample_weight=weights), 0, 1e-15, case)
        print(f"PASS {case} (max probability error {error:.3g})")
    assert not actual, actual.keys()


if __name__ == "__main__":
    main([Path(arg).resolve() for arg in sys.argv[1:]])
