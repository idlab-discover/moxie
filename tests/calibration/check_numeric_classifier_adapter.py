# SPDX-License-Identifier: BSD-3-Clause
"""Compare generic dense calibration adapters against pinned scikit-learn."""
import runpy
import subprocess
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator

from check_parity import ROOT, reference

sys.path.insert(0, str(ROOT / "tools"))
from compose_parity_io import load_pinned, verify_reference


def fixture(start, size):
    rows = np.arange(start, start + size)
    codes = rows % 2
    X = np.column_stack((8 * codes + rows % 11, 3 * codes + rows**2 % 17)) / 4
    return X, 7 * codes - 3


def main(binary):
    calibrate = reference().CalibratedClassifierCV
    ridge_source = "sklearn/linear_model/_ridge.py"
    gpc_source = "sklearn/gaussian_process/_gpc.py"
    verify_reference([ridge_source, gpc_source])
    ridge = load_pinned(ridge_source).RidgeClassifier
    gpc = load_pinned(gpc_source).GaussianProcessClassifier
    mlp_class = runpy.run_path(str(ROOT / "families/neural_network/tests/mlp_parity.py"))[
        "load_reference"
    ]().MLPClassifier

    def mlp():
        return mlp_class(
            hidden_layer_sizes=(3,), activation="tanh", solver="adam", batch_size=8,
            learning_rate_init=0.02, max_iter=40, tol=0, random_state=42,
        )

    X, y = fixture(0, 36)
    query, truth = fixture(36, 14)
    weights = 1 + np.arange(len(y)) % 5
    X32, y32, query32 = X.astype(np.float32), y.astype(np.int32), query.astype(np.float32)
    prefit_X, prefit_y = fixture(50, 28)
    wide_offset = 2**53
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ordinary_mlp = calibrate(mlp(), cv=3, ensemble=False).fit(X32, y32, sample_weight=weights)
        prefit_mlp = mlp().fit(prefit_X.astype(np.float32), prefit_y.astype(np.int32))
        frozen_mlp = calibrate(FrozenEstimator(prefit_mlp), cv=3).fit(X32, y32)
        bool_mlp = calibrate(mlp(), cv=3, ensemble=False).fit(
            X32, y > 0, sample_weight=weights,
        )
        wide_base = mlp().fit(prefit_X.astype(np.float32), wide_offset + (prefit_y > 0))
        wide_frozen_mlp = calibrate(FrozenEstimator(wide_base), cv=3).fit(
            X32, wide_offset + (y > 0),
        )

    cases = {
        "ridge": (
            calibrate(ridge(solver="cholesky"), cv=3, ensemble=False).fit(
                X32, y32, sample_weight=weights,
            ),
            query32,
            truth,
            5e-6,
        ),
        "gpc": (calibrate(gpc(optimizer=None), cv=3).fit(X, y), query, truth, 5e-6),
        # The reference's sigmoid objective uses the MLP response's Float32 dtype.
        "mlp": (ordinary_mlp, query32, truth, 2e-4),
        "frozen_mlp": (frozen_mlp, query32, truth, 2e-4),
        "bool_mlp": (bool_mlp, query32, truth > 0, 2e-4),
        "wide_frozen_mlp": (wide_frozen_mlp, query32, wide_offset + (truth > 0), 2e-4),
    }
    output = iter(subprocess.check_output([binary], text=True).splitlines())
    for name, (model, query_X, query_y, probability_atol) in cases.items():
        observed_name, first, second, accuracy = next(output).split()
        assert observed_name == name
        parse_label = int if name in {"bool_mlp", "wide_frozen_mlp"} else float
        np.testing.assert_array_equal([parse_label(first), parse_label(second)], model.classes_)
        observed = [next(output).split() for _ in query_X]
        predictions = model.predict(query_X)
        probabilities = model.predict_proba(query_X)
        np.testing.assert_array_equal([parse_label(row[0]) for row in observed], predictions)
        np.testing.assert_equal(float(accuracy), np.mean(predictions == query_y))
        observed_probabilities = np.array([row[1:] for row in observed], dtype=float)
        np.testing.assert_allclose(observed_probabilities, probabilities, atol=probability_atol, rtol=0)
        difference = np.max(np.abs(observed_probabilities - probabilities))
        print(f"PASS {name}: exact classes, predictions and accuracy, "
              f"max probability difference {difference:.3g}")
    assert next(output, None) is None


if __name__ == "__main__":
    main(sys.argv[1])
