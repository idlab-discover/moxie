# SPDX-License-Identifier: BSD-3-Clause
"""Compare generic dense calibration adapters against pinned scikit-learn."""
import subprocess
import sys

import numpy as np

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
    X, y = fixture(0, 36)
    query, truth = fixture(36, 14)
    weights = 1 + np.arange(len(y)) % 5
    cases = {
        "ridge": (
            calibrate(ridge(solver="cholesky"), cv=3, ensemble=False).fit(
                X.astype(np.float32), y.astype(np.int32), sample_weight=weights,
            ),
            query.astype(np.float32),
        ),
        "gpc": (calibrate(gpc(optimizer=None), cv=3).fit(X, y), query),
    }
    output = iter(subprocess.check_output([binary], text=True).splitlines())
    for name, (model, query_X) in cases.items():
        observed_name, first, second, accuracy = next(output).split()
        assert observed_name == name
        np.testing.assert_array_equal([float(first), float(second)], model.classes_)
        observed = np.array([next(output).split() for _ in query_X], dtype=float)
        predictions = model.predict(query_X)
        probabilities = model.predict_proba(query_X)
        np.testing.assert_array_equal(observed[:, 0], predictions)
        np.testing.assert_equal(float(accuracy), np.mean(predictions == truth))
        np.testing.assert_allclose(observed[:, 1:], probabilities, atol=5e-6, rtol=0)
        difference = np.max(np.abs(observed[:, 1:] - probabilities))
        print(f"PASS {name}: exact classes, predictions and accuracy, "
              f"max probability difference {difference:.3g}")
    assert next(output, None) is None


if __name__ == "__main__":
    main(sys.argv[1])
