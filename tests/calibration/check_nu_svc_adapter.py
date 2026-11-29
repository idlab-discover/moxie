# SPDX-License-Identifier: BSD-3-Clause
"""Compare dense NuSVC calibration against pinned scikit-learn."""
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from sklearn.frozen import FrozenEstimator

from check_parity import ROOT, reference

sys.path.insert(0, str(ROOT / "tools"))
from compose_parity_io import load_pinned, pinned_code, verify_reference


def fixture(start, size, classes, *, wide=False):
    rows = np.arange(start, start + size)
    codes = rows % classes
    X = np.column_stack((8 * codes + rows % 11, 3 * codes + rows**2 % 17)) / 4
    return X, 2**53 + codes if wide else 7 * codes - 3


def main(binary):
    calibrate = reference().CalibratedClassifierCV
    svm_base = "sklearn/svm/_base.py"
    svm_classes = "sklearn/svm/_classes.py"
    verify_reference([svm_base, svm_classes])
    base = load_pinned(svm_base)
    with patch.dict(sys.modules, {"sklearn.svm._base": base}):
        nu_svc = load_pinned(svm_classes).NuSVC
    pinned_code(nu_svc.__init__, svm_classes)
    pinned_code(nu_svc.decision_function, svm_base)
    ordinary = calibrate(nu_svc(nu=0.3, tol=1e-9), cv=3).fit(*fixture(0, 48, 3))
    prefit = nu_svc(nu=0.3, tol=1e-9, decision_function_shape="ovo").fit(
        *fixture(0, 48, 2, wide=True)
    )
    frozen = calibrate(FrozenEstimator(prefit), cv=3).fit(*fixture(48, 24, 2, wide=True))
    cases = {
        "ordinary": (ordinary, *fixture(48, 18, 3)),
        "frozen": (frozen, *fixture(72, 18, 2, wide=True)),
    }
    output = iter(subprocess.check_output([binary], text=True).splitlines())
    for name, (model, X, y) in cases.items():
        observed_name, *classes, accuracy = next(output).split()
        assert observed_name == name
        np.testing.assert_array_equal([int(label) for label in classes], model.classes_)
        observed = [next(output).split() for _ in y]
        predictions = model.predict(X)
        np.testing.assert_array_equal([int(row[0]) for row in observed], predictions)
        np.testing.assert_equal(float(accuracy), np.mean(predictions == y))
        probabilities = np.array([row[1:] for row in observed], dtype=float)
        expected = model.predict_proba(X)
        np.testing.assert_allclose(probabilities, expected, atol=5e-6, rtol=0, err_msg=name)
        print(f"PASS {name}: exact classes, predictions and accuracy, "
              f"max probability difference {np.max(np.abs(probabilities - expected)):.3g}")
    assert next(output, None) is None


if __name__ == "__main__":
    main(sys.argv[1])
