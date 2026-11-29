# SPDX-License-Identifier: BSD-3-Clause
"""Compare calibration of native string-list classifiers with pinned sklearn."""
import subprocess
import sys

import numpy as np
from sklearn.frozen import FrozenEstimator

from check_parity import production_reference, reference


def main(binary):
    calibrate = reference().CalibratedClassifierCV
    *_, lda, qda, _, linear_svc, svc = production_reference()

    rows = np.arange(63)
    codes = rows % 3
    X = np.column_stack((3 * codes + rows % 11, 2 * codes + rows**2 % 17)) / 4.0
    labels = np.array(["éland", "ant", "yak"])
    y = labels[codes]
    query, actual = X[48:], y[48:]
    X, y = X[:48], y[:48]
    classes = np.sort(labels)
    cases = {
        "lda": calibrate(lda(), cv=3).fit(X, y),
        "qda": calibrate(
            FrozenEstimator(qda().fit(X[:24].astype(np.float32), y[:24])),
            method="isotonic", cv=3,
        ).fit(X[24:].astype(np.float32), y[24:]),
        "linear_svc": calibrate(
            linear_svc(random_state=0, tol=1e-10), cv=3, ensemble=False,
        ).fit(X, y, sample_weight=1 + rows[:48] % 5),
        # The pinned temperature implementation calibrates on consecutive codes.
        # Preserve sorted label order, then map its predicted codes back to strings.
        "svc": calibrate(svc(), method="temperature", cv=3).fit(X, np.searchsorted(classes, y)),
    }
    lines = subprocess.check_output([binary], text=True).splitlines()
    assert len(lines) == len(cases) * (len(query) + 1)
    output = iter(lines)
    for name, model in cases.items():
        observed_name, score = next(output).split()
        assert observed_name == name
        predictions, *columns = zip(*(next(output).split() for _ in query))
        expected_labels = model.predict(query)
        if name == "svc":
            np.testing.assert_array_equal(classes[model.classes_], classes)
            expected_labels = classes[expected_labels]
        else:
            np.testing.assert_array_equal(model.classes_, classes)
        np.testing.assert_array_equal(predictions, expected_labels)
        np.testing.assert_equal(float(score), np.mean(expected_labels == actual))
        observed = np.array(columns, dtype=float).T
        expected = model.predict_proba(query)
        # Allow rounding in Float32 QDA and the calibration/decision solvers.
        np.testing.assert_allclose(observed, expected, atol=5e-6, rtol=0, err_msg=name)
        print(f"PASS {name}: exact classes, predictions and accuracy, "
              f"max probability difference {np.max(np.abs(observed - expected)):.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
