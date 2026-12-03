"""Partial kernel evidence, not an optimizer acceptance gate.

Evaluates LIBSVM kernels through the scikit-learn 1.9.1 wheel's
`sklearn.svm._libsvm.decision_function`: a one-vector epsilon-SVR model with
unit coefficient and zero intercept returns K(x_i, x_j) for every query row.
"""
import json
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.svm import _libsvm

ROOT = Path(__file__).resolve().parent
KINDS = ("linear", "poly", "rbf", "sigmoid")


def reference_kernel(x, kind):
    """Row-major Gram matrix of LIBSVM's kernel at gamma=0.7, degree=3, coef0=0.2."""
    columns = []
    for j in range(len(x)):
        columns.append(_libsvm.decision_function(
            x, np.array([j], dtype=np.int32), x[j:j + 1].copy(),
            np.array([1, 1], dtype=np.int32), np.ones((1, 1)), np.zeros(1),
            svm_type=3, kernel=kind, degree=3, gamma=0.7, coef0=0.2,
        ).ravel())
    return np.column_stack(columns).ravel()


def run():
    cases = []
    for rows, cols in ((1, 1), (2, 3), (3, 2), (17, 7), (7, 17), (65, 33)):
        i, j = np.arange(rows)[:, None], np.arange(cols)[None, :]
        x = ((i * 17 + (2 * cols - 1 - 2 * j) * 3) % 31 - 15) / 97.0
        for kind in KINDS:
            raw = subprocess.check_output(
                [str(ROOT / "builds/evaluate_kernels"), str(rows), str(cols), kind], text=True
            )
            actual = [float(line.split()[1]) for line in raw.splitlines() if line.startswith("kernel ")]
            gamma = float(next(line.split()[1] for line in raw.splitlines() if line.startswith("gamma ")))
            np.testing.assert_allclose(actual, reference_kernel(x, kind), rtol=1e-12, atol=1e-12)
            expected_gamma = 1 / (cols * x.var()) if x.var() else 1.0
            np.testing.assert_allclose(gamma, expected_gamma, rtol=1e-12, atol=1e-12)
            cases.append([rows, cols, kind])
    report = {"scope": "kernels and NumPy gamma composition only; no solver parity",
              "sklearn": sklearn.__version__, "cases": cases,
              "tolerance": "rtol=atol=1e-12 on bounded finite Float64 fixtures; allows reduction order "
                           "and training-versus-prediction kernel arithmetic differences"}
    destination = ROOT.parents[2] / "docs/private/svm/libsvm/kernel-parity.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(cases)} native/wheel-LIBSVM kernel arithmetic cases", flush=True)


if __name__ == "__main__":
    run()
