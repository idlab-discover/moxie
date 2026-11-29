"""Bridge sklearn's dense train_wrap to the pinned LIBLINEAR C++ oracle."""
from pathlib import Path
import runpy
import subprocess

import numpy as np

from parity_io import REFERENCE

FAMILY = Path(__file__).resolve().parents[1]
SVM_BASE = "sklearn/svm/_base.py"
LIBLINEAR = "sklearn/svm/src/liblinear"
SOURCES = [
    SVM_BASE, "sklearn/svm/_liblinear.pyx",
    *(f"{LIBLINEAR}/{name}" for name in ("linear.cpp", "linear.h", "tron.cpp", "tron.h")),
    "sklearn/svm/src/newrand/newrand.h",
]


def load(output):
    """Adapt the existing engine oracle to sklearn's dense train_wrap layout."""
    engine_tests = FAMILY.parent / "svm/shared/liblinear/tests"
    source = REFERENCE / LIBLINEAR
    binary = output / "liblinear_oracle"
    subprocess.run(
        ["g++", "-O3", "-ffp-contract=off", "-std=c++17", f"-I{source}",
         engine_tests / "oracle.cpp", source / "linear.cpp", source / "tron.cpp", "-o", binary],
        check=True,
    )
    adapter = runpy.run_path(str(engine_tests / "parity.py"))

    def train_wrap(X, y, sparse, solver, tol, bias, C, cw, max_iter, seed, epsilon, sw):
        assert not sparse and solver in (0, 6, 7)
        if tol <= 0:
            raise ValueError("eps <= 0")
        fixture = output / "liblinear_reference.txt"
        adapter["write_case"](
            fixture, X.astype(np.float64), y, sw, cw, solver, c=C, epsilon=epsilon,
            tol=tol, fit=bias > 0, scale=bias, limit=max_iter, seed=seed,
        )
        coef, intercept, iterations, _ = adapter["invoke"](binary, fixture)
        if bias > 0:
            coef = np.column_stack((coef, intercept / bias))
        return coef, iterations.astype(np.int32)

    return train_wrap
