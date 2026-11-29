# SPDX-License-Identifier: BSD-3-Clause
"""Compare typed base fit arguments with pinned scikit-learn **fit_params."""

from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
svm_base_path = "sklearn/svm/_base.py"
svm_path = "sklearn/svm/_classes.py"
validation_path = "sklearn/utils/validation.py"
selection_path = "sklearn/model_selection/_validation.py"
io.verify_reference([calibration_path, svm_base_path, svm_path, validation_path, selection_path])

# Install the reference indexing helper in both modules that use it.
reference_validation = io.load_pinned(validation_path)
selection = io.load_pinned(selection_path)
selection._check_method_params = reference_validation._check_method_params
calibration = io.load_pinned(calibration_path)
calibration._check_method_params = reference_validation._check_method_params
calibration.cross_val_predict = selection.cross_val_predict
svm_base = io.load_pinned(svm_base_path, register=True)
linear_svc = io.load_pinned(svm_path).LinearSVC
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(calibration.cross_val_predict, selection_path)
io.pinned_code(calibration._check_method_params, validation_path)
io.pinned_code(linear_svc.fit, svm_path)
assert linear_svc.fit.__wrapped__.__globals__["_fit_liblinear"] is svm_base._fit_liblinear


class CustomFitSVC(linear_svc):
    def fit(self, X, y, sample_weight=None, *, row_factor, factor):
        reference_validation.check_consistent_length(X, row_factor)
        weights = np.asarray(row_factor) * factor
        if sample_weight is not None:
            weights *= sample_weight
        return super().fit(X, y, sample_weight=weights)


rows = np.arange(24)
labels = rows % 2
X = np.column_stack((2 * labels + rows % 7, rows % 5)).astype(np.float64)
y = 5 * labels - 7
weights = 1.0 + (rows * 5) % 11
row_factor = (1.0 + (rows * 2) % 7).tolist()
native = np.loadtxt(StringIO(subprocess.check_output([sys.argv[1]], text=True)))

with config_context(enable_metadata_routing=False):
    for i, (mode, use_ensemble, sample_weight) in enumerate(
        (
            ("weighted ensemble", True, weights),
            ("unweighted pooled", False, None),
            ("weighted pooled", False, weights),
        )
    ):
        model = calibration.CalibratedClassifierCV(
            CustomFitSVC(random_state=0), cv=3, ensemble=use_ensemble,
        )
        model.fit(X, y, sample_weight=sample_weight, row_factor=row_factor, factor=0.5)
        actual = native[i * len(y):(i + 1) * len(y)]
        expected = model.predict_proba(X)
        np.testing.assert_array_equal(model.classes_, [-7, -2])
        np.testing.assert_array_equal(actual[:, 0], model.predict(X))
        np.testing.assert_allclose(actual[:, 1:], expected, atol=1e-7, rtol=0)
        print(f"PASS {mode}, max probability error {np.max(np.abs(actual[:, 1:] - expected)):.3g}")
