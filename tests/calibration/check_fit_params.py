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
nb_path = "sklearn/naive_bayes.py"
io.verify_reference([
    calibration_path, svm_base_path, svm_path, validation_path, selection_path, nb_path,
])

# Install the reference indexing helper in both modules that use it.
reference_validation = io.load_pinned(validation_path)
selection = io.load_pinned(selection_path)
selection._check_method_params = reference_validation._check_method_params
calibration = io.load_pinned(calibration_path)
calibration._check_method_params = reference_validation._check_method_params
calibration.cross_val_predict = selection.cross_val_predict
svm_base = io.load_pinned(svm_base_path, register=True)
linear_svc = io.load_pinned(svm_path).LinearSVC
gaussian_nb = io.load_pinned(nb_path).GaussianNB
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(calibration.cross_val_predict, selection_path)
io.pinned_code(calibration._check_method_params, validation_path)
io.pinned_code(linear_svc.fit, svm_path)
io.pinned_code(gaussian_nb.fit, nb_path)
assert linear_svc.fit.__wrapped__.__globals__["_fit_liblinear"] is svm_base._fit_liblinear


class RowWeightedFit:
    def fit(self, X, y, sample_weight=None, *, row_factor, factor):
        reference_validation.check_consistent_length(X, row_factor)
        weights = np.asarray(row_factor) * factor
        if sample_weight is not None:
            weights *= sample_weight
        return super().fit(X, y, sample_weight=weights)


class CustomFitSVC(RowWeightedFit, linear_svc):
    pass


class CustomFitGaussianNB(RowWeightedFit, gaussian_nb):
    pass


rows = np.arange(24)
labels = rows % 2
X = np.column_stack((2 * labels + rows % 7, rows % 5)).astype(np.float64)
y = 5 * labels - 7
weights = 1.0 + (rows * 5) % 11
row_factor = (1.0 + (rows * 2) % 7).tolist()
lines = iter(subprocess.check_output([sys.argv[1]], text=True).splitlines())

with config_context(enable_metadata_routing=False):
    for mode, use_ensemble, sample_weight in (
        ("weighted ensemble", True, weights),
        ("unweighted pooled", False, None),
        ("weighted pooled", False, weights),
    ):
        model = calibration.CalibratedClassifierCV(
            CustomFitSVC(random_state=0), cv=3, ensemble=use_ensemble,
        )
        model.fit(X, y, sample_weight=sample_weight, row_factor=row_factor, factor=0.5)
        actual = np.loadtxt(StringIO("\n".join(next(lines) for _ in rows)))
        expected = model.predict_proba(X)
        np.testing.assert_array_equal(model.classes_, [-7, -2])
        np.testing.assert_array_equal(actual[:, 0], model.predict(X))
        np.testing.assert_allclose(actual[:, 1:], expected, atol=1e-7, rtol=0)
        print(f"PASS {mode}, max probability error {np.max(np.abs(actual[:, 1:] - expected)):.3g}")

    for kind, labels, ensemble, sample_weight in (
        ("string", np.where(rows % 2, "éland", "ant"), True, weights),
        ("numeric", 2**53 + rows % 2, False, None),
    ):
        observed_kind, *classes = next(lines).split()
        assert observed_kind == kind
        actual = [next(lines).split() for _ in rows]
        predictions = np.asarray([row[0] for row in actual], dtype=labels.dtype)
        probabilities = np.asarray([row[1:] for row in actual], dtype=np.float64)
        comparisons = [(X, 1e-7)]
        if kind == "string":
            # Moxie widens Float32 features for this base. With Float32
            # sklearn input, Gaussian rounding affects sigmoid convergence.
            comparisons.append((X.astype(np.float32), 3e-5))
        for data, tolerance in comparisons:
            model = calibration.CalibratedClassifierCV(
                CustomFitGaussianNB(), cv=3, ensemble=ensemble,
            )
            model.fit(
                data, labels, sample_weight=sample_weight, row_factor=row_factor, factor=0.5,
            )
            expected = model.predict_proba(data)
            np.testing.assert_array_equal(np.asarray(classes, dtype=labels.dtype), model.classes_)
            np.testing.assert_array_equal(predictions, model.predict(data))
            np.testing.assert_allclose(probabilities, expected, atol=tolerance, rtol=0)
            print(f"PASS {kind} typed fit arguments ({data.dtype}), max probability error "
                  f"{np.max(np.abs(probabilities - expected)):.3g}")

assert next(lines, None) is None
