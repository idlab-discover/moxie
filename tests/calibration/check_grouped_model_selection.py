# SPDX-License-Identifier: BSD-3-Clause
"""Compare nested, grouped calibration CV with the pinned sklearn reference."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

split_path = "sklearn/model_selection/_split.py"
selection_path = "sklearn/model_selection/_validation.py"
calibration_path = "sklearn/calibration.py"
nb_path = "sklearn/naive_bayes.py"
validation_path = "sklearn/utils/validation.py"
io.verify_reference([
    split_path, selection_path, calibration_path, nb_path, validation_path,
    "sklearn/utils/_metadata_requests.py",
])

split = io.load_pinned(split_path, register=True)
selection = io.load_pinned(selection_path)
calibration = io.load_pinned(calibration_path)
validation = io.load_pinned(validation_path)
selection._check_method_params = validation._check_method_params
calibration._check_method_params = validation._check_method_params
gaussian_nb = io.load_pinned(nb_path).GaussianNB
io.pinned_code(selection.cross_validate, selection_path)
io.pinned_code(selection.cross_val_predict, selection_path)
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(gaussian_nb.fit, nb_path)
io.pinned_code(split.GroupKFold._iter_test_indices, split_path)

rows = np.arange(36)
label = rows % 2
X = np.column_stack((((rows * 17) % 29 + 5 * label) / 8, ((rows * 11) % 19 + 3 * label) / 4))
y = 5 * label - 2
params = {
    "outer_groups": rows // 4,
    "inner_groups": 2**53 + (rows // 4 + rows % 4) % 9,
    "calibration_weight": 1.0 + rows % 5,
    "train_weight": 1.0 + rows % 7,
}

with config_context(enable_metadata_routing=True):
    model = calibration.CalibratedClassifierCV(
        gaussian_nb().set_fit_request(sample_weight="train_weight"),
        cv=split.GroupKFold(2).set_split_request(groups="inner_groups"),
    ).set_fit_request(sample_weight="calibration_weight")
    model.set_score_request(sample_weight="score_weight")
    outer = split.GroupKFold(3).set_split_request(groups="outer_groups")
    reference = selection.cross_validate(
        model, X, y, cv=outer,
        params={**params, "score_weight": 1.0 + rows % 11},
        return_estimator=True, return_indices=True, error_score="raise",
    )
    reference_labels = selection.cross_val_predict(model, X, y, cv=outer, params=params)

records = [line.split() for line in subprocess.check_output([sys.argv[1]], text=True).splitlines()]
actual_scores = [float(fields[1]) for fields in records if fields[0] == "score"]
np.testing.assert_allclose(actual_scores, reference["test_score"], atol=2e-15, rtol=0)
actual_rows = np.array([fields[1:] for fields in records if fields[0] == "row"], dtype=float)
np.testing.assert_array_equal(actual_rows[:, 0], np.concatenate(reference["indices"]["test"]))
np.testing.assert_array_equal(actual_rows[:, 1], reference_labels[actual_rows[:, 0].astype(int)])
expected_probabilities = np.concatenate([
    estimator.predict_proba(X[test])
    for estimator, test in zip(reference["estimator"], reference["indices"]["test"], strict=True)
])
np.testing.assert_allclose(actual_rows[:, 2:], expected_probabilities, atol=1e-7, rtol=1e-7)
print(
    f"PASS nested grouped CV: {len(actual_scores)} weighted fold scores, {len(actual_rows)} labels, "
    f"{expected_probabilities.size} probabilities "
    f"(max absolute error {np.max(np.abs(actual_rows[:, 2:] - expected_probabilities)):.3g})"
)
