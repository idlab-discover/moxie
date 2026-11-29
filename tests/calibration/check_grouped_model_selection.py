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
mode = sys.argv[2] if len(sys.argv) == 3 else "float"
if mode == "numeric":
    y = 2**53 + label
    parse_label = int
elif mode == "string":
    y = np.where(label == 0, "ant", "zebra")
    parse_label = str
else:
    assert mode == "float"
    y = 5 * label - 2
    parse_label = float
params = {
    "outer_groups": rows // 4,
    "inner_groups": 2**53 + (rows // 4 + rows % 4) % 9,
    "calibration_weight": 1.0 + rows % 5,
    "train_weight": 1.0 + rows % 7,
}


def reference_outputs(features):
    with config_context(enable_metadata_routing=True):
        model = calibration.CalibratedClassifierCV(
            gaussian_nb().set_fit_request(sample_weight="train_weight"),
            cv=split.GroupKFold(2).set_split_request(groups="inner_groups"),
        ).set_fit_request(sample_weight="calibration_weight")
        model.set_score_request(sample_weight="score_weight")
        outer = split.GroupKFold(3).set_split_request(groups="outer_groups")
        result = selection.cross_validate(
            model, features, y, cv=outer,
            params={**params, "score_weight": 1.0 + rows % 11},
            return_estimator=True, return_indices=True, error_score="raise",
        )
        labels = selection.cross_val_predict(model, features, y, cv=outer, params=params)
    indices = result["indices"]["test"]
    probabilities = np.concatenate([
        estimator.predict_proba(features[test])
        for estimator, test in zip(result["estimator"], indices, strict=True)
    ])
    return result["test_score"], np.concatenate(indices), labels, probabilities


records = [line.split() for line in subprocess.check_output(sys.argv[1:], text=True).splitlines()]
actual_scores = [float(fields[1]) for fields in records if fields[0] == "score"]
actual_rows = [fields[1:] for fields in records if fields[0] == "row"]
indices = [int(row[0]) for row in actual_rows]
actual_labels = [parse_label(row[1]) for row in actual_rows]
actual_probabilities = np.array([row[2:] for row in actual_rows], dtype=float)


def compare(features, label, atol, rtol):
    scores, test_indices, labels, probabilities = reference_outputs(features)
    np.testing.assert_allclose(actual_scores, scores, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(indices, test_indices)
    np.testing.assert_array_equal(actual_labels, labels[indices])
    np.testing.assert_allclose(actual_probabilities, probabilities, atol=atol, rtol=rtol)
    error = np.max(np.abs(actual_probabilities - probabilities))
    print(
        f"PASS nested grouped CV ({label}): {len(scores)} weighted fold scores, "
        f"{len(test_indices)} labels, {probabilities.size} probabilities "
        f"(max absolute error {error:.3g})"
    )


# Calibration widens Float32 features before fitting; every fixture value is
# exactly representable in both dtypes. Sklearn's Float32 GaussianNB response
# and sigmoid path differ from its Float64 path on these folds.
compare(X, mode, atol=1e-7, rtol=1e-7)
if mode == "string":
    compare(X.astype(np.float32), "string, Float32 reference", atol=6e-5, rtol=0)
