# SPDX-License-Identifier: BSD-3-Clause
"""Compare routed OvO calibration with the pinned scikit-learn reference."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

multiclass_path = "sklearn/multiclass.py"
calibration_path = "sklearn/calibration.py"
split_path = "sklearn/model_selection/_split.py"
nb_path = "sklearn/naive_bayes.py"
pipeline_path = "sklearn/pipeline.py"
scaler_path = "sklearn/preprocessing/_data.py"
io.verify_reference([
    multiclass_path, calibration_path, split_path, nb_path, pipeline_path,
    scaler_path, "sklearn/utils/_metadata_requests.py",
])

ovo = io.load_pinned(multiclass_path).OneVsOneClassifier
calibration = io.load_pinned(calibration_path).CalibratedClassifierCV
group_kfold = io.load_pinned(split_path, register=True).GroupKFold
gaussian_nb = io.load_pinned(nb_path).GaussianNB
make_pipeline = io.load_pinned(pipeline_path).make_pipeline
standard_scaler = io.load_pinned(scaler_path).StandardScaler
for function, path in [
    (ovo.fit, multiclass_path), (calibration.fit, calibration_path),
    (group_kfold._iter_test_indices, split_path), (gaussian_nb.fit, nb_path),
    (make_pipeline, pipeline_path), (standard_scaler.fit, scaler_path),
]:
    io.pinned_code(function, path)

rows = np.arange(36)
label = rows % 3
X = np.column_stack((
    ((rows * 17) % 29 + 11 * label) / 8,
    ((rows * 11) % 19 + 9 * ((label + 1) % 3)) / 4,
))
y = 7 * label - 4
groups = rows // 6
weights = {"training_weight": 1.0 + rows % 7, "calibration_weight": 1.0 + rows % 5}
records = [line.split() for line in subprocess.check_output(sys.argv[1:], text=True).splitlines()]


def component():
    return calibration(
        gaussian_nb().set_fit_request(sample_weight="training_weight"),
        cv=group_kfold(3),
    ).set_fit_request(sample_weight="calibration_weight")


def compare(name, estimator, **metadata):
    estimator.fit(X, y, groups=groups, **metadata)
    np.testing.assert_array_equal(estimator.classes_, [-4, 3, 10])
    actual = np.array([row[1:] for row in records if row[0] == name], dtype=float)
    expected = estimator.decision_function(X)
    np.testing.assert_array_equal(actual[:, 0], estimator.predict(X))
    # Calibration optimizers can stop at slightly different parameter values.
    np.testing.assert_allclose(actual[:, 1:], expected, atol=1e-7, rtol=0)
    error = np.max(np.abs(actual[:, 1:] - expected))
    print(f"PASS {name}: {len(y)} exact predictions, {expected.size} decisions (max error {error:.3g})")


with config_context(enable_metadata_routing=True):
    compare("groups", ovo(component()))
    joint = ovo(component())
    compare("joint", joint, **weights)
    pair_rows = np.array([row[1:] for row in records if row[0] == "pair"], dtype=float)
    for pair, fitted in enumerate(joint.estimators_):
        selected = pair_rows[pair_rows[:, 0] == pair]
        np.testing.assert_array_equal(selected[:, 1], rows)
        expected = fitted.predict_proba(X)
        np.testing.assert_allclose(selected[:, 2:], expected, atol=1e-7, rtol=0)
        error = np.max(np.abs(selected[:, 2:] - expected))
        print(f"PASS pair {pair}: {expected.size} probabilities (max error {error:.3g})")
    compare(
        "pipeline",
        make_pipeline(standard_scaler().set_fit_request(sample_weight="scaler_weight"), ovo(component())),
        **weights,
        scaler_weight=weights["training_weight"],
    )
