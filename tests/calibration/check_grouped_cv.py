# SPDX-License-Identifier: BSD-3-Clause
"""Compare the native grouped calibration paths with pinned scikit-learn."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
split_path = "sklearn/model_selection/_split.py"
validation_path = "sklearn/model_selection/_validation.py"
nb_path = "sklearn/naive_bayes.py"
io.verify_reference([calibration_path, split_path, validation_path, nb_path])
split = io.load_pinned(split_path)
calibration = io.load_pinned(calibration_path)
calibration.check_cv = split.check_cv
calibration.cross_val_predict = io.load_pinned(validation_path).cross_val_predict
CalibratedClassifierCV = calibration.CalibratedClassifierCV
GaussianNB = io.load_pinned(nb_path).GaussianNB
io.pinned_code(CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(GaussianNB.fit, nb_path)
io.pinned_code(split.GroupKFold._iter_test_indices, split_path)
io.pinned_code(split.StratifiedGroupKFold._iter_test_indices, split_path)


def main(binary):
    actual = {name: [] for name in ("float", "numeric", "string")}
    for line in subprocess.check_output([binary], text=True).splitlines():
        name, p0, p1 = line.split()
        actual[name].append((float(p0), float(p1)))

    row = np.arange(24)
    label = row % 2
    X = np.column_stack(
        (((row * 17) % 29 + 5 * label) / 8, ((row * 11) % 19 + 3 * label) / 4)
    )
    groups = 2**53 + row // 4
    weight = 1 + row % 5
    training_weight = 1 + row % 7
    with config_context(enable_metadata_routing=True):
        base = GaussianNB().set_fit_request(sample_weight="training_weight")
        model = CalibratedClassifierCV(
            base, cv=split.GroupKFold(3, shuffle=True, random_state=17)
        )
        model.fit(X, label, groups=groups, sample_weight=weight, training_weight=training_weight)
        expected_float = model.predict_proba(X)

        string_labels = np.where(label == 0, "ant", "zebra")
        model = CalibratedClassifierCV(
            GaussianNB().set_fit_request(sample_weight=True), cv=split.GroupKFold(3),
            method="temperature",
        )
        model.fit(X, string_labels, groups=(row // 4).astype(str), sample_weight=weight)
        expected_string = model.predict_proba(X)

    # The pinned pooled path passes only estimator metadata to cross_val_predict.
    numeric = 2**53 + label
    folds = list(split.StratifiedGroupKFold(3).split(X, numeric, groups))
    model = CalibratedClassifierCV(GaussianNB(), cv=folds, method="isotonic", ensemble=False)
    model.fit(X, numeric, sample_weight=weight)
    expected_numeric = model.predict_proba(X)
    for name, expected, tolerance in (
        ("float", expected_float, 1e-7),
        ("numeric", expected_numeric, 2e-12),
        ("string", expected_string, 2e-7),
    ):
        np.testing.assert_allclose(actual[name], expected, rtol=0, atol=tolerance)
        print(f"{name}: {expected.size} probabilities, max absolute error "
              f"{np.max(np.abs(np.asarray(actual[name]) - expected)):.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
