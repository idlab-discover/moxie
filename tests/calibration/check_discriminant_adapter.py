# SPDX-License-Identifier: BSD-3-Clause
"""Compare restored Float32 discriminant calibrators to pinned scikit-learn."""
import subprocess
import sys

import numpy as np
from sklearn.frozen import FrozenEstimator

from check_parity import production_reference, reference


FIRST_LABEL = 2**53


def fixture(start, count):
    rows = np.arange(start, start + count)
    codes = rows % 3
    features = np.column_stack((3 * codes + rows % 11, 2 * codes + rows**2 % 17)) / 4
    return features.astype(np.float32), FIRST_LABEL + codes


def main(binary):
    calibrate = reference().CalibratedClassifierCV
    *_, lda, qda, _, _, _ = production_reference()
    train, y = fixture(0, 48)
    calibration, calibration_y = fixture(48, 24)
    query, truth = fixture(72, 15)
    def fit_cases(dtype):
        cases = {}
        X = train.astype(dtype)
        calibration_X = calibration.astype(dtype)
        for offset, suffix in ((FIRST_LABEL, ""), (0, "_float64_boundary")):
            train_y = y - FIRST_LABEL + offset
            calibration_labels = calibration_y - FIRST_LABEL + offset
            query_labels = truth - FIRST_LABEL + offset
            for name, classifier, ensemble in (("lda", lda, True), ("qda", qda, False)):
                cases[name + suffix] = (
                    calibrate(classifier(), cv=3, ensemble=ensemble).fit(X, train_y),
                    query_labels,
                )
            for name, classifier in (("frozen_lda", lda), ("frozen_qda", qda)):
                base = FrozenEstimator(classifier().fit(X, train_y))
                cases[name + suffix] = (
                    calibrate(base, cv=3, ensemble=False).fit(calibration_X, calibration_labels),
                    query_labels,
                )
        return cases

    cases = fit_cases(np.float32)
    wide_cases = fit_cases(np.float64)
    output = iter(subprocess.check_output([binary], text=True).splitlines())
    for name, (model, query_labels) in cases.items():
        observed_name, score = next(output).split()
        assert observed_name == name
        classes = [int(next(output)) for _ in model.classes_]
        np.testing.assert_array_equal(classes, model.classes_)
        observed_labels, observed = [], []
        for _ in query:
            observed_labels.append(int(next(output)))
            observed.append([float(next(output)) for _ in classes])
        predictions = model.predict(query)
        np.testing.assert_array_equal(observed_labels, predictions)
        np.testing.assert_equal(float(score), np.mean(predictions == query_labels))
        expected = model.predict_proba(query)
        # Moxie widens the discriminant and sigmoid working values. Compare
        # with both reference precisions to bound the Float32 path's effect.
        wide_model, _ = wide_cases[name]
        wide_probabilities = wide_model.predict_proba(query.astype(np.float64))
        tolerance = 1e-4 if "lda" in name else 5e-6
        np.testing.assert_allclose(observed, expected, atol=tolerance, rtol=0, err_msg=name)
        np.testing.assert_allclose(observed, wide_probabilities, atol=5e-7, rtol=0, err_msg=name)
        print(f"PASS {name}: exact classes, predictions and accuracy, "
              f"max probability difference {np.max(np.abs(observed - expected)):.3g} vs Float32 "
              f"and {np.max(np.abs(observed - wide_probabilities)):.3g} vs Float64")
    assert next(output, None) is None


if __name__ == "__main__":
    main(sys.argv[1])
