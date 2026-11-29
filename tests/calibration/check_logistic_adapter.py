# SPDX-License-Identifier: BSD-3-Clause
"""Compare typed LogisticRegression calibration with pinned scikit-learn."""
import subprocess
import sys

import numpy as np
from sklearn.frozen import FrozenEstimator

from check_parity import production_reference, reference


def fixture(start, size, classes, dtype=np.float64):
    rows = np.arange(start, start + size)
    codes = rows % classes
    X = np.column_stack((3 * codes + rows % 11, 2 * codes + rows**2 % 17)) / 4
    y = 7 * codes - 3
    return X.astype(dtype), y


def main(binary):
    calibrate = reference().CalibratedClassifierCV
    *_, logistic, _, _ = production_reference()

    def base():
        return logistic(tol=1e-9, max_iter=500)

    X, y = fixture(0, 48, 2)
    query, truth = fixture(48, 16, 2)

    def typed_cases(dtype):
        train_x, train_y = fixture(0, 48, 3, dtype)
        calibration_x, calibration_y = fixture(48, 24, 3, dtype)
        multi_query, multi_truth = fixture(72, 16, 3, dtype)
        return {
            "weighted_float32": (
                calibrate(base(), cv=3, ensemble=False).fit(
                    X.astype(dtype), y.astype(np.int32), sample_weight=1 + np.arange(len(y)) % 5,
                ),
                query.astype(dtype), truth,
            ),
            "frozen_float32": (
                calibrate(
                    FrozenEstimator(base().fit(train_x, train_y.astype(np.float32))), cv=3,
                ).fit(calibration_x, calibration_y.astype(np.float32)),
                multi_query, multi_truth,
            ),
        }

    widened = typed_cases(np.float64)
    cases = {
        **typed_cases(np.float32),
        "default": (calibrate(base(), cv=3).fit(X, y), query, truth),
        "frozen_default": (
            calibrate(FrozenEstimator(base().fit(X, y)), cv=3).fit(query, truth),
            X, y,
        ),
    }

    output = iter(subprocess.check_output([binary], text=True).splitlines())
    for name, (model, query_X, query_y) in cases.items():
        observed_name, score = next(output).split()
        assert observed_name == name
        classes = model.classes_
        np.testing.assert_array_equal([float(next(output)) for _ in classes], classes)
        rows = np.array([
            [float(next(output)) for _ in range(len(classes) + 1)] for _ in query_X
        ])
        predictions = model.predict(query_X)
        expected = model.predict_proba(query_X)
        np.testing.assert_array_equal(rows[:, 0], predictions)
        np.testing.assert_equal(float(score), np.mean(predictions == query_y))
        observed = rows[:, 1:]
        bound = 2e-4 if name in widened else 5e-6
        np.testing.assert_allclose(observed, expected, atol=bound, rtol=0, err_msg=name)
        difference = f"{np.max(np.abs(observed - expected)):.3g}"
        if name in widened:
            # Moxie widens the working values for both fits. The Float64 oracle
            # isolates the reference's sensitivity to its Float32 path.
            wide_model, wide_query, _ = widened[name]
            wide_probabilities = wide_model.predict_proba(wide_query)
            np.testing.assert_allclose(observed, wide_probabilities, atol=5e-6, rtol=0, err_msg=name)
            difference += f" ({np.max(np.abs(observed - wide_probabilities)):.3g} vs Float64)"
        print(f"PASS {name}: exact classes, predictions and accuracy, "
              f"max probability difference {difference}")
    assert next(output, None) is None


if __name__ == "__main__":
    main(sys.argv[1])
