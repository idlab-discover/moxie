# SPDX-License-Identifier: BSD-3-Clause
"""Compare named native-label calibration against pinned scikit-learn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn import config_context

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
nb_path = "sklearn/naive_bayes.py"
io.verify_reference([calibration_path, nb_path])
CalibratedClassifierCV = io.load_pinned(calibration_path).CalibratedClassifierCV
GaussianNB = io.load_pinned(nb_path).GaussianNB
io.pinned_code(CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(GaussianNB.fit, nb_path)

rows = np.arange(24)
features = np.column_stack((2 * (rows % 2) + rows % 7, rows % 5))
columns = ["masse", "hauteur"]
weights = 1.0 + (rows * 5) % 11
training_weights = 1.0 + (rows * 2) % 7
actual = iter(subprocess.check_output([sys.argv[1]], text=True).splitlines())

for kind, data, labels in (
    ("string", features.astype(np.float32), np.where(rows % 2, "éland", "ant")),
    ("numeric", features.astype(np.float64), 2**53 + rows % 2),
):
    X = pd.DataFrame(data, columns=columns)
    with config_context(enable_metadata_routing=kind == "string"):
        base = GaussianNB()
        if kind == "string":
            model = CalibratedClassifierCV(
                base.set_fit_request(sample_weight="training_weight"), cv=3,
            )
            model.fit(X, labels, sample_weight=weights, training_weight=training_weights)
        else:
            model = CalibratedClassifierCV(base, cv=3, ensemble=False)
            model.fit(X, labels, sample_weight=weights)

    observed_kind, first, second, *header = next(actual).split()
    assert observed_kind == kind
    np.testing.assert_array_equal([first, second], model.feature_names_in_)
    np.testing.assert_array_equal(np.asarray(header[:2], dtype=labels.dtype), model.classes_)
    np.testing.assert_allclose(float(header[2]), model.score(X, labels, sample_weight=weights), rtol=0, atol=1e-14)
    results = [next(actual).split() for _ in rows]
    predictions = np.array([row[0] for row in results], dtype=labels.dtype)
    probabilities = np.array([row[1:] for row in results], dtype=np.float64)
    np.testing.assert_array_equal(predictions, model.predict(X))
    expected = model.predict_proba(X)
    np.testing.assert_allclose(probabilities, expected, rtol=5e-6, atol=5e-6)
    try:
        model.predict(X[columns[::-1]])
    except ValueError as err:
        assert "feature names" in str(err)
    else:
        raise AssertionError("scikit-learn accepted reordered feature names")
    print(f"PASS {kind} named calibration, maximum probability error {np.max(np.abs(probabilities - expected)):.3g}")

assert next(actual, None) is None
