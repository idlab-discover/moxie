"""Compare independently routed native-label calibration weights with pinned sklearn."""

from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.utils import _metadata_requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

nb_source = "sklearn/naive_bayes.py"
calibration_source = "sklearn/calibration.py"
routing_source = "sklearn/utils/_metadata_requests.py"
io.verify_reference([nb_source, calibration_source, routing_source])
assert Path(_metadata_requests.__file__).read_bytes() == (
    io.REFERENCE / routing_source
).read_bytes()
nb = io.load_pinned(nb_source)
calibration = io.load_pinned(calibration_source)
io.pinned_code(nb.GaussianNB.fit, nb_source)
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_source)

rows = np.arange(24)
codes = rows % 2
X = np.column_stack((2 * codes + rows % 7, rows % 5))
training = 1.0 + (rows * 3) % 8
calibration_weights = 1.0 + (rows * 5) % 11
native = np.loadtxt(StringIO(subprocess.check_output([sys.argv[1]], text=True)))
native = native.reshape(3, len(rows), 4)

with config_context(enable_metadata_routing=True):
    for name, vocabulary, dtype, column in (
        ("Int64", np.array([2**53, 2**53 + 1]), np.float64, 0),
        ("UTF-8", np.array(["ant", "zèbre"]), np.float32, 1),
    ):
        # The wrapper widens Float32 inputs before fitting the Float64 base.
        features = X.astype(dtype).astype(np.float64, copy=False)
        for case, (calibration_weight, training_weight) in enumerate(
            [(calibration_weights, training), (None, training), (calibration_weights, None)]
        ):
            base = nb.GaussianNB().set_fit_request(sample_weight="training_weight")
            model = calibration.CalibratedClassifierCV(base, cv=2)
            metadata = {} if training_weight is None else {"training_weight": training_weight}
            model.fit(features, vocabulary[codes], sample_weight=calibration_weight, **metadata)
            np.testing.assert_array_equal(model.classes_, vocabulary)
            predicted = vocabulary[native[case, :, column].astype(int)]
            np.testing.assert_array_equal(predicted, model.predict(features))
            probabilities = model.predict_proba(features)[:, 1]
            np.testing.assert_allclose(native[case, :, column + 2], probabilities, atol=4e-8, rtol=0)
            error = np.max(np.abs(native[case, :, column + 2] - probabilities))
            print(f"PASS {name}, case {case + 1}, max probability error {error:.3g}")
