# SPDX-License-Identifier: BSD-3-Clause
"""Check routed implicit LinearSVC calibration against pinned scikit-learn."""

from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.utils import _metadata_requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
svm_base_path = "sklearn/svm/_base.py"
svm_path = "sklearn/svm/_classes.py"
pipeline_path = "sklearn/pipeline.py"
scaler_path = "sklearn/preprocessing/_data.py"
routing_path = "sklearn/utils/_metadata_requests.py"
io.verify_reference([
    calibration_path, svm_base_path, svm_path, pipeline_path, scaler_path, routing_path,
])
assert Path(_metadata_requests.__file__).read_bytes() == (io.REFERENCE / routing_path).read_bytes()

calibration = io.load_pinned(calibration_path)
svm_base = io.load_pinned(svm_base_path, register=True)
calibration.LinearSVC = io.load_pinned(svm_path).LinearSVC
pipeline = io.load_pinned(pipeline_path)
scaler = io.load_pinned(scaler_path)
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(calibration.LinearSVC.fit, svm_path)
assert calibration.LinearSVC.fit.__wrapped__.__globals__["_fit_liblinear"] is svm_base._fit_liblinear
io.pinned_code(pipeline.Pipeline.fit, pipeline_path)
io.pinned_code(scaler.StandardScaler.fit, scaler_path)

rows = np.arange(24)
labels = rows % 2
X = np.column_stack((2 * labels + rows % 7, rows % 5)).astype(np.float64)
X32 = X.astype(np.float32)
y = 5 * labels - 7
weights = 1.0 + (rows * 5) % 11
scale_weights = 1.0 + (rows * 2) % 7
native = np.loadtxt(StringIO(subprocess.check_output([sys.argv[1]], text=True)))

with config_context(enable_metadata_routing=True):
    direct = calibration.CalibratedClassifierCV(cv=2, ensemble=False)
    direct.fit(X32, y, sample_weight=weights)
    calibrated = calibration.CalibratedClassifierCV(cv=2)
    calibrated.set_fit_request(sample_weight=True)
    chain = pipeline.make_pipeline(
        scaler.StandardScaler().set_fit_request(sample_weight="scale_weight"),
        calibrated,
    )
    chain.fit(X, y, sample_weight=weights, scale_weight=scale_weights)

with config_context(enable_metadata_routing=False):
    direct_chain = pipeline.make_pipeline(
        scaler.StandardScaler(), calibration.CalibratedClassifierCV(cv=2),
    )
    direct_chain.fit(X, y, calibratedclassifiercv__sample_weight=weights)

for offset, name, model, features in (
    (0, "Float32 pooled direct fit", direct, X32),
    (3, "Float64 ensemble Pipeline", chain, X),
    (6, "Float64 Pipeline with direct final-step weights", direct_chain, X),
):
    np.testing.assert_array_equal(model.classes_, [-7, -2])
    np.testing.assert_array_equal(native[:, offset], model.predict(features))
    expected = model.predict_proba(features)
    actual = native[:, offset + 1:offset + 3]
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
    print(f"PASS {name}, max probability error {np.max(np.abs(actual - expected)):.3g}")
