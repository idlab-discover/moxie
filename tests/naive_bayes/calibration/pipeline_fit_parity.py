"""Compare Pipeline fit metadata for native Naive Bayes calibration with pinned sklearn."""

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

sources = {
    "nb": "sklearn/naive_bayes.py",
    "calibration": "sklearn/calibration.py",
    "pipeline": "sklearn/pipeline.py",
    "scaler": "sklearn/preprocessing/_data.py",
    "routing": "sklearn/utils/_metadata_requests.py",
}
io.verify_reference(sources.values())
assert Path(_metadata_requests.__file__).read_bytes() == (
    io.REFERENCE / sources["routing"]
).read_bytes()
nb = io.load_pinned(sources["nb"]).GaussianNB
calibrate = io.load_pinned(sources["calibration"]).CalibratedClassifierCV
pipeline_module = io.load_pinned(sources["pipeline"])
pipeline = pipeline_module.make_pipeline
scaler = io.load_pinned(sources["scaler"]).StandardScaler
for name, method in (
    ("nb", nb.fit),
    ("calibration", calibrate.fit),
    ("pipeline", pipeline_module.Pipeline.fit),
    ("scaler", scaler.fit),
):
    io.pinned_code(method, sources[name])

rows = np.arange(24)
codes = rows % 2
X = np.column_stack((2 * codes + rows % 7, rows % 5)).astype(np.float64)
scale = 1.0 + (rows * 2) % 7
training = 1.0 + (rows * 3) % 8
calibration = 1.0 + (rows * 5) % 11
native = np.loadtxt(StringIO(subprocess.check_output([sys.argv[1]], text=True)))

with config_context(enable_metadata_routing=True):
    weighted_scaler = scaler().set_fit_request(sample_weight="scale_weight")
    numeric = calibrate(nb().set_fit_request(sample_weight="training_weight"), cv=2)
    numeric.set_fit_request(sample_weight="calibration_weight")
    text = calibrate(nb().set_fit_request(sample_weight=True), cv=2)
    text.set_fit_request(sample_weight=True)
    array = calibrate(nb().set_fit_request(sample_weight="training_weight"), cv=2)
    array.set_fit_request(sample_weight=False)
    with np.testing.assert_raises_regex(TypeError, "unexpected argument.*sample_weight"):
        pipeline("passthrough", array).fit(X, codes, training_weight=training)
    # The reference inserts sample_weight=None in its inner routing call.
    # An unset self request accepts that argument without weighting calibration.
    array.set_fit_request(sample_weight=None)

    collision = calibrate(nb().set_fit_request(sample_weight=True), cv=2)
    collision.set_fit_request(sample_weight="calibration_weight")
    with np.testing.assert_raises_regex(ValueError, "conflict on sample_weight"):
        _metadata_requests.process_routing(
            pipeline("passthrough", collision),
            "fit",
            sample_weight=training,
            calibration_weight=calibration,
        )
    cases = [
        (
            "Int64, independent aliases",
            pipeline(weighted_scaler, numeric),
            np.array([2**53, 2**53 + 1]),
            dict(scale_weight=scale, training_weight=training, calibration_weight=calibration),
        ),
        (
            "UTF-8, nested pipeline and shared weight",
            pipeline("passthrough", pipeline(weighted_scaler, text)),
            np.array(["ant", "zèbre"]),
            dict(scale_weight=scale, sample_weight=calibration),
        ),
        (
            "Float64, base-only routing",
            pipeline("passthrough", array),
            np.array([0.0, 1.0]),
            dict(training_weight=training),
        ),
    ]
    for case, (name, model, vocabulary, metadata) in enumerate(cases):
        model.fit(X, vocabulary[codes], **metadata)
        np.testing.assert_array_equal(model.classes_, vocabulary)
        np.testing.assert_array_equal(
            vocabulary[native[:, 2 * case].astype(int)], model.predict(X)
        )
        probabilities = model.predict_proba(X)[:, 1]
        actual = native[:, 2 * case + 1]
        np.testing.assert_allclose(actual, probabilities, atol=4e-8, rtol=0)
        print(f"PASS {name}, max probability error {np.max(np.abs(actual - probabilities)):.3g}")
