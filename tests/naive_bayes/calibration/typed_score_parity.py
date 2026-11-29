"""Compare routed accuracy for native-label calibration with pinned sklearn."""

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
    "naive_bayes": "sklearn/naive_bayes.py",
    "calibration": "sklearn/calibration.py",
    "pipeline": "sklearn/pipeline.py",
    "scalers": "sklearn/preprocessing/_data.py",
    "routing": "sklearn/utils/_metadata_requests.py",
}
io.verify_reference(sources.values())
assert Path(_metadata_requests.__file__).read_bytes() == (
    io.REFERENCE / sources["routing"]
).read_bytes()
nb = io.load_pinned(sources["naive_bayes"])
calibration = io.load_pinned(sources["calibration"])
pipeline = io.load_pinned(sources["pipeline"])
scalers = io.load_pinned(sources["scalers"])
io.pinned_code(nb.GaussianNB.fit, sources["naive_bayes"])
io.pinned_code(calibration.CalibratedClassifierCV.fit, sources["calibration"])
io.pinned_code(pipeline.Pipeline.score, sources["pipeline"])
io.pinned_code(scalers.StandardScaler.fit, sources["scalers"])

native_scores = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(native_scores) == 2
rows = np.arange(24)
codes = rows % 2
X = np.column_stack((12 * codes + rows % 3, rows % 5)).astype(np.float64)
weights = np.array([5.0, 1.0, 1.0, 1.0])

with config_context(enable_metadata_routing=True):
    for vocabulary, score in zip(
        [np.array([2**53, 2**53 + 1], dtype=np.int64), np.array(["ant", "zèbre"])],
        native_scores,
        strict=True,
    ):
        y = vocabulary[codes]
        model = calibration.CalibratedClassifierCV(nb.GaussianNB(), cv=2)
        model.set_score_request(sample_weight="evaluation_weight")
        parent = pipeline.make_pipeline(scalers.StandardScaler(), model)
        parent.fit(X, y)
        expected = vocabulary[[1, 1, 0, 1]]
        # Resolve the alias separately because sklearn's score also routes a default sample_weight.
        routing = _metadata_requests.process_routing(
            parent, "score", evaluation_weight=weights,
        )
        resolved = routing.calibratedclassifiercv.score["sample_weight"]
        np.testing.assert_array_equal(resolved, weights)
        model.set_score_request(sample_weight=True)
        reference = parent.score(X[:4], expected, sample_weight=resolved)
        np.testing.assert_equal(float(score), reference)
        print(f"PASS {y.dtype} routed weighted accuracy ({reference})")
