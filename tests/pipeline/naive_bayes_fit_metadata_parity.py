# SPDX-License-Identifier: BSD-3-Clause
"""Compare separately routed StandardScaler and GaussianNB weights with sklearn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.utils import _metadata_requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

sources = {
    "pipeline": "sklearn/pipeline.py",
    "scalers": "sklearn/preprocessing/_data.py",
    "nb": "sklearn/naive_bayes.py",
    "routing": "sklearn/utils/_metadata_requests.py",
    "threshold": "sklearn/model_selection/_classification_threshold.py",
}
io.verify_reference(sources.values())
assert Path(_metadata_requests.__file__).read_bytes() == (
    io.REFERENCE / sources["routing"]
).read_bytes()
pipeline = io.load_pinned(sources["pipeline"])
scalers = io.load_pinned(sources["scalers"])
nb = io.load_pinned(sources["nb"])
threshold = io.load_pinned(sources["threshold"])
io.pinned_code(pipeline.Pipeline.fit, sources["pipeline"])
io.pinned_code(pipeline.Pipeline.get_metadata_routing, sources["pipeline"])
io.pinned_code(scalers.StandardScaler.fit, sources["scalers"])
io.pinned_code(nb.GaussianNB.fit, sources["nb"])

binary = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "builds/tests/pipeline/test_naive_bayes_fit_metadata"
actual = io.parse_results(subprocess.check_output([binary], text=True))
assert set(actual) == {"float32", "float64"}
i = np.arange(12)
y = np.where(i % 2 == 0, -2, 7)
for dtype, result in sorted(actual.items()):
    X = np.column_stack((i % 4 + i % 2, (i * 7) % 13)).astype(dtype)
    scale = (1 + i % 3).astype(dtype)
    train = ((1 + i % 5) / 2).astype(dtype)
    # Float32 standardization and Gaussian statistics round in the feature dtype.
    atol = 2e-6 if dtype == "float32" else 1e-12
    with config_context(enable_metadata_routing=True):
        scaler = scalers.StandardScaler().set_fit_request(sample_weight=True)
        classifier = nb.GaussianNB()
        model = pipeline.make_pipeline(scaler, classifier)
        with np.testing.assert_raises(UnsetMetadataPassedError):
            model.fit(X, y, sample_weight=scale)
        scaler.set_fit_request(sample_weight="scale_weights")
        classifier.set_fit_request(sample_weight="train_weights")
        with np.testing.assert_raises(TypeError):
            model.fit(X, y, typo=scale)
        with np.testing.assert_raises(ValueError):
            model.fit(X, y, train_weights=X)
        model.fit(X, y, scale_weights=scale, train_weights=train)
        io.close(result["classes"], model.classes_, 0, 0, f"{dtype} classes")
        io.close(result["predictions"], model.predict(X), 0, 0, f"{dtype} predictions")
        io.close(result["mean"], scaler.mean_, 0, atol, f"{dtype} scaler mean")
        io.close(result["counts"], classifier.class_count_, 0, 0, f"{dtype} counts")
        error = io.close(result["probabilities"], model.predict_proba(X), 0, atol,
                         f"{dtype} probabilities")
        fixed = threshold.FixedThresholdClassifier(model, threshold=0.7)
        fixed.fit(X, y, scale_weights=scale, train_weights=train)
        io.close(result["fixed_predictions"], fixed.predict(X), 0, 0,
                 f"{dtype} routed threshold predictions")
        io.close(result["fixed_probabilities"], fixed.predict_proba(X), 0, atol,
                 f"{dtype} routed threshold probabilities")
        model.fit(X, y, scale_weights=scale)
        io.close(result["scale_only_counts"], classifier.class_count_, 0, 0,
                 f"{dtype} unweighted class counts")
        model.fit(X, y, train_weights=train)
        io.close(result["train_only_mean"], scaler.mean_, 0, atol,
                 f"{dtype} unweighted scaler mean")
        scaler.set_fit_request(sample_weight=True)
        classifier.set_fit_request(sample_weight=True)
        model.fit(X, y, sample_weight=scale)
        io.close(result["shared_counts"], classifier.class_count_, 0, 0,
                 f"{dtype} shared weights class counts")
    print(f"PASS {dtype} routed GaussianNB Pipeline, max probability error {error:.3g}")
