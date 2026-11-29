"""Compare supervised inference copy routing against the pinned sklearn pipeline."""
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.utils.metadata_routing import process_routing

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

PIPELINE = "sklearn/pipeline.py"
SCALERS = "sklearn/preprocessing/_data.py"
LDA = "sklearn/discriminant_analysis.py"
FROZEN = "sklearn/frozen/_frozen.py"
io.verify_reference([PIPELINE, SCALERS, LDA, FROZEN, "sklearn/utils/_metadata_requests.py"])
pipeline = io.load_pinned(PIPELINE)
scalers = io.load_pinned(SCALERS)
discriminant = io.load_pinned(LDA)
Frozen = io.load_pinned(FROZEN).FrozenEstimator
methods = ("predict", "predict_proba", "predict_log_proba", "decision_function", "score", "transform")
for method in methods:
    io.pinned_code(getattr(pipeline.Pipeline, method), PIPELINE)
io.pinned_code(scalers.StandardScaler.transform, SCALERS)
io.pinned_code(discriminant.LinearDiscriminantAnalysis.fit, LDA)

binary = ROOT / "builds/tests/pipeline/test_pipeline_nested_copy_inference"
actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
assert set(actual) == {"float32", "float64"}

with config_context(enable_metadata_routing=True):
    # Float32 scaling and SVD round earlier in sklearn. LDA components also
    # have an arbitrary sign, so align the projection before comparing.
    for dtype, tolerance in ((np.float32, 1e-5), (np.float64, 1e-12)):
        X = np.array([[-4, 0], [-3, 1], [-2, 0], [-2, 2], [2, 0], [3, 1], [4, 0], [4, 2]], dtype=dtype)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        # Keep logits away from Float32 probability saturation in sklearn.
        query = np.array([[-0.5, 1], [0, 1], [0.5, 1]], dtype=dtype)
        targets = np.array([0, 1, 0])
        weights = np.array([1, 2, 3], dtype=dtype)
        first = scalers.StandardScaler().set_transform_request(copy="first_copy")
        second = scalers.StandardScaler().set_transform_request(copy="second_copy")
        third = scalers.StandardScaler().set_transform_request(copy="third_copy")
        lda = discriminant.LinearDiscriminantAnalysis().set_score_request(sample_weight=True)
        pipe = pipeline.make_pipeline(
            pipeline.make_pipeline(first, second), pipeline.make_pipeline(third, lda)
        ).fit(X, y)
        metadata = {"first_copy": False, "second_copy": True, "third_copy": False}
        prediction = pipe.predict(query.copy(), **metadata)
        exact = {f"prediction_{i}": label for i, label in enumerate(prediction)}
        exact["score"] = pipe.score(query.copy(), targets, **metadata)
        exact["weighted_score"] = pipe.score(query.copy(), targets, sample_weight=weights, **metadata)
        frozen = Frozen(Frozen(pipe))
        exact["frozen_score"] = frozen.score(
            query.copy(), targets, sample_weight=weights, **metadata
        )
        identity = scalers.StandardScaler(with_mean=False, with_std=False).set_transform_request(
            copy="outer_copy"
        )
        parent = pipeline.make_pipeline(identity, frozen).fit(X, y)
        combined = dict(metadata, outer_copy=False)
        # The reference parent cannot route aliases inside FrozenEstimator.
        with np.testing.assert_raises_regex(TypeError, "unexpected argument"):
            process_routing(parent, "score", **combined)
        intermediate = identity.transform(query.copy(), copy=False)
        exact["frozen_nested_score"] = frozen.score(
            intermediate, targets, sample_weight=weights, **metadata
        )
        # Mojo's borrowed-input scaler returns owned data for either copy flag.
        exact["query_after"] = query
        name = np.dtype(dtype).name
        projection = pipe.transform(query.copy(), **metadata)
        assert projection.dtype == dtype
        signs = np.where(np.sum(actual[name]["projection"] * projection, axis=0) < 0, -1, 1)
        numeric = {
            "probability": pipe.predict_proba(query.copy(), **metadata),
            "log_probability": pipe.predict_log_proba(query.copy(), **metadata),
            "decision": pipe.decision_function(query.copy(), **metadata),
            "projection": projection * signs,
        }
        assert set(actual[name]) == set(exact) | set(numeric)
        for key, expected in exact.items():
            np.testing.assert_array_equal(actual[name][key], expected, err_msg=f"{name} {key}")
        errors = [
            io.close(actual[name][key], expected, 0, tolerance, f"{name} {key}")
            for key, expected in numeric.items()
        ]
        print(f"PASS: {name} exact labels and scores, max array error {max(errors):.3g}")
