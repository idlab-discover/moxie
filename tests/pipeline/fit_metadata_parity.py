"""Compare Pipeline.fit sample-weight requests with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main():
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        IsotonicRegression: "sklearn/isotonic.py",
    }
    io.verify_reference(list(sources.values()))
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes()

    binary = ROOT / "builds/tests/pipeline/test_pipeline_fit_metadata"
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert set(actual) == {"float32", "float64"}
    for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-12)):
        X = np.arange(4, dtype=dtype).reshape(-1, 1)
        y = np.array([0, 4, 2, 8], dtype=dtype)
        scale_weights = np.array([1, 1, 1, 5], dtype=dtype)
        model_weights = np.array([1, 1, 3, 1], dtype=dtype)
        scale = StandardScaler()
        model = IsotonicRegression()
        pipe = Pipeline([("scale", scale), ("model", model)])
        expected = {}
        with config_context(enable_metadata_routing=True):
            scale.set_fit_request(sample_weight=True)
            with np.testing.assert_raises(UnsetMetadataPassedError):
                pipe.fit(X, y, sample_weight=model_weights)
            scale.set_fit_request(sample_weight="scale_weights")
            model.set_fit_request(sample_weight="model_weights")
            separate = {"scale_weights": scale_weights, "model_weights": model_weights}
            with np.testing.assert_raises(TypeError):
                pipe.fit(X, y, **separate, typo=scale_weights)
            expected["separate"] = pipe.fit(X, y, **separate).predict(X)
            expected["separate_mean"] = scale.mean_.copy()

            scale.set_fit_request(sample_weight=True)
            model.set_fit_request(sample_weight=True)
            expected["shared"] = pipe.fit(X, y, sample_weight=model_weights).predict(X)
            expected["shared_mean"] = scale.mean_.copy()

            model.set_fit_request(sample_weight=False)
            expected["prefix_only"] = pipe.fit(X, y, sample_weight=model_weights).predict(X)
            model.set_fit_request(sample_weight=True)
            scale.set_fit_request(sample_weight=False)
            expected["declined"] = pipe.fit(X, y, sample_weight=model_weights).predict(X)
            expected["declined_mean"] = scale.mean_.copy()
            expected["empty"] = pipe.fit(X, y).predict(X)

            terminal = Pipeline([
                ("identity", "passthrough"),
                ("model", IsotonicRegression().set_fit_request(sample_weight=True)),
            ])
            expected["terminal_only"] = terminal.fit(X, y, sample_weight=model_weights).predict(X)

        outputs = actual[np.dtype(dtype).name]
        assert outputs.keys() == expected.keys()
        largest = max(
            io.close(outputs[name], value, 0, tolerance, name)
            for name, value in expected.items()
        )
        print(f"PASS: {np.dtype(dtype).name} fit metadata. Maximum absolute error {largest:.3g}.")


if __name__ == "__main__":
    main()
