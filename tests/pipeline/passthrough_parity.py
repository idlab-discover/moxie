"""Compare typed identity steps with the pinned sklearn Pipeline."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def reference(dtype, Pipeline, DummyRegressor, StandardScaler):
    X = np.array([[0], [2]], dtype=dtype)
    y = np.array([0, 8], dtype=dtype)
    predictor = Pipeline([("passthrough", None), ("dummyregressor", DummyRegressor())])
    predictions = predictor.fit(X, y).predict(X)
    prefix = Pipeline([("passthrough", "passthrough"), ("standardscaler", StandardScaler())])
    prefix_values = prefix.fit_transform(X)
    tail = Pipeline([("standardscaler", StandardScaler()), ("passthrough", "passthrough")])
    assert not tail.__sklearn_is_fitted__()
    tail_values = tail.fit_transform(X)
    assert tail.__sklearn_is_fitted__()
    original = tail.inverse_transform(tail_values)
    fresh = clone(tail)
    assert not fresh.__sklearn_is_fitted__()
    fresh.fit(X + dtype(4))
    refit = fresh.transform(X)
    nested = Pipeline([("passthrough", "passthrough"), ("tail", fresh)]).fit(X)
    identity = Pipeline([("first", "passthrough"), ("last", "passthrough")])
    assert identity.__sklearn_is_fitted__()
    assert identity.get_feature_names_out() is None
    np.testing.assert_array_equal(identity.transform(X), X)

    values = np.concatenate([
        predictions, prefix_values.ravel(), tail_values.ravel(),
        original.ravel(), refit.ravel(), nested.transform(X).ravel(),
    ])
    names = [*prefix.get_feature_names_out(), *tail.get_feature_names_out(["height"])]
    return values, names


def main():
    pipeline_source = "sklearn/pipeline.py"
    dummy_source = "sklearn/dummy.py"
    scaler_source = "sklearn/preprocessing/_data.py"
    io.verify_reference([pipeline_source, dummy_source, scaler_source])
    Pipeline = io.load_pinned(pipeline_source).Pipeline
    DummyRegressor = io.load_pinned(dummy_source).DummyRegressor
    StandardScaler = io.load_pinned(scaler_source).StandardScaler
    io.pinned_code(Pipeline.fit, pipeline_source)
    io.pinned_code(Pipeline.inverse_transform, pipeline_source)
    io.pinned_code(DummyRegressor.fit, dummy_source)
    io.pinned_code(StandardScaler.fit, scaler_source)

    output = subprocess.check_output(
        [ROOT / "builds/tests/pipeline/test_pipeline_passthrough"], text=True, cwd=ROOT
    )
    results = {}
    for line in output.splitlines():
        dtype, *fields = line.split()
        assert dtype not in results
        results[dtype] = (list(map(float, fields[:-2])), fields[-2:])
    assert set(results) == {"float32", "float64"}, results
    for dtype in [np.float32, np.float64]:
        expected_values, expected_names = reference(dtype, Pipeline, DummyRegressor, StandardScaler)
        values, names = results[dtype.__name__]
        np.testing.assert_array_equal(values, expected_values)
        assert names == expected_names, (names, expected_names)
    print("PASS: Float32 and Float64 passthrough compositions match sklearn exactly.")


if __name__ == "__main__":
    main()
