"""Compare typed identity steps with the pinned sklearn Pipeline."""
from inspect import getfile
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def reference(dtype):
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
    sources = {
        Pipeline: "sklearn/pipeline.py",
        DummyRegressor: "sklearn/dummy.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
    }
    io.verify_reference(sources.values())
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes()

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
        expected_values, expected_names = reference(dtype)
        values, names = results[dtype.__name__]
        np.testing.assert_array_equal(values, expected_values)
        assert names == expected_names, (names, expected_names)
    print("PASS: Float32 and Float64 passthrough compositions match sklearn exactly.")


if __name__ == "__main__":
    main()
