"""Compare borrowed Pipeline slice inverse transforms with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_raises
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def expected_results(dtype):
    X = np.array([[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3],
                  [4, 2], [5, 3], [6, 2], [0, 9]], dtype=dtype)
    query = np.array([[-4, -2], [5, 2], [0, 18]], dtype=dtype)
    pipe = make_pipeline(StandardScaler(), PCA(n_components=1), StandardScaler(with_mean=False))
    prefix = pipe[:-1]
    pipe.fit(X)
    with assert_raises(ValueError):
        prefix.inverse_transform(query)
    nested = Pipeline([("scaler", pipe[0]), ("tail", pipe[1:])])
    scaled = pipe[0].transform(query)
    projected = prefix.transform(query)
    transformed = pipe[:].transform(query)
    expected = {
        "prefix": prefix.inverse_transform(projected),
        "full": pipe[:].inverse_transform(transformed),
        "tail": pipe[1:].inverse_transform(transformed),
        "leaf": pipe[1:2].inverse_transform(projected),
        "immediate_full": nested[:].inverse_transform(transformed),
        "immediate_prefix": nested[:-1].inverse_transform(scaled),
        "immediate_tail": nested[-1:].inverse_transform(transformed),
    }
    pipe.fit(X + 2)
    expected["refitted_prefix"] = prefix.inverse_transform(prefix.transform(query))
    return expected


def main(binary):
    sources = {
        PCA: "sklearn/decomposition/_pca.py",
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
    }
    io.verify_reference(sources.values())
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes()

    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert actual.keys() == {"float32", "float64"}
    for dtype, atol in ((np.float32, 1e-5), (np.float64, 1e-12)):
        name = dtype.__name__
        expected = expected_results(dtype)
        assert actual[name].keys() == expected.keys()
        error = max(io.close(actual[name][key], value, 0, atol, key)
                    for key, value in expected.items())
        print(f"PASS: {name} slice inverse transforms, maximum absolute error {error:.3g}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
         ROOT / "builds/tests/pipeline/test_pipeline_slice_inverse")
