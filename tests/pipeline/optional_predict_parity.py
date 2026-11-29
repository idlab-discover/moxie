"""Compare optional-target predict routing with pinned scikit-learn."""
from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.metadata_routing import process_routing

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main(binary):
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        KMeans: "sklearn/cluster/_kmeans.py",
        process_routing: "sklearn/utils/_metadata_requests.py",
    }
    io.verify_reference([*sources.values(), "sklearn/cluster/_k_means_lloyd.pyx"])
    for obj, relative in sources.items():
        assert Path(getfile(obj)).read_bytes() == (io.REFERENCE / relative).read_bytes()

    actual = io.parse_results(io.run(ROOT, Path(binary).resolve(), capture=True).stdout)
    assert set(actual) == {"float32", "float64"}
    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X = np.array(
                [[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3], [4, 2], [5, 3], [6, 2], [0, 9]],
                dtype=dtype,
            )
            query = np.array([[-4, -2], [5, 2], [0, 18]], dtype=dtype)
            centers = np.array([[-1, -1], [1, 1]], dtype=dtype)
            direct = make_pipeline(
                StandardScaler().set_transform_request(copy="inner_copy"),
                KMeans(n_clusters=2, init=centers, n_init=1),
            )
            expected_direct = direct.fit(X).predict(query.copy(), inner_copy=False)
            nested = make_pipeline(StandardScaler().set_transform_request(copy=True), direct)
            expected_nested = nested.fit(X).predict(query.copy(), copy=True, inner_copy=False)
            name = np.dtype(dtype).name
            assert set(actual[name]) == {"direct", "nested", "query_after"}
            np.testing.assert_array_equal(actual[name]["direct"], expected_direct)
            np.testing.assert_array_equal(actual[name]["nested"], expected_nested)
            # A Mojo Pipeline borrows the caller's query and keeps it intact.
            np.testing.assert_array_equal(actual[name]["query_after"], query)
            with np.testing.assert_raises(TypeError):
                nested.predict(query.copy(), unknown=True)
            nested.steps[0][1].set_transform_request(copy=None)
            with np.testing.assert_raises(UnsetMetadataPassedError):
                nested.predict(query.copy(), copy=False)
            print(f"PASS: {name} direct and nested KMeans labels match exactly")


if __name__ == "__main__":
    main(sys.argv[1])
