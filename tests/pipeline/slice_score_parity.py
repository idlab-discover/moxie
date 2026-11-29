"""Compare aggregate scoring of borrowed slices with pinned scikit-learn."""
from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main(binary):
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        LogisticRegression: "sklearn/linear_model/_logistic.py",
        KMeans: "sklearn/cluster/_kmeans.py",
        KernelDensity: "sklearn/neighbors/_kde.py",
    }
    io.verify_reference(sources.values())
    for obj, relative in sources.items():
        assert Path(getfile(obj)).read_bytes() == (io.REFERENCE / relative).read_bytes()

    X = np.array([[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3],
                  [4, 2], [5, 3], [6, 2], [0, 9]], dtype=np.float64)
    query = np.array([[-4, -2], [5, 2], [0, 18]], dtype=np.float64)
    y = np.array([-2] * 4 + [7] * 5, dtype=np.int64)
    truth = np.array([7, -2, 7], dtype=np.int64)
    weights = np.array([1, 4, 1], dtype=np.float64)
    classifier = make_pipeline(
        StandardScaler(), StandardScaler(with_mean=False), LogisticRegression()
    ).fit(X, y)
    classifier_slice = classifier[:]
    expected_classifier = {
        "ordinary": classifier_slice.score(query, truth),
        "weighted": classifier_slice.score(query, truth, sample_weight=weights),
    }
    classifier.fit(X, 5 - y)
    expected_classifier["refitted"] = classifier_slice.score(query, truth, sample_weight=weights)
    assert expected_classifier["ordinary"] != expected_classifier["weighted"]
    assert expected_classifier["weighted"] != expected_classifier["refitted"]

    unsupervised = make_pipeline(
        StandardScaler(),
        KMeans(2, init=np.array([[-1., -1.], [1., 1.]]), n_init=1),
        KernelDensity(),
    ).fit(X)
    prefix = unsupervised[:-1]
    expected_unsupervised = {
        "ordinary_cluster": prefix.score(query),
        "weighted_cluster": prefix.score(query, sample_weight=weights),
        "density": unsupervised[:].score(query),
    }
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert actual.keys() == {"classifier", "unsupervised"}
    # Allow Float64 rounding differences from scaling, distance and log reductions.
    for name, expected, atol in (
        ("classifier", expected_classifier, 0),
        ("unsupervised", expected_unsupervised, 1e-12),
    ):
        assert actual[name].keys() == expected.keys()
        error = max(
            io.close(actual[name][key], value, 0, atol, key)
            for key, value in expected.items()
        )
        print(f"PASS: {name} slice scores, maximum absolute error {error:.3g}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
         ROOT / "builds/tests/pipeline/test_pipeline_slice_score")
