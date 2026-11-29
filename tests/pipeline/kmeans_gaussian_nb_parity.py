"""Compare the dense KMeans to GaussianNB pipeline with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main(binary):
    sources = {
        KMeans: "sklearn/cluster/_kmeans.py",
        GaussianNB: "sklearn/naive_bayes.py",
        make_pipeline: "sklearn/pipeline.py",
        clone: "sklearn/base.py",
    }
    io.verify_reference(sources.values())
    for implementation, relative in sources.items():
        assert Path(getfile(implementation)).read_bytes() == (
            io.REFERENCE / relative
        ).read_bytes(), relative

    i = np.arange(20)
    X = np.column_stack((4 * (i % 10) + i // 10, (7 * i) % 11))
    y = np.where(i % 10 >= 5, 7, -2)
    y[[2, 17]] = [7, -2]
    i = np.arange(5)
    query = np.column_stack((9 * i + 2, (3 * i) % 11))
    query[2] = [18, 10]
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert set(actual) == {"float32", "float32_refit", "float64", "float64_refit"}

    for dtype, tolerance in ((np.float32, 4e-6), (np.float64, 1e-12)):
        train = X.astype(dtype)
        held_out = query.astype(dtype)
        pipe = make_pipeline(KMeans(10, n_init=4, random_state=0), GaussianNB()).fit(train, y)
        fresh = clone(pipe).fit(train, y)
        fresh.set_params(gaussiannb__var_smoothing=0.05).fit(train, y + 10)
        for suffix, model in (("", pipe), ("_refit", fresh)):
            name = dtype.__name__ + suffix
            native = actual[name]
            np.testing.assert_array_equal(native["classes"], model.classes_)
            np.testing.assert_array_equal(native["prediction"], model.predict(held_out))
            probabilities = model.predict_proba(held_out)
            assert np.any((probabilities > 0.05) & (probabilities < 0.95)), name
            error = io.close(native["probabilities"], probabilities, 0, tolerance, name)
            print(f"PASS: {name} classes and predictions exact, max probability error {error:.3g}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else
         ROOT / "builds/tests/pipeline/test_kmeans_gaussian_nb")
