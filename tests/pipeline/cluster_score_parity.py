"""Compare direct and nested cluster pipeline scores with pinned scikit-learn."""
from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.cluster import BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main(binary):
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        KMeans: "sklearn/cluster/_kmeans.py",
        BisectingKMeans: "sklearn/cluster/_bisect_k_means.py",
    }
    io.verify_reference([*sources.values(), "sklearn/cluster/_k_means_lloyd.pyx"])
    for obj, relative in sources.items():
        assert Path(getfile(obj)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    actual = io.parse_results(io.run(ROOT, Path(binary).resolve(), capture=True).stdout)
    assert set(actual) == {
        f"{model}_{dtype}"
        for model in ("kmeans", "minibatch", "bisecting")
        for dtype in ("f32", "f64")
    }
    with config_context(enable_metadata_routing=False):
        # Both implementations learn the same two centers on repeated points.
        # Float32 scaling and reduction round differently across implementations.
        for dtype, suffix, atol in [(np.float32, "f32", 1e-5), (np.float64, "f64", 1e-12)]:
            X = np.array([[2, -2]] * 4 + [[6, 4]] * 4, dtype=dtype)
            query = np.array([[3, -2], [4, 4], [8, 7]], dtype=dtype)
            weights = np.array([-1, 1, -1, 2, -1, 4], dtype=dtype)[1::2]
            init = np.array([[-1, -1], [1, 1]], dtype=dtype)
            cases = {
                "kmeans": make_pipeline(
                    StandardScaler(),
                    KMeans(2, init=init, n_init=1),
                ),
                "minibatch": make_pipeline(
                    StandardScaler(with_std=False),
                    make_pipeline(
                        StandardScaler(with_mean=False),
                        MiniBatchKMeans(2, init=init, n_init=1, random_state=42),
                    ),
                ),
                "bisecting": make_pipeline(
                    StandardScaler(with_std=False),
                    StandardScaler(with_mean=False),
                    BisectingKMeans(2, random_state=42),
                ),
            }
            for name, pipe in cases.items():
                pipe.fit(X)
                result = actual[f"{name}_{suffix}"]
                error = max(
                    io.close(result["ordinary"], pipe.score(query), 0, atol, f"{name} score"),
                    io.close(
                        result["weighted"],
                        pipe.score(query, sample_weight=weights),
                        0, atol, f"{name} weighted score",
                    ),
                )
                print(f"PASS: {name} {suffix} cluster pipeline scores, maximum error {error:.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
