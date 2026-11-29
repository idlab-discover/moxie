"""Compare direct and nested cluster pipeline scores with pinned scikit-learn."""
from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.cluster import BisectingKMeans, KMeans, MiniBatchKMeans
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.frozen import FrozenEstimator
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.metadata_routing import process_routing

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def score_with_metadata(pipe, X, **metadata):
    # The pinned Pipeline.score always inserts sample_weight=None. Use its
    # router with the supplied key only and follow the same transform chain.
    while isinstance(pipe, Pipeline):
        routed = process_routing(pipe, "score", **metadata)
        for name, prefix in pipe.steps[:-1]:
            X = prefix.transform(X, **routed[name].transform)
        name, pipe = pipe.steps[-1]
        metadata = routed[name].score
    return pipe.score(X, **metadata)


def main(binary):
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        KMeans: "sklearn/cluster/_kmeans.py",
        BisectingKMeans: "sklearn/cluster/_bisect_k_means.py",
        FrozenEstimator: "sklearn/frozen/_frozen.py",
        KernelDensity: "sklearn/neighbors/_kde.py",
    }
    sources[process_routing] = "sklearn/utils/_metadata_requests.py"
    io.verify_reference([*sources.values(), "sklearn/cluster/_k_means_lloyd.pyx"])
    for obj, relative in sources.items():
        assert Path(getfile(obj)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    actual = io.parse_results(io.run(ROOT, Path(binary).resolve(), capture=True).stdout)
    assert set(actual) == {
        f"{model}{route}_{dtype}"
        for model in ("kmeans", "minibatch", "bisecting")
        for route in ("", "_routed")
        for dtype in ("f32", "f64")
    } | {"frozen_kmeans_f32", "frozen_kmeans_f64", "density_copy"}
    with config_context(enable_metadata_routing=False):
        # Both implementations learn the same two centers on repeated points.
        # Float32 scaling and reduction round differently across implementations.
        for dtype, suffix, atol in [(np.float32, "f32", 1e-5), (np.float64, "f64", 1e-12)]:
            X = np.array([[2, -2]] * 4 + [[6, 4]] * 4, dtype=dtype)
            query = np.array([[3, -2], [4, 4], [8, 7]], dtype=dtype)
            weights = np.array([-1, 1, -1, 2, -1, 4], dtype=dtype)[1::2]
            init = np.array([[-1, -1], [1, 1]], dtype=dtype)
            scaler = StandardScaler().fit(X)
            clusterer = KMeans(2, init=init, n_init=1).fit(scaler.transform(X))
            frozen = FrozenEstimator(FrozenEstimator(clusterer))
            pipe = make_pipeline(StandardScaler(), frozen).fit(X)
            result = actual[f"frozen_kmeans_{suffix}"]
            error = io.close(
                result["ordinary"], pipe.score(query), 0, atol, "frozen KMeans score"
            )
            with config_context(enable_metadata_routing=True):
                clusterer.set_score_request(sample_weight="validation_weight")
                pipe[0].set_transform_request(copy="scale_copy")
                error = max(
                    error,
                    io.close(
                        result["weighted"],
                        score_with_metadata(
                            pipe, query.copy(), validation_weight=weights, scale_copy=False
                        ),
                        0, atol, "frozen KMeans routed score",
                    ),
                )
                frozen_pipeline = FrozenEstimator(FrozenEstimator(pipe))
                identity = StandardScaler(with_mean=False, with_std=False).set_transform_request(
                    copy="outer_copy"
                )
                parent = make_pipeline(identity, frozen_pipeline).fit(X)
                with np.testing.assert_raises_regex(TypeError, "unexpected argument"):
                    process_routing(parent, "score", scale_copy=False, outer_copy=True)
                reference = {"validation_weight": weights, "scale_copy": False}
                error = max(
                    error,
                    io.close(
                        result["whole_pipeline"], score_with_metadata(pipe, query.copy(), **reference),
                        0, atol, "whole frozen KMeans pipeline score",
                    ),
                    io.close(
                        result["nested_pipeline"],
                        score_with_metadata(pipe, identity.transform(query, copy=True), **reference),
                        0, atol, "nested frozen KMeans pipeline score",
                    ),
                )
            print(f"PASS: frozen KMeans {suffix} pipeline scores, maximum error {error:.3g}")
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
                with config_context(enable_metadata_routing=True):
                    final = pipe[-1][-1] if name == "minibatch" else pipe[-1]
                    if name == "kmeans":
                        with np.testing.assert_raises(UnsetMetadataPassedError):
                            pipe.score(query, sample_weight=weights)
                        final.set_score_request(sample_weight=True)
                        pipe[0].set_transform_request(copy=True)
                        routed = pipe.score(query.copy(), sample_weight=weights, copy=False)
                        final.set_score_request(sample_weight=False)
                        with np.testing.assert_raises(TypeError):
                            pipe.score(query, sample_weight=weights)
                    else:
                        final.set_score_request(sample_weight="validation_weight")
                        with np.testing.assert_raises_regex(TypeError, "sample_weight"):
                            pipe.score(query, validation_weight=weights)
                        if name == "minibatch":
                            pipe[0].set_transform_request(copy="outer_copy")
                            pipe[-1][0].set_transform_request(copy="inner_copy")
                            routed = score_with_metadata(
                                pipe, query.copy(), validation_weight=weights,
                                outer_copy=True, inner_copy=False,
                            )
                        else:
                            routed = score_with_metadata(pipe, query, validation_weight=weights)
                        with np.testing.assert_raises_regex(TypeError, "sample_weight"):
                            pipe.score(query, sample_weight=weights)
                    error = max(
                        error,
                        io.close(
                            actual[f"{name}_routed_{suffix}"]["score"],
                            routed, 0, atol, f"{name} routed score",
                        ),
                    )
                print(f"PASS: {name} {suffix} cluster pipeline scores, maximum error {error:.3g}")

    with config_context(enable_metadata_routing=True):
        density = make_pipeline(
            StandardScaler(with_std=False),
            make_pipeline(
                StandardScaler(with_mean=False).set_transform_request(copy="inner_copy"),
                KernelDensity(bandwidth=0.5),
            ),
        ).fit(np.ones((4, 1)))
        query = np.full((2, 1), 3.0)
        with np.testing.assert_raises_regex(TypeError, "sample_weight"):
            density.score(query, inner_copy=False)
        error = io.close(
            actual["density_copy"]["score"],
            score_with_metadata(density, query, inner_copy=False),
            0, 1e-12, "nested unweighted density score with routed copy",
        )
        print(f"PASS: nested unweighted density score with routed copy, maximum error {error:.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
