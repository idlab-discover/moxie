"""Compare dense unsupervised finals against pinned scikit-learn."""
import argparse
from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.base import clone, is_clusterer
from sklearn.cluster import BisectingKMeans, DBSCAN, KMeans, MiniBatchKMeans
from sklearn.frozen import FrozenEstimator
from sklearn.neighbors import KernelDensity, LocalOutlierFactor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import _metadata_requests
from sklearn.utils.metadata_routing import process_routing

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-only", action="store_true")
    args = parser.parse_args()
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        DBSCAN: "sklearn/cluster/_dbscan.py",
        KMeans: "sklearn/cluster/_kmeans.py",
        BisectingKMeans: "sklearn/cluster/_bisect_k_means.py",
        FrozenEstimator: "sklearn/frozen/_frozen.py",
        is_clusterer: "sklearn/base.py",
        _metadata_requests: "sklearn/utils/_metadata_requests.py",
    }
    binaries = ["test_pipeline_cluster"]
    expected_cases = {
        "dbscan", "kmeans", "weighted_dbscan_f32", "weighted_dbscan_f64",
        "copy_dbscan_f32", "copy_dbscan_f64",
        "joint_dbscan_f32", "joint_dbscan_f64",
        "terminal_dbscan_f32", "terminal_dbscan_f64",
        "weighted_kmeans_f32", "weighted_kmeans_f64",
        "weighted_minibatch_f32", "weighted_minibatch_f64",
        "weighted_bisecting_f32", "weighted_bisecting_f64",
    }
    if not args.cluster_only:
        sources.update({
            KernelDensity: "sklearn/neighbors/_kde.py",
            LocalOutlierFactor: "sklearn/neighbors/_lof.py",
        })
        binaries.append("test_pipeline_density")
        expected_cases.update({"density", "novelty"})
    io.verify_reference(sources.values())
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    actual = {}
    for binary in binaries:
        output = io.run(ROOT, ROOT / "builds/tests/pipeline" / binary, capture=True).stdout
        actual.update(io.parse_results(output))
    assert set(actual) == expected_cases

    X = np.array(
        [[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3], [4, 2], [5, 3], [6, 2], [0, 9]],
        dtype=np.float64,
    )
    query = np.array([[-4, -2], [5, 2], [0, 18]], dtype=np.float64)

    dbscan = Pipeline([("transformer", StandardScaler()), ("estimator", DBSCAN(eps=0.55, min_samples=2))])
    train = X.astype(np.float32)
    native = actual["dbscan"]
    labels = dbscan.fit_predict(train)
    np.testing.assert_array_equal(native["labels"], labels)
    np.testing.assert_array_equal(native["original"], labels)
    refit = clone(dbscan).set_params(estimator__eps=0.15).fit(train)
    np.testing.assert_array_equal(native["refit"], refit[-1].labels_)
    print("PASS: DBSCAN Float32 labels, clone independence and refit labels match exactly")

    with config_context(enable_metadata_routing=True):
        for dtype, suffix, atol in [(np.float32, "f32", 2e-7), (np.float64, "f64", 1e-12)]:
            train = X.astype(dtype)
            outer = np.ones(len(train), dtype=dtype)
            inner = np.ones(len(train), dtype=dtype)
            outer[8] = 20
            inner[4] = 20
            weighted = make_pipeline(
                StandardScaler().set_fit_request(sample_weight="outer_weight"),
                make_pipeline(
                    StandardScaler().set_fit_request(sample_weight="inner_weight"),
                    DBSCAN(eps=0.55, min_samples=2),
                ),
            )
            native = actual[f"weighted_dbscan_{suffix}"]
            labels = weighted.fit_predict(train, outer_weight=outer, inner_weight=inner)
            np.testing.assert_array_equal(native["labels"], labels)
            error = max(
                io.close(native["outer_mean"], weighted[0].mean_, 0, atol, "outer weighted mean"),
                io.close(native["inner_mean"], weighted[1][0].mean_, 0, atol, "inner weighted mean"),
            )
            refit = weighted.fit_predict(train)
            np.testing.assert_array_equal(native["refit"], refit)
            assert np.any(labels != refit)
            print(f"PASS: nested weighted DBSCAN {suffix} labels and refit exact, max mean error {error:.3g}")

        for dtype, suffix in [(np.float32, "f32"), (np.float64, "f64")]:
            train = X.astype(dtype)
            weights = np.zeros(2 * len(train), dtype=dtype)[1::2]
            weights[8] = 3
            direct = Pipeline([
                ("passthrough", "passthrough"),
                ("dbscan", DBSCAN(eps=0.55, min_samples=2).set_fit_request(sample_weight=True)),
            ])
            native = actual[f"terminal_dbscan_{suffix}"]
            np.testing.assert_array_equal(native["direct"], direct.fit_predict(train, sample_weight=weights))
            np.testing.assert_array_equal(native["fit"], clone(direct).fit(train, sample_weight=weights)[-1].labels_)

            terminal = clone(direct)
            terminal[-1].set_fit_request(sample_weight="cluster_weight")
            nested = make_pipeline(StandardScaler().set_fit_request(sample_weight="scale_weight"), terminal)
            scale_weights = np.ones(len(train), dtype=dtype)
            scale_weights[0] = 2
            labels = nested.fit_predict(train, scale_weight=scale_weights, cluster_weight=weights)
            np.testing.assert_array_equal(native["nested"], labels)
            np.testing.assert_array_equal(native["refit"], nested.fit_predict(train))
            print(f"PASS: DBSCAN {suffix} terminal-only and nested routed labels, fit and refit match exactly")

        for dtype, suffix in [(np.float32, "f32"), (np.float64, "f64")]:
            backing = np.full((len(X), 3), 99, dtype=dtype)
            backing[:, :2] = X
            train = backing[:, :2]
            snapshot = backing.copy()
            scaler = StandardScaler().set_transform_request(copy="scale_copy").fit(train)
            direct = make_pipeline(FrozenEstimator(scaler), DBSCAN(eps=0.55, min_samples=2))
            nested = make_pipeline(StandardScaler(with_mean=False, with_std=False), clone(direct))
            routed = process_routing(nested, "fit_predict", scale_copy=False)
            assert routed.pipeline.fit_predict == {"scale_copy": False}
            direct_input = train.copy()
            labels = direct.fit_predict(direct_input, scale_copy=False)
            assert np.any(direct_input != train)
            np.testing.assert_array_equal(nested.fit_predict(train, scale_copy=True), labels)
            np.testing.assert_array_equal(
                nested.fit_predict(train, np.zeros(len(train), dtype=dtype), scale_copy=False),
                labels,
            )
            np.testing.assert_array_equal(backing, snapshot)
            np.testing.assert_array_equal(actual[f"copy_dbscan_{suffix}"]["labels"], labels)
            print(f"PASS: nested DBSCAN {suffix} labels match exactly for both copy flags")

        for dtype, suffix, atol in [(np.float32, "f32", 2e-7), (np.float64, "f64", 1e-12)]:
            train = X.astype(dtype)
            frozen = FrozenEstimator(StandardScaler().set_transform_request(copy="scale_copy").fit(train))
            pipe = make_pipeline(
                StandardScaler().set_fit_request(sample_weight="scale_weight"),
                make_pipeline(frozen, DBSCAN(eps=0.25, min_samples=2).set_fit_request(
                    sample_weight="cluster_weight",
                )),
            )
            scale_weights = np.ones(len(train), dtype=dtype)
            scale_weights[0] = 2
            cluster_weights = np.zeros(len(train), dtype=dtype)
            cluster_weights[8] = 3
            weights = {"scale_weight": scale_weights, "cluster_weight": cluster_weights}
            native = actual[f"joint_dbscan_{suffix}"]
            pipe.fit(train, **weights, scale_copy=False)
            np.testing.assert_array_equal(native["fit"], pipe[-1][-1].labels_)
            error = io.close(native["weighted_mean"], pipe[0].mean_, 0, atol, "joint weighted mean")
            labels = pipe.fit_predict(train, np.zeros(len(train), dtype=dtype), **weights, scale_copy=True)
            np.testing.assert_array_equal(native["fit_predict"], labels)
            pipe.fit(train, scale_copy=False)
            np.testing.assert_array_equal(native["copy_only_fit"], pipe[-1][-1].labels_)
            print(f"PASS: joint fit and fit_predict DBSCAN {suffix} labels match exactly, mean error {error:.3g}")

        for name, clusterer, params in (
            ("kmeans", KMeans, {}),
            ("minibatch", MiniBatchKMeans, {"max_iter": 10, "random_state": 42}),
            ("bisecting", BisectingKMeans, {"init": "random", "random_state": 42}),
        ):
            for dtype, suffix, atol in [(np.float32, "f32", 2e-6), (np.float64, "f64", 1e-12)]:
                train = X.astype(dtype)
                weights = np.full(2 * len(train), -99, dtype=dtype)[1::2]
                weights[:] = 1
                weights[8] = 30
                centers = np.array([[-1, -1], [1, 1]], dtype=dtype)
                final = clusterer(2, n_init=1, **({"init": centers} | params))
                final.set_fit_request(sample_weight=True)
                direct = Pipeline([("passthrough", "passthrough"), ("cluster", final)])
                native = actual[f"weighted_{name}_{suffix}"]
                np.testing.assert_array_equal(native["direct_labels"], direct.fit_predict(train, sample_weight=weights))
                errors = [io.close(native["direct_centers"], final.cluster_centers_, 0, atol, "direct weighted centers")]

                tail = clone(direct)
                tail[-1].set_fit_request(sample_weight="cluster_weight")
                nested = make_pipeline(StandardScaler(), tail)
                fitted = clone(nested).fit(train, cluster_weight=weights)
                errors.append(io.close(native["fit_centers"], fitted[-1][-1].cluster_centers_, 0, atol, "fit centers"))
                np.testing.assert_array_equal(native["nested_labels"], nested.fit_predict(train, cluster_weight=weights))
                weighted_centers = nested[-1][-1].cluster_centers_.copy()
                errors.append(io.close(native["nested_centers"], weighted_centers, 0, atol, "nested weighted centers"))
                distances = nested.fit_transform(train, cluster_weight=weights)
                errors.append(io.close(native["training_distances"], distances, 0, atol, "weighted training distances"))
                np.testing.assert_array_equal(native["refit_labels"], nested.fit_predict(train))
                refit_centers = nested[-1][-1].cluster_centers_
                errors.append(io.close(native["refit_centers"], refit_centers, 0, atol, "unweighted refit centers"))
                assert not np.allclose(weighted_centers, refit_centers)
                print(f"PASS: weighted {clusterer.__name__} {suffix} labels exact, max center/distance error {max(errors):.3g}")

    centers = np.array([[-1, -1], [1, 1]], dtype=np.float64)
    kmeans = make_pipeline(StandardScaler(), make_pipeline(
        StandardScaler(), KMeans(n_clusters=2, init=centers, n_init=1),
    ))
    native = actual["kmeans"]
    np.testing.assert_array_equal(native["labels"], kmeans.fit_predict(X, np.zeros(len(X))))
    np.testing.assert_array_equal(native["predictions"], kmeans.predict(query))
    error = max(
        io.close(native["distances"], kmeans.transform(query), 0, 1e-12, "KMeans query distances"),
        io.close(native["fit_transform"], clone(kmeans).fit_transform(X), 0, 1e-12, "KMeans training distances"),
    )
    print(f"PASS: nested KMeans labels and predictions match exactly, max distance error {error:.3g}")

    frozen_final = make_pipeline(StandardScaler(), FrozenEstimator(kmeans[-1]))
    before = is_clusterer(frozen_final)
    frozen_final.fit(X)
    np.testing.assert_array_equal(native["frozen_identity"], [before, is_clusterer(frozen_final)])
    np.testing.assert_array_equal(native["frozen_predictions"], frozen_final.predict(query))
    print("PASS: pipeline with frozen final step preserves cluster identity and predictions")
    if args.cluster_only:
        return

    density = make_pipeline(StandardScaler(), KernelDensity(bandwidth=0.45)).fit(X)
    native = actual["density"]
    refit = clone(density).set_params(kerneldensity__bandwidth=0.9).fit(X)
    error = max(
        io.close(native["samples"], density.score_samples(query), 0, 1e-12, "KDE samples"),
        io.close(native["score"], density.score(query), 0, 1e-12, "KDE total"),
        io.close(native["refit"], refit.score_samples(query), 0, 1e-12, "KDE refit"),
        io.close(native["original"], density.score_samples(query), 0, 1e-12, "KDE original"),
    )
    print(f"PASS: KernelDensity sample, total and refitted scores, max error {error:.3g}")

    novelty = make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=2, novelty=True)).fit(X)
    native = actual["novelty"]
    np.testing.assert_array_equal(native["prediction"], novelty.predict(query))
    error = max(
        io.close(native["decision"], novelty.decision_function(query), 0, 1e-12, "LOF decisions"),
        io.close(native["samples"], novelty.score_samples(query), 0, 1e-12, "LOF samples"),
    )
    print(f"PASS: LocalOutlierFactor predictions match exactly, max score error {error:.3g}")


if __name__ == "__main__":
    main()
