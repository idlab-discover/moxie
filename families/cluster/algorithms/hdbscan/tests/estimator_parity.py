"""Compare the public native dense estimator with the pinned sklearn class."""

import hashlib
import itertools
import json
import os
import subprocess
import warnings

import numpy as np
from joblib import effective_n_jobs
from scipy.spatial.distance import cdist

from hierarchy_parity import BUILD, REFERENCE, REVISION, SOURCE, pinned_linkage_oracles
from tree_parity import pinned_tree_oracle


DRIVER = BUILD / "hdbscan_estimator_driver"
BOOLEAN_METRICS = ("dice", "jaccard", "rogerstanimoto", "russellrao", "sokalsneath", "yule")


def _distance(left, right):
    if abs(left[0] - right[0]) >= 100:
        return np.inf
    distance = 0.125
    for k, (a, b) in enumerate(zip(left, right, strict=True)):
        distance += (k + 1) * abs(a - b)
    return distance + 0.01 * abs(left[0])


def pinned_estimator():
    brute, prims, hashes = pinned_linkage_oracles()
    tree = pinned_tree_oracle()
    path = REFERENCE / "hdbscan.py"
    source = (SOURCE / path).read_bytes()
    assert hashlib.sha256(source).hexdigest() == hashes[str(path)]
    namespace = {"__name__": "sklearn.cluster._hdbscan.pinned_hdbscan"}
    exec(compile(source, str(SOURCE / path), "exec"), namespace)
    namespace.update(
        _hdbscan_brute=brute,
        _hdbscan_prims=prims,
        pairwise_distances=brute.__globals__["pairwise_distances"],
        labelling_at_cut=tree.labelling_at_cut,
        tree_to_labels=tree.tree_to_labels,
    )
    return namespace["HDBSCAN"], hashes


def native(X, layout, options, cuts=()):
    def get(name, default):
        value = options.get(name, default)
        return -1 if value is None else value

    params = options.get("metric_params", {})
    metric = get("metric", "euclidean")
    [(parameter, values)] = [
        (name, np.ravel(params[name]))
        for name in ("w", "V", "VI", "missing_values") if name in params
    ] or [("-", ())]
    args = [
        DRIVER, X.dtype.itemsize * 8, *X.shape,
        "callable" if callable(metric) else metric, get("algorithm", "auto"),
        get("cluster_selection_method", "eom"), options.get("store_centers", "-"),
        get("min_cluster_size", 5), get("min_samples", -1), get("alpha", 1),
        get("cluster_selection_epsilon", 0), get("max_cluster_size", -1),
        int(get("allow_single_cluster", False)), get("leaf_size", 40),
        params.get("p", 2), layout,
        str(get("copy", "warn")).lower(), get("n_jobs", 1),
        parameter, len(values), *values, int(params.get("centered", True)),
        *X.ravel(), *(v for pair in cuts for v in pair),
    ]
    return subprocess.run(list(map(str, args)), capture_output=True, text=True)


def _check_centers(lines, expected, field):
    header, *values = lines.splitlines()
    if expected is None:
        assert header == "-1" and not values, (field, lines)
        return
    actual_shape = tuple(map(int, header.split()))
    assert actual_shape == expected.shape, (field, actual_shape, expected.shape)
    actual = np.array(values, dtype=np.float64).reshape(actual_shape)
    assert expected.dtype == np.float64
    if field == "medoids_":
        np.testing.assert_array_equal(actual, expected)
    else:
        # Small differences in membership strengths carry through to centroids.
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-15)


def _boolean_rows(seed, flip_probability):
    rng = np.random.default_rng(seed)
    masks = (np.array([1] * 4 + [0] * 6), np.array([0] * 4 + [1] * 4 + [0] * 2))
    binary = np.vstack([mask ^ (rng.random((8, 10)) < flip_probability) for mask in masks])
    # Signed, unequal nonzero coordinates must count as true, including in medoids.
    return binary * np.arange(1, 11) * np.where(rng.random(binary.shape) < .5, -1, 1)


def check_case(oracle, X, layout, options, cuts):
    result = native(X, layout, options, cuts)
    assert result.returncode == 0, (layout, options, result.stdout, result.stderr)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        model = oracle(**options)
        # Float64 precomputed copy=False mutates its input in sklearn only.
        expected = model.fit_predict(X.copy())
    assert expected.shape == (len(X),)
    assert expected.dtype in (np.dtype(np.int32), np.dtype(np.intp))
    assert model.probabilities_.dtype == np.float64
    points, rest = result.stdout.removeprefix("points\n").split("centroids\n")
    centroids, rest = rest.split("medoids\n")
    medoids, rest = rest.split("warnings\n")
    categories, *cut_blocks = rest.split("cut\n")
    actual = np.loadtxt(points.splitlines(), ndmin=2)
    np.testing.assert_array_equal(actual[:, 0], expected)
    probability_rtol = 1e-10 if options.get("metric") in ("cosine", "correlation") else 2e-12
    np.testing.assert_allclose(actual[:, 1], model.probabilities_, rtol=probability_rtol)
    _check_centers(centroids, getattr(model, "centroids_", None), "centroids_")
    _check_centers(medoids, getattr(model, "medoids_", None), "medoids_")
    assert categories.splitlines() == [
        record.category.__name__ for record in records
        if record.category in (FutureWarning, UserWarning)
    ]
    assert len(cut_blocks) == len(cuts)
    for block, cut in zip(cut_blocks, cuts, strict=True):
        actual_cut = np.array(block.splitlines(), dtype=np.int64)
        expected_cut = model.dbscan_clustering(*cut)
        np.testing.assert_array_equal(actual_cut, expected_cut, err_msg=f"Cut {cut}")


def main():
    oracle, hashes = pinned_estimator()
    rng = np.random.default_rng(26)
    groups = rng.permutation(np.vstack([
        rng.normal(loc=center, scale=0.18, size=(12, 3))
        for center in (0, 3, 8)
    ]))
    nonfinite = groups.copy()
    nonfinite[1, 0] = np.inf
    nonfinite[4, 2] = -np.inf
    nonfinite[7, :2] = (np.inf, np.nan)
    nonfinite[11, :2] = (-np.inf, np.inf)
    nonfinite[19, 0] = np.nan
    tied = np.array([[0.], [1.], [2.], [10.], [11.], [12.], [20.]])
    two_finite = np.array([[np.inf], [0.], [1.], [np.nan]])
    incomplete = np.array([
        [0, 1, np.inf, np.inf], [1, 0, np.inf, np.inf],
        [np.inf, np.inf, 0, 2], [np.inf, np.inf, 2, 0],
    ])
    float32_and_float64 = (np.float32, np.float64)
    layouts = ("contiguous", "strided")
    cuts = (
        (np.nan, 1), (-np.inf, 0), (0, 1), (0.3, 2), (0.8, 5),
        (1, 2), (np.nextafter(1., np.inf), 2), (2, 1), (2, 3), (np.inf, 2),
    )
    cases = []
    # At this offset the brute norm/dot identity and direct distances give
    # different reachability weights. Steps of eight survive Float32 promotion.
    offset_rows = np.random.default_rng(1).integers(0, 10, (21, 5))
    for metric, jobs, step in itertools.product(
        ("euclidean", "l2", "nan_euclidean"), (1, 2), (1, 8),
    ):
        cases.append(("large_offset_euclidean", 1e8 + step * offset_rows, {
            "metric": metric, "algorithm": "brute", "n_jobs": jobs,
            "min_cluster_size": 2, "min_samples": 3, "store_centers": "both",
        }))
    cases.append(("large_offset_minkowski", 1e8 + 8 * offset_rows, {
        "metric": "minkowski", "metric_params": {"p": 2.0}, "algorithm": "brute",
        "min_cluster_size": 2, "min_samples": 3, "store_centers": "both",
    }))
    wide_offset_rows = np.random.default_rng(1).integers(0, 10, (21, 9))
    cases.append(("large_offset_euclidean_wide", 1e8 + 8 * wide_offset_rows, {
        "algorithm": "brute", "min_cluster_size": 2, "min_samples": 3,
        "store_centers": "both",
    }))
    marker = -99.
    # Partial overlap at large offsets exercises both masked corrections.
    # Direct squared differences give different labels on the Float64 input.
    masked_offset = 1e8 + np.random.default_rng(0).integers(0, 10, (21, 5))
    masked_offset = np.column_stack((masked_offset, np.full(len(masked_offset), marker)))
    masked_offset[::5, 1] = marker
    masked_offset[2::5, 3] = marker
    disjoint = np.array([
        [1., 1., marker, marker], [1., 2., marker, marker], [2., 2., marker, marker],
        [marker, marker, 4., 4.], [marker, marker, 4., 5.], [marker, marker, 5., 5.],
    ])
    for (name, data), backend, jobs in itertools.product(
        (("nan_euclidean_offset_marker", masked_offset),
         ("nan_euclidean_disjoint_marker", disjoint)),
        ("auto", "brute"), (1, 2),
    ):
        cases.append((name, data, {
            "metric": "nan_euclidean", "metric_params": {"missing_values": marker},
            "algorithm": backend, "n_jobs": jobs, "min_cluster_size": 2,
            "min_samples": 3, "store_centers": "both",
        }))
    for method, backend, store in itertools.product(
        ("eom", "leaf"), ("auto", "brute", "kd_tree", "ball_tree"),
        (None, "centroid", "medoid", "both"),
    ):
        options = {"algorithm": backend, "cluster_selection_method": method, "min_samples": 4}
        if store:
            options["store_centers"] = store
        cases.append(("features", groups, options))
    cases.extend([
        ("epsilon", groups, {"cluster_selection_epsilon": 4.0, "max_cluster_size": 14}),
        ("minkowski", groups, {"metric": "minkowski", "metric_params": {"p": 3.}, "alpha": 1.75}),
        ("weighted_minkowski_brute", groups, {
            "metric": "minkowski", "metric_params": {"p": 3., "w": [1., 2., 3.]},
            "algorithm": "brute", "store_centers": "medoid", "n_jobs": 2,
        }),
        ("weighted_minkowski_ball", groups, {
            "metric": "minkowski", "metric_params": {"p": 3., "w": [1., 2., 3.]},
            "algorithm": "ball_tree", "store_centers": "both",
        }),
        ("mahalanobis", groups, {
            "metric": "mahalanobis", "metric_params": {"VI": np.diag([1., 2., 3.])},
            "store_centers": "both",
        }),
        ("seuclidean", groups, {"metric": "seuclidean", "metric_params": {"V": [2.] * 3},
                                "store_centers": "both"}),
        ("cosine", groups, {"metric": "cosine", "min_samples": 3, "copy": True}),
        ("nonfinite", nonfinite, {"min_samples": 3, "copy": False}),
        ("two_finite", two_finite, {"min_cluster_size": 2, "copy": False}),
        ("nonfinite_leaf", nonfinite, {"cluster_selection_method": "leaf", "min_cluster_size": 4}),
        ("callable_nonfinite", nonfinite, {"metric": _distance, "min_samples": 3, "copy": True}),
        ("callable_missing_edges", np.array([[0.], [1.], [200.], [201.]]), {
            "metric": _distance, "min_cluster_size": 2, "copy": True,
        }),
        ("precomputed", cdist(groups, groups), {"metric": "precomputed", "min_samples": 4}),
        ("incomplete", incomplete, {"metric": "precomputed", "min_cluster_size": 2, "copy": False}),
        ("ties", tied, {"metric": "manhattan", "min_cluster_size": 2, "store_centers": "both"}),
        ("root", np.zeros((7, 2)), {"allow_single_cluster": True, "store_centers": "both"}),
        ("no_clusters", np.zeros((7, 2)), {"store_centers": "both"}),
    ])
    # The cosine pairwise path leaves near-zero rows unscaled. Two small
    # parallel vectors therefore stay a unit distance apart.
    small_cosine = np.array([
        [4., 1.], [3., 1.], [2., .5], [1., 4.], [.8, 3.], [.5, 3.],
        [1e-17, 0.], [2e-17, 0.], [0., 0.],
    ])
    for backend, jobs, samples in itertools.product(
        ("auto", "brute"), (1, 2), (1, 3),
    ):
        cases.append(("cosine_near_zero", small_cosine, {
            "metric": "cosine", "algorithm": backend, "n_jobs": jobs,
            "min_cluster_size": 2, "min_samples": samples, "store_centers": "both",
        }))
    # A near-zero row's computed self-distance can affect its core distance
    # when sklearn evaluates cosine against sliced columns.
    diagonal_cosine = np.array([[1., 0.], [0., 1.], [1e-15, 0.]])
    for jobs in (1, 2):
        cases.append(("cosine_diagonal", diagonal_cosine, {
            "metric": "cosine", "n_jobs": jobs, "min_cluster_size": 2, "min_samples": 2,
        }))
    # Force one cluster so a near-zero row competes for the medoid. Unit
    # normalization would select the first row instead of [3, 1].
    mixed_cosine = np.vstack(([3e-18, 4e-18], small_cosine))
    cases.append(("cosine_near_zero_medoid", mixed_cosine, {
        "metric": "cosine", "min_cluster_size": len(mixed_cosine), "min_samples": 1,
        "allow_single_cluster": True, "cluster_selection_epsilon": 1.1,
        "store_centers": "both",
    }))
    visible_cpus = os.process_cpu_count() or 1
    callable_jobs = [1, 2, -visible_cpus]
    # The native runtime uses visible CPUs. Joblib can additionally cap the
    # count through its own environment or container configuration.
    if visible_cpus > 1 and effective_n_jobs(-1) == visible_cpus:
        callable_jobs.append(1 - visible_cpus)  # Resolves to two workers.
    for backend, method, sample_count, jobs in itertools.product(
        ("auto", "brute"), ("eom", "leaf"), (1, 4), callable_jobs,
    ):
        cases.append(("callable", groups, {
            "metric": _distance, "algorithm": backend, "cluster_selection_method": method,
            "min_samples": sample_count, "store_centers": "both", "alpha": 1.25, "n_jobs": jobs,
        }))
    cases.append(("sliced_callable_nonfinite", nonfinite, {
        "metric": _distance, "min_samples": 3, "copy": True, "n_jobs": 2,
    }))

    precision = np.array([[2., .25, 0.], [.25, 3., -.5], [0., -.5, 1.]])
    covariance = np.array([[2., .4, 0.], [.4, 3., -.5], [0., -.5, 1.]])
    for (metric, params), backend in itertools.product(
        (("mahalanobis", {"VI": precision}), ("seuclidean", {"V": [1., 6., 2.]})),
        ("auto", "brute", "ball_tree"),
    ):
        cases.append((metric, groups, {
            "metric": metric, "metric_params": params, "algorithm": backend,
            "store_centers": "both", "alpha": 1.25,
        }))
    for backend in ("auto", "ball_tree"):
        cases.append(("mahalanobis_covariance", groups, {
            "metric": "mahalanobis", "metric_params": {"V": covariance},
            "algorithm": backend, "store_centers": "centroid", "alpha": 1.25,
        }))
    for metric in ("seuclidean", "mahalanobis"):
        cases.append((f"inferred_{metric}", groups, {
            "metric": metric, "algorithm": "brute", "store_centers": "both",
        }))
    # The final row has undefined distances to the first group, but has
    # three defined distances to the second group in addition to its own.
    indefinite_rows = np.array([
        [0., 0.], [.125, 0.], [.375, 0.], [8., 0.], [8.25, 0.], [8.625, 0.],
        [0., 1.],
    ])
    indefinite_precision = {"VI": [[1., 0.], [0., -1.]]}
    for jobs, samples in itertools.product((1, 2), (1, 2, 3, 4)):
        cases.append(("mahalanobis_defined_core", indefinite_rows, {
            "metric": "mahalanobis", "metric_params": indefinite_precision,
            "algorithm": "brute", "n_jobs": jobs,
            "min_samples": samples, "min_cluster_size": 2, "store_centers": "both",
        }))
    # A rank-one precision discards the large common coordinate. Expanding
    # the quadratic form before reduction can overflow or erase separations.
    position = np.array([
        1539091, 6431772, 5920841, 15951953, 13700753, 4830332,
        9558392, 12425977, 2911770, 10911925, 957181, 16677013,
    ])
    separation = np.array([0, 1, 4, 6, 20, 21, 25, 27, 60, 61, 65, 68])
    projection = np.array([[1., -1.], [-1., 1.]])
    projection_cases = (
        ("mahalanobis_projection_overflow", position, (2. ** 980) * projection),
        ("mahalanobis_projection_cancellation", position * 10000, projection),
    )
    constant_feature = np.column_stack((np.zeros(len(tied)), tied[:, 0]))
    mixed_zero_variance = constant_feature.copy()
    # Cross-group pairs have infinite distance and supply defined sliced cores.
    mixed_zero_variance[3:, 0] = 1
    for data, params, jobs in (
        (constant_feature, {}, 1),
        (constant_feature, {"V": [0., 1.]}, 1),
        (mixed_zero_variance, {"V": [0., 1.]}, 2),
    ):
        cases.append(("seuclidean_zero_variance", data, {
            "metric": "seuclidean", "metric_params": params, "algorithm": "brute",
            "n_jobs": jobs, "min_samples": 1, "min_cluster_size": 2,
            "allow_single_cluster": True, "store_centers": "both",
        }))
    # Nonzero feature values differ inside each group. Boolean conversion
    # would collapse the distances and change the resulting hierarchy.
    categorical = np.array([
        [2, 3, 4], [2, 3, 5], [2, 3, 6],
        [7, 8, 9], [7, 8, 10], [7, 8, 11],
    ])
    for backend, jobs in itertools.product(("auto", "brute"), (1, 2)):
        cases.append(("matching", categorical, {
            "metric": "matching", "algorithm": backend, "n_jobs": jobs,
            "min_cluster_size": 2, "store_centers": "both", "alpha": 1.25,
        }))
    # These weights change membership strengths and the first medoid.
    hamming_rows = np.array([
        [2, 2, 4, 4, 4], [2, 3, 3, 2, 3], [2, 4, 4, 3, 3],
        [2, 3, 4, 2, 2], [2, 4, 3, 2, 2], [2, 2, 4, 3, 2],
    ])
    for (metric, backend), jobs in itertools.product(
        (("hamming", "brute"), ("matching", "auto"), ("matching", "brute")), (1, 2),
    ):
        cases.append(("weighted_hamming", np.vstack((hamming_rows, hamming_rows + 10)), {
            "metric": metric, "metric_params": {"w": [5., 1., 3., 0., 4.]},
            "algorithm": backend, "n_jobs": jobs, "min_cluster_size": 2,
            "min_samples": 3, "store_centers": "both", "alpha": 1.25,
        }))
    weighted_metrics = (
        ("braycurtis", "brute"), ("canberra", "brute"), ("chebyshev", "brute"),
        ("sqeuclidean", "auto"), ("sqeuclidean", "brute"),
    )
    # Signed data differentiates brute Bray–Curtis from the tree formula.
    # Zero weight excludes the feature with the widest between-group spread.
    weighted_rows = groups * [1., 10., 1.]
    weighted_rows[::4, 0] = 0.
    for (metric, backend), jobs in itertools.product(weighted_metrics, (1, 2)):
        cases.append(("weighted_distance", weighted_rows, {
            "metric": metric, "metric_params": {"w": [3., 0., 0.25]},
            "algorithm": backend, "n_jobs": jobs, "min_samples": 3,
            "store_centers": "both", "alpha": 1.25,
        }))
    for metric in ("canberra", "chebyshev", "sqeuclidean"):
        cases.append(("zero_weights", weighted_rows, {
            "metric": metric, "metric_params": {"w": [0.] * 3},
            "algorithm": "brute", "allow_single_cluster": True,
        }))
    # Different feature profiles form separated correlation clusters. Remove
    # the high-variance last coordinate from the weighted distance.
    correlation_rows = rng.permutation(np.vstack([
        rng.normal(loc=profile, scale=[.2, .3, .5, .4, 8.], size=(12, 5))
        for profile in ([3., 0., -3., 1., 0.], [-3., 2., 0., 1., 0.], [0., -1., 3., -4., 0.])
    ]))
    correlation_weights = [1., 4., .5, 3., 0.]
    for backend, jobs, method, centered in itertools.product(
        ("auto", "brute"), (1, 2), ("eom", "leaf"), (True, False),
    ):
        params = {"w": correlation_weights} if centered else {"w": correlation_weights, "centered": False}
        cases.append(("weighted_correlation", correlation_rows, {
            "metric": "correlation", "metric_params": params,
            "algorithm": backend, "n_jobs": jobs, "min_samples": 3,
            "cluster_selection_method": method, "store_centers": "both", "alpha": 1.25,
        }))
    correlation_nonfinite = correlation_rows.copy()
    correlation_nonfinite[0, 0] = np.nan
    correlation_nonfinite[1, 0] = np.inf
    for params in ({"w": correlation_weights}, {"w": correlation_weights, "centered": False}):
        cases.append(("weighted_correlation_nonfinite", correlation_nonfinite, {
            "metric": "correlation", "metric_params": params,
            "n_jobs": 2, "min_samples": 3,
        }))
    # Positive-weight coordinates are constant when centered and zero
    # otherwise. Serial squareform supplies a zero diagonal, so
    # min_samples=1 has a defined core even for that row.
    degenerate_correlation_inputs = []
    for centered in (True, False):
        value = 4. if centered else 0.
        rows = np.vstack((correlation_rows, [value, value, value, value, 19.]))
        params = {"w": [1., 2., 1., 4., 0.], "centered": centered}
        degenerate_correlation_inputs.append(("correlation", rows, params, (2, 1)))
        for backend in ("auto", "brute"):
            cases.append(("weighted_correlation_defined_core", rows, {
                "metric": "correlation", "metric_params": params,
                "algorithm": backend, "n_jobs": 1, "min_samples": 1,
                "min_cluster_size": 3, "store_centers": "both",
            }))

    boolean_rows = _boolean_rows(314, .10)
    empty_boolean_rows = np.vstack((boolean_rows, np.zeros((2, boolean_rows.shape[1]))))
    empty_row_metrics = ("dice", "sokalsneath")
    for metric, jobs, samples in itertools.product(
        empty_row_metrics, (1, 2), (1, 3, len(boolean_rows)),
    ):
        cases.append(("unweighted_boolean_empty_rows", empty_boolean_rows, {
            "metric": metric, "algorithm": "brute", "n_jobs": jobs,
            "min_cluster_size": 3, "min_samples": samples, "store_centers": "both",
        }))
    # Two rows have an undefined distance to each other. Their diagonal
    # contributes a defined zero only when sklearn uses pdist/squareform.
    bray_rng = np.random.default_rng(26)
    bray_rows = np.vstack((
        np.zeros((2, 3)), bray_rng.uniform(.1, .3, (7, 3)), bray_rng.uniform(2., 3., (7, 3)),
    ))
    weighted_bray_rows = bray_rows.copy()
    weighted_bray_rows[:2, 2] = [-2., 5.]
    weighted_empty_rows = np.vstack((
        [[0., 0., -2.], [0., 0., 5.]], np.tile([1., 0., 0.], (6, 1)), np.tile([0., 1., 0.], (6, 1)),
    ))
    empty_pair_weights = {"w": [2., 1., 0.]}
    empty_pair_inputs = [
        ("braycurtis", bray_rows, {}),
        ("braycurtis", weighted_bray_rows, empty_pair_weights),
        *((metric, weighted_empty_rows, empty_pair_weights) for metric in empty_row_metrics),
    ]
    for (metric, data, params), jobs in itertools.product(empty_pair_inputs, (1, 2)):
        defined_count = len(data) - jobs
        for samples in (2, defined_count):
            cases.append(("brute_undefined_pairs", data, {
                "metric": metric, "metric_params": params, "algorithm": "brute", "n_jobs": jobs,
                "min_cluster_size": 3, "min_samples": samples, "store_centers": "both",
            }))
    boolean_weights = [1., 3., 7., 2., 6., 8., 4., 5., 0., .5]
    for metric, jobs in itertools.product(BOOLEAN_METRICS, (1, 2)):
        cases.append(("weighted_boolean", boolean_rows, {
            "metric": metric, "metric_params": {"w": boolean_weights},
            "algorithm": "brute", "n_jobs": jobs, "min_cluster_size": 3,
            "min_samples": 3, "store_centers": "both", "alpha": 1.25,
        }))
    # Weighted Jaccard changes the medoid in the second cluster on these rows.
    cases.append(("weighted_jaccard_medoid", _boolean_rows(318, .12), {
        "metric": "jaccard", "metric_params": {"w": boolean_weights}, "algorithm": "brute",
        "min_cluster_size": 3, "min_samples": 3, "store_centers": "both", "alpha": 1.25,
    }))
    for jobs in (1, 2):
        cases.append(("weighted_russellrao_diagonal", boolean_rows, {
            "metric": "russellrao", "metric_params": {"w": boolean_weights},
            "algorithm": "brute", "n_jobs": jobs, "min_cluster_size": 3, "min_samples": 1,
        }))
    cases.append(("weighted_yule_auto", boolean_rows, {
        "metric": "yule", "metric_params": {"w": [1., 1., 1., 1., 1., 1., 1., 1., 1., 2.]},
        "min_samples": 3, "min_cluster_size": 3, "store_centers": "both",
    }))
    for metric in ("jaccard", "yule"):
        cases.append(("zero_boolean_weights", boolean_rows, {
            "metric": metric, "metric_params": {"w": [0.] * 10}, "algorithm": "brute",
        }))
    for backend in ("auto", "kd_tree", "ball_tree"):
        cases.append(("infinity_alias", groups, {
            "metric": "infinity", "algorithm": backend, "store_centers": "centroid",
        }))
    cases.append(("sokalmichener_tree", np.eye(6), {
        "metric": "sokalmichener", "algorithm": "ball_tree", "min_cluster_size": 2,
        "allow_single_cluster": True, "store_centers": "centroid",
    }))
    cases.extend([
        ("minkowski_alias", groups, {"metric": "p", "metric_params": {"p": 3.}}),
        ("minkowski_quasimetric", groups, {
            "metric": "minkowski", "metric_params": {"p": .5}, "algorithm": "brute",
        }),
        ("minkowski_weighted_infinity", groups, {
            "metric": "minkowski", "metric_params": {"p": np.inf, "w": [0., 1., 3.]},
            "algorithm": "brute",
        }),
    ])

    # The two middle samples have nearly equal weighted distance sums.
    # A sequential sum selects the wrong Float64 medoid on the 16-row fixture.
    medoid_order = [13, 12, 0, 6, 2, 1, 8, 7, 4, 5, 10, 15, 9, 11, 14, 3]
    medoid_rng = np.random.default_rng(2)
    for order in (medoid_order, *(medoid_rng.permutation(n) for n in (7, 8, 9, 127, 128, 130))):
        cases.append((f"medoid_pairwise_sum_{len(order)}", np.array(order)[:, None] * .137, {
            "metric": "manhattan", "algorithm": "brute",
            "min_samples": 1, "min_cluster_size": 2, "allow_single_cluster": True,
            "cluster_selection_epsilon": 90., "store_centers": "both", "copy": True,
        }))

    # Hamming puts these distinct rows at distance one, giving each row unit
    # strength. Cancellation exposes the different axis-0 reduction orders
    # for contiguous one-feature data and strided multi-feature columns.
    for size, width in itertools.product((7, 8, 9, 127, 128, 129, 130), (1, 2)):
        data = np.arange(size, dtype=np.float64)[:, None]
        data[0, 0], data[4, 0] = 2. ** 60, -(2. ** 60)
        if width == 2:
            data = np.column_stack((data, np.arange(size)))
        cases.append((f"centroid_reduction_{size}x{width}", data, {
            "metric": "hamming", "algorithm": "brute",
            "min_samples": 1, "min_cluster_size": 2, "allow_single_cluster": True,
            "cluster_selection_epsilon": 2., "store_centers": "centroid", "copy": True,
        }))

    offset_rng = np.random.default_rng(84)
    profiles = offset_rng.permutation(np.vstack([
        profile + offset_rng.integers(-5, 6, size=(8, 3))
        for profile in ([0., 8., 40.], [50., 0., 12.], [7., 47., 0.])
    ]))
    constant_correlation = np.vstack([profiles, [0., 0., 0.]])
    cases.append(("unweighted_correlation_constant_row", constant_correlation, {
        "metric": "correlation", "algorithm": "brute", "n_jobs": 1,
        "min_cluster_size": 2, "min_samples": 1, "copy": True,
    }))
    # Exercise the reduction at its lane and recursive block boundaries.
    wide_profiles = []
    for width in (7, 8, 9, 127, 128, 129, 257):
        pattern = offset_rng.integers(-20, 21, size=(3, width))
        rows = offset_rng.permutation(np.vstack([
            row + offset_rng.integers(-5, 6, size=(8, width)) for row in pattern
        ]))
        wide_profiles.append((width, rows))
    checked = []
    for dtype in float32_and_float64:
        offset = 2. ** (19 if dtype == np.float32 else 49)
        minkowski_scales = [(16., 1e20)]
        if dtype == np.float64:
            minkowski_scales.extend([(1., 1e308), (2., 1e200), (3., 1e200), (np.inf, 1e308)])
        # The signed coordinate has zero weight. A finite-order distance can
        # still be undefined across signs when subtraction or powering overflows.
        minkowski_cases = [
            ("weighted_minkowski_overflow", np.column_stack((
                [0., 1., 3., 9., 11., 12., 20., 21.], [scale, -scale] * 4,
            )), {
                "metric": "minkowski", "metric_params": {"p": p, "w": [1., 0.]},
                "algorithm": "brute", "n_jobs": jobs, "min_samples": 2,
                "min_cluster_size": 2, "store_centers": "medoid", "copy": True,
                "allow_single_cluster": single, "cluster_selection_epsilon": 100. if single else 0.,
            })
            for (p, scale), jobs, single in itertools.product(minkowski_scales, (1, 2), (False, True))
        ]
        mahalanobis_cases = [
            (name, np.column_stack((common, common + separation)), {
                "metric": "mahalanobis", "metric_params": {"VI": matrix},
                "algorithm": "brute", "n_jobs": jobs, "min_samples": 2,
                "min_cluster_size": 2, "store_centers": "both", "copy": True,
            })
            for (name, common, matrix), jobs in itertools.product(
                projection_cases[:1] if dtype == np.float32 else projection_cases, (1, 2)
            )
        ]
        correlation_cases = [
            ("unweighted_correlation_large_offset", offset + profiles * .25, {
                "metric": "correlation", "algorithm": algorithm, "n_jobs": jobs,
                "min_cluster_size": 3, "min_samples": 3, "store_centers": "both", "copy": True,
            })
            for algorithm, jobs in itertools.product(("auto", "brute"), (1, 2))
        ]
        # Quarter weights make the rounded mean observable independently of
        # the BLAS reduction for these large-offset, three-feature rows.
        correlation_cases.extend(
            ("weighted_correlation_large_offset", offset + profiles * .125, {
                "metric": "correlation", "metric_params": {"w": [1., 2., 1.]},
                "algorithm": algorithm, "n_jobs": jobs, "min_cluster_size": 3,
                "min_samples": 3, "store_centers": "both", "copy": True,
            })
            for algorithm, jobs in itertools.product(("auto", "brute"), (1, 2))
        )
        correlation_cases.extend(
            (f"unweighted_correlation_width_{width}", offset + rows * .25, {
                "metric": "correlation", "algorithm": "brute", "n_jobs": jobs,
                "min_cluster_size": 3, "min_samples": 3, "store_centers": "both", "copy": True,
            })
            for (width, rows), jobs in itertools.product(wide_profiles, (1, 2))
        )
        for (name, data, options), layout in itertools.product(
            cases + mahalanobis_cases + correlation_cases + minkowski_cases, layouts
        ):
            try:
                check_case(oracle, data.astype(dtype), layout, options, cuts)
            except Exception as error:
                error.add_note(str((name, dtype.__name__, layout, options)))
                raise
            report_options = {**options, "metric": "callable"} if callable(options.get("metric")) else options
            checked.append((name, dtype.__name__, layout, report_options))
    x = groups[:5]
    rejected = (
        (x[:1], "contiguous", {}, "more than one sample"),
        (x[:0], "contiguous", {}, "Found array with 0 sample(s) (shape=(0, 3)) while a minimum of 1 is required by HDBSCAN."),
        (x, "flat", {}, "rank-2"),
        (x, "contiguous", {"min_samples": 6}, "min_samples"),
        (x, "contiguous", {"min_samples": 0}, "min_samples"),
        (x, "contiguous", {"min_cluster_size": 1}, "min_cluster_size"),
        (x, "contiguous", {"alpha": 0}, "alpha"),
        (x, "contiguous", {"cluster_selection_epsilon": -1}, "cluster_selection_epsilon"),
        (x, "contiguous", {"max_cluster_size": 0}, "max_cluster_size"),
        (x, "contiguous", {"cluster_selection_method": "none"}, "cluster_selection_method"),
        (x, "contiguous", {"leaf_size": 0}, "leaf_size"),
        (x, "contiguous", {"algorithm": "unknown"}, "algorithm"),
        (x, "contiguous", {"n_jobs": 0}, "n_jobs"),
        (x, "contiguous", {"store_centers": "unknown"}, "store_centers"),
        (x, "contiguous", {"metric": "unknown"}, "metric"),
        (x, "contiguous", {"metric": _distance, "algorithm": "kd_tree"}, "callable metrics require"),
        (x, "contiguous", {"metric": _distance, "algorithm": "ball_tree"}, "callable metrics require"),
        (x, "contiguous", {
            "metric": "minkowski", "metric_params": {"p": 3., "w": [1., 2., 3.]},
        }, "KDTree"),
        (x, "contiguous", {"metric": "cosine", "algorithm": "kd_tree"}, "KDTree"),
        (x, "contiguous", {
            "metric": "hamming", "algorithm": "kd_tree", "metric_params": {"w": [1., 2., 3.]},
        }, "KDTree"),
        (x, "contiguous", {
            "metric": "hamming", "algorithm": "brute", "metric_params": {"w": [1., -2., 3.]},
        }, "finite and nonnegative"),
        (x, "contiguous", {
            "metric": "matching", "metric_params": {"w": [1., 2.]},
        }, "weights must match features"),
        (x, "contiguous", {
            "metric": "minkowski", "metric_params": {"p": 3., "w": [1., 2.]},
            "algorithm": "brute",
        }, "weights must match features"),
        (x, "contiguous", {"metric": "precomputed"}, "square"),
        (np.eye(5), "contiguous", {"metric": "precomputed", "algorithm": "ball_tree"}, "auto or brute"),
        (np.eye(5), "contiguous", {"metric": "precomputed", "store_centers": "both"}, "precomputed"),
        (np.full((5, 5), np.nan), "contiguous", {"metric": "precomputed"}, "NaN"),
        (np.full((5, 2), np.nan), "contiguous", {}, "nonempty"),
        (nonfinite, "contiguous", {"store_centers": "both"}, "IndexError"),
    )
    for (data, layout, options, error), dtype in itertools.product(rejected, float32_and_float64):
        arr = data.astype(dtype)
        reference_input = arr.ravel() if layout == "flat" else arr.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                oracle(**options).fit(reference_input)
            except (ValueError, IndexError):
                pass
            else:
                raise AssertionError(("reference accepted", options, data.shape))
        result = native(arr, layout, options)
        assert result.returncode and error in result.stderr + result.stdout, (options, result)
    metric_errors = (
        ({"metric": "mahalanobis", "algorithm": "ball_tree"},
         ValueError, "'VI' parameter is required"),
        ({"metric": "seuclidean"}, TypeError, "'V' parameter is required"),
        ({"metric": "mahalanobis", "metric_params": {"V": covariance}, "algorithm": "brute"},
         TypeError, "brute Mahalanobis accepts VI"),
        ({"metric": "mahalanobis", "metric_params": {"V": covariance}, "store_centers": "medoid"},
         TypeError, "Mahalanobis medoids accept VI"),
    ) + tuple(
        ({"metric": "matching", "algorithm": backend}, ValueError, "requires algorithm")
        for backend in ("kd_tree", "ball_tree")
    ) + tuple(
        ({"metric": "hamming", "algorithm": backend, "metric_params": {"w": [1., 2., 3.]}},
         TypeError, "BallTree Hamming does not accept feature weights")
        for backend in ("auto", "ball_tree")
    ) + tuple(
        ({"metric": "wminkowski", "algorithm": backend, **params},
         ValueError, "does not support metric='wminkowski'")
        for backend, params in itertools.product(
            ("auto", "brute", "kd_tree", "ball_tree"),
            ({}, {"metric_params": {"w": [1., 2., 3.]}}),
        )
    ) + tuple(
        ({"metric": metric, "algorithm": "brute"}, ValueError, "pairwise distances")
        for metric in ("p", "infinity", "sokalmichener")
    ) + tuple(
        ({"metric": metric, "store_centers": "medoid", "allow_single_cluster": True},
         ValueError, "pairwise distances")
        for metric in ("infinity", "sokalmichener")
    ) + (
        ({"metric": "p", "metric_params": {"p": 3.}, "store_centers": "medoid"},
         ValueError, "pairwise distances"),
    )
    metric_errors += tuple(
        ({"metric": metric, "algorithm": "brute", "metric_params": {"w": weights}},
         ValueError, message)
        for metric in ("braycurtis", "canberra", "chebyshev", "sqeuclidean", "correlation", *BOOLEAN_METRICS)
        for weights, message in (
            ([1., -2., 3.], "finite and nonnegative"), ([1., 2.], "match features"),
        )
    )
    metric_errors += tuple(
        ({"metric": metric, "algorithm": algorithm, "metric_params": {"w": [3., 0., .25]}},
         TypeError, f"TypeError: {backend} {metric} does not accept feature weights")
        for metric, algorithm, backend in (
            ("braycurtis", "auto", "ball_tree"), ("canberra", "auto", "ball_tree"),
            ("chebyshev", "auto", "kd_tree"), ("braycurtis", "ball_tree", "ball_tree"),
            ("canberra", "ball_tree", "ball_tree"), ("chebyshev", "ball_tree", "ball_tree"),
            ("chebyshev", "kd_tree", "kd_tree"),
        )
    )
    metric_errors += tuple(
        ({"metric": "correlation", "algorithm": backend, "metric_params": {"w": [1., 2., 3.]}},
         ValueError, "does not support correlation")
        for backend in ("kd_tree", "ball_tree")
    )
    metric_errors += tuple(
        ({"metric": "correlation", "algorithm": backend, "n_jobs": jobs,
          "metric_params": {"centered": False}},
         TypeError, "uncentered correlation requires feature weights")
        for backend, jobs in itertools.product(("auto", "brute"), (1, 2))
    ) + tuple(
        ({"metric": "correlation", "algorithm": backend,
          "metric_params": {"w": [1., 2., 3.], "centered": False}},
         ValueError, "does not support correlation")
        for backend in ("kd_tree", "ball_tree")
    ) + (
        ({"metric": "euclidean", "algorithm": "brute", "metric_params": {"centered": False}},
         TypeError, "correlation_centered=False requires metric='correlation'"),
    )
    tree_boolean_metrics = (*BOOLEAN_METRICS[:-1], "sokalmichener")
    metric_errors += tuple(
        ({"metric": metric, "algorithm": algorithm, "metric_params": {"w": [1., 2., 3.]}},
         TypeError, f"TypeError: ball_tree {metric} does not accept feature weights")
        for metric, algorithm in itertools.product(tree_boolean_metrics, ("auto", "ball_tree"))
    ) + tuple(
        ({"metric": metric, "algorithm": backend, "metric_params": {"w": [1., 2., 3.]}},
         ValueError, f"{backend} does not support {metric}")
        for metric, backend in [
            *((name, "kd_tree") for name in (*tree_boolean_metrics, "yule")),
            ("yule", "ball_tree"),
        ]
    )
    for (options, reference_error, message), dtype in itertools.product(
        metric_errors, float32_and_float64
    ):
        arr = groups.astype(dtype)
        with np.testing.assert_raises(reference_error):
            oracle(**options, copy=True).fit(arr)
        result = native(arr, "contiguous", {**options, "copy": True})
        assert result.returncode and message in result.stderr + result.stdout, result

    undefined_weights = (
        ([0., 0., 0.], "finite positive sum"),
        ([1e308, 1e308, 1.], "finite positive sum"),
        ([1., np.inf, 1.], "finite and nonnegative"),
        ([1., np.nan, 1.], "finite and nonnegative"),
    )
    undefined_cases = [
        (metric, weights, message)
        for metric, (weights, message) in itertools.product(("matching", "correlation"), undefined_weights)
    ]
    for (metric, weights, message), dtype in itertools.product(undefined_cases, float32_and_float64):
        result = native(x.astype(dtype), "contiguous", {
            "metric": metric, "metric_params": {"w": weights},
        })
        assert result.returncode and message in result.stderr + result.stdout, result
    boolean_undefined = [
        (metric, weights, message)
        for metric, (weights, message) in itertools.product(BOOLEAN_METRICS, undefined_weights[2:])
    ] + [
        (metric, [0., 0., 0.], "undefined or negative distance")
        for metric in ("rogerstanimoto", "russellrao")
    ]
    for (metric, weights, message), dtype in itertools.product(boolean_undefined, float32_and_float64):
        result = native(x.astype(dtype), "contiguous", {
            "metric": metric, "algorithm": "brute", "metric_params": {"w": weights},
        })
        assert result.returncode and message in result.stderr + result.stdout, result

    # The reference can emit a NaN hierarchy when a row lacks enough defined
    # distances. The native fit reports the undefined core explicitly.
    all_missing = np.array([[marker, marker], [1., 2.], [1., 3.], [2., 2.], [3., 3.]])
    undefined_core_inputs = [
        (metric, empty_boolean_rows, {}, (len(empty_boolean_rows), len(empty_boolean_rows) - 1))
        for metric in empty_row_metrics
    ] + [
        (metric, data, params, (len(data), len(data) - 1))
        for metric, data, params in empty_pair_inputs
    ] + [
        (metric, x, {"w": [0.] * x.shape[1]}, (2, 1))
        for metric in ("braycurtis", *empty_row_metrics)
    ] + [
        ("nan_euclidean", disjoint, {"missing_values": marker}, (len(disjoint), len(disjoint) - 1)),
        ("nan_euclidean", all_missing, {"missing_values": marker}, (1, 1)),
        ("correlation", constant_correlation, {}, (2, 1)),
        ("mahalanobis", indefinite_rows, indefinite_precision, (5, 5)),
        ("minkowski", np.column_stack(([0., 1., 3., 4.], [1e20, -1e20] * 2)),
         {"p": 16., "w": [1., 0.]}, (3, 3)),
        ("seuclidean", constant_feature, {}, (2, 1)),
        ("seuclidean", constant_feature, {"V": [0., 1.]}, (2, 1)),
        # One positive weight gives every centered row zero variance.
        ("correlation", x, {"w": [0., 1., 0.]}, (2, 1)),
        *degenerate_correlation_inputs,
    ]
    undefined_core_cases = list(itertools.product(undefined_core_inputs, (1, 2), float32_and_float64))
    for (metric, data, params, sample_counts), jobs, dtype in undefined_core_cases:
        arr = data.astype(dtype)
        options = {
            "metric": metric, "algorithm": "brute", "n_jobs": jobs,
            "min_samples": sample_counts[jobs - 1], "metric_params": params,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = oracle(**options).fit(arr)
        assert np.isnan(fitted._single_linkage_tree_["value"]).any()
        result = native(arr, "strided", options)
        output = result.stdout + result.stderr
        assert result.returncode and "fewer than min_samples defined distances" in output, result

    report = {
        "reference": REVISION, "source_hashes": hashes, "cases": checked,
        "cuts_per_case": len(cuts),
        "rejections": (len(rejected) + len(metric_errors)) * len(float32_and_float64),
        "undefined_weight_rejections": (len(undefined_cases) + len(boolean_undefined)) * len(float32_and_float64),
        "undefined_core_rejections": len(undefined_core_cases),
    }
    (BUILD / "hdbscan-estimator-parity.json").write_text(json.dumps(report, indent=2, default=np.ndarray.tolist) + "\n")
    print(
        f"PASS: {len(checked)} pinned sklearn estimator comparisons, "
        f"{len(checked) * len(cuts)} cuts, {report['rejections']} rejections, "
        f"{report['undefined_weight_rejections']} native undefined-weight rejections, "
        f"{report['undefined_core_rejections']} native undefined-core rejections"
    )


if __name__ == "__main__":
    main()
