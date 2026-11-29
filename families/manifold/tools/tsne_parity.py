"""Validate dense t-SNE against pinned Python and Cython sklearn sources."""
from contextlib import contextmanager
import importlib.util
from itertools import product
import math
import os
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import pairwise_distances
from sklearn.utils import _array_api

from check import ROOT, assemble, compile_file, environment

REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
FOLDER = ROOT / "builds/tsne-parity"
BINARY = ROOT / "builds/tsne_driver"


def source(relative):
    path = REFERENCE / relative
    expected = subprocess.check_output(["git", "-C", str(REFERENCE), "show", f"{REVISION}:{relative}"])
    assert path.read_bytes() == expected, f"{relative} differs from pinned revision"
    return path


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_module():
    # Isolate the pinned perplexity extension. Its sole non-libc Cython
    # dependency is a typedef header. All compilation output stays in builds.
    utils = source("sklearn/manifold/_utils.pyx")
    source("sklearn/utils/_typedefs.pxd")
    native = FOLDER / "reference"
    native.mkdir(exist_ok=True)
    (native / "sklearn/neighbors").mkdir(parents=True, exist_ok=True)
    pyx = native / "_pinned_tsne_perplexity.pyx"
    if not pyx.exists() or pyx.read_bytes() != utils.read_bytes():
        pyx.write_bytes(utils.read_bytes())
    source("sklearn/neighbors/_quad_tree.pxd")
    quad_source = source("sklearn/neighbors/_quad_tree.pyx").read_text()
    # The installed sklearn exposes a different set of fused allocator
    # specializations. Inline the pinned allocator's Cell* specialization.
    allocator_source = source("sklearn/tree/_utils.pyx").read_text()
    allocator = allocator_source.split("cdef int safe_realloc(", 1)[1].split("\n\n\ndef _realloc_test", 1)[0]
    allocator = "cdef int safe_realloc(" + allocator.replace("realloc_ptr", "Cell*")
    quad_source = quad_source.replace("from sklearn.tree._utils cimport safe_realloc",
                                      "from libc.stdlib cimport realloc\n\n" + allocator)
    for name, content in (
        ("_quad_tree.pyx", quad_source.encode()),
        ("_barnes_hut_tsne.pyx", source("sklearn/manifold/_barnes_hut_tsne.pyx").read_bytes()),
    ):
        target = native / name
        if not target.exists() or target.read_bytes() != content:
            target.write_bytes(content)
    setup = native / "build_reference.py"
    setup.write_text(
        "from Cython.Build import cythonize\n"
        "import numpy as np\n"
        "from setuptools import Extension, setup\n"
        "setup(name='pinned-tsne-perplexity', ext_modules=cythonize("
        "[Extension('_pinned_tsne_perplexity', ['_pinned_tsne_perplexity.pyx']),"
        " Extension('sklearn.neighbors._quad_tree', ['_quad_tree.pyx'], include_dirs=[np.get_include()]),"
        " Extension('_barnes_hut_tsne', ['_barnes_hut_tsne.pyx'], include_dirs=[np.get_include()])],"
        f" include_path=[{str(REFERENCE)!r}], compiler_directives={{'language_level': 3,"
        " 'boundscheck': False, 'wraparound': False, 'initializedcheck': False, 'cdivision': True}))\n"
    )
    subprocess.run(
        [sys.executable, str(setup), "build_ext", "--inplace"],
        cwd=native, env=environment(ROOT), check=True,
    )
    extension, = native.glob("_pinned_tsne_perplexity*.so")
    module = imported("sklearn.manifold._moxie_t_sne", source("sklearn/manifold/_t_sne.py"))
    module._utils = imported("_pinned_tsne_perplexity", extension)
    quad_tree, = (native / "sklearn/neighbors").glob("_quad_tree*.so")
    barnes_hut, = native.glob("_barnes_hut_tsne*.so")
    quad_name = "sklearn.neighbors._quad_tree"
    with patch.dict(sys.modules, {quad_name: imported(quad_name, quad_tree)}):
        module._barnes_hut_tsne = imported("_barnes_hut_tsne", barnes_hut)
    array_api = imported("sklearn.utils._moxie_tsne_array_api", source("sklearn/utils/_array_api.py"))
    with patch.multiple(_array_api, create=True, _cov=array_api._cov, array_device=array_api.array_device):
        module.PCA = imported("sklearn.decomposition._moxie_tsne_pca", source("sklearn/decomposition/_pca.py")).PCA
    return module


def matrix(name, values):
    path = FOLDER / f"{name}.txt"
    path.write_text(
        f"{values.shape[0]} {values.shape[1]}\n" + " ".join(repr(float(v)) for v in values.flat)
    )
    return str(path)


def native(*args):
    return subprocess.check_output([str(BINARY), *map(str, args)], text=True, env=environment(ROOT))


def native_fit(X, init, *, operation="fit", components=2, metric="euclidean", max_iter=300,
               exaggeration=1, lr=2, min_grad=0, patience=300, seed=0, perplexity=4,
               method="exact", angle=0.5, feature_weights=None, n_jobs=None, centered=None,
               squared=None, missing_values=None, norm_cache=None, p=None, variance=None,
               mahalanobis_matrix=None, covariance=False, expected_warnings=None):
    path = matrix("X", X)
    dtype = init.dtype if isinstance(init, np.ndarray) else np.dtype("float32")
    init = matrix("init", init) if isinstance(init, np.ndarray) else init
    options = [] if feature_weights is None else [matrix("weights", feature_weights[None, :])]
    if variance is not None:
        options.append(matrix("variance", variance[None, :]))
    if mahalanobis_matrix is not None:
        options.append(matrix("mahalanobis", mahalanobis_matrix))
    if (n_jobs is not None or centered is not None or squared is not None
            or missing_values is not None or norm_cache is not None or p is not None or covariance):
        if not options:
            options.append("-")
        options.append(1 if n_jobs is None else n_jobs)
    if centered is not None:
        options.append("centered" if centered else "uncentered")
    if norm_cache is not None:
        options.extend(["norms", *norm_cache, "squared" if squared else "unsquared"])
    elif squared is not None:
        options.append("squared" if squared else "unsquared")
        if missing_values is not None:
            options.append(missing_values)
    elif missing_values is not None:
        options.extend(["missing", missing_values])
    elif p is not None:
        options.extend(["p", p])
    elif covariance:
        options.append("covariance")
    if expected_warnings is not None:
        assert operation == "fit"
        operation = "fit_warnings"
    lines = native(operation, X.dtype, dtype, path, init, components, metric, max_iter,
                   exaggeration, lr, min_grad, patience, seed, perplexity, method, angle, *options).splitlines()
    if operation == "init":
        return np.asarray(lines, dtype=dtype).reshape(len(X), components)
    iteration, kl, rate, features = lines[0].split()
    n, m, kind = lines[1].split()
    assert (int(n), int(m), kind) == (len(X), components, dtype.name)
    values = lines[2:]
    if expected_warnings is not None:
        size = len(X) * components
        reported = values[size:]
        values = values[:size]
        actual_warnings = list(zip(reported[::2], reported[1::2], strict=True))
        assert actual_warnings == expected_warnings, (actual_warnings, expected_warnings)
    return int(iteration), float(kl), float(rate), int(features), np.asarray(values, dtype=dtype).reshape(len(X), components)


def weighted_distance(x, y):
    delta = np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    return sum(weight * value for weight, value in enumerate(delta, start=1))


def objective_checks(reference):
    rng = np.random.RandomState(2)
    count = 0
    for dtype in (np.float32, np.float64):
        for components in (1, 2, 3, 4, 7):
            X = rng.standard_normal((12, 5))
            Y = rng.standard_normal((len(X), components)).astype(dtype)
            # Scale one fixture enough to trigger fallback when all row
            # Gaussian numerators underflow on the first beta trial.
            squared = squareform(pdist(X, "sqeuclidean")).astype(np.float32)
            if components == 4:
                squared *= 5000
            args = ("objective", np.dtype(dtype), matrix("Y", Y), matrix("squared", squared), 3)
            objective = np.fromstring(native(*args), sep="\n")
            P = reference._joint_probabilities(squared, 3, 0)
            dof = max(components - 1, 1)
            error, gradient = reference._kl_divergence(Y.ravel(), P, dof, len(Y), components)
            np.testing.assert_allclose(objective[1 + Y.size:], P, atol=2e-16, rtol=2e-14)
            np.testing.assert_allclose(objective[0], error, atol=2e-14, rtol=2e-14)
            np.testing.assert_allclose(objective[1:1 + Y.size], gradient, atol=3e-10 if dtype is np.float32 else 2e-16, rtol=2e-7 if dtype is np.float32 else 2e-14)
            count += 1
    return count


def patience_check(reference):
    coordinates = np.random.RandomState(37).normal(size=(8, 2))
    probabilities = np.zeros(28)
    y, loss, iteration = reference._gradient_descent(
        reference._kl_divergence, coordinates.ravel(), 0, 150, n_iter_check=50,
        n_iter_without_progress=-1, momentum=0.8, learning_rate=2, min_grad_norm=0,
        args=[probabilities, 1, 8, 2],
    )
    lines = native("descent", matrix("Y", coordinates)).splitlines()
    observed_loss, observed_iteration = lines[0].split()
    assert int(observed_iteration) == iteration == 99
    assert float(observed_loss) == loss == 0
    np.testing.assert_allclose(np.asarray(lines[1:], dtype=np.float64), y, rtol=2e-12, atol=2e-12)


def distance_checks():
    count = 0
    for dtype in (np.float64, np.float32):
        X = np.random.RandomState(3).normal(size=(12, 5)).astype(dtype)
        boolean_metrics = ("dice", "jaccard", "rogerstanimoto", "russellrao", "sokalsneath", "yule")
        for metric in (
            "euclidean", "l2", "manhattan", "l1", "cityblock", "cosine", "sqeuclidean",
            "minkowski", "chebyshev", "correlation", "mahalanobis", "seuclidean",
            "braycurtis", "canberra", "precomputed", "hamming", "matching", "haversine", "nan_euclidean", "callable",
            *boolean_metrics,
        ):
            data = X
            args = []
            if metric == "precomputed":
                # Exact sklearn uses both input triangles in its perplexity search.
                distances = pairwise_distances(X)
                distances[1, 0] *= 1.25
                data = distances.copy()
            elif metric == "euclidean":
                distances = pairwise_distances(X, metric=metric, squared=True)
            elif metric == "minkowski":
                distances = pairwise_distances(X, metric=metric, p=1.5)
                args = [1.5]
            elif metric == "haversine":
                data = X[:, :2]
                distances = pairwise_distances(data, metric=metric)
            elif metric == "callable":
                distances = pairwise_distances(X, metric=weighted_distance)
            elif metric == "matching":
                # Shared nonzero categories distinguish numeric Hamming from
                # Hamming on a Boolean conversion of the same rows.
                data = np.round(X * 2)
                distances = pairwise_distances(data, metric=metric)
            elif metric in boolean_metrics:
                mask = X > 0
                mask[:, 0] = True  # Keep every row out of the all-zero case.
                data = mask.astype(dtype)
                distances = pairwise_distances(mask, metric=metric)
            else:
                distances = pairwise_distances(X, metric=metric)
            if metric != "euclidean":
                distances **= 2
            got = np.fromstring(native("distances", X.dtype, matrix("X", data), metric, *args), sep="\n")
            np.testing.assert_allclose(got.reshape(distances.shape), distances.astype(np.float32), atol=2e-7, rtol=4e-7)
            count += 1
    return count


def pairwise_worker_checks(reference):
    rng = np.random.RandomState(43)
    X = rng.normal(size=(17, 5))
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        for metric, oracle_metric, jobs in (
            ("euclidean", "euclidean", 0),
            ("precomputed", "precomputed", 0),
            ("canberra", "canberra", 2),
            ("jaccard", "jaccard", 2),
            ("callable", weighted_distance, 2),
        ):
            data = X.astype(dtype)
            if metric == "precomputed":
                data = reference.pairwise_distances(data)
            elif metric == "jaccard":
                data = (data > 0).astype(dtype)
                data[:, 0] = 1
            if metric == "euclidean":
                expected = reference.pairwise_distances(data, squared=True)
            else:
                expected = reference.pairwise_distances(data.copy(), metric=oracle_metric, n_jobs=jobs) ** 2
            np.fill_diagonal(expected, 0)
            got = np.fromstring(native(
                "parallel_distances", data.dtype, matrix("X", data), metric, jobs,
            ), sep="\n").reshape(expected.shape)
            if dtype == np.float32 and metric == "canberra":
                np.testing.assert_array_equal(got, expected)
                serial = reference.pairwise_distances(data, metric=metric) ** 2
                assert np.any(got != serial.astype(np.float32))
            else:
                np.testing.assert_allclose(got, expected.astype(np.float32), atol=2e-7, rtol=4e-7)
            model = reference.TSNE(
                method="exact", metric=oracle_metric, n_jobs=jobs, init=init.copy(),
                perplexity=4, max_iter=275, early_exaggeration=1.0, learning_rate=2.0,
                min_grad_norm=0, random_state=0,
            )
            expected = model.fit_transform(data.copy())
            iteration, kl, rate, features, got = native_fit(
                data, init, metric=metric, max_iter=275, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=0)


def ordered_callable_checks(reference):
    def ordered_distance(left, right):
        return weighted_distance(left, right) + 1 + float(left[0]) * 0.25

    rng = np.random.RandomState(99)
    X = rng.randint(-12, 13, size=(17, 5)) / 8
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        for jobs in (1, 2):
            expected = reference.pairwise_distances(data, metric=ordered_distance, n_jobs=jobs)
            assert np.array_equal(expected, expected.T) == (jobs == 1)
            assert np.all(expected.diagonal() > 0)
            got = np.fromstring(native(
                "parallel_distances", data.dtype, matrix("X", data), "ordered_callable", jobs,
            ), sep="\n", dtype=np.float32).reshape(expected.shape)
            np.testing.assert_array_equal(got, (expected ** 2).astype(np.float32))
            model = reference.TSNE(
                method="exact", metric=ordered_distance, n_jobs=jobs, init=init.copy(),
                perplexity=4, max_iter=275, early_exaggeration=1.0, learning_rate=2.0,
                min_grad_norm=0, random_state=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, got = native_fit(
                data, init, metric="ordered_callable", max_iter=275, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
            np.testing.assert_allclose(got, coordinates, atol=2e-5, rtol=0)


def exact_cosine_checks(reference):
    rng = np.random.RandomState(86)
    for dtype in (np.float32, np.float64):
        eps = np.finfo(dtype).eps
        # Axis-aligned rows make the distances exact despite BLAS reduction
        # order, and put vectors on both sides of the normalization cutoff.
        data = np.zeros((12, 4), dtype=dtype)
        data[:6, 0] = [1, -4, 9 * eps, 10 * eps, 11 * eps, -eps]
        data[6:9, 1] = [2, 3 * eps, -16]
        data[9:11, 2] = [1, -1]
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        for jobs in (1, 2):
            expected = (reference.pairwise_distances(data, metric="cosine", n_jobs=jobs) ** 2).astype(np.float32)
            # Parallel cosine uses cross-queries and can leave a nonzero
            # diagonal. Both t-SNE perplexity searches skip self distances.
            np.fill_diagonal(expected, 0)
            assert expected[0, 2] > 0.99
            assert expected[0, 3] == expected[0, 4] == 0
            assert expected[0, 11] == 1
            got = np.fromstring(native(
                "parallel_distances", data.dtype, matrix("X", data), "cosine", jobs,
            ), sep="\n", dtype=np.float32).reshape(expected.shape)
            np.testing.assert_array_equal(got, expected)
            model = reference.TSNE(
                method="exact", metric="cosine", n_jobs=jobs, init=initial.copy(),
                perplexity=4, max_iter=275, early_exaggeration=1, learning_rate=2,
                min_grad_norm=0, random_state=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, got = native_fit(
                data, initial, metric="cosine", max_iter=275, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
            np.testing.assert_allclose(got, coordinates, atol=2e-5, rtol=0)


def exact_euclidean_checks(reference):
    # A large shared coordinate exposes cancellation in the norm/dot
    # formula. In particular, the raw squared distance for rows 2 and 3
    # rounds negative before the oracle clamps it.
    X = np.column_stack((np.full(12, 2**27), np.arange(12)))
    initial = np.random.RandomState(59).normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    count = 0
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        for metric, jobs in (("euclidean", 1), ("l2", 1), ("l2", 2)):
            params = {"squared": True} if metric == "euclidean" else {}
            distances = reference.pairwise_distances(data, metric=metric, n_jobs=jobs, **params)
            expected = (distances if metric == "euclidean" else distances**2).astype(np.float32)
            assert expected[0, 1] == expected[2, 3] == 0
            assert expected[0, 2] == 4
            got = np.fromstring(native(
                "parallel_distances", data.dtype, matrix("X", data), metric, jobs,
            ), sep="\n", dtype=np.float32).reshape(expected.shape)
            np.testing.assert_array_equal(got, expected)
            model = reference.TSNE(
                method="exact", metric=metric, n_jobs=jobs, init=initial.copy(),
                perplexity=4, max_iter=275, early_exaggeration=1,
                learning_rate=2, min_grad_norm=0, random_state=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, got = native_fit(
                data, initial, metric=metric, max_iter=275, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
            np.testing.assert_allclose(got, coordinates, atol=2e-5, rtol=0)
            count += 1
    return count


def squared_l2_checks(reference):
    rng = np.random.RandomState(73)
    # Exactly representable squared Euclidean distances isolate the alias's
    # second square from differences in the Euclidean reduction order.
    X = rng.randint(-12, 13, size=(17, 5)) / 8
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        for jobs in (1, 2):
            for squared in (False, True):
                distances = reference.pairwise_distances(data, metric="l2", n_jobs=jobs, squared=squared)
                expected = (distances ** 2).astype(np.float32)
                got = np.fromstring(native(
                    "squared_distances", data.dtype, matrix("X", data), "l2", jobs,
                    "squared" if squared else "unsquared",
                ), sep="\n").reshape(expected.shape)
                np.testing.assert_array_equal(got.astype(np.float32), expected)
                model = reference.TSNE(
                    method="exact", metric="l2", metric_params={"squared": squared},
                    n_jobs=jobs, init=init.copy(), perplexity=4, max_iter=275,
                    early_exaggeration=1.0, learning_rate=2.0, min_grad_norm=0, random_state=0,
                )
                coordinates = model.fit_transform(data)
                iteration, kl, rate, features, got = native_fit(
                    data, init, metric="l2", max_iter=275, n_jobs=jobs, squared=squared,
                )
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
                np.testing.assert_allclose(got, coordinates, atol=2e-5, rtol=0)


def l2_norm_cache_checks(reference):
    rng = np.random.RandomState(93)
    X = rng.randint(-12, 13, size=(17, 5)) / 8
    initial = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    true_norms = np.sum(X**2, axis=1)
    # Offsets distinguish cached from recomputed norms, including orientation.
    x_norms = true_norms + np.arange(len(X)) / 32
    y_norms = true_norms + np.arange(len(X))[::-1] / 16
    x_path = matrix("x_norms", x_norms[None, :])
    y_path = matrix("y_norms", y_norms[None, :])
    count = 0
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        for jobs in (1, 2):
            for squared in (False, True):
                for use_x, use_y in ((True, False), (False, True), (True, True)):
                    params = {"squared": squared}
                    if use_x:
                        params["X_norm_squared"] = x_norms
                    if use_y:
                        params["Y_norm_squared"] = y_norms
                    paths = (x_path if use_x else "-", y_path if use_y else "-")
                    distances = reference.pairwise_distances(data, metric="l2", n_jobs=jobs, **params)
                    expected = (distances ** 2).astype(np.float32)
                    if jobs == 2 and use_x:
                        assert np.any(expected != expected.T)
                    got = np.fromstring(native(
                        "norm_distances", data.dtype, matrix("X", data), "l2", jobs, *paths,
                        "squared" if squared else "unsquared",
                    ), sep="\n", dtype=np.float32).reshape(expected.shape)
                    np.testing.assert_array_equal(got, expected)
                    model = reference.TSNE(
                        method="exact", metric="l2", metric_params=params, n_jobs=jobs,
                        init=initial.copy(), perplexity=4, max_iter=275, early_exaggeration=1,
                        learning_rate=2, min_grad_norm=0, random_state=0,
                    )
                    coordinates = model.fit_transform(data)
                    iteration, kl, rate, features, got = native_fit(
                        data, initial, metric="l2", max_iter=275, n_jobs=jobs,
                        squared=squared, norm_cache=paths,
                    )
                    assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                    np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
                    np.testing.assert_allclose(got, coordinates, atol=2e-5, rtol=0)
                    count += 1
    return count


def exact_standardized_euclidean_checks(reference):
    offsets = np.array([
        [0, 1, 2], [2, 2, 1], [4, 3, 1], [6, 5, 3], [8, 1, 4], [10, 6, 9],
        [12, 8, 4], [14, 5, 7], [16, 4, 4], [18, 1, 2], [22, 2, 3], [24, 4, 7],
    ])
    offsets[:, 0] += 2**24
    init = np.random.RandomState(63).normal(scale=0.1, size=(len(offsets), 2)).astype(np.float32)
    count = 0
    for dtype in (np.float32, np.float64):
        for rows in (offsets, offsets[::-1]):
            X = np.ascontiguousarray(rows, dtype=dtype)
            for jobs in (1, 2):
                expected = (reference.pairwise_distances(
                    X, metric="seuclidean", n_jobs=jobs,
                ) ** 2).astype(np.float32)
                if dtype == np.float32:
                    widened = (reference.pairwise_distances(
                        X, metric="seuclidean", V=np.var(X.astype(np.float64), axis=0, ddof=1),
                        n_jobs=jobs,
                    ) ** 2).astype(np.float32)
                    assert np.max(np.abs(expected - widened)) > 0.05
                got = np.fromstring(native(
                    "parallel_distances", X.dtype, matrix("X", X), "seuclidean", jobs,
                ), sep="\n", dtype=np.float32).reshape(expected.shape)
                np.testing.assert_array_equal(got, expected)
                model = reference.TSNE(
                    method="exact", metric="seuclidean", n_jobs=jobs, init=init.copy(),
                    perplexity=4, max_iter=275, early_exaggeration=1, learning_rate=2,
                    min_grad_norm=0, random_state=0,
                )
                coordinates = model.fit_transform(X)
                iteration, kl, rate, features, got = native_fit(
                    X, init, metric="seuclidean", max_iter=275, n_jobs=jobs,
                )
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
                np.testing.assert_allclose(got, coordinates, atol=2e-5, rtol=0)
                count += 1
    return count


def nan_euclidean_option_checks(reference):
    rng = np.random.RandomState(174)
    X = rng.randint(-12, 13, size=(17, 4)) / 8
    init_fixture = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    count = 0
    for dtype in (np.float32, np.float64):
        cases = []
        for squared, marker in ((True, None), (True, -8.125), (False, None), (False, -8.1)):
            data = X.astype(dtype)
            if marker is not None:
                # Missing coordinates vary by row so pairs have two to four common features.
                rows = np.arange(len(X) - 1)
                data[rows, rows % X.shape[1]] = marker
            cases.append((data, squared, marker))
        # Separate rounding of the two missing-feature corrections makes the
        # first pair asymmetric in the oracle for both input dtypes.
        scale = 4096 if dtype == np.float32 else 2**27
        cancellation = np.array(
            [[1, scale, 0], [3, 0, 1], [5, 0, 2], [7, 0, -2], [9, 0, 4], [13, 0, -4]],
            dtype=dtype,
        )
        cases.extend((cancellation, squared, 0) for squared in (True, False))
        for data, squared, marker in cases:
            init = init_fixture[: len(data)]
            params = {"squared": squared}
            marker_args = []
            if marker is not None:
                params["missing_values"] = marker
                marker_args.append(marker)
            for jobs in (1, 2):
                distances = reference.pairwise_distances(
                    data, metric="nan_euclidean", n_jobs=jobs, **params,
                )
                expected = (distances ** 2).astype(np.float32)
                if data is cancellation and squared:
                    assert (expected[0, 1], expected[1, 0]) == (81, 144)
                got = np.fromstring(native(
                    "squared_distances", data.dtype, matrix("X", data), "nan_euclidean",
                    jobs, "squared" if squared else "unsquared", *marker_args,
                ), dtype=np.float32, sep="\n").reshape(expected.shape)
                np.testing.assert_array_equal(got, expected)
                model = reference.TSNE(
                    method="exact", metric="nan_euclidean", metric_params=params,
                    n_jobs=jobs, init=init.copy(), perplexity=4, max_iter=275,
                    early_exaggeration=1.0, learning_rate=2.0, min_grad_norm=0, random_state=0,
                )
                coordinates = model.fit_transform(data)
                iteration, kl, rate, features, got = native_fit(
                    data, init, metric="nan_euclidean", max_iter=275, n_jobs=jobs,
                    squared=squared, missing_values=marker,
                )
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0)
                np.testing.assert_allclose(got, coordinates, atol=2e-5, rtol=0)
                count += 1
    return count


@contextmanager
def pinned_neighbor_queries(reference, pinned_pairwise):
    base = imported("sklearn.neighbors._moxie_tsne_base", source("sklearn/neighbors/_base.py"))
    base.pairwise_distances_chunked = pinned_pairwise.pairwise_distances_chunked
    with patch.dict(sys.modules, {"sklearn.neighbors._base": base}):
        neighbors = imported(
            "sklearn.neighbors._moxie_tsne_unsupervised", source("sklearn/neighbors/_unsupervised.py"),
        )
    with patch.object(reference, "NearestNeighbors", neighbors.NearestNeighbors):
        yield


def barnes_hut_euclidean_precision_checks(reference):
    rng = np.random.RandomState(101)
    comparisons = 0
    for width, metric, backend in (
        (3, "euclidean", "kd_tree"),
        (3, "l2", "kd_tree"),
        (3, "sqeuclidean", "brute"),
        (16, "sqeuclidean", "brute"),
        (16, "euclidean", "brute"),
        (16, "l2", "brute"),
        (3, "minkowski", "kd_tree"),
        (16, "minkowski", "brute"),
    ):
        data = rng.normal(size=(40, width)).astype(np.float32)
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        for jobs in (1, 2):
            nearest = reference.NearestNeighbors(n_neighbors=7, metric=metric, n_jobs=jobs).fit(data)
            assert nearest._fit_method == backend
            if metric == "minkowski":
                assert nearest.effective_metric_ == "euclidean"
            distances = nearest.kneighbors_graph(mode="distance")
            assert distances.dtype == np.dtype(np.float64)
            if metric == "l2" and backend == "brute":
                rows = np.repeat(np.arange(len(data)), nearest.n_neighbors)
                delta = (data[rows] - data[distances.indices]).astype(np.float64)
                reduced = np.sum(delta ** 2, axis=1).astype(np.float32)
                np.testing.assert_array_equal(distances.data, np.sqrt(reduced))
            squared = (distances.data ** 2).astype(np.float32)
            wide_distances = backend == "kd_tree" or metric == "sqeuclidean"
            assert np.any(squared != distances.data.astype(np.float32) ** 2) == wide_distances
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data),
                matrix("Y", initial), metric, 2, 0, jobs,
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10,
                                       err_msg=f"{metric}, {backend}, n_jobs={jobs}")
            model = reference.TSNE(
                method="barnes_hut", metric=metric, n_jobs=jobs,
                init=initial.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method="barnes_hut", metric=metric, max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            comparisons += 1
    return comparisons


def barnes_hut_brute_euclidean_checks(reference):
    rng = np.random.RandomState(104)
    positions = [0, 39, 81, 123, 180, 241, 315, 404]
    perplexity = 2.4
    checks = 0
    for dtype in (np.float32, np.float64):
        data = np.zeros((len(positions), 16), dtype=dtype)
        data[:, 0] = 2**30
        data[:, 1] = positions
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(dtype)
        for metric in ("euclidean", "l2", "sqeuclidean", "minkowski"):
            for jobs in (1, 2):
                nearest = reference.NearestNeighbors(
                    n_neighbors=len(data) - 1, metric=metric, n_jobs=jobs,
                ).fit(data)
                assert nearest._fit_method == "brute"
                if metric == "minkowski":
                    assert nearest.effective_metric_ == "euclidean"
                distances = nearest.kneighbors_graph(mode="distance")
                rows = np.repeat(np.arange(len(data)), len(data) - 1)
                direct = np.abs(data[rows, 1] - data[distances.indices, 1])
                if metric == "sqeuclidean":
                    direct **= 2
                if metric == "l2":
                    np.testing.assert_array_equal(distances.data, direct)
                else:
                    assert np.max(np.abs(distances.data - direct) / direct) > 0.01
                distances.data **= 2
                expected = reference._joint_probabilities_nn(distances, perplexity, 0).toarray()
                lines = native(
                    "barnes_hut_objective", data.dtype, matrix("X", data),
                    matrix("Y", initial), metric, perplexity, 0, jobs,
                ).splitlines()
                actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
                np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10,
                                           err_msg=f"{dtype}, {metric}, n_jobs={jobs}")
                model = reference.TSNE(
                    method="barnes_hut", metric=metric, n_jobs=jobs,
                    init=initial.copy(), perplexity=perplexity, max_iter=275,
                    early_exaggeration=1, learning_rate=0.125, min_grad_norm=0,
                    random_state=0, angle=0,
                )
                coordinates = model.fit_transform(data)
                iteration, kl, rate, features, actual = native_fit(
                    data, initial, method="barnes_hut", metric=metric, max_iter=275,
                    perplexity=perplexity, lr=0.125, angle=0, n_jobs=jobs,
                )
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
                np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
                checks += 1
    return checks


def barnes_hut_manhattan_checks(reference):
    rng = np.random.RandomState(107)
    checks = 0
    for shape, backend in (((40, 5), "kd_tree"), ((40, 16), "brute"), ((12, 5), "brute")):
        data = rng.normal(size=shape).astype(np.float32)
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        for metric, jobs in product(("manhattan", "cityblock", "l1", "minkowski"), (1, 2)):
            p = {"p": 1} if metric == "minkowski" else {}
            nearest = reference.NearestNeighbors(n_neighbors=7, metric=metric, n_jobs=jobs, **p).fit(data)
            assert nearest._fit_method == backend
            if p:
                assert nearest.effective_metric_ == "manhattan"
            distances = nearest.kneighbors_graph(mode="distance")
            assert distances.dtype == np.dtype(np.float64)
            rows = np.repeat(np.arange(len(data)), 7)
            values = data.astype(np.float64) if backend == "kd_tree" else data
            direct = np.abs(values[rows] - values[distances.indices]).sum(axis=1, dtype=np.float64)
            if backend == "brute":
                direct = direct.astype(np.float32)
            np.testing.assert_array_equal(distances.data, direct)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", initial),
                metric, 2, 0, jobs, *p.values(),
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10,
                                       err_msg=f"{shape}, {metric}, {backend}, n_jobs={jobs}")
            model = reference.TSNE(
                method="barnes_hut", metric=metric, metric_params=p or None, n_jobs=jobs,
                init=initial.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method="barnes_hut", metric=metric, max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs, **p,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
    return checks


def barnes_hut_chebyshev_checks(reference):
    rng = np.random.RandomState(109)
    checks = 0
    for shape, backend in (((40, 5), "kd_tree"), ((40, 16), "brute"), ((12, 5), "brute")):
        data = rng.normal(size=shape).astype(np.float32)
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        for metric, jobs in product(("chebyshev", "minkowski"), (1, 2)):
            params = {"p": float("inf")} if metric == "minkowski" else {}
            nearest = reference.NearestNeighbors(n_neighbors=7, metric=metric, n_jobs=jobs, **params).fit(data)
            assert nearest._fit_method == backend
            assert nearest.effective_metric_ == "chebyshev"
            distances = nearest.kneighbors_graph(mode="distance")
            assert distances.dtype == np.dtype(np.float64)
            rows = np.repeat(np.arange(len(data)), 7)
            values = data.astype(np.float64) if backend == "kd_tree" else data
            direct = np.abs(values[rows] - values[distances.indices]).max(axis=1)
            np.testing.assert_array_equal(distances.data, direct)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", initial),
                metric, 2, 0, jobs, *params.values(),
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10,
                                       err_msg=f"{shape}, {metric}, {backend}, n_jobs={jobs}")
            model = reference.TSNE(
                method="barnes_hut", metric=metric, metric_params=params or None, n_jobs=jobs,
                init=initial.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method="barnes_hut", metric=metric, max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs, **params,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
    return checks


def barnes_hut_finite_minkowski_checks(reference):
    source("sklearn/metrics/_dist_metrics.pyx.tp")
    source("sklearn/metrics/_pairwise_distances_reduction/_datasets_pair.pyx.tp")
    source("sklearn/metrics/_pairwise_distances_reduction/_argkmin.pyx.tp")
    rng = np.random.RandomState(110)
    checks = 0
    for dtype, shape in product((np.float32, np.float64), ((40, 5), (40, 16), (12, 5))):
        data = rng.normal(size=shape).astype(dtype)
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        weights = np.linspace(0, 2, shape[1], dtype=dtype)
        orders = ((1.75, False), (2.0, True), (3.5, True), (0.75, False))
        for (p, weighted), jobs in product(orders, (1, 2)):
            backend = "brute"
            if shape == (40, 5) and p >= 1:
                backend = "ball_tree" if weighted else "kd_tree"
            weight_option = {"w": weights} if weighted else {}
            nearest = reference.NearestNeighbors(
                n_neighbors=7, metric="minkowski", n_jobs=jobs, p=p, metric_params=weight_option,
            )
            model = reference.TSNE(
                method="barnes_hut", metric="minkowski", metric_params={"p": p, **weight_option}, n_jobs=jobs,
                init=initial.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Mind that for 0 < p < 1")
                nearest.fit(data)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                coordinates = model.fit_transform(data)
            expected_warnings = [(w.category.__name__, str(w.message)) for w in caught]
            assert [kind for kind, _ in expected_warnings] == (
                ["SyntaxWarning", "UserWarning"] if p < 1 else ["SyntaxWarning"]
            )
            assert nearest._fit_method == backend
            distances = nearest.kneighbors_graph(mode="distance")
            assert distances.dtype == np.dtype(np.float64)
            rows = np.repeat(np.arange(len(data)), 7)
            values = data if backend == "brute" else data.astype(np.float64)
            delta = np.abs(values[rows] - values[distances.indices])
            scales = weights if weighted else np.ones(shape[1])
            reduced = [sum(float(w) * math.pow(float(d), p) for d, w in zip(row, scales)) for row in delta]
            direct = np.array(
                [math.pow(float(r), 1 / p) for r in np.asarray(reduced, dtype=values.dtype)],
                dtype=values.dtype,
            )
            np.testing.assert_allclose(distances.data, direct, rtol=5e-15, atol=0)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            weight_args = [matrix("weights", weights[None, :])] if weighted else []
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", initial),
                "minkowski", 2, 0, jobs, p, *weight_args,
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10,
                                       err_msg=f"{dtype}, {shape}, p={p}, {weighted=}, {backend}, n_jobs={jobs}")
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method="barnes_hut", metric="minkowski", max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs, p=p,
                feature_weights=weights if weighted else None,
                expected_warnings=expected_warnings,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
    return checks


def infinite_minkowski_checks(reference):
    rng = np.random.RandomState(113)
    checks = 0
    for dtype, width, jobs in product((np.float32, np.float64), (5, 16), (1, 2)):
        data = rng.normal(size=(40, width)).astype(dtype)
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        weights = np.linspace(0, 2, width, dtype=dtype)
        options = dict(metric="minkowski", n_jobs=jobs, perplexity=2, max_iter=275,
                       early_exaggeration=1, learning_rate=0.125, min_grad_norm=0,
                       random_state=0, angle=0)
        native_options = dict(metric="minkowski", n_jobs=jobs, perplexity=2, max_iter=275,
                              lr=0.125, angle=0, p=np.inf)
        for method, feature_weights in (("barnes_hut", None), ("exact", weights)):
            params = {"p": np.inf}
            if feature_weights is not None:
                params["w"] = feature_weights
            model = reference.TSNE(method=method, metric_params=params, init=initial.copy(), **options)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                expected = model.fit_transform(data)
            expected_warnings = [(w.category.__name__, str(w.message)) for w in caught]
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method=method, feature_weights=feature_weights,
                expected_warnings=expected_warnings, **native_options,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)

        message = "MinkowskiDistance requires finite p"
        model = reference.TSNE(method="barnes_hut", metric_params={"p": np.inf, "w": weights},
                               init=initial.copy(), **options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            with np.testing.assert_raises_regex(ValueError, message):
                model.fit(data)
        with np.testing.assert_raises(subprocess.CalledProcessError) as failure:
            native_fit(data, initial, method="barnes_hut", feature_weights=weights, **native_options)
        assert message in failure.exception.output
        checks += 1
    return checks


def barnes_hut_sqeuclidean_weights_checks(reference):
    source("sklearn/metrics/_pairwise_distances_reduction/_argkmin.pyx.tp")
    rng = np.random.RandomState(113)
    checks = 0
    for dtype, width in product((np.float32, np.float64), (5, 16)):
        data = rng.normal(size=(40, width)).astype(dtype)
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        weights = np.linspace(0, 10, width, dtype=dtype)
        for jobs in (1, 2):
            model = reference.TSNE(
                method="barnes_hut", metric="sqeuclidean", metric_params={"w": weights},
                n_jobs=jobs, init=initial.copy(), perplexity=2, max_iter=275,
                early_exaggeration=1, learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                coordinates = model.fit_transform(data)
            assert any(
                w.category == UserWarning and "metric_kwargs" in str(w.message) and "ignored" in str(w.message)
                for w in caught
            )
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method="barnes_hut", metric="sqeuclidean", max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs, feature_weights=weights,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            nearest = reference.NearestNeighbors(
                n_neighbors=7, metric="sqeuclidean", n_jobs=jobs, metric_params={"w": weights},
            ).fit(data)
            assert nearest._fit_method == "brute"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                distances = nearest.kneighbors_graph(mode="distance")
            assert any(w.category == UserWarning for w in caught)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", initial),
                "sqeuclidean", 2, 0, jobs, matrix("weights", weights[None, :]),
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10)
            checks += 1
    return checks


def barnes_hut_standardized_euclidean_checks(reference):
    source("sklearn/metrics/_dist_metrics.pyx.tp")
    source("sklearn/metrics/_pairwise_distances_reduction/_argkmin.pyx.tp")
    source("sklearn/neighbors/_ball_tree.pyx.tp")
    rng = np.random.RandomState(111)
    checks = 0
    for dtype, shape in product((np.float32, np.float64), ((40, 5), (40, 16), (12, 5))):
        X = rng.normal(size=shape).astype(dtype)
        V = np.linspace(0.125, 3, shape[1], dtype=dtype)
        init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
        backend = "ball_tree" if shape == (40, 5) else "brute"
        values = X.astype(np.float64) if backend == "ball_tree" else X
        for jobs in (1, 2):
            nearest = reference.NearestNeighbors(
                n_neighbors=7, metric="seuclidean", metric_params={"V": V}, n_jobs=jobs,
            ).fit(X)
            assert nearest._fit_method == backend
            distances = nearest.kneighbors_graph(mode="distance")
            assert distances.dtype == np.dtype(np.float64)
            rows = np.repeat(np.arange(len(X)), 7)
            delta = (values[rows] - values[distances.indices]).astype(np.float64)
            reduced = [sum(row * row / V) for row in delta]
            rounded = np.array(reduced, dtype=values.dtype)
            np.testing.assert_allclose(distances.data, np.sqrt(rounded), atol=0, rtol=5e-15)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            lines = native(
                "barnes_hut_objective", X.dtype, matrix("X", X), matrix("Y", init),
                "seuclidean", 2, 0, jobs, matrix("variance", V[None, :]),
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + init.size:], len(X))
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10,
                                       err_msg=f"{dtype}, {shape}, {backend}, n_jobs={jobs}")
            model = reference.TSNE(
                method="barnes_hut", metric="seuclidean", metric_params={"V": V}, n_jobs=jobs,
                init=init.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(X)
            iteration, kl, rate, features, actual = native_fit(
                X, init, method="barnes_hut", metric="seuclidean", max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs, variance=V,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
    return checks


def barnes_hut_required_covariance_checks(reference):
    source("sklearn/metrics/_dist_metrics.pyx.tp")
    source("sklearn/metrics/_pairwise_distances_reduction/_dispatcher.py")
    rng = np.random.RandomState(114)
    rejected = inferred = 0
    for dtype, shape, jobs in product(
        (np.float32, np.float64), ((40, 5), (40, 16), (12, 5)), (1, 2),
    ):
        X = rng.normal(size=shape).astype(dtype)
        init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
        backend = "ball_tree" if shape == (40, 5) else "brute"
        for metric in ("seuclidean", "mahalanobis"):
            model = reference.TSNE(
                method="barnes_hut", metric=metric, n_jobs=jobs, init=init.copy(),
                perplexity=2, max_iter=275, early_exaggeration=1, learning_rate=0.125,
                min_grad_norm=0, random_state=0, angle=0,
            )
            native_options = dict(
                method="barnes_hut", metric=metric, n_jobs=jobs, perplexity=2,
                max_iter=275, lr=0.125, angle=0,
            )
            if metric == "mahalanobis" and backend == "brute":
                expected = model.fit_transform(X)
                iteration, kl, rate, features, actual = native_fit(X, init, **native_options)
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
                # Inferred covariance uses the native Cholesky inverse. Small
                # distance differences can accumulate across Barnes–Hut steps.
                np.testing.assert_allclose(actual, expected, atol=1.5e-4, rtol=0,
                                           err_msg=f"{dtype}, {shape}, n_jobs={jobs}")
                inferred += 1
                continue
            if metric == "seuclidean":
                with np.testing.assert_raises(TypeError):
                    model.fit(X)
                message = "requires V"
            else:
                with np.testing.assert_raises_regex(ValueError, "Must provide either V or VI"):
                    model.fit(X)
                message = "Must provide either V or VI"
            with np.testing.assert_raises(subprocess.CalledProcessError) as failure:
                native_fit(X, init, **native_options)
            assert message in failure.exception.output
            rejected += 1
    return rejected, inferred


def barnes_hut_mahalanobis_checks(reference):
    source("sklearn/metrics/_dist_metrics.pyx.tp")
    source("sklearn/metrics/_pairwise_distances_reduction/_dispatcher.py")
    source("sklearn/neighbors/_ball_tree.pyx.tp")
    rng = np.random.RandomState(112)
    checks = 0
    for dtype, shape in product((np.float32, np.float64), ((40, 5), (40, 16), (12, 5))):
        X = rng.normal(size=shape).astype(dtype)
        width = shape[1]
        basis = rng.normal(size=(width, width))
        metric_matrix = (basis @ basis.T / width + np.eye(width)).astype(dtype)
        init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
        backend = "ball_tree" if shape == (40, 5) else "brute"
        forms = ("VI", "V") if backend == "ball_tree" else ("VI",)
        for jobs, form in product((1, 2), forms):
            params = {form: metric_matrix}
            nearest = reference.NearestNeighbors(
                n_neighbors=7, metric="mahalanobis", metric_params=params, n_jobs=jobs,
            ).fit(X)
            assert nearest._fit_method == backend
            distances = nearest.kneighbors_graph(mode="distance")
            expected_dtype = X.dtype if backend == "brute" and jobs > 1 else np.dtype(np.float64)
            assert distances.dtype == expected_dtype
            values = X.astype(np.float64)
            rows = np.repeat(np.arange(len(X)), 7)
            delta = values[rows] - values[distances.indices]
            precision = np.linalg.inv(metric_matrix) if form == "V" else metric_matrix
            direct = np.sqrt(np.einsum("ki,ij,kj->k", delta, precision, delta))
            np.testing.assert_allclose(distances.data, direct.astype(expected_dtype), atol=0, rtol=5e-15)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            form_args = ["covariance"] if form == "V" else []
            lines = native(
                "barnes_hut_objective", X.dtype, matrix("X", X), matrix("Y", init),
                "mahalanobis", 2, 0, jobs, matrix("mahalanobis", metric_matrix), *form_args,
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + init.size:], len(X))
            np.testing.assert_allclose(
                actual, expected, atol=5e-12, rtol=5e-10,
                err_msg=f"{dtype}, {shape}, {backend}, {form}, n_jobs={jobs}",
            )
            model = reference.TSNE(
                method="barnes_hut", metric="mahalanobis", metric_params=params, n_jobs=jobs,
                init=init.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(X)
            iteration, kl, rate, features, actual = native_fit(
                X, init, method="barnes_hut", metric="mahalanobis", max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs,
                mahalanobis_matrix=metric_matrix, covariance=form == "V",
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
    return checks


def barnes_hut_haversine_checks(reference):
    source("sklearn/metrics/_dist_metrics.pyx.tp")
    source("sklearn/metrics/_pairwise_distances_reduction/_argkmin.pyx.tp")
    source("sklearn/neighbors/_ball_tree.pyx.tp")
    rng = np.random.RandomState(113)
    checks = 0
    for dtype, n in product((np.float32, np.float64), (40, 12)):
        X = rng.uniform((-np.pi / 2, -np.pi), (np.pi / 2, np.pi), size=(n, 2)).astype(dtype)
        init = rng.normal(scale=0.1, size=(n, 2)).astype(np.float32)
        backend = "ball_tree" if n == 40 else "brute"
        values = X.astype(np.float64) if backend == "ball_tree" else X
        for jobs in (1, 2):
            nearest = reference.NearestNeighbors(
                n_neighbors=7, metric="haversine", n_jobs=jobs,
            ).fit(X)
            assert nearest._fit_method == backend
            distances = nearest.kneighbors_graph(mode="distance")
            assert distances.dtype == np.dtype(np.float64)
            rows = np.repeat(np.arange(n), 7)
            left, right = values[rows], values[distances.indices]
            half_delta = 0.5 * (left - right).astype(np.float64)
            lat_sine, lon_sine = np.sin(half_delta).T
            reduced = (
                lat_sine * lat_sine
                + np.cos(left[:, 0].astype(np.float64)) * np.cos(right[:, 0].astype(np.float64))
                * lon_sine * lon_sine
            ).astype(values.dtype)
            angles = (2 * np.arcsin(np.sqrt(reduced.astype(np.float64)))).astype(values.dtype)
            np.testing.assert_allclose(distances.data, angles, atol=0, rtol=5e-15)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            lines = native(
                "barnes_hut_objective", X.dtype, matrix("X", X), matrix("Y", init),
                "haversine", 2, 0, jobs,
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + init.size:], n)
            np.testing.assert_allclose(
                actual, expected, atol=5e-12, rtol=5e-10,
                err_msg=f"{dtype}, {n} samples, {backend}, n_jobs={jobs}",
            )
            model = reference.TSNE(
                method="barnes_hut", metric="haversine", n_jobs=jobs, init=init.copy(),
                perplexity=2, max_iter=275, early_exaggeration=1, learning_rate=0.125,
                min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(X)
            iteration, kl, rate, features, actual = native_fit(
                X, init, method="barnes_hut", metric="haversine", max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
    return checks


def barnes_hut_correlation_checks(reference):
    source("sklearn/metrics/_pairwise_distances_reduction/_dispatcher.py")
    rng = np.random.RandomState(126)
    # Large row offsets exercise centering without obscuring Float32 rounding.
    X = rng.normal(size=(40, 9))
    X[:, 1:] += np.linspace(-2, 2, 8)
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    checks = 0
    for dtype, jobs, mode in product((np.float32, np.float64), (1, 2),
                                     ("unweighted", "centered", "uncentered")):
        data = (X if mode == "uncentered" else X + 512 * np.arange(len(X))[:, None]).astype(dtype)
        params = None
        options = []
        weights = None
        centered = None
        if mode != "unweighted":
            weights = np.array([0, 1, 0.5, 2, 0.75, 3, 1.25, 0.25, 1.5], dtype=dtype)
            centered = mode == "centered"
            params = {"w": weights, "centered": centered}
            options = [matrix("weights", weights[None, :]), mode]
        nearest = reference.NearestNeighbors(
            n_neighbors=7, metric="correlation", metric_params=params, n_jobs=jobs,
        ).fit(data)
        assert nearest._fit_method == "brute"
        distances = nearest.kneighbors_graph(mode="distance")
        assert distances.dtype == (np.dtype(np.float64) if jobs == 1 else data.dtype)
        distances.data **= 2
        expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
        lines = native(
            "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", init),
            "correlation", 2, 0, jobs, *options,
        ).splitlines()
        actual = read_barnes_hut_probabilities(lines[1 + init.size:], len(data))
        np.testing.assert_allclose(
            actual, expected, atol=5e-12, rtol=5e-10, err_msg=f"{dtype}, {mode}, n_jobs={jobs}",
        )
        model = reference.TSNE(
            method="barnes_hut", metric="correlation", metric_params=params, n_jobs=jobs,
            init=init.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
            learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
        )
        coordinates = model.fit_transform(data)
        iteration, kl, rate, features, actual = native_fit(
            data, init, method="barnes_hut", metric="correlation", max_iter=275,
            perplexity=2, lr=0.125, angle=0, n_jobs=jobs, feature_weights=weights,
            centered=centered,
        )
        assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
        np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
        np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
        checks += 1
    return checks


def barnes_hut_callable_checks(reference):
    rng = np.random.RandomState(127)
    X = rng.normal(size=(48, 16))
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    checks = 0
    for dtype, jobs, (width, perplexity, backend) in product(
        (np.float32, np.float64), (1, 2),
        ((5, 2, "ball_tree"), (5, 8, "brute"), (16, 2, "brute")),
    ):
        data = np.ascontiguousarray(X[:, :width], dtype=dtype)
        nearest = reference.NearestNeighbors(
            n_neighbors=int(3 * perplexity + 1), metric=weighted_distance, n_jobs=jobs,
        ).fit(data)
        assert nearest._fit_method == backend
        distances = nearest.kneighbors_graph(mode="distance")
        assert distances.dtype == (np.dtype(np.float64) if backend == "ball_tree" else data.dtype)
        distances.data **= 2
        expected = reference._joint_probabilities_nn(distances, perplexity, 0).toarray()
        lines = native(
            "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", init),
            "callable", perplexity, 0, jobs,
        ).splitlines()
        actual = read_barnes_hut_probabilities(lines[1 + init.size:], len(data))
        np.testing.assert_allclose(
            actual, expected, atol=5e-12, rtol=5e-10, err_msg=f"{dtype}, {backend}, {width=}, {jobs=}",
        )
        model = reference.TSNE(
            method="barnes_hut", metric=weighted_distance, n_jobs=jobs, init=init.copy(),
            perplexity=perplexity, max_iter=275, early_exaggeration=1,
            learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
        )
        coordinates = model.fit_transform(data)
        iteration, kl, rate, features, actual = native_fit(
            data, init, method="barnes_hut", metric="callable", max_iter=275,
            perplexity=perplexity, lr=0.125, angle=0, n_jobs=jobs,
        )
        assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
        np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
        np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
        checks += 1
    return checks


def barnes_hut_discrete_metric_checks(reference):
    source("sklearn/metrics/_pairwise_distances_reduction/_dispatcher.py")
    source("sklearn/neighbors/_ball_tree.pyx.tp")
    rng = np.random.RandomState(99)
    wide = rng.randint(-1, 2, size=(36, 23)) * rng.uniform(1, 4, size=(36, 23))
    weights = rng.uniform(0.1, 4, size=wide.shape[1])
    weights[0] = 0
    hamming_rng = np.random.RandomState(81)
    numeric = hamming_rng.randint(-2, 3, size=wide.shape)
    hamming_weights = hamming_rng.uniform(0.2, 2, size=wide.shape[1])
    hamming_weights[0] = 0
    # Four groups of nine. The prefix separates groups by at least five
    # mismatches, so the eight selected neighbors belong to one group.
    prefixes = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 5, axis=1)
    tails = (np.arange(9)[:, None] >> np.arange(4)) & 1
    narrow = np.column_stack((np.repeat(prefixes, 9, axis=0), np.tile(tails, (4, 1))))
    init = rng.normal(scale=0.1, size=(len(wide), 2)).astype(np.float32)

    boolean_metrics = ("jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule")
    cases = [("hamming", narrow, None, 2.5, "ball_tree")]
    for metric in ("hamming", *boolean_metrics):
        # Discrete unweighted distances can tie. The full neighborhood
        # isolates precision from the reference's cutoff tie ordering.
        values, feature_weights = (numeric, hamming_weights) if metric == "hamming" else (wide, weights)
        cases.append((metric, values, None, 12, "brute"))
        cases.append((metric, values, feature_weights, 4, "brute"))

    checks = 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DataConversionWarning, message="Data was converted to boolean")
        for (metric, X, w, perplexity, backend), dtype, jobs in product(
            cases, (np.float32, np.float64), (1, 2),
        ):
            data = X.astype(dtype)
            w = None if w is None else w.astype(dtype)
            params = None if w is None else {"w": w}
            k = min(len(data) - 1, int(3 * perplexity + 1))
            nearest = reference.NearestNeighbors(
                n_neighbors=k, metric=metric, metric_params=params, n_jobs=jobs,
            ).fit(data)
            assert nearest._fit_method == backend
            graph = nearest.kneighbors_graph(mode="distance")
            parallel_hamming = metric == "hamming" and backend == "brute" and jobs > 1
            assert graph.dtype == np.dtype(dtype if parallel_hamming else np.float64)
            graph.data **= 2
            expected = reference._joint_probabilities_nn(graph, perplexity, 0).toarray()
            options = [] if w is None else [matrix("weights", w[None, :])]
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", init),
                metric, perplexity, 0, jobs, *options,
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + init.size:], len(data))
            np.testing.assert_allclose(
                actual, expected, atol=5e-12, rtol=5e-10,
                err_msg=f"{metric}, {dtype}, {backend}, weighted={w is not None}, n_jobs={jobs}",
            )
            model = reference.TSNE(
                method="barnes_hut", metric=metric, metric_params=params, n_jobs=jobs,
                init=init.copy(), perplexity=perplexity, max_iter=275, early_exaggeration=1,
                learning_rate=0.015625, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, actual = native_fit(
                data, init, method="barnes_hut", metric=metric, max_iter=275, perplexity=perplexity,
                lr=0.015625, angle=0, n_jobs=jobs, feature_weights=w,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
        for dtype in (np.float32, np.float64):
            with np.testing.assert_raises_regex(TypeError, "unexpected keyword argument 'w'"):
                reference.NearestNeighbors(
                    n_neighbors=8, metric="hamming", metric_params={"w": np.ones(narrow.shape[1], dtype=dtype)},
                ).fit(narrow.astype(dtype))
    return checks


def barnes_hut_ratio_checks(reference):
    rng = np.random.RandomState(108)
    checks = 0
    for shape, backend in (((40, 5), "ball_tree"), ((40, 16), "brute"), ((12, 5), "brute")):
        data = rng.normal(size=shape).astype(np.float32)
        data[::5, 0] = 0
        initial = rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
        for metric, jobs in product(("canberra", "braycurtis"), (1, 2)):
            nearest = reference.NearestNeighbors(n_neighbors=7, metric=metric, n_jobs=jobs).fit(data)
            assert nearest._fit_method == backend
            distances = nearest.kneighbors_graph(mode="distance")
            assert distances.dtype == np.dtype(np.float64)
            rows = np.repeat(np.arange(len(data)), 7)
            values = data.astype(np.float64) if backend == "ball_tree" else data
            left, right = values[rows], values[distances.indices]
            numerator = np.abs(left - right).astype(np.float64)
            denominator = np.abs(left.astype(np.float64)) + np.abs(right.astype(np.float64))
            if metric == "canberra":
                direct = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
                direct = np.add.accumulate(direct, axis=1)[:, -1]
            else:
                direct = np.add.accumulate(numerator, axis=1)[:, -1] / np.add.accumulate(denominator, axis=1)[:, -1]
            if backend == "brute":
                direct = direct.astype(np.float32)
            np.testing.assert_array_equal(distances.data, direct)
            distances.data **= 2
            expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data), matrix("Y", initial),
                metric, 2, 0, jobs,
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=5e-10,
                                       err_msg=f"{shape}, {metric}, {backend}, n_jobs={jobs}")
            model = reference.TSNE(
                method="barnes_hut", metric=metric, n_jobs=jobs,
                init=initial.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method="barnes_hut", metric=metric, max_iter=275,
                perplexity=2, lr=0.125, angle=0, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            checks += 1
    return checks


def barnes_hut_cosine_checks(reference):
    rng = np.random.RandomState(86)
    tiny_rng = np.random.RandomState(186)
    checks = 0
    for dtype in (np.float32, np.float64):
        eps = np.finfo(dtype).eps
        edge = np.zeros((8, 4), dtype=dtype)
        edge[:5, 0] = [1, -4, 9 * eps, 10 * eps, 11 * eps]
        edge[5:7, 1] = [2, -16]
        ordinary = rng.normal(size=(24, 4)).astype(dtype)
        tiny = tiny_rng.normal(size=(24, 4)).astype(dtype)
        tiny[:, 0] = np.linspace(1, 3, len(tiny))
        tiny[0] = [9 * eps, 0, 0, 0]
        for data in (edge, ordinary, tiny, tiny[::-1]):
            has_tiny_row = np.shares_memory(data, tiny)
            initial_rng = tiny_rng if has_tiny_row else rng
            initial = initial_rng.normal(scale=0.1, size=(len(data), 2)).astype(np.float32)
            rate = 0.025 if has_tiny_row else 0.125
            for jobs in (1, 2):
                nearest = reference.NearestNeighbors(
                    n_neighbors=7, metric="cosine", n_jobs=jobs,
                ).fit(data)
                assert nearest._fit_method == "brute"
                distances = nearest.kneighbors_graph(mode="distance")
                assert distances.dtype == np.dtype(dtype)
                if data is edge:
                    assert distances[0, 2] > 0.99
                    assert distances[0, 3] == distances[0, 4] == 0
                    assert distances[0, 7] == 1
                if has_tiny_row:
                    # The tiny row retains its original magnitude after normalization.
                    # Its self-distance is one in the parallel cross-query.
                    row = np.argmin(np.linalg.norm(data, axis=1))
                    candidates = nearest.kneighbors(nearest._fit_X, n_neighbors=8, return_distance=False)[row]
                    retained = distances.getrow(row).indices
                    if jobs == 1:
                        assert row in candidates and candidates[1] in retained
                    else:
                        assert row not in candidates and candidates[0] not in retained
                distances.data **= 2
                expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
                lines = native(
                    "barnes_hut_objective", data.dtype, matrix("X", data),
                    matrix("Y", initial), "cosine", 2, 0, jobs,
                ).splitlines()
                actual = read_barnes_hut_probabilities(lines[1 + initial.size:], len(data))
                np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-5)
                # Keep the fit sensitive to the metric without amplifying BLAS rounding.
                model = reference.TSNE(
                    method="barnes_hut", metric="cosine", n_jobs=jobs,
                    init=initial.copy(), perplexity=2, max_iter=275, early_exaggeration=1,
                    learning_rate=rate, min_grad_norm=0, random_state=0, angle=0,
                )
                coordinates = model.fit_transform(data)
                iteration, kl, rate, features, actual = native_fit(
                    data, initial, method="barnes_hut", metric="cosine", max_iter=275,
                    perplexity=2, lr=rate, angle=0, n_jobs=jobs,
                )
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
                np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
                checks += 1
    return checks


def barnes_hut_nan_euclidean_checks(reference):
    rng = np.random.RandomState(176)
    X = rng.normal(size=(24, 4))
    init_fixture = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    count = 0
    for dtype in (np.float32, np.float64):
        # These two rows have no common features, but both have enough
        # finite distances for the bounded query. The marker rounds in Float32.
        masked = X.astype(dtype)
        masked[0, :2] = masked[1, 2:] = -8.1
        scale = 4096 if dtype == np.float32 else 2**27
        cancellation = np.array(
            [[1, scale, 0], [3, 0, 1], [5, 0, 2], [7, 0, -2], [9, 0, 4], [13, 0, -4]],
            dtype=dtype,
        )
        for data, marker in ((X.astype(dtype), None), (masked, -8.1), (cancellation, 0)):
            init = init_fixture[: len(data)]
            for squared, jobs in product((None, False, True), (1, 2)):
                params = {} if marker is None else {"missing_values": marker}
                if squared is not None:
                    params["squared"] = squared
                flag = "default" if squared is None else ("squared" if squared else "unsquared")
                metric_args = [flag] if marker is None else [flag, marker]
                nearest = reference.NearestNeighbors(
                    n_neighbors=min(len(data) - 1, 7), metric="nan_euclidean",
                    metric_params=params, n_jobs=jobs,
                ).fit(data)
                assert nearest._fit_method == "brute"
                distances = nearest.kneighbors_graph(mode="distance")
                assert distances.dtype == np.dtype(dtype)
                if data is masked:
                    assert 1 not in distances[0].indices and 0 not in distances[1].indices
                if data is cancellation:
                    assert distances[0, 1] == (9 if squared else 3)
                    assert distances[0, 1] != distances[1, 0]
                distances.data **= 2
                expected = reference._joint_probabilities_nn(distances, 2, 0).toarray()
                lines = native(
                    "barnes_hut_objective", data.dtype, matrix("X", data),
                    matrix("Y", init), "nan_euclidean", 2, 0, jobs, *metric_args,
                ).splitlines()
                actual = read_barnes_hut_probabilities(lines[1 + init.size:], len(data))
                np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-5)
                model = reference.TSNE(
                    method="barnes_hut", metric="nan_euclidean", metric_params=params,
                    n_jobs=jobs, init=init.copy(), perplexity=2, max_iter=275,
                    early_exaggeration=1, learning_rate=0.5, min_grad_norm=0,
                    random_state=0, angle=0,
                )
                coordinates = model.fit_transform(data)
                iteration, kl, rate, features, actual = native_fit(
                    data, init, method="barnes_hut", metric="nan_euclidean", max_iter=275,
                    perplexity=2, lr=0.5, angle=0, n_jobs=jobs,
                    squared=squared, missing_values=marker,
                )
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
                np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
                count += 1
    return count


def fit_checks(reference):
    rng = np.random.RandomState(3)
    X = rng.standard_normal((16, 5))
    cases = (
        (X, rng.normal(scale=0.01, size=(16, 2)), {}),
        (X.astype(np.float32), rng.normal(scale=0.01, size=(16, 3)).astype(np.float32), dict(components=3)),
        (pairwise_distances(X), rng.normal(scale=0.01, size=(16, 1)), dict(components=1, metric="precomputed")),
        (X, np.zeros((16, 2)), dict(lr="auto", min_grad=1e-7, exaggeration=12)),
        (X, rng.normal(scale=0.01, size=(16, 2)), dict(max_iter=250)),
        (X, rng.normal(scale=0.01, size=(16, 2)), dict(max_iter=301, patience=-1, min_grad=100)),
    )
    for data, init, overrides in cases:
        settings = dict(components=2, max_iter=300, perplexity=4, exaggeration=1,
                        lr=2, min_grad=0, patience=300, metric="euclidean") | overrides
        fitted = reference.TSNE(
            n_components=settings["components"], method="exact", init=init, random_state=0,
            max_iter=settings["max_iter"], perplexity=settings["perplexity"], metric=settings["metric"],
            early_exaggeration=settings["exaggeration"], learning_rate=settings["lr"],
            min_grad_norm=settings["min_grad"], n_iter_without_progress=settings["patience"],
        )
        wanted = fitted.fit_transform(data.copy())
        iteration, kl, rate, features, got = native_fit(data, init, **settings)
        assert (iteration, rate, features) == (fitted.n_iter_, fitted.learning_rate_, fitted.n_features_in_)
        if init.dtype == np.float32:
            np.testing.assert_allclose(kl, fitted.kl_divergence_, atol=2e-7, rtol=2e-7)
            np.testing.assert_allclose(got, wanted, atol=2e-5, rtol=2e-6)
        else:
            np.testing.assert_allclose(kl, fitted.kl_divergence_, atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(got, wanted, atol=3e-9, rtol=3e-9)
    return len(cases)


def metric_fit_checks(reference, metric, reference_metric, feature_count):
    rng = np.random.RandomState(74)
    X = rng.normal(size=(36, feature_count))
    initial = rng.normal(scale=0.1, size=(len(X), 2))
    count = 0
    for dtype in (np.float32, np.float64):
        for method, angle in (("exact", 0.0), ("barnes_hut", 0.5)):
            data = X.astype(dtype)
            init = initial.astype(np.float32)
            n_jobs = 2 if method == "barnes_hut" and metric == "callable" else None
            model = reference.TSNE(
                method=method, angle=angle, metric=reference_metric, init=init.copy(),
                perplexity=4, max_iter=275, early_exaggeration=1, learning_rate=0.5,
                min_grad_norm=0, random_state=0, n_jobs=n_jobs,
            )
            expected = model.fit_transform(data)
            iteration, kl, rate, features, got = native_fit(
                data, init, method=method, angle=angle, metric=metric, max_iter=275, lr=0.5, n_jobs=n_jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            # Native and sklearn accumulate gradients in different orders.
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=0)
            count += 1
    return count


def matching_fit_checks(reference):
    rng = np.random.RandomState(74)
    X = rng.randint(-2, 3, size=(24, 5))
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        model = reference.TSNE(
            method="exact", metric="matching", init=init.copy(),
            perplexity=4, max_iter=275, early_exaggeration=1, learning_rate=0.5,
            min_grad_norm=0, random_state=0,
        )
        expected = model.fit_transform(data)
        iteration, kl, rate, features, got = native_fit(
            data, init, metric="matching", max_iter=275, lr=0.5,
        )
        assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
        np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
        np.testing.assert_allclose(got, expected, atol=2e-5, rtol=0)
        with np.testing.assert_raises_regex(ValueError, "metric.*NearestNeighbors"):
            model.set_params(method="barnes_hut").fit(data)


def weighted_hamming_checks(reference):
    rng = np.random.RandomState(81)
    X = rng.randint(-2, 3, size=(24, 5))
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        weights = np.array([0, 1, 2, 4, 3], dtype=dtype)
        for metric in ("hamming", "matching"):
            expected_distances = pairwise_distances(data, metric=metric, w=weights)
            values = native("distances", data.dtype, matrix("X", data), metric,
                            matrix("weights", weights[None, :]))
            distances = np.fromstring(values, sep="\n", dtype=np.float32).reshape(len(X), len(X))
            np.testing.assert_array_equal(distances, (expected_distances ** 2).astype(np.float32))
            model = reference.TSNE(
                method="exact", metric=metric, metric_params={"w": weights}, init=init.copy(),
                perplexity=4, max_iter=275, early_exaggeration=1, learning_rate=0.5,
                min_grad_norm=0, random_state=0,
            )
            expected = model.fit_transform(data)
            iteration, kl, rate, features, got = native_fit(
                data, init, metric=metric, feature_weights=weights, max_iter=275, lr=0.5,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=0)


def weighted_distance_checks(reference, metrics):
    rng = np.random.RandomState(68)
    X = rng.normal(size=(24, 5))
    X[:2, 1] = 0
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        weights = np.array([0, 1.25, 2, 0.5, 3], dtype=dtype)
        for metric in metrics:
            expected_distances = pairwise_distances(data, metric=metric, w=weights)
            values = native("distances", data.dtype, matrix("X", data), metric,
                            matrix("weights", weights[None, :]))
            distances = np.fromstring(values, sep="\n", dtype=np.float32).reshape(len(X), len(X))
            np.testing.assert_array_equal(distances, (expected_distances ** 2).astype(np.float32))
            model = reference.TSNE(
                method="exact", metric=metric, metric_params={"w": weights}, init=init.copy(),
                perplexity=4, max_iter=275, early_exaggeration=1, learning_rate=0.5,
                min_grad_norm=0, random_state=0,
            )
            expected = model.fit_transform(data)
            iteration, kl, rate, features, got = native_fit(
                data, init, metric=metric, feature_weights=weights, max_iter=275, lr=0.5,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=0)
            if metric == "sqeuclidean":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    weighted = model.set_params(method="barnes_hut").fit_transform(data)
                assert any("metric_kwargs" in str(w.message) and "ignored" in str(w.message) for w in caught)
                unweighted = model.set_params(metric_params=None).fit_transform(data)
                np.testing.assert_array_equal(weighted, unweighted)
            else:
                with np.testing.assert_raises_regex(TypeError, "unexpected keyword argument 'w'"):
                    model.set_params(method="barnes_hut").fit(data)


def unweighted_correlation_checks(reference):
    rng = np.random.RandomState(432)
    X = rng.normal(size=(24, 5)) + np.arange(24)[:, None] * 1024
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        for jobs in (1, 2):
            expected = reference.pairwise_distances(data, metric="correlation", n_jobs=jobs) ** 2
            # SciPy's parallel cdist may leave tiny self-distances. The
            # perplexity search skips the diagonal.
            np.fill_diagonal(expected, 0)
            values = native("parallel_distances", data.dtype, matrix("X", data), "correlation", jobs)
            squared = np.fromstring(values, sep="\n", dtype=np.float32).reshape(expected.shape)
            np.testing.assert_array_equal(squared, expected.astype(np.float32))
            for method in ("exact", "barnes_hut"):
                model = reference.TSNE(
                    method=method, metric="correlation", init=init.copy(), perplexity=4,
                    max_iter=275, early_exaggeration=1, learning_rate=0.5, min_grad_norm=0,
                    random_state=0, angle=0, n_jobs=jobs,
                )
                expected_embedding = model.fit_transform(data)
                iteration, kl, rate, features, got = native_fit(
                    data, init, metric="correlation", method=method, max_iter=275,
                    lr=0.5, angle=0, n_jobs=jobs,
                )
                assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
                np.testing.assert_allclose(got, expected_embedding, atol=2e-5, rtol=0)

        constant = np.arange(30, dtype=dtype).reshape(6, 5)
        constant[0] = 1.7
        expected = reference.pairwise_distances(constant, metric="correlation")
        assert np.isnan(expected[0, 1:]).all()
        for method in ("exact", "barnes_hut"):
            model = reference.TSNE(
                method=method, metric="correlation", init="random", random_state=7,
                perplexity=2, max_iter=250,
            )
            with np.testing.assert_raises(ValueError if method == "exact" else AssertionError):
                model.fit(constant)
            with np.testing.assert_raises(subprocess.CalledProcessError) as failure:
                native_fit(constant, "random", metric="correlation", method=method,
                           max_iter=250, perplexity=2, seed=7)
            assert "nonconstant rows" in failure.exception.output


def weighted_correlation_checks(reference, centered=None):
    rng = np.random.RandomState(64)
    X = rng.normal(size=(36, 5))
    initial = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    for dtype in (np.float32, np.float64):
        data = X.astype(dtype)
        weights = np.array([0, 1.25, 2, 0.5, 3], dtype=dtype)
        metric_params = {"w": weights}
        mode = []
        if centered is not None:
            metric_params["centered"] = centered
            mode.append("centered" if centered else "uncentered")
        expected_distances = reference.pairwise_distances(data, metric="correlation", **metric_params)
        values = native("distances", data.dtype, matrix("X", data), "correlation",
                        matrix("weights", weights[None, :]), *mode)
        squared = np.fromstring(values, sep="\n", dtype=np.float32).reshape(len(X), len(X))
        np.testing.assert_array_equal(squared, (expected_distances ** 2).astype(np.float32))
        for method in ("exact", "barnes_hut"):
            model = reference.TSNE(
                method=method, metric="correlation", metric_params=metric_params,
                init=initial.copy(), perplexity=4, max_iter=275, early_exaggeration=1,
                learning_rate=0.5, min_grad_norm=0, random_state=0,
            )
            expected = model.fit_transform(data)
            iteration, kl, rate, features, got = native_fit(
                data, initial, metric="correlation", feature_weights=weights, method=method,
                max_iter=275, lr=0.5, centered=centered,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(got, expected, atol=2e-5, rtol=0)


def weighted_boolean_checks(reference):
    metrics = ("jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule")
    rng = np.random.RandomState(99)
    # More than 15 features selects sklearn's SciPy brute-force fallback.
    # Signed, nonbinary values check the boolean conversion in both methods.
    X = rng.randint(-1, 2, size=(36, 23)) * rng.uniform(1, 4, size=(36, 23))
    weights = rng.uniform(0.1, 4, size=X.shape[1])
    weights[0] = 0
    init = rng.normal(scale=0.1, size=(len(X), 2)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DataConversionWarning, message="Data was converted to boolean")
        for dtype in (np.float32, np.float64):
            data = X.astype(dtype)
            w = weights.astype(dtype)
            for metric in metrics:
                expected_distances = pairwise_distances(data, metric=metric, w=w)
                values = native("distances", data.dtype, matrix("X", data), metric,
                                matrix("weights", w[None, :]))
                squared = np.fromstring(values, sep="\n", dtype=np.float32).reshape(len(X), len(X))
                np.testing.assert_array_equal(squared, (expected_distances ** 2).astype(np.float32))
                for method in ("exact", "barnes_hut"):
                    model = reference.TSNE(
                        method=method, metric=metric, metric_params={"w": w},
                        init=init.copy(), perplexity=4, max_iter=275, early_exaggeration=1,
                        learning_rate=0.5, min_grad_norm=0, random_state=0, angle=0,
                    )
                    expected = model.fit_transform(data)
                    iteration, kl, rate, features, got = native_fit(
                        data, init, metric=metric, feature_weights=w, method=method,
                        max_iter=275, lr=0.5, angle=0,
                    )
                    assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
                    np.testing.assert_allclose(kl, model.kl_divergence_, atol=1e-6, rtol=0,
                                               err_msg=f"{metric} {method} {dtype}")
                    coordinate_atol = 5e-5 if method == "barnes_hut" and dtype is np.float32 else 2e-5
                    np.testing.assert_allclose(got, expected, atol=coordinate_atol, rtol=0,
                                               err_msg=f"{metric} {method} {dtype}")

                if metric != "yule":
                    with np.testing.assert_raises_regex(TypeError, "unexpected keyword argument 'w'"):
                        model.set_params(metric_params={"w": w[:5]}).fit(data[:, :5])


def initialization_checks(reference):
    rng = np.random.RandomState(1)
    X = rng.standard_normal((25, 4))
    drawn = 0
    seeds = (0, 1, 42, 271, 2**32 - 1)
    for data in (X, X.astype(np.float32)):
        for seed in seeds:
            wanted = 1e-4 * np.random.RandomState(seed).standard_normal((len(data), 3)).astype(np.float32)
            got = native_fit(data, "random", operation="init", seed=seed, components=3)
            np.testing.assert_array_equal(got, wanted)
            drawn += got.size

        for pca_input in (data, np.vstack((data, 2 * data, 3 * data))):
            scores = reference.PCA(n_components=2).fit_transform(pca_input).astype(np.float32)
            expected = scores / np.std(scores[:, 0]) * np.float32(1e-4)
            got = native_fit(pca_input, "pca", operation="init")
            np.testing.assert_allclose(got, expected, atol=3e-10, rtol=3e-6)
            np.testing.assert_allclose(np.std(got[:, 0]), 1e-4, rtol=5e-7)

    # For naturally seeded fits, the exact optimizer can amplify tiny
    # reduction-order differences. Compare neighborhood structure and KL.
    X = rng.normal(scale=0.15, size=(30, 4)) + np.repeat(np.eye(3, 4) * 5, 10, axis=0)
    expected, actual = [], []
    for seed in seeds:
        options = dict(perplexity=5, method="exact", random_state=seed, init="random", max_iter=500)
        model = reference.TSNE(**options)
        y = model.fit_transform(X)
        _, kl, rate, _, z = native_fit(X, "random", max_iter=500, perplexity=5,
                                       exaggeration=12, lr="auto", min_grad=1e-7, seed=seed)
        assert rate == model.learning_rate_ == 50
        expected.append((model.kl_divergence_, reference.trustworthiness(X, y, n_neighbors=5)))
        actual.append((kl, reference.trustworthiness(X, z, n_neighbors=5)))
    expected, actual = np.array(expected), np.array(actual)
    assert np.min(actual[:, 1]) > 0.9, (actual, expected)
    np.testing.assert_allclose(np.mean(actual[:, 0]), np.mean(expected[:, 0]), atol=0.15, rtol=0)
    np.testing.assert_allclose(np.mean(actual[:, 1]), np.mean(expected[:, 1]), atol=0.04, rtol=0)
    return drawn, len(seeds)


def barnes_hut_checks(reference):
    rng = np.random.RandomState(37)
    comparisons = 0
    for dtype in (np.float32, np.float64):
        for components in (1, 2, 3):
            X = rng.normal(size=(41, 5)).astype(dtype)
            Y = rng.normal(size=(len(X), components)).astype(np.float32)
            # Include coincident embedding points in a nondegenerate tree.
            Y[1] = Y[0]
            for metric in ("euclidean", "precomputed"):
                data = pairwise_distances(X) if metric == "precomputed" else X.copy()
                perplexity = 4.0 if metric == "euclidean" else 20.0
                k = min(len(X) - 1, int(3 * perplexity + 1))
                nearest = reference.NearestNeighbors(n_neighbors=k, metric=metric).fit(data)
                distances = nearest.kneighbors_graph(mode="distance")
                distances.data **= 2
                P = reference._joint_probabilities_nn(distances, perplexity, 0)
                dof = max(components - 1, 1)
                native_gradients = []
                for angle in (0.0, 0.5, 0.85):
                    loss, gradient = reference._kl_divergence_bh(
                        Y.ravel(), P, dof, len(X), components, angle=angle,
                    )
                    lines = native("barnes_hut_objective", dtype.__name__, matrix("X", data),
                                   matrix("Y", Y), metric, perplexity, angle).splitlines()
                    got = read_barnes_hut_probabilities(lines[1 + Y.size:], len(X))
                    np.testing.assert_allclose(got, P.toarray(), atol=2e-8, rtol=2e-5)
                    np.testing.assert_allclose(float(lines[0]), loss, atol=4e-6, rtol=2e-6)
                    native_gradient = np.asarray(lines[1:1 + Y.size], dtype=float)
                    np.testing.assert_allclose(native_gradient, gradient, atol=2e-8, rtol=3e-5)
                    native_gradients.append(native_gradient)
                    comparisons += 1
                assert np.max(np.abs(native_gradients[0] - native_gradients[-1])) > 1e-5
    return comparisons


def barnes_hut_precomputed_self_checks(reference):
    pinned_neighbors = imported(
        "sklearn.neighbors._moxie_tsne_neighbors_base", source("sklearn/neighbors/_base.py"),
    ).KNeighborsMixin
    rng = np.random.RandomState(54)
    n = 20
    # Use distinct distances within each row to isolate self removal from tie ordering.
    distances = np.stack([rng.permutation(n) + 1 for _ in range(n)]).astype(np.float64)
    distances[0, 0] = n + 1
    distances[1, 1] = 1.5
    first_neighbor = np.argmin(distances[0])
    assert np.argmin(distances[1]) != 1
    initial = rng.normal(scale=0.1, size=(n, 2)).astype(np.float32)
    comparisons = 0
    with patch.multiple(
        reference.NearestNeighbors, kneighbors=pinned_neighbors.kneighbors,
        kneighbors_graph=pinned_neighbors.kneighbors_graph,
        _kneighbors_reduce_func=pinned_neighbors._kneighbors_reduce_func,
    ):
        for dtype, jobs, perplexity in product((np.float32, np.float64), (1, 2), (2, 8)):
            data = distances.astype(dtype) / dtype(n)
            k = min(n - 1, 3 * perplexity + 1)
            nearest = reference.NearestNeighbors(
                n_neighbors=k, metric="precomputed", n_jobs=jobs,
            ).fit(data)
            graph = nearest.kneighbors_graph(mode="distance")
            assert graph[0, first_neighbor] == (0 if k < n - 1 else data[0, first_neighbor])
            assert graph[1, 1] == 0 and graph[1, np.argmin(data[1])] > 0
            graph.data **= 2
            expected = reference._joint_probabilities_nn(graph, perplexity, 0).toarray()
            lines = native(
                "barnes_hut_objective", data.dtype, matrix("X", data),
                matrix("Y", initial), "precomputed", perplexity, 0, jobs,
            ).splitlines()
            actual = read_barnes_hut_probabilities(lines[1 + initial.size:], n)
            np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-5)
            model = reference.TSNE(
                method="barnes_hut", metric="precomputed", n_jobs=jobs,
                init=initial.copy(), perplexity=perplexity, max_iter=275, early_exaggeration=1,
                learning_rate=0.125, min_grad_norm=0, random_state=0, angle=0,
            )
            coordinates = model.fit_transform(data)
            iteration, kl, rate, features, actual = native_fit(
                data, initial, method="barnes_hut", metric="precomputed", max_iter=275,
                perplexity=perplexity, lr=0.125, angle=0, n_jobs=jobs,
            )
            assert (iteration, rate, features) == (model.n_iter_, model.learning_rate_, model.n_features_in_)
            np.testing.assert_allclose(kl, model.kl_divergence_, atol=5e-6, rtol=0)
            np.testing.assert_allclose(actual, coordinates, atol=5e-5, rtol=0)
            comparisons += 1
    return comparisons


def read_barnes_hut_probabilities(lines, n_samples):
    probabilities = np.zeros((n_samples, n_samples))
    for line in lines:
        left, right, value = line.split()
        probabilities[int(left), int(right)] = probabilities[int(right), int(left)] = float(value)
    return probabilities


def barnes_hut_fit_checks(reference):
    rng = np.random.RandomState(93)
    comparisons = 0
    for components in (1, 2, 3):
        X = rng.normal(size=(30, 5))
        metric = "precomputed" if components == 3 else "euclidean"
        if metric == "precomputed":
            X = pairwise_distances(X)
        if components == 2:
            X = X.astype(np.float32)
        init = rng.normal(scale=0.1, size=(len(X), components)).astype(np.float32)
        for angle in (0.0, 0.5):
            options = dict(n_components=components, method="barnes_hut", init=init.copy(),
                           random_state=0, max_iter=275, perplexity=5, metric=metric, angle=angle,
                           early_exaggeration=1.0, learning_rate=0.5, min_grad_norm=0,
                           n_jobs=2)
            fitted = reference.TSNE(**options)
            expected = fitted.fit_transform(X.copy())
            iteration, kl, rate, features, got = native_fit(
                X, init, method="barnes_hut", components=components, angle=angle,
                metric=metric, max_iter=275, perplexity=5, lr=0.5, n_jobs=2,
            )
            assert (iteration, rate, features) == (fitted.n_iter_, fitted.learning_rate_, fitted.n_features_in_)
            np.testing.assert_allclose(kl, fitted.kl_divergence_, atol=5e-6, rtol=0)
            # In the octree fixture, rounding can switch the opening decision
            # mid-fit. The zero-angle run also bounds drift without summaries.
            coordinate_atol = 2e-3 if components == 3 and angle > 0 else 5e-6
            np.testing.assert_allclose(got, expected, atol=coordinate_atol, rtol=0)
            comparisons += 1
    return comparisons


def main():
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ.get(variable) == "1", f"set {variable}=1 for reproducible reductions"
    assemble(ROOT)
    FOLDER.mkdir(exist_ok=True)
    compile_file(ROOT / "tests/tsne_driver.mojo", BINARY)
    reference = reference_module()
    print(f"PASS: {objective_checks(reference)} exact P, KL and gradient comparisons")
    print(f"PASS: {distance_checks()} dense distance comparisons")
    pinned_pairwise = imported("sklearn.metrics._moxie_tsne_pairwise", source("sklearn/metrics/pairwise.py"))
    with patch.object(reference, "pairwise_distances", pinned_pairwise.pairwise_distances):
        pairwise_worker_checks(reference)
        ordered_callable_checks(reference)
        exact_cosine_checks(reference)
        euclidean_checks = exact_euclidean_checks(reference)
        squared_l2_checks(reference)
        norm_checks = l2_norm_cache_checks(reference)
        standardized_checks = exact_standardized_euclidean_checks(reference)
        nan_euclidean_checks = nan_euclidean_option_checks(reference)
    print("PASS: 10 exact n_jobs distance comparisons and 10 fits")
    print("PASS: 4 exact ordered callable distance matrices and 4 fits")
    print("PASS: 4 exact cosine distance matrices and 4 fits with tiny and zero rows")
    print(f"PASS: {euclidean_checks} exact Euclidean and l2 distance matrices and fits with large shared coordinates")
    print("PASS: 8 exact l2 squared-option distance matrices and 8 fits")
    print(f"PASS: {norm_checks} exact l2 cached-norm distance matrices and {norm_checks} fits")
    print(f"PASS: {standardized_checks} exact standardized Euclidean distance matrices and fits with large feature offsets")
    print(f"PASS: {nan_euclidean_checks} exact nan_euclidean distance matrices and fits, including masked cancellation")
    with pinned_neighbor_queries(reference, pinned_pairwise), patch.object(
        reference, "pairwise_distances", pinned_pairwise.pairwise_distances,
    ):
        infinite_minkowski = infinite_minkowski_checks(reference)
    print(f"PASS: {infinite_minkowski} infinite Minkowski cases per method and weighted Barnes–Hut rejection")
    with pinned_neighbor_queries(reference, pinned_pairwise):
        euclidean_precision_checks = barnes_hut_euclidean_precision_checks(reference)
        brute_euclidean_checks = barnes_hut_brute_euclidean_checks(reference)
        manhattan_checks = barnes_hut_manhattan_checks(reference)
        chebyshev_checks = barnes_hut_chebyshev_checks(reference)
        minkowski_checks = barnes_hut_finite_minkowski_checks(reference)
        sqeuclidean_weights_checks = barnes_hut_sqeuclidean_weights_checks(reference)
        standardized_neighbor_checks = barnes_hut_standardized_euclidean_checks(reference)
        missing_covariance, inferred_covariance = barnes_hut_required_covariance_checks(reference)
        mahalanobis_checks = barnes_hut_mahalanobis_checks(reference)
        haversine_checks = barnes_hut_haversine_checks(reference)
        correlation_checks = barnes_hut_correlation_checks(reference)
        discrete_checks = barnes_hut_discrete_metric_checks(reference)
        callable_checks = barnes_hut_callable_checks(reference)
        ratio_checks = barnes_hut_ratio_checks(reference)
        cosine_checks = barnes_hut_cosine_checks(reference)
        masked_barnes_hut_checks = barnes_hut_nan_euclidean_checks(reference)
    print(f"PASS: {euclidean_precision_checks} Barnes–Hut Euclidean-family probability matrices and fits")
    print(f"PASS: {brute_euclidean_checks} Barnes–Hut brute Euclidean probability matrices and fits with large offsets")
    print(f"PASS: {manhattan_checks} Barnes–Hut Manhattan probability matrices and fits")
    print(f"PASS: {chebyshev_checks} Barnes–Hut Chebyshev probability matrices and fits")
    print(f"PASS: {minkowski_checks} Barnes–Hut finite Minkowski probability matrices, fits and warning records")
    print(f"PASS: {sqeuclidean_weights_checks} Barnes–Hut squared Euclidean probability matrices and fits with ignored weights")
    print(f"PASS: {standardized_neighbor_checks} Barnes–Hut standardized Euclidean probability matrices and fits")
    print(f"PASS: {missing_covariance} Barnes–Hut missing covariance argument rejections and "
          f"{inferred_covariance} brute Mahalanobis fits with inferred covariance")
    print(f"PASS: {mahalanobis_checks} Barnes–Hut Mahalanobis probability matrices and fits")
    print(f"PASS: {haversine_checks} Barnes–Hut Haversine probability matrices and fits")
    print(f"PASS: {correlation_checks} Barnes–Hut correlation probability matrices and fits")
    print(f"PASS: {discrete_checks} Barnes–Hut Hamming and boolean probability matrices and fits")
    print(f"PASS: {callable_checks} Barnes–Hut callable probability matrices and fits")
    print(f"PASS: {ratio_checks} Barnes–Hut Canberra/Bray–Curtis probability matrices and fits")
    print(f"PASS: {cosine_checks} Barnes–Hut cosine probability matrices and fits")
    print(f"PASS: {masked_barnes_hut_checks} Barnes–Hut nan_euclidean probability matrices and fits")
    print(f"PASS: {fit_checks(reference)} explicit-initialization fits, including stopping edges")
    callable_count = metric_fit_checks(reference, "callable", weighted_distance, 5)
    print(f"PASS: {callable_count} exact and Barnes–Hut callable metric fits")
    # For 36 samples at perplexity 4, sklearn chooses BallTree at width 5
    # and the brute-force reduction backend at width 16.
    bray_curtis_count = sum(
        metric_fit_checks(reference, "braycurtis", "braycurtis", width)
        for width in (5, 16)
    )
    print(f"PASS: {bray_curtis_count} exact and Barnes–Hut Bray–Curtis fits on signed inputs")
    matching_fit_checks(reference)
    print("PASS: 2 exact matching fits and 2 Barnes–Hut matching rejections")
    weighted_hamming_checks(reference)
    print("PASS: 4 weighted Hamming/matching distance matrices and 4 exact fits")
    weighted_distance_checks(reference, ("canberra", "braycurtis"))
    print("PASS: 4 weighted Canberra/Bray–Curtis distance matrices, 4 exact fits and 4 Barnes–Hut rejections")
    weighted_distance_checks(reference, ("chebyshev", "sqeuclidean"))
    print("PASS: 4 weighted Chebyshev/squared Euclidean distance matrices and 4 exact fits")
    print("PASS: sklearn Barnes–Hut rejects Chebyshev weights and warns before ignoring squared Euclidean weights")
    with patch.object(reference, "pairwise_distances", pinned_pairwise.pairwise_distances):
        unweighted_correlation_checks(reference)
        for centered in (None, True, False):
            weighted_correlation_checks(reference, centered)
    print("PASS: 4 unweighted correlation distance matrices, 8 fits and 4 constant-row rejections")
    print("PASS: 6 weighted correlation distance matrices and 12 exact/Barnes–Hut fits for default, centered and uncentered options")
    weighted_boolean_checks(reference)
    print("PASS: 12 weighted boolean distance matrices, "
          "24 fits and 10 sklearn BallTree rejections")
    patience_check(reference)
    print("PASS: no-progress stopping against pinned sklearn gradient descent")
    draws, seeds = initialization_checks(reference)
    print(f"PASS: {draws} identical Float32 RNG initialization draws, 4 PCA initializations and {seeds} seeded distribution comparisons")
    print(f"PASS: {barnes_hut_checks(reference)} Barnes–Hut P, KL and gradient comparisons")
    print(f"PASS: {barnes_hut_precomputed_self_checks(reference)} Barnes–Hut precomputed self-selection comparisons and fits")
    print(f"PASS: {barnes_hut_fit_checks(reference)} Barnes–Hut explicit-initialization fits with n_jobs=2")
    print(f"sklearn oracle revision {REVISION}")


if __name__ == "__main__":
    main()
