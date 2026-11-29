"""Compare dense native label assignment and learned affinity with pinned sklearn."""

from contextlib import redirect_stdout
import hashlib
import importlib.util
from io import StringIO
import itertools
import json
from pathlib import Path
import subprocess
import warnings
from unittest.mock import patch

import numpy as np
import scipy
import sklearn
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from sklearn.datasets import make_moons

FAMILY = Path(__file__).resolve().parents[3]
SOURCE = FAMILY.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
DRIVER = FAMILY / "builds/spectral_driver"
ASSIGNMENTS = ("kmeans", "discretize", "cluster_qr")


def pinned(relative, name, hashes):
    path = SOURCE / relative
    source = subprocess.check_output(["git", "-C", SOURCE, "show", f"{REVISION}:{relative}"])
    assert path.read_bytes() == source, f"{relative} differs from {REVISION}"
    hashes[relative] = hashlib.sha256(source).hexdigest()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def oracle():
    hashes = {}
    cluster = pinned("sklearn/cluster/_spectral.py", "sklearn.cluster._pinned_spectral", hashes)
    embedding = pinned(
        "sklearn/manifold/_spectral_embedding.py", "sklearn.manifold._pinned_spectral", hashes,
    )
    kmeans = pinned("sklearn/cluster/_kmeans.py", "sklearn.cluster._pinned_kmeans", hashes)
    cluster._spectral_embedding = embedding._spectral_embedding
    cluster.k_means = kmeans.k_means
    pairwise = pinned("sklearn/metrics/pairwise.py", "sklearn.metrics._pinned_pairwise", hashes)
    cluster.pairwise_kernels = pairwise.pairwise_kernels
    return cluster, hashes


def dense_lapack(adjacency, *, n_components, drop_first, **_):
    """Reference the deterministic eigensolver with an independent dense factorization."""
    operator, scales = laplacian(adjacency, normed=True, return_diag=True)
    _, vectors = eigh(operator)
    start = int(drop_first)
    coordinates = vectors[:, start:start + n_components] / scales[:, None]
    pivots = np.argmax(abs(coordinates), axis=0)
    signs = np.sign(coordinates[pivots, np.arange(coordinates.shape[1])])
    return coordinates * signs


def native(x, *, affinity="precomputed", assign_labels="kmeans", n_clusters=2,
           n_components=None, random_state=0, gamma=1, n_init=10, layout="dense",
           operation="estimator", eigen_solver="dense", degree=3, coef0=1):
    args = [
        DRIVER, x.dtype.itemsize * 8, *x.shape, affinity, assign_labels, n_clusters,
        "-" if n_components is None else n_components, random_state, gamma, n_init,
        layout, operation, "-" if eigen_solver is None else eigen_solver, degree, coef0, *x.ravel(),
    ]
    return subprocess.run(list(map(str, args)), capture_output=True, text=True)


def assert_partition(actual, expected):
    assert actual.shape == expected.shape
    assert int(actual.min()) >= 0
    actual_pairs = actual[:, None] == actual
    expected_pairs = expected[:, None] == expected
    np.testing.assert_array_equal(actual_pairs, expected_pairs)


def scaled_affinity(a, b, *, scale):
    return np.exp(-scale * np.abs(a - b).sum())


def row_affinity(a, b, *, scale):
    return 1 / (1 + scale * np.abs(a - b).sum()) + 0.01 * (a[0] - b[0])


def compare(case, x, oracle, *, layout="dense", compare_function=False, eigen_solver="dense",
            **params):
    reference_params = {**params, "kernel_params": {"scale": params["gamma"]}}
    if params["affinity"] == "callable":
        reference_params["affinity"] = scaled_affinity
    elif params["affinity"] == "row_callable":
        reference_params["affinity"] = row_affinity
    reference_solver = "lobpcg" if eigen_solver == "dense" else eigen_solver
    reference = oracle.SpectralClustering(eigen_solver=reference_solver, **reference_params)
    # Iterative LOBPCG consumes the RNG stream before assignment on larger graphs.
    embedding = (
        dense_lapack if eigen_solver == "dense" and case in {"moons", "named-and-callable-kernels"}
        else oracle._spectral_embedding
    )
    with patch.object(oracle, "_spectral_embedding", embedding), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        expected = reference.fit_predict(x)
    result = native(x, layout=layout, eigen_solver=eigen_solver, **params)
    assert result.returncode == 0 and not result.stderr, result
    lines = iter(result.stdout.splitlines())
    n_features, n_warnings = map(int, next(lines).split())
    assert n_features == reference.n_features_in_
    assert [(next(lines), next(lines)) for _ in range(n_warnings)] == [
        (warning.category.__name__, str(warning.message)) for warning in seen
    ], case
    rows, cols, dtype = next(lines).split()
    shape = int(rows), int(cols)
    assert shape == reference.affinity_matrix_.shape
    assert dtype == "float64" and reference.affinity_matrix_.dtype == np.float64
    matrix = np.array([next(lines) for _ in range(shape[0] * shape[1])], dtype=float).reshape(shape)
    if params["affinity"] == "precomputed":
        np.testing.assert_array_equal(matrix, reference.affinity_matrix_)
    else:
        np.testing.assert_allclose(matrix, reference.affinity_matrix_, rtol=2e-13, atol=2e-15)
    labels = np.array(list(lines), dtype=np.int64)
    try:
        assert_partition(labels, expected)
    except AssertionError as error:
        raise AssertionError(f"{case}/{x.dtype}/{params}: {labels=} {expected=}") from error

    if compare_function:
        kwargs = {name: value for name, value in params.items() if name not in ("affinity", "gamma")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            expected_function = oracle.spectral_clustering(x, eigen_solver=reference_solver, **kwargs)
        fn = native(x, layout=layout, operation="function", eigen_solver=eigen_solver, **kwargs)
        assert fn.returncode == 0 and not fn.stderr, fn
        fn_labels = np.fromstring(fn.stdout, sep=" ", dtype=np.int64)
        np.testing.assert_array_equal(fn_labels, labels)
        assert_partition(fn_labels, expected_function)
    return case, str(x.dtype), layout, {"eigen_solver": eigen_solver, **params}


def cases():
    rng = np.random.RandomState(17)
    blobs = np.concatenate([
        rng.normal(center, 0.10, (8, 2)) for center in ([0, 0], [0, 4], [4, 4])
    ])
    moons, _ = make_moons(n_samples=30, noise=0.035, random_state=23)
    block = np.repeat([0, 1], [3, 4])
    toy = np.where(block[:, None] == block, 1.0, 0.0)
    toy[3, :3] = toy[:3, 3] = 0.2
    asymmetric = toy.copy()
    asymmetric[3, 1] += 0.07
    signed = np.array([
        [-4, 1, -1, 0],
        [1, -1, 0, 2],
        [-1, 0, -3, 3],
        [0, 2, 3, -2],
    ])
    disconnected = np.kron(np.eye(2), np.ones((4, 4)))
    # Force sklearn's warning about square feature arrays.
    square_features = np.array([[0, 0, 0], [0.2, 0.2, 0], [3, 2, 1]])
    return [
        ("blobs", blobs, "rbf", 3, None, 0.5),
        ("moons", moons, "rbf", 2, None, 12),
        ("square-features", square_features, "rbf", 2, None, 0.5),
        ("toy-graph", toy, "precomputed", 2, None, 1),
        ("asymmetric-graph", asymmetric, "precomputed", 2, None, 1),
        ("signed-zero-degree-graph", signed, "precomputed", 2, None, 1),
        ("disconnected-graph", disconnected, "precomputed", 2, None, 1),
        ("extra-mode", np.array([
            [1.0, 0.9, 0.1, 0.1, 0.08, 0.1],
            [0.9, 1.0, 0.2, 0.1, 0.10, 0.1],
            [0.1, 0.2, 1.0, 0.8, 0.10, 0.1],
            [0.1, 0.1, 0.8, 1.0, 0.10, 0.05],
            [0.08, 0.1, 0.1, 0.1, 1.0, 0.95],
            [0.1, 0.1, 0.1, 0.05, 0.95, 1.0],
        ]), "precomputed", 2, 3, 1),
        ("constant-rbf", square_features, "rbf", 1, 1, 0),
    ]


def compare_kernels(reference):
    rng = np.random.RandomState(32)
    features = np.concatenate([
        rng.uniform(0.05, 0.12, (6, 3)) + center
        for center in ([1, 0, 0], [0, 1, 0], [0, 0, 1])
    ])
    # Include shared zero entries to exercise the 0/0 chi2 term.
    features[:, 2] = np.where(features[:, 2] < 1, 0, features[:, 2])
    records = []
    for dtype, affinity, assignment, layout in itertools.product(
        (np.float32, np.float64),
        ("linear", "poly", "polynomial", "sigmoid", "cosine", "laplacian", "chi2", "callable",
         "row_callable"),
        ASSIGNMENTS, ("dense", "strided"),
    ):
        records.append(compare(
            "named-and-callable-kernels", features.astype(dtype), reference,
            affinity=affinity, n_clusters=3, gamma=0.7, degree=2.0, coef0=0.2,
            assign_labels=assignment, random_state=29, n_init=10, layout=layout,
            eigen_solver=None if affinity == "row_callable" else "dense",
        ))
    # Identical nonnegative rows yield valid zero additive chi2 graph weights.
    for dtype in (np.float32, np.float64):
        records.append(compare(
            "zero-additive-chi2", np.ones((4, 2), dtype=dtype), reference,
            affinity="additive_chi2", n_clusters=1, gamma=1, random_state=0,
        ))
    signed_features = np.array([[1, 1], [1, -2], [1, 1.2], [1, -0.2], [1, 0.3], [1, -0.4]])
    for dtype, affinity, assignment in itertools.product(
        (np.float32, np.float64), ("linear", "cosine"), ASSIGNMENTS,
    ):
        records.append(compare(
            "signed-feature-kernels", signed_features.astype(dtype), reference,
            affinity=affinity, n_clusters=2, gamma=1, random_state=29,
            assign_labels=assignment, layout="strided",
        ))
    return records


def rejections(reference):
    x = np.eye(3)
    for values, options in [
        (x, {"n_clusters": 0}),
        (x, {"n_components": 0}),
        (x, {"n_init": 0}),
        (x, {"gamma": -1}),
        (x, {"random_state": -1}),
        (x, {"assign_labels": "invalid"}),
        (x[:, :2], {}),
        (x[:1, :1], {}),
        (np.empty((0, 0)), {}),
        (np.where(x == 0, np.nan, x), {}),
        (np.where(x == 0, np.inf, x), {}),
        (x, {"n_clusters": 4}),
        (np.array([[1.0], [-1.0]]), {"affinity": "linear"}),
    ]:
        options = {"affinity": "precomputed", "n_clusters": 2, **options}
        result = native(values, **options)
        assert result.returncode and "ValueError:" in result.stdout + result.stderr, (values, options, result)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                reference.SpectralClustering(eigen_solver="lobpcg", **options).fit(values)
            except ValueError:
                continue
        raise AssertionError(f"reference accepted invalid config {options}")
    for options in [
        {"eigen_solver": "lobpcg"},
        {"eigen_solver": "amg"},
        {"affinity": "nearest_neighbors"},
        {"affinity": "precomputed_nearest_neighbors"},
    ]:
        result = native(x, **options)
        assert result.returncode and "NotImplementedError:" in result.stdout + result.stderr, result
    # A zero embedding row cannot be projected onto the unit sphere.
    for dtype in (np.float32, np.float64):
        isolated = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=dtype)
        options = {"affinity": "precomputed", "n_clusters": 1, "assign_labels": "discretize",
                   "random_state": 0}
        result = native(isolated, **options)
        assert result.returncode and "LinAlgError:" in result.stdout + result.stderr, result
        with warnings.catch_warnings(), redirect_stdout(StringIO()):
            warnings.simplefilter("ignore")
            try:
                reference.SpectralClustering(eigen_solver="lobpcg", **options).fit(isolated)
            except np.linalg.LinAlgError:
                continue
        raise AssertionError(f"reference unexpectedly discretized an all-zero embedding row ({dtype})")
    invalid_chi2 = native(np.array([[1.0], [-1.0]]), affinity="chi2")
    assert invalid_chi2.returncode and "chi-squared" in invalid_chi2.stdout + invalid_chi2.stderr
    return 20


def compare_borrowed_streams(reference):
    graph = next(raw for case, raw, *_ in cases() if case == "toy-graph")
    records = []
    for dtype, assignment, solver, operation in itertools.product(
        (np.float32, np.float64), ASSIGNMENTS, ("dense", None),
        ("estimator_stream", "function_stream"),
    ):
        x = graph.astype(dtype)
        seed = 29
        options = {"assign_labels": assignment, "n_clusters": 2, "n_init": 2}
        result = native(
            x, eigen_solver=solver, random_state=seed, operation=operation,
            layout="strided", **options,
        )
        assert result.returncode == 0 and not result.stderr, result
        lines = iter(result.stdout.splitlines())
        rng = np.random.RandomState(seed)
        rng.random_sample(3)
        kwargs = {**options, "random_state": rng,
                  "eigen_solver": "lobpcg" if solver == "dense" else solver}
        model = reference.SpectralClustering(affinity="precomputed", **kwargs)
        for _ in range(2):
            if operation == "estimator_stream":
                expected = model.fit_predict(x)
            else:
                expected = reference.spectral_clustering(x, **kwargs)
            actual_word = int(next(lines))
            assert actual_word == rng.randint(2**32, dtype=np.uint32), (
                dtype, assignment, solver, operation, actual_word,
            )
            labels = np.array([int(next(lines)) for _ in range(len(x))])
            assert_partition(labels, expected)
        assert next(lines, None) is None
        records.append((str(x.dtype), assignment, solver, operation))
    return records


def compare_callback_streams(reference):
    records = []
    for dtype, assignment, solver in itertools.product(
        (np.float32, np.float64), ASSIGNMENTS, ("dense", None),
    ):
        x = np.array([[0], [0.125], [0.25], [3], [3.25], [3.5]], dtype=dtype)
        seed = 29
        rng = np.random.RandomState(seed)

        def random_affinity(a, b):
            return (1 + 0.01 * rng.random_sample()) / (1 + abs(a[0] - b[0]))

        options = {"assign_labels": assignment, "n_clusters": 2, "n_init": 2}
        model = reference.SpectralClustering(
            affinity=random_affinity, random_state=rng,
            eigen_solver="lobpcg" if solver == "dense" else solver, **options,
        )
        result = native(
            x, eigen_solver=solver, random_state=seed, operation="callback_stream",
            layout="strided", **options,
        )
        assert result.returncode == 0 and not result.stderr, result
        lines = iter(result.stdout.splitlines())
        for _ in range(2):
            expected = model.fit_predict(x)
            assert int(next(lines)) == rng.randint(2**32, dtype=np.uint32)
            affinity = np.array([float(next(lines)) for _ in range(len(x) ** 2)])
            np.testing.assert_allclose(
                affinity.reshape(len(x), len(x)), model.affinity_matrix_, rtol=2e-15, atol=0,
            )
            assert_partition(np.array([int(next(lines)) for _ in x]), expected)
        assert next(lines, None) is None
        records.append((str(x.dtype), assignment, solver))
    return records


def main():
    reference, hashes = oracle()
    records = []
    functions = 0
    for case, raw, affinity, clusters, components, gamma in cases():
        for dtype, assignment, seed, layout in itertools.product(
            (np.float32, np.float64), ASSIGNMENTS, (0, 29), ("dense", "strided"),
        ):
            compare_function = affinity == "precomputed"
            records.append(compare(
                case, raw.astype(dtype), reference, affinity=affinity, n_clusters=clusters,
                n_components=components, gamma=gamma, assign_labels=assignment, random_state=seed,
                n_init=1 if seed == 0 else 10, layout=layout, compare_function=compare_function,
            ))
            functions += compare_function
    records.extend(compare_kernels(reference))
    for case, raw, affinity, clusters, components, gamma in cases():
        if case not in {"blobs", "moons", "asymmetric-graph", "signed-zero-degree-graph"}:
            continue
        for dtype, assignment, solver in itertools.product(
            (np.float32, np.float64), ASSIGNMENTS, (None, "arpack"),
        ):
            compare_function = affinity == "precomputed"
            records.append(compare(
                case, raw.astype(dtype), reference, affinity=affinity, n_clusters=clusters,
                n_components=components, gamma=gamma, assign_labels=assignment, random_state=29,
                eigen_solver=solver, compare_function=compare_function,
            ))
            functions += compare_function
    borrowed_streams = compare_borrowed_streams(reference)
    callback_streams = compare_callback_streams(reference)
    rejected = rejections(reference)
    (FAMILY / "builds/spectral-parity.json").write_text(json.dumps({
        "revision": REVISION, "sources": hashes, "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn_support": sklearn.__version__,
        "estimator_cases": records, "function_cases": functions, "rejections": rejected,
        "borrowed_stream_cases": borrowed_streams,
        "callback_stream_cases": callback_streams,
        "embedding_oracle": "Pinned sklearn ARPACK and dense LAPACK, independent SciPy LAPACK on native dense moons and kernel fixtures",
        "threads": 1, "flags": ["-O3", "--fp-mode=contract=off"],
    }, indent=2) + "\n")
    print(f"PASS: {len(records)} estimator fits, {functions} function comparisons and {rejected} rejections")
    print(f"PASS: {2 * len(borrowed_streams)} borrowed-stream fits and next-word comparisons")
    print(f"PASS: {2 * len(callback_streams)} callback-stream fits, affinities and next-word comparisons")


if __name__ == "__main__":
    main()
