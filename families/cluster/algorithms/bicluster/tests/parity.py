"""Differential checks for the public estimators against compiled, pinned sklearn."""

from collections import defaultdict
from inspect import getfile, unwrap
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.base import BiclusterMixin
from sklearn.cluster import SpectralBiclustering, SpectralCoclustering
from sklearn.cluster._bicluster import _scale_normalize
from sklearn.datasets import make_biclusters, make_checkerboard
from sklearn.metrics import consensus_score

REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
CLUSTER = Path(__file__).resolve().parents[3]
REFERENCE = CLUSTER.parents[2] / "scikit-learn"
DRIVER = CLUSTER / "builds/coclustering_driver"


def check_oracle():
    def git(*args):
        return subprocess.check_output(["git", "-C", REFERENCE, *args])

    assert git("rev-parse", "HEAD").decode().strip() == REVISION
    for name, implementation in (
        ("cluster/_bicluster.py", SpectralCoclustering),
        ("base.py", BiclusterMixin),
        ("datasets/_samples_generator.py", make_biclusters),
        ("metrics/cluster/_bicluster.py", consensus_score),
    ):
        pinned = git("show", f"{REVISION}:sklearn/{name}")
        assert Path(getfile(unwrap(implementation))).read_bytes() == pinned, name


def run(x, path, config, *, check=True, checkerboard=False):
    init = config.get("init", "k-means++")
    centers = init.ravel() if isinstance(init, np.ndarray) else []
    np.savetxt(path, np.concatenate([x.ravel(), centers]), fmt="%.17g")
    clusters = config["n_clusters"]
    row_clusters, col_clusters = (clusters, clusters) if isinstance(clusters, int) else clusters
    command = [
        str(DRIVER), x.dtype.name, str(path), *map(str, x.shape),
        str(row_clusters), config.get("svd_method", "randomized"),
        str(-1 if config.get("n_svd_vecs") is None else config["n_svd_vecs"]),
        str(int(config.get("mini_batch", False))),
        init if isinstance(init, str) else "array", str(config.get("n_init", 10)),
        str(0 if isinstance(init, str) else init.shape[1]),
    ]
    if checkerboard:
        command.extend((
            config.get("method", "bistochastic"), str(col_clusters),
            "square" if isinstance(clusters, int) else "rectangular",
            str(config.get("n_components", 6)), str(config.get("n_best", 3)),
        ))
    result = subprocess.run(command, text=True, capture_output=True)
    if not check:
        return result
    assert result.returncode == 0, (x.shape, x.dtype, config, result.stdout, result.stderr)

    labels = defaultdict(list)
    values = defaultdict(lambda: defaultdict(list))
    for line in result.stdout.splitlines():
        key, *payload = line.split()
        if key in ("FEATURES", "ROW", "COL"):
            labels[key].append(int(payload[0]))
        else:
            cluster, *items = payload
            values[key][int(cluster)].extend(
                map(float if key == "SUB" else int, items)
            )
    return labels, values


def compare(x, path, config, truth=None, *, checkerboard=False):
    estimator = SpectralBiclustering if checkerboard else SpectralCoclustering
    expected = estimator(random_state=0, **config).fit(x)
    labels, actual = run(x, path, config, checkerboard=checkerboard)
    assert labels["FEATURES"] == [expected.n_features_in_]
    k = expected.rows_.shape[0]
    mask = (
        np.asarray([actual["RM"][i] for i in range(k)], dtype=bool),
        np.asarray([actual["CM"][i] for i in range(k)], dtype=bool),
    )
    if (mask[0].any(axis=1) | mask[1].any(axis=1)).all() and (
        expected.rows_.any(axis=1) | expected.columns_.any(axis=1)
    ).all():
        score = consensus_score(mask, expected.biclusters_)
        assert score == 1, (x.shape, x.dtype, config, score)
    if truth is not None:
        score = consensus_score(mask, truth)
        assert score == 1, (x.shape, x.dtype, config, score)

    if checkerboard:
        row_clusters, col_clusters = expected.n_clusters if isinstance(expected.n_clusters, tuple) else (
            expected.n_clusters, expected.n_clusters,
        )
        row_map = label_mapping(labels["ROW"], expected.row_labels_, row_clusters)
        col_map = label_mapping(labels["COL"], expected.column_labels_, col_clusters)
        mapping = [row * col_clusters + col for row in row_map for col in col_map]
    else:
        # A common relabeling must match both axes.
        mapping = label_mapping(
            labels["ROW"] + labels["COL"], np.r_[expected.row_labels_, expected.column_labels_], k,
        )
    for i, other in enumerate(mapping):
        np.testing.assert_array_equal(mask[0][i], expected.rows_[other])
        np.testing.assert_array_equal(mask[1][i], expected.columns_[other])
        rows, cols = expected.get_indices(other)
        np.testing.assert_array_equal(actual["RI"][i], rows)
        np.testing.assert_array_equal(actual["CI"][i], cols)
        assert tuple(actual["SHAPE"][i]) == expected.get_shape(other)
        np.testing.assert_allclose(
            actual["SUB"][i], expected.get_submatrix(other, x).ravel(),
            rtol=2e-15, atol=0,
        )
    np.testing.assert_array_equal(
        np.take(row_map if checkerboard else mapping, labels["ROW"]), expected.row_labels_,
    )
    np.testing.assert_array_equal(
        np.take(col_map if checkerboard else mapping, labels["COL"]), expected.column_labels_,
    )


def label_mapping(actual, expected, count):
    """Match label IDs by their sample masks, pairing unused IDs arbitrarily."""
    actual = np.asarray(actual)
    remaining = set(range(count))
    mapping = []
    for i in range(count):
        other = next(j for j in sorted(remaining) if np.array_equal(actual == i, expected == j))
        remaining.remove(other)
        mapping.append(other)
    return mapping


def check_biclustering(path):
    count = 0
    for (shape, clusters), dtype, method, solver, mini_batch in product(
        (((30, 30), 3), ((27, 34), (3, 2)), ((34, 27), (2, 3))),
        (np.float32, np.float64), ("scale", "bistochastic", "log"),
        ("randomized", "arpack"), (False, True),
    ):
        x, rows, cols = make_checkerboard(shape, clusters, noise=0.1, random_state=42)
        if not isinstance(clusters, int):
            x -= x.mean()
        config = dict(
            n_clusters=clusters, method=method, svd_method=solver, mini_batch=mini_batch,
            n_svd_vecs=12 if solver == "arpack" else 5, n_init=5,
        )
        compare(x.astype(dtype), path, config, checkerboard=True)
        count += 1

    # Pinned gallery data and the original independent shuffles.
    x, rows, cols = make_checkerboard(
        (300, 300), (4, 3), noise=10, shuffle=False, random_state=42,
    )
    rng = np.random.RandomState(0)
    row_idx, col_idx = rng.permutation(300), rng.permutation(300)
    compare(
        x[np.ix_(row_idx, col_idx)], path, dict(n_clusters=(4, 3), method="log"),
        (rows[:, row_idx], cols[:, col_idx]), checkerboard=True,
    )
    count += 1

    for shape in ((30, 30), (40, 30), (30, 40)):
        x, rows, cols = make_checkerboard(shape, 3, noise=0, random_state=42)
        compare(x, path, dict(n_clusters=3, svd_method="arpack"), (rows, cols), checkerboard=True)
        count += 1

    # The randomized path truncates to min(X.shape), even for the default rank.
    x, _, _ = make_checkerboard((3, 3), 3, noise=0.5, random_state=0)
    compare(x, path, dict(n_clusters=3), checkerboard=True)
    count += 1

    # Duplicate points can leave empty partitions. A singleton axis is valid
    # when log normalization retains its sole singular vector.
    for x, clusters, n_best in (
        (np.ones((8, 5)), 3, 3),
        (np.array([[-3.0], [-2.0], [-1.0], [1.0]]), (2, 1), 1),
        (np.array([[2.0, 3.0, 4.0], [3.0, 4.0, 8.0], [4.0, 7.0, 11.0]]), 1, 2),
    ):
        compare(x, path, dict(n_clusters=clusters, method="log", n_best=n_best), checkerboard=True)
        count += 1

    x, _, _ = make_checkerboard((15, 13), 2, noise=0.1, random_state=42)
    for mini_batch in (False, True):
        compare(
            x, path, dict(n_clusters=2, n_best=1, n_components=1, method="log",
                          init=np.array([[-0.5], [0.5]]), n_init=1, mini_batch=mini_batch),
            checkerboard=True,
        )
        count += 1

    cases = [
        (x, dict(n_clusters=16)),
        (x, dict(n_clusters=(0, 2))),
        (x, dict(n_clusters=(2, 14))),
        (x, dict(n_clusters=2, n_components=3, n_best=4)),
        (x, dict(n_clusters=2, n_best=0)),
        (x, dict(n_clusters=2, method="invalid")),
        (x, dict(n_clusters=2, svd_method="invalid")),
        (x, dict(n_clusters=2, n_init=0)),
        (x, dict(n_clusters=2, n_svd_vecs=-2)),
        (x, dict(n_clusters=2, svd_method="arpack", n_svd_vecs=7)),
        (x[:, :7], dict(n_clusters=2, svd_method="arpack")),
        (x, dict(n_clusters=2, init=np.zeros((2, 2)))),
        (np.zeros_like(x), dict(n_clusters=2, method="scale")),
        (np.full_like(x, np.nan), dict(n_clusters=2, method="log")),
    ]
    for bad, config in cases:
        with np.testing.assert_raises(ValueError):
            SpectralBiclustering(random_state=0, **config).fit(bad)
        error = run(bad, path, config, check=False, checkerboard=True)
        assert error.returncode and "ValueError:" in error.stdout + error.stderr, error
    print(f"PASS: {count} biclustering parity cases and {len(cases)} error cases against {REVISION}")



def main():
    check_oracle()
    with TemporaryDirectory(dir=CLUSTER / "builds") as temp:
        path = Path(temp) / "matrix.txt"
        count = 0
        for shape, dtype, method, mini_batch, oversampled in product(
            ((30, 30), (24, 32), (33, 24)), (np.float32, np.float64),
            ("randomized", "arpack"), (False, True), (False, True),
        ):
            x, rows, cols = make_biclusters(shape, 3, noise=0.1, random_state=42)
            if shape == (30, 30):
                x = np.where(x - x.min() < 1, 0.125, x - x.min())
            # The other two matrices exercise the dense negative-value shift.
            config = dict(n_clusters=3, svd_method=method, mini_batch=mini_batch,
                          n_svd_vecs=(20 if method == "arpack" else 5) if oversampled else None,
                          init="random" if oversampled else "k-means++")
            compare(x.astype(dtype), path, config, (rows, cols))
            count += 1

        # Reproduce the pinned gallery data generation and both permutations.
        x, rows, cols = make_biclusters(
            (300, 300), 5, noise=5, shuffle=False, random_state=0,
        )
        rng = np.random.RandomState(0)
        row_idx, col_idx = rng.permutation(300), rng.permutation(300)
        compare(x[np.ix_(row_idx, col_idx)], path, {"n_clusters": 5},
                (rows[:, row_idx], cols[:, col_idx]))
        count += 1

        # Explicit centers belong to the embedding, not the input matrix.
        x, rows, cols = make_biclusters((30, 25), 3, noise=0.1, random_state=42)
        normalized, row_scale, col_scale = _scale_normalize(x)
        estimator = SpectralCoclustering(random_state=0)
        u, v = estimator._svd(normalized, 3, 1)
        z = np.vstack([u * row_scale[:, None], v * col_scale[:, None]])
        centers = np.stack([z[np.r_[r, c]].mean(axis=0) for r, c in zip(rows, cols)])
        for mini_batch in (False, True):
            compare(x, path, dict(n_clusters=3, init=centers, n_init=1, mini_batch=mini_batch),
                    (rows, cols))
            count += 1

        invalid_cases = [
            (x, dict(n_clusters=1)),
            (x, dict(n_clusters=31)),
            (x, dict(n_clusters=3, svd_method="invalid")),
            (x, dict(n_clusters=3, n_init=0)),
            (x, dict(n_clusters=3, svd_method="arpack", n_svd_vecs=3)),
            (x[:, :3], dict(n_clusters=3, svd_method="arpack")),
            (np.zeros_like(x), dict(n_clusters=3)),
            (np.full_like(x, np.nan), dict(n_clusters=3)),
        ]
        for bad, config in invalid_cases:
            with np.testing.assert_raises(ValueError):
                SpectralCoclustering(random_state=0, **config).fit(bad)
            error = run(bad, path, config, check=False)
            assert error.returncode and "ValueError:" in error.stdout + error.stderr, error
        print(f"PASS: {count} co-clustering parity cases and {len(invalid_cases)} error cases against {REVISION}")
        check_biclustering(path)


if __name__ == "__main__":
    main()
