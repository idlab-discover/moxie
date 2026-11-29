"""Differential checks for the public estimator against compiled, pinned sklearn."""

from collections import defaultdict
from inspect import getfile, unwrap
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.base import BiclusterMixin
from sklearn.cluster import SpectralCoclustering
from sklearn.cluster._bicluster import _scale_normalize
from sklearn.datasets import make_biclusters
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
    ):
        pinned = git("show", f"{REVISION}:sklearn/{name}")
        assert Path(getfile(unwrap(implementation))).read_bytes() == pinned, name


def run(x, path, config, *, check=True):
    init = config.get("init", "k-means++")
    centers = init.ravel() if isinstance(init, np.ndarray) else []
    np.savetxt(path, np.concatenate([x.ravel(), centers]), fmt="%.17g")
    command = [
        str(DRIVER), x.dtype.name, str(path), *map(str, x.shape),
        str(config["n_clusters"]), config.get("svd_method", "randomized"),
        str(-1 if config.get("n_svd_vecs") is None else config["n_svd_vecs"]),
        str(int(config.get("mini_batch", False))),
        init if isinstance(init, str) else "array", str(config.get("n_init", 10)),
        str(0 if isinstance(init, str) else init.shape[1]),
    ]
    result = subprocess.run(command, check=check, text=True, capture_output=True)
    if not check:
        return result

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


def compare(x, path, config, truth=None):
    expected = SpectralCoclustering(random_state=0, **config).fit(x)
    labels, actual = run(x, path, config)
    assert labels["FEATURES"] == [expected.n_features_in_]
    k = expected.n_clusters
    mask = (
        np.asarray([actual["RM"][i] for i in range(k)], dtype=bool),
        np.asarray([actual["CM"][i] for i in range(k)], dtype=bool),
    )
    score = consensus_score(mask, expected.biclusters_)
    assert score == 1, (x.shape, x.dtype, config, score)
    if truth is not None:
        score = consensus_score(mask, truth)
        assert score == 1, (x.shape, x.dtype, config, score)

    # A single relabeling must match both axes. Pair empty masks arbitrarily.
    remaining = set(range(k))
    mapping = []
    for i in range(k):
        other = next(j for j in sorted(remaining) if (
            np.array_equal(mask[0][i], expected.rows_[j])
            and np.array_equal(mask[1][i], expected.columns_[j])
        ))
        remaining.remove(other)
        mapping.append(other)
        rows, cols = expected.get_indices(other)
        np.testing.assert_array_equal(actual["RI"][i], rows)
        np.testing.assert_array_equal(actual["CI"][i], cols)
        assert tuple(actual["SHAPE"][i]) == expected.get_shape(other)
        np.testing.assert_allclose(
            actual["SUB"][i], expected.get_submatrix(other, x).ravel(),
            rtol=2e-15, atol=0,
        )
    np.testing.assert_array_equal(np.take(mapping, labels["ROW"]), expected.row_labels_)
    np.testing.assert_array_equal(np.take(mapping, labels["COL"]), expected.column_labels_)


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


if __name__ == "__main__":
    main()
