"""Compare public dense pairwise distances with the pinned scikit-learn build."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import (
    cosine_distances,
    euclidean_distances,
    haversine_distances,
    manhattan_distances,
    nan_euclidean_distances,
)

from clustering_centroids_parity import verify_oracle
from parity import REVISION, native_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle()
    actual = native_output(args.executable, expected_warnings=[])

    X = np.array([[0, 0], [1, -2], [3, 5], [-4, 1]], dtype=np.float64)
    Y = np.array([[1, 0], [2, 2], [-1, -3]], dtype=np.int32)
    geo = np.array([[0, 0], [0.3, -1], [1, -0.2]], dtype=np.float32)
    f32 = np.array([[0, 0, 0], [1, 4, -3], [2, -1, 3], [1e-8, 3, -1e-8]], dtype=np.float32)
    strided = f32[::-1, ::-2]
    incomplete = np.array([[np.nan, np.nan], [1, np.nan], [2, 4]], dtype=np.float32)
    sentinel = np.array([[1, -9], [-9, 4], [2, 7], [-9, -9]], dtype=np.float64)
    precomputed = np.array([[2, 3, 1], [4, 2, 0]], dtype=np.int64)

    expected = {}
    for metric in (
        "euclidean", "l2", "sqeuclidean", "manhattan", "cityblock", "l1",
        "cosine", "chebyshev", "minkowski",
    ):
        expected["cross_" + metric] = pairwise_distances(X, Y, metric=metric)
        expected["self_" + metric] = pairwise_distances(X, metric=metric)
    expected.update({
        "minkowski_p": pairwise_distances(X, Y, metric="minkowski", p=3.5),
        "minkowski_inf": pairwise_distances(X, Y, metric="minkowski", p=np.inf),
        "euclidean_squared": euclidean_distances(X, Y, squared=True),
        "manhattan_named": manhattan_distances(X),
        "manhattan_cross": manhattan_distances(X, Y),
        "cosine_same": cosine_distances(X, X),
        "cosine_copy": cosine_distances(X, X.copy()),
        "cosine_named": cosine_distances(X),
        "haversine": haversine_distances(geo),
        "haversine_cross": haversine_distances(geo, X),
        "haversine_dispatch": pairwise_distances(geo, metric="haversine"),
        "f32_euclidean": euclidean_distances(strided),
        "f32_cosine": cosine_distances(strided, strided.copy()),
        "f32_dispatch": pairwise_distances(strided, metric="cosine"),
        "mixed_cosine": cosine_distances(strided, Y),
        "mixed_euclidean": euclidean_distances(Y, strided),
        "nan": nan_euclidean_distances(incomplete),
        "nan_cross": nan_euclidean_distances(incomplete, geo, squared=True),
        "nan_dispatch": pairwise_distances(incomplete, metric="nan_euclidean"),
        "sentinel": nan_euclidean_distances(sentinel, squared=True, missing_values=-9),
        "decimal_sentinel": nan_euclidean_distances(
            np.array([[0.1, 2], [3, 0.1], [1, 4]], dtype=np.float32), missing_values=0.1,
        ),
        "precomputed": pairwise_distances(precomputed[::-1, ::-1], Y, metric="precomputed"),
    })
    for name, oracle in expected.items():
        rows, cols, bits, *values = actual.pop(name)
        assert (rows, cols) == oracle.shape, name
        expected_bits = 64 if name.endswith("_dispatch") else oracle.dtype.itemsize * 8
        assert bits == expected_bits, name
        tol = 2e-6 if oracle.dtype == np.float32 else 1e-13
        np.testing.assert_allclose(
            np.array(values).reshape(oracle.shape), oracle, rtol=tol, atol=tol, err_msg=name,
        )

    invalid = [
        (pairwise_distances, (X, np.zeros((2, 3))), {}),
        (pairwise_distances, (np.zeros(2),), {}),
        (pairwise_distances, (np.zeros((0, 2)),), {}),
        (euclidean_distances, (incomplete,), {}),
        (nan_euclidean_distances, (incomplete,), {"missing_values": -9}),
        (nan_euclidean_distances, ([[np.inf, 0]],), {}),
        (haversine_distances, (f32,), {}),
        (pairwise_distances, (X,), {"metric": "euclidean", "p": 2}),
        (pairwise_distances, (X,), {"metric": "manhattan", "squared": True}),
        (pairwise_distances, (X,), {"metric": "cosine", "missing_values": 0}),
        (pairwise_distances, (precomputed,), {"metric": "precomputed"}),
        (pairwise_distances, (X,), {"metric": "precomputed"}),
        (pairwise_distances, ([[0, -1], [1, 0]],), {"metric": "precomputed"}),
        (pairwise_distances, (X,), {"metric": "invalid"}),
    ]
    for metric, inputs, kwargs in invalid:
        with np.testing.assert_raises((ValueError, TypeError)):
            metric(*inputs, **kwargs)

    assert actual.pop("error_checks") == [len(invalid) + 1]  # Positive p is required in Mojo.
    assert not actual
    count = sum(matrix.size for matrix in expected.values())
    print(f"Matched {count} values in {len(expected)} matrices and {len(invalid)} error cases "
          f"against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
