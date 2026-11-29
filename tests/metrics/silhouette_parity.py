"""Compare dense silhouette samples, sampling, and a CV scorer with pinned sklearn."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import silhouette_samples, silhouette_score

from clustering_centroids_parity import verify_oracle
from parity import REVISION, native_output, silhouette_cv_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    verify_oracle()
    actual = native_output(args.executable, expected_warnings=[])
    X = np.array([[0, 0], [0, 1], [5, 4], [5, 5], [-4, 4], [-4, 5], [1, 0], [2, 0]], dtype=float)
    y = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    distance = ((X[:, None] - X[None, :]) ** 2).sum(axis=2).astype(np.int64)
    metrics = ("euclidean", "l2", "sqeuclidean", "manhattan", "cityblock",
               "l1", "cosine", "minkowski", "chebyshev")
    fixtures = {metric: (X, y, {"metric": metric}) for metric in metrics}
    asymmetric = np.array([[0, 1, 2], [2, 1e-6, 3], [4, 0, 0]], dtype=np.float32)
    perturbed = asymmetric.astype(np.float64)
    perturbed[1, 1] = 1e-15
    precomputed = {"metric": "precomputed"}
    fixtures.update({
        "minkowski_p3": (X, y, {"metric": "minkowski", "p": 3.0}),
        "precomputed": (distance, y, precomputed),
        "precomputed_reversed": (distance[::-1, ::-1], y[::-1], precomputed),
        "float32_strided": (X[::-1].astype(np.float32), (y - 0.5)[::-1], {}),
        "float32_cosine": (X[::-1].astype(np.float32), (y - 0.5)[::-1], {"metric": "cosine"}),
        "constant": (np.zeros((4, 2)), [0, 0, 1, 1], {}),
        "singletons": (np.array([[0], [1], [2]]), ["é", "é", "a"], {}),
        "float32_diagonal": (asymmetric, [0, 0, 1], precomputed),
        "float64_diagonal": (perturbed, [0, 0, 1], precomputed),
    })

    def callback(a, b):
        return 2.5 * abs(float(a[0]) - float(b[0])) + abs(float(a[1]) - float(b[1])) + 0.25

    callback_X, callback_y, _ = fixtures["float32_strided"]
    fixtures["callback"] = (callback_X, callback_y, {"metric": callback})
    comparisons = 0
    for name, (features, labels, kw) in fixtures.items():
        expected_samples = silhouette_samples(features, labels, **kw)
        expected = [silhouette_score(features, labels, **kw), *expected_samples]
        # Float32 feature distances and cluster means may round in the oracle.
        tolerance = 2e-6 if expected_samples.dtype == np.float32 else 1e-13
        np.testing.assert_allclose(actual.pop(name), expected, rtol=tolerance,
                                   atol=tolerance, err_msg=name)
        comparisons += len(expected)

    stream = np.random.RandomState(42)
    np.random.seed(42)
    sampled = {
        "seeded": [silhouette_score(X, y, sample_size=5, random_state=42)],
        "two_clusters": [silhouette_score(X, y, sample_size=4, random_state=0)],
        "oversize": [silhouette_score(X, y, sample_size=11, random_state=42)],
        "sampled_precomputed": [silhouette_score(
            distance, y, metric="precomputed", sample_size=5, random_state=42)],
        "borrowed": [silhouette_score(X, y, sample_size=5, random_state=stream)
                     for _ in range(2)],
        "global": [silhouette_score(X, y, sample_size=5)],
    }
    for name, expected in sampled.items():
        np.testing.assert_allclose(actual.pop(name), expected, rtol=1e-13, atol=1e-13,
                                   err_msg=name)
        comparisons += len(expected)

    callback_stream = np.random.RandomState(42)
    callback_seeded = silhouette_score(
        callback_X, callback_y, metric=callback, sample_size=5, random_state=42,
    )
    callback_borrowed = [
        silhouette_score(callback_X, callback_y, metric=callback, sample_size=5,
                         random_state=callback_stream)
        for _ in range(2)
    ]
    for name, expected in (
        ("callback_seeded", [callback_seeded]), ("callback_borrowed", callback_borrowed),
    ):
        np.testing.assert_allclose(actual.pop(name), expected, rtol=2e-6, atol=2e-6,
                                   err_msg=name)
        comparisons += len(expected)

    def fail(a, b):
        raise RuntimeError("custom silhouette error")

    with np.testing.assert_raises(RuntimeError):
        silhouette_samples(callback_X, callback_y, metric=fail)
    with np.testing.assert_raises(ValueError):
        silhouette_score(callback_X, callback_y, metric=fail, sample_size=2, random_state=42)
    assert actual.pop("callback_errors") == [2]

    bad_diagonal = distance.copy()
    bad_diagonal[0, 0] = 1
    negative = distance.copy()
    negative[0, 1] = -1
    asymmetric[1, 1] = 0.001
    perturbed[1, 1] = 1e-12
    missing, infinite = X.copy(), X.copy()
    missing[1, 0] = np.nan
    infinite[1, 0] = np.inf
    invalid = [
        (X, np.zeros(8), {}), (X, np.arange(8), {}), (X, [0, 1], {}),
        (X, y, {"sample_size": 0}), (X, y, {"sample_size": 2, "random_state": 42}),
        (X, y, {"random_state": -1}),
        (X, y, {"metric": "invalid"}), (X, y, {"metric": "infinity"}),
        (X, y, precomputed), (bad_diagonal, y, precomputed), (negative, y, precomputed),
        (asymmetric, [0, 0, 1], precomputed), (perturbed, [0, 0, 1], precomputed),
        (missing, y, {}), (infinite, y, {}), (X[:, 0], y, {}),
        (X[:, :0], y, {}),
    ]
    for features, labels, kw in invalid:
        with np.testing.assert_raises(ValueError):
            silhouette_score(features, labels, **kw)
    assert actual.pop("error_checks") == [len(invalid) + 3]
    assert not actual

    expected = silhouette_cv_scores()
    cv_score = native_output(args.scorer)["cv_silhouette"]
    np.testing.assert_allclose(cv_score, expected, rtol=1e-13, atol=1e-13)
    print(f"Silhouette parity: {comparisons} values, {len(invalid) + 2} shared error cases, "
          f"3 native input checks, and {len(expected)} CV scores ({REVISION})")


if __name__ == "__main__":
    main()
