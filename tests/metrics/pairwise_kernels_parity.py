"""Compare dense pairwise kernels with the pinned scikit-learn build."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import (
    PAIRWISE_KERNEL_FUNCTIONS,
    additive_chi2_kernel,
    chi2_kernel,
    cosine_similarity,
    laplacian_kernel,
    linear_kernel,
    pairwise_kernels,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)

from clustering_centroids_parity import verify_oracle
from parity import REVISION, native_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    verify_oracle()
    actual = native_output(args.executable, expected_warnings=[])

    X = np.array([[0, 0, 0], [1, 2, 3], [4, 0.25, 0]], dtype=np.float32)
    Y = np.array([[0, 1, 2], [3, 1, 0]], dtype=np.float32)
    reverse = Y[::-1, ::-1]
    integers = np.array([[2, 0, 3], [0, 4, 1]], dtype=np.int32)
    mixed = Y.astype(np.float64)
    gram = np.array([[1, -2], [-3, 4]], dtype=np.float32)
    negative = np.array([[-1.0, 0.0, 0.0]])
    expected = {}
    dispatch = set()
    for metric in PAIRWISE_KERNEL_FUNCTIONS:
        for prefix, inputs in (
            ("self", (X,)), ("cross", (X, reverse)), ("mixed", (integers, reverse)),
        ):
            name = f"{prefix}_{metric}"
            expected[name] = pairwise_kernels(*inputs, metric=metric)
            dispatch.add(name)
    expected.update({
        "linear": linear_kernel(X, reverse),
        "polynomial": polynomial_kernel(X, reverse, degree=2.5, gamma=0.4, coef0=0.25),
        "rbf": rbf_kernel(X, reverse, gamma=0.3),
        "laplacian": laplacian_kernel(X, reverse, gamma=0.3),
        "sigmoid": sigmoid_kernel(X, reverse, gamma=0.2, coef0=-1),
        "cosine": cosine_similarity(X, reverse),
        "additive_chi2": additive_chi2_kernel(X, reverse),
        "chi2": chi2_kernel(X, reverse, gamma=0.3),
        "rbf_zero_gamma": rbf_kernel(X, gamma=0),
        "mixed_float": linear_kernel(X, mixed),
        "filtered": pairwise_kernels(X, reverse, metric="rbf", filter_params=True,
                                     gamma=0.3, degree=-1),
        "precomputed_self": pairwise_kernels(gram[::-1, ::-1], metric="precomputed"),
        "precomputed_cross": pairwise_kernels(X, mixed.T, metric="precomputed"),
        "callback_cross": pairwise_kernels(
            X, integers, metric=lambda a, b: 2 + a[0] - b[1],
        ),
        "callback_self": pairwise_kernels(X, metric=lambda a, b: a[0] - b[0]),
    })
    for metric in PAIRWISE_KERNEL_FUNCTIONS.keys() - {"poly"}:
        expected[f"{metric}_self"] = PAIRWISE_KERNEL_FUNCTIONS[metric](X)
    dispatch.update({
        "filtered", "precomputed_self", "precomputed_cross", "callback_self",
        "callback_cross",
    })
    large = np.arange(48, dtype=np.float32).reshape(16, 3) / 8
    expected["matmul"] = polynomial_kernel(large, large[::-1, ::-1], degree=2)
    with np.errstate(invalid="ignore"):
        expected["fractional_negative"] = polynomial_kernel(
            negative, mixed, degree=1.5, coef0=-1,
        )

    for name, oracle in expected.items():
        rows, cols, bits, *values = actual.pop(name)
        assert (rows, cols) == oracle.shape, name
        assert bits == (64 if name in dispatch else oracle.dtype.itemsize * 8), name
        tol = 2e-6 if oracle.dtype == np.float32 else 1e-13
        np.testing.assert_allclose(
            np.array(values).reshape(oracle.shape), oracle, rtol=tol, atol=tol, err_msg=name,
        )

    invalid = [
        (pairwise_kernels, (X,), {"metric": "unknown"}),
        (linear_kernel, (X, gram), {}),
        (linear_kernel, (np.zeros((0, 3)),), {}),
        (linear_kernel, (np.zeros(3),), {}),
        (cosine_similarity, ([[np.nan]],), {}),
        (additive_chi2_kernel, (X, negative), {}),
        (chi2_kernel, (X,), {"gamma": 0}),
        (laplacian_kernel, (X,), {"gamma": 0}),
        (rbf_kernel, (X,), {"gamma": -1}),
        (polynomial_kernel, (X,), {"degree": 0}),
        (pairwise_kernels, (X,), {"metric": "linear", "gamma": 0.5}),
        (pairwise_kernels, (X, Y), {"metric": "precomputed"}),
    ]
    for kernel, inputs, kwargs in invalid:
        with np.testing.assert_raises((ValueError, TypeError)):
            kernel(*inputs, **kwargs)
    assert actual.pop("error_checks") == [len(invalid)]
    assert not actual
    count = sum(array.size for array in expected.values())
    print(f"Matched {count} values in {len(expected)} kernel matrices and "
          f"{len(invalid)} error cases against sklearn {REVISION}.")


if __name__ == "__main__":
    main()
