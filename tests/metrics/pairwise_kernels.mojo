"""Native contracts and oracle fixtures for dense pairwise kernels."""

from std.math import nan
from std.testing import assert_equal, assert_raises

from moxie.metrics import pairwise_kernels
from moxie.metrics.pairwise import (
    additive_chi2_kernel, chi2_kernel, cosine_similarity, laplacian_kernel,
    linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel,
)
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros


def _matrix[dtype: DType](rows: List[List[Float64]]) raises -> NDArray[dtype]:
    var result = zeros[dtype](Shape(len(rows), len(rows[0])))
    for i in range(len(rows)):
        for j in range(len(rows[0])):
            result[Item(i, j)] = Scalar[dtype](rows[i][j])
    return result^


def _emit[dtype: DType](name: String, values: NDArray[dtype]) raises:
    var line = name + " " + String(values.shape[0]) + " " + String(values.shape[1])
    line += " " + String(32 if dtype == DType.float32 else 64)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            line += " " + String(values[Item(i, j)])
    print(line)


def main() raises:
    var X = _matrix[DType.float32]([[0, 0, 0], [1, 2, 3], [4, 0.25, 0]])
    var Y = _matrix[DType.float32]([[0, 1, 2], [3, 1, 0]])
    var reverse = Y.view_with_layout(Shape(2, 3), NDArrayStrides(-3, -1), offset=5)
    var integers = _matrix[DType.int32]([[2, 0, 3], [0, 4, 1]])
    var mixed = _matrix[DType.float64]([[0, 1, 2], [3, 1, 0]])
    for metric in [
        String("linear"), "poly", "polynomial", "rbf", "laplacian", "sigmoid",
        "cosine", "chi2", "additive_chi2",
    ]:
        _emit("self_" + metric, pairwise_kernels(X, metric=metric))
        _emit("cross_" + metric, pairwise_kernels(X, reverse, metric=metric))
        _emit("mixed_" + metric, pairwise_kernels(integers, reverse, metric=metric))

    _emit("linear", linear_kernel(X, reverse))
    _emit("polynomial", polynomial_kernel(X, reverse, degree=2.5, gamma=0.4, coef0=0.25))
    _emit("rbf", rbf_kernel(X, reverse, gamma=0.3))
    _emit("laplacian", laplacian_kernel(X, reverse, gamma=0.3))
    _emit("sigmoid", sigmoid_kernel(X, reverse, gamma=0.2, coef0=-1))
    _emit("cosine", cosine_similarity(X, reverse))
    _emit("additive_chi2", additive_chi2_kernel(X, reverse))
    _emit("chi2", chi2_kernel(X, reverse, gamma=0.3))
    _emit("linear_self", linear_kernel(X))
    _emit("polynomial_self", polynomial_kernel(X))
    _emit("sigmoid_self", sigmoid_kernel(X))
    _emit("rbf_self", rbf_kernel(X))
    _emit("laplacian_self", laplacian_kernel(X))
    _emit("cosine_self", cosine_similarity(X))
    _emit("additive_chi2_self", additive_chi2_kernel(X))
    _emit("chi2_self", chi2_kernel(X))
    _emit("rbf_zero_gamma", rbf_kernel(X, gamma=0.0))
    _emit("mixed_float", linear_kernel(X, mixed))
    _emit("filtered", pairwise_kernels(
        X, reverse, metric="rbf", filter_params=True, gamma=0.3, degree=-1.0,
    ))

    var large = zeros[DType.float32](Shape(16, 3))
    for i in range(16):
        for j in range(3):
            large[Item(i, j)] = Float32(i * 3 + j) / 8
    var reversed_large = large.view_with_layout(
        Shape(16, 3), NDArrayStrides(-3, -1), offset=47,
    )
    _emit("matmul", polynomial_kernel(large, reversed_large, degree=2))
    var negative = _matrix[DType.float64]([[-1, 0, 0]])
    _emit("fractional_negative", polynomial_kernel(negative, mixed, degree=1.5, coef0=-1))

    var gram = _matrix[DType.float32]([[1, -2], [-3, 4]])
    var gram_reverse = gram.view_with_layout(
        Shape(2, 2), NDArrayStrides(-2, -1), offset=3,
    )
    var precomputed = pairwise_kernels(gram_reverse, metric="precomputed")
    _emit("precomputed_self", precomputed)
    precomputed[Item(0, 0)] = 99
    assert_equal(gram[Item(1, 1)], 4)
    _emit("precomputed_cross", pairwise_kernels(X, mixed.T(), metric="precomputed"))

    var offset = Float64(2)

    def callback(
        A: NDArray[DType.float32], B: NDArray[DType.int32], i: Int, j: Int,
    ) raises {imm offset} -> Float64:
        return offset + Float64(A[Item(i, 0)]) - Float64(B[Item(j, 1)])

    def asymmetric(
        A: NDArray[DType.float32], B: NDArray[DType.float32], i: Int, j: Int,
    ) raises -> Float64:
        return Float64(A[Item(i, 0)]) - Float64(B[Item(j, 0)])

    _emit("callback_cross", pairwise_kernels(X, integers, metric=callback))
    _emit("callback_self", pairwise_kernels(X, metric=asymmetric))

    with assert_raises(contains="ValueError:"):
        _ = pairwise_kernels(X, metric="unknown")
    with assert_raises(contains="ValueError:"):
        _ = linear_kernel(X, gram)
    with assert_raises(contains="ValueError:"):
        _ = linear_kernel(zeros[DType.float32](Shape(0, 3)))
    with assert_raises(contains="ValueError:"):
        _ = linear_kernel(zeros[DType.float32](Shape(3)))
    with assert_raises(contains="ValueError:"):
        _ = cosine_similarity(_matrix[DType.float64]([[nan[DType.float64]()]]))
    with assert_raises(contains="ValueError:"):
        _ = additive_chi2_kernel(X, negative)
    with assert_raises(contains="ValueError:"):
        _ = chi2_kernel(X, gamma=0)
    with assert_raises(contains="ValueError:"):
        _ = laplacian_kernel(X, gamma=0.0)
    with assert_raises(contains="ValueError:"):
        _ = rbf_kernel(X, gamma=-1.0)
    with assert_raises(contains="ValueError:"):
        _ = polynomial_kernel(X, degree=0)
    with assert_raises(contains="TypeError:"):
        _ = pairwise_kernels(X, metric="linear", gamma=0.5)
    with assert_raises(contains="ValueError:"):
        _ = pairwise_kernels(X, Y, metric="precomputed")
    print("error_checks", 12)
