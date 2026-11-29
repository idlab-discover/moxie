from std.testing import assert_equal, assert_true

from moxie.linear_model import OMPGramResult, orthogonal_mp, orthogonal_mp_gram
from numojo import NDArrayStrides, Shape, zeros


def contracts[dtype: DType]() raises:
    var system = zeros[dtype](Shape(4, 4))
    var gram = system.view_with_layout(Shape(2, 2), NDArrayStrides(8, 2), 5)
    gram.unsafe_set(0, 1)
    gram.unsafe_set(10, 1)
    var vector = zeros[dtype](Shape(5))
    var xy = vector.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    xy.unsafe_set(0, 3)
    vector.unsafe_set(1, -2)

    var result: OMPGramResult[dtype] = orthogonal_mp_gram(
        gram,
        xy,
        n_nonzero_coefs=2,
        return_path=True,
    )
    assert_equal(result.coef.ndim, 1)
    assert_equal(result.coef.shape[0], 2)
    assert_equal(result.coef.item(0), 3)
    assert_equal(result.coef.item(1), -2)
    assert_equal(result.paths[0].item(0, 0), 3)
    assert_equal(result.paths[0].item(1, 0), 0)
    assert_equal(result.paths[0].item(1, 1), -2)
    assert_equal(result.n_iters[0], 2)
    assert_true(not result.premature[0])

    result.coef.unsafe_set(0, 8)
    assert_equal(vector.item(3), 3)
    assert_equal(vector.item(1), -2)
    assert_equal(system.item(1, 1), 1)
    assert_equal(result.paths[0].item(0, 1), 3)

    var empty = zeros[dtype](Shape(2))
    var stopped = orthogonal_mp_gram(
        gram, empty, n_nonzero_coefs=2, return_path=True
    )
    assert_equal(stopped.n_iters[0], 0)
    assert_true(stopped.premature[0])
    assert_equal(stopped.paths[0].ndim, 2)
    assert_equal(stopped.paths[0].shape[0], 2)
    assert_equal(stopped.paths[0].shape[1], 0)

    var singleton = zeros[dtype](Shape(1, 1))
    singleton.unsafe_set(0, 1)
    var single = orthogonal_mp_gram(
        singleton, singleton, n_nonzero_coefs=1, return_path=True
    )
    assert_equal(single.coef.ndim, 1)
    assert_equal(single.coef.item(0), 1)
    assert_equal(single.paths[0].ndim, 2)
    assert_equal(single.paths[0].item(0, 0), 1)


def direct_contracts[dtype: DType]() raises:
    var backing = zeros[dtype](Shape(4, 4))
    var X = backing.view_with_layout(Shape(2, 2), NDArrayStrides(-8, 2), 9)
    X.unsafe_set(0, 1)
    X.unsafe_set(-6, 1)
    var labels = zeros[dtype](Shape(4))
    var y = labels.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    y.unsafe_set(0, 3)
    y.unsafe_set(-2, -2)

    var modes: List[Optional[Bool]] = [False, True, None]
    for precompute in modes:
        var result = orthogonal_mp(
            X, y, n_nonzero_coefs=2, precompute=precompute, return_path=True
        )
        assert_equal(result.coef.ndim, 1)
        assert_equal(result.coef.item(0), 3)
        assert_equal(result.coef.item(1), -2)
        assert_equal(result.paths[0].item(1, 0), 0)
        assert_equal(result.paths[0].item(1, 1), -2)
        assert_equal(result.n_iters[0], 2)
        assert_true(not result.premature[0])
        result.coef.unsafe_set(0, 9)
        assert_equal(result.paths[0].item(0, 1), 3)
        assert_equal(labels.item(3), 3)
        assert_equal(backing.item(2, 1), 1)

        var default_count = orthogonal_mp(X, y, precompute=precompute)
        assert_equal(default_count.n_iters[0], 1)
        assert_equal(default_count.coef.item(1), 0)

    comptime scale = Scalar[dtype](1e200 if dtype == DType.float64 else 1e20)
    y.unsafe_set(0, 2 * scale)
    y.unsafe_set(-2, scale)
    var large = orthogonal_mp(X, y, n_nonzero_coefs=2)
    assert_equal(large.coef.item(0), 2 * scale)
    assert_equal(large.coef.item(1), scale)


def main() raises:
    contracts[DType.float32]()
    contracts[DType.float64]()
    direct_contracts[DType.float32]()
    direct_contracts[DType.float64]()
    print("PASS: public dense OMP contracts in Float32 and Float64")
