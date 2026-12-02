"""Storage ownership and stride tests for the pinned local compatibility copy."""
from numojo import NDArray, Shape, Item, NDArrayStrides
from numojo.routines.linalg.products import dot
from std.testing import assert_equal
from moxie._optimize import EvaluationState
from objectives import Quadratic


def escaped_view[dtype: DType]() raises -> NDArray[dtype]:
    var owner = NDArray[dtype](Shape(4))
    for i in range(4):
        owner[Item(i)] = SIMD[dtype, 1](i + 1)
    return owner.view_with_layout(Shape(2), NDArrayStrides(2), 1)


def check[dtype: DType]() raises:
    var x = escaped_view[dtype]()
    assert_equal(x[Item(0)], SIMD[dtype, 1](2))
    assert_equal(x[Item(1)], SIMD[dtype, 1](4))
    var independent = x.copy()
    var shared = x.view()
    shared[Item(0)] = 3
    assert_equal(x[Item(0)], SIMD[dtype, 1](3))
    assert_equal(independent[Item(0)], SIMD[dtype, 1](2))
    var state = EvaluationState[dtype](2)
    var objective = Quadratic[dtype]()
    assert_equal(state.initialize(objective, x), True)
    assert_equal(state.value, SIMD[dtype, 1](6))
    x[Item(0)] = 9
    assert_equal(state.x[Item(0)], SIMD[dtype, 1](3))
    # Characterization only; moxie._optimize does not use it. NuMojo 0.12 `dot`
    # of two vectors is a 0-d inner product (NuMojo 0.10, which mojo-optimize
    # pinned, returned the elementwise products).
    var product = dot(state.x, state.x)
    assert_equal(product.ndim, 0)
    assert_equal(product.size, 1)
    assert_equal(product.item(), SIMD[dtype, 1](25))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("storage compatibility passed; upstream dot is an inner product")
