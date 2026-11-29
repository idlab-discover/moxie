"""Contracts for the runtime-sized symmetric eigenpair kernel."""
from numojo import NDArrayStrides, Shape, zeros
from std.math import abs
from std.testing import assert_equal, assert_raises, assert_true
from std.utils.numerics import nan
from moxie._symmetric_eigh import leading_symmetric_eigenpairs


def check[dtype: DType]() raises:
    # The lower triangle of this reversed, offset view represents
    # [[2, 1, 0], [1, 2, 0], [0, 0, -2]], with spectrum [3, 1, -2].
    var backing = zeros[dtype](Shape(4, 5))
    var matrix = backing.view_with_layout(Shape(3, 3), NDArrayStrides(-5, 1), 11)
    matrix.unsafe_set(0, 2)
    matrix.unsafe_set(1, nan[dtype]())
    matrix.unsafe_set(2, nan[dtype]())
    matrix.unsafe_set(-5, 1)
    matrix.unsafe_set(-4, 2)
    matrix.unsafe_set(-3, nan[dtype]())
    matrix.unsafe_set(-8, -2)
    var spectrum = leading_symmetric_eigenpairs(matrix, 3)
    var tolerance = 1e-6 if dtype == DType.float32 else 1e-14
    var expected: List[Float64] = [3.0, 1.0, -2.0]
    assert_equal(spectrum.vectors.shape, Shape(3, 3))
    for col in range(3):
        assert_true(abs(Float64(spectrum.values.unsafe_get(col)) - expected[col]) < tolerance)
        var first = Float64(spectrum.vectors.unsafe_get(col))
        var second = Float64(spectrum.vectors.unsafe_get(3 + col))
        var third = Float64(spectrum.vectors.unsafe_get(6 + col))
        assert_true(abs(2 * first + second - expected[col] * first) < tolerance)
        assert_true(abs(first + 2 * second - expected[col] * second) < tolerance)
        assert_true(abs((-2 - expected[col]) * third) < tolerance)
        for other in range(3):
            var product: Float64 = 0
            for row in range(3):
                product += Float64(spectrum.vectors.unsafe_get(row * 3 + col)) * Float64(
                    spectrum.vectors.unsafe_get(row * 3 + other)
                )
            assert_true(abs(product - (1.0 if col == other else 0.0)) < tolerance)
    assert_equal(matrix.unsafe_get(-5), Scalar[dtype](1))

    var leading = leading_symmetric_eigenpairs(matrix, 1)
    assert_equal(leading.values.shape, Shape(1))
    assert_equal(leading.vectors.shape, Shape(3, 1))
    assert_equal(leading.values.unsafe_get(0), spectrum.values.unsafe_get(0))

    var singleton = zeros[dtype](Shape(1, 1))
    singleton.unsafe_set(0, Scalar[dtype](-3))
    var single = leading_symmetric_eigenpairs(singleton, 1)
    assert_equal(single.values.unsafe_get(0), Scalar[dtype](-3))
    assert_equal(single.vectors.unsafe_get(0), Scalar[dtype](1))

    var identity = zeros[dtype](Shape(3, 3))
    for i in range(3):
        identity.unsafe_set(4 * i, Scalar[dtype](1.0e30))
    var repeated = leading_symmetric_eigenpairs(identity, 3)
    for i in range(3):
        assert_equal(repeated.values.unsafe_get(i), identity.unsafe_get(4 * i))

    with assert_raises(contains="square matrix"):
        _ = leading_symmetric_eigenpairs(zeros[dtype](Shape(2, 1)), 1)
    with assert_raises(contains="eigenpair count"):
        _ = leading_symmetric_eigenpairs(matrix, 4)
    matrix.unsafe_set(-5, nan[dtype]())
    with assert_raises(contains="finite entries"):
        _ = leading_symmetric_eigenpairs(matrix, 1)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: runtime symmetric eigensolver Float32/Float64 contracts")
