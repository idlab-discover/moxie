"""Internal checked Float64 workspaces for scalar spectral algorithms."""
from numojo import NDArray, Shape, zeros
from std.math import abs, sqrt, isfinite
from ._storage import NumericalError, check_dtype, entry, check_rhs_finite


def matrix[dtype: DType](a: NDArray[dtype]) raises NumericalError:
    check_dtype[dtype]()
    if a.ndim != 2:
        raise NumericalError("shape", "factorization", -1)
    check_rhs_finite(a, "factorization")


def get[dtype: DType](a: NDArray[dtype], i: Int, j: Int) raises NumericalError -> Float64:
    return Float64(entry(a, i, j))


def put[dtype: DType](mut a: NDArray[dtype], i: Int, j: Int, x: Float64) raises NumericalError:
    var y = SIMD[dtype, 1](x)
    if not isfinite(y):
        raise NumericalError("nonfinite_output", "factorization", i)
    a.unsafe_set(i * a.shape[1] + j, y)


def identity(m: Int, n: Int) raises NumericalError -> NDArray[DType.float64]:
    var a = zeros[DType.float64](Shape(m, n))
    for i in range(min(m, n)):
        put(a, i, i, 1)
    return a^


def norm(a: NDArray[DType.float64], col: Int, start: Int = 0) raises NumericalError -> Float64:
    var scale: Float64 = 0
    var ss: Float64 = 1
    for i in range(start, a.shape[0]):
        var x = abs(get(a, i, col))
        if x != 0:
            if x > scale:
                ss = 1 + ss * (scale / x) ** 2
                scale = x
            else:
                ss += (x / scale) ** 2
    var result = scale * sqrt(ss)
    if not isfinite(result):
        raise NumericalError("nonfinite_output", "column_norm", col)
    return result


def rotation(tau: Float64) -> Float64:
    # Avoid squaring a large cotangent.
    var a = abs(tau)
    var t: Float64
    if a > 1:
        t = (1 / a) / (1 + sqrt(1 + (1 / a) ** 2))
    else:
        t = 1 / (a + sqrt(1 + a * a))
    return t if tau >= 0 else -t


def rotate(mut a: NDArray[DType.float64], p: Int, q: Int, c: Float64, s: Float64) raises NumericalError:
    for i in range(a.shape[0]):
        var x = get(a, i, p)
        var y = get(a, i, q)
        put(a, i, p, c * x - s * y)
        put(a, i, q, s * x + c * y)


def complete(mut a: NDArray[DType.float64], col: Int) raises NumericalError:
    var m = a.shape[0]
    for axis in range(m):
        for i in range(m):
            put(a, i, col, 1.0 if i == axis else 0.0)
        for _ in range(2):
            for j in range(col):
                var dot: Float64 = 0
                for i in range(m):
                    dot += get(a, i, j) * get(a, i, col)
                for i in range(m):
                    put(a, i, col, get(a, i, col) - dot * get(a, i, j))
        var length = norm(a, col)
        if length > 0.25:
            for i in range(m):
                put(a, i, col, get(a, i, col) / length)
            return
    raise NumericalError("nonconvergence", "orthogonal_completion", col)


def cutoff(largest: Float64, rtol: Float64, atol: Float64) raises NumericalError -> Float64:
    if not isfinite(rtol) or not isfinite(atol) or rtol < 0 or atol < 0:
        raise NumericalError("invalid_tolerance", "cutoff", -1)
    # Overflow to +inf is intentional: no finite value can exceed it.
    return max(atol, rtol * largest)


def orthogonal[dtype: DType](a: NDArray[dtype]) raises NumericalError:
    var tol: Float64 = (2e-6 if dtype == DType.float32 else 2e-12) * Float64(max(1, a.shape[0]))
    for j in range(a.shape[1]):
        for k in range(j + 1):
            var dot: Float64 = 0
            for i in range(a.shape[0]):
                dot += get(a, i, j) * get(a, i, k)
            if abs(dot - (1.0 if j == k else 0.0)) > tol:
                raise NumericalError("nonconvergence", "orthogonality_certificate", j)
