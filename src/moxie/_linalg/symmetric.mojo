"""Selected-triangle cyclic Jacobi eigenfactors and signed pseudoinverses."""
from numojo import NDArray, Shape, zeros
from std.math import abs, sqrt, isfinite
from ._storage import NumericalError, square_order, check_triangle
from ._spectral import get, put, identity, rotation, rotate, orthogonal, cutoff


@fieldwise_init
struct PseudoinverseResult[dtype: DType](Copyable, Movable):
    var matrix: NDArray[Self.dtype]
    var rank: Int
    var cutoff: Float64


@fieldwise_init
struct SymmetricEigenFactor[dtype: DType](Copyable, Movable):
    var _values: NDArray[Self.dtype]
    var _vectors: NDArray[Self.dtype]
    var sweeps: Int

    def order(self) -> Int:
        return self._values.size

    def eigenvalues(self) -> NDArray[Self.dtype]:
        return self._values.copy()

    def eigenvectors(self) -> NDArray[Self.dtype]:
        return self._vectors.copy()

    def pseudoinverse(self, *, rtol: Float64, atol: Float64) raises NumericalError -> PseudoinverseResult[Self.dtype]:
        var n = self.order()
        var largest: Float64 = 0
        for j in range(n):
            largest = max(largest, abs(Float64(self._values.unsafe_get(j))))
        var threshold = cutoff(largest, rtol, atol)
        var rank = 0
        for j in range(n):
            if abs(Float64(self._values.unsafe_get(j))) > threshold:
                rank += 1
        var result = zeros[Self.dtype](Shape(n, n))
        for i in range(n):
            for j in range(i + 1):
                var value: Float64 = 0
                for k in range(n):
                    var eigenvalue = Float64(self._values.unsafe_get(k))
                    if abs(eigenvalue) > threshold:
                        value += (get(self._vectors, i, k) * get(self._vectors, j, k)) / eigenvalue
                put(result, i, j, value)
                put(result, j, i, value)
        return PseudoinverseResult[Self.dtype](result^, rank, threshold)


def symmetric_eigh[dtype: DType](a: NDArray[dtype], *, lower: Bool = True, max_sweeps: Int = 100) raises NumericalError -> SymmetricEigenFactor[dtype]:
    var n = square_order(a, "symmetric_eigh")
    check_triangle(a, lower, False, "symmetric_eigh")
    if max_sweeps < 0:
        raise NumericalError("invalid_iterations", "symmetric_eigh", -1)
    var work = zeros[DType.float64](Shape(n, n))
    var vectors = identity(n, n)
    for i in range(n):
        for j in range(i + 1):
            var x = get(a, i, j) if lower else get(a, j, i)
            put(work, i, j, x)
            put(work, j, i, x)
    var converged = n < 2
    var sweeps = 0
    for iteration in range(max_sweeps):
        var changed = False
        for p in range(n):
            for q in range(p + 1, n):
                var off = get(work, p, q)
                if off == 0:
                    continue
                var dp = get(work, p, p)
                var dq = get(work, q, q)
                var scale = max(abs(off), max(abs(dp), abs(dq)))
                if abs(off) / scale <= 8e-16:
                    continue
                var tau = ((dq / scale) - (dp / scale)) / (2 * (off / scale))
                var t = rotation(tau)
                var c = 1 / sqrt(1 + t * t)
                var s = c * t
                put(work, p, p, dp - t * off)
                put(work, q, q, dq + t * off)
                put(work, p, q, 0)
                put(work, q, p, 0)
                for i in range(n):
                    if i != p and i != q:
                        var x = get(work, i, p)
                        var y = get(work, i, q)
                        put(work, i, p, c * x - s * y)
                        put(work, p, i, get(work, i, p))
                        put(work, i, q, s * x + c * y)
                        put(work, q, i, get(work, i, q))
                rotate(vectors, p, q, c, s)
                changed = True
        sweeps = iteration + 1
        if not changed:
            converged = True
            break
    if not converged:
        raise NumericalError("nonconvergence", "symmetric_eigh", sweeps)
    var order = List[Int]()
    for i in range(n):
        order.append(i)
    for i in range(n):
        var best = i
        for j in range(i + 1, n):
            if get(work, order[j], order[j]) < get(work, order[best], order[best]):
                best = j
        var old = order[i]
        order[i] = order[best]
        order[best] = old
    var values = zeros[dtype](Shape(n))
    var output = zeros[dtype](Shape(n, n))
    for j in range(n):
        var value = SIMD[dtype, 1](get(work, order[j], order[j]))
        if not isfinite(value):
            raise NumericalError("nonfinite_output", "symmetric_eigh", j)
        values.unsafe_set(j, value)
        for i in range(n):
            put(output, i, j, get(vectors, i, order[j]))
    orthogonal(output)
    return SymmetricEigenFactor[dtype](values^, output^, sweeps)


def symmetric_pinv[dtype: DType](a: NDArray[dtype], *, rtol: Float64, atol: Float64, lower: Bool = True, max_sweeps: Int = 100) raises NumericalError -> PseudoinverseResult[dtype]:
    var factor = symmetric_eigh(a, lower=lower, max_sweeps=max_sweeps)
    return factor.pseudoinverse(rtol=rtol, atol=atol)
