"""Economy cyclic one-sided Jacobi SVD; no LAPACK driver aliases."""
from numojo import NDArray, Shape, zeros
from std.math import abs, sqrt, isfinite
from ._storage import NumericalError, rhs_columns, check_rhs_finite
from ._spectral import matrix, get, put, norm, identity, rotation, rotate, complete, orthogonal, cutoff


@fieldwise_init
struct LeastSquaresResult[dtype: DType](Copyable, Movable):
    var solution: NDArray[Self.dtype]
    var rank: Int
    var cutoff: Float64


@fieldwise_init
struct SVDFactor[dtype: DType](Copyable, Movable):
    var _u: NDArray[Self.dtype]
    var _s: NDArray[Self.dtype]
    var _vt: NDArray[Self.dtype]
    var sweeps: Int

    def u(self) -> NDArray[Self.dtype]:
        return self._u.copy()

    def singular_values(self) -> NDArray[Self.dtype]:
        return self._s.copy()

    def vt(self) -> NDArray[Self.dtype]:
        return self._vt.copy()

    def rows(self) raises NumericalError -> Int:
        return self._u.shape[0]

    def columns(self) raises NumericalError -> Int:
        return self._vt.shape[1]

    def solve(self, b: NDArray[Self.dtype], *, rtol: Float64, atol: Float64) raises NumericalError -> LeastSquaresResult[Self.dtype]:
        var m = self.rows()
        var n = self.columns()
        var cols = rhs_columns(b, m, "SVDFactor.solve")
        check_rhs_finite(b, "SVDFactor.solve")
        var k = self._s.size
        var largest = Float64(self._s.unsafe_get(0)) if k else Float64(0)
        var threshold = cutoff(largest, rtol, atol)
        var rank = 0
        for j in range(k):
            if Float64(self._s.unsafe_get(j)) > threshold:
                rank += 1
        var x = zeros[Self.dtype](Shape(n) if b.ndim == 1 else Shape(n, cols))
        var projected = zeros[DType.float64](Shape(k, cols))
        var stride = Int(b.strides[1]) if b.ndim == 2 else 0
        for c in range(cols):
            var scale: Float64 = 0
            for i in range(m):
                scale = max(scale, abs(Float64(b.unsafe_get(i * Int(b.strides[0]) + c * stride))))
            if scale == 0:
                continue
            for j in range(rank):
                var dot: Float64 = 0
                for i in range(m):
                    dot += get(self._u, i, j) * (Float64(b.unsafe_get(i * Int(b.strides[0]) + c * stride)) / scale)
                var singular = Float64(self._s.unsafe_get(j))
                var ratio = scale / singular
                var value = dot * ratio if isfinite(ratio) and ratio != 0 else (dot * scale) / singular
                put(projected, j, c, value)
        for i in range(n):
            for c in range(cols):
                var value: Float64 = 0
                for j in range(rank):
                    value += get(self._vt, j, i) * get(projected, j, c)
                var output = SIMD[Self.dtype, 1](value)
                if not isfinite(output):
                    raise NumericalError("nonfinite_output", "SVDFactor.solve", i)
                x.unsafe_set(i * cols + c, output)
        return LeastSquaresResult[Self.dtype](x^, rank, threshold)


def _column_norm(w: List[Float64], h: Int, col: Int) raises NumericalError -> Float64:
    """Scaled Euclidean norm of one workspace column (same algorithm as _spectral.norm)."""
    var scale: Float64 = 0
    var ss: Float64 = 1
    for i in range(h):
        var x = abs(w[i + col * h])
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


def svd[dtype: DType](a: NDArray[dtype], *, max_sweeps: Int = 100) raises NumericalError -> SVDFactor[dtype]:
    matrix(a)
    if max_sweeps < 0:
        raise NumericalError("invalid_iterations", "svd", -1)
    var m = a.shape[0]
    var n = a.shape[1]
    var k = min(m, n)
    var h = max(m, n)
    var wide = m < n
    var work = zeros[DType.float64](Shape(h, k))
    var v = identity(k, k)
    for i in range(h):
        for j in range(k):
            put(work, i, j, get(a, j, i) if wide else get(a, i, j))
    # Keep column directions normalized separately from their magnitudes.
    # This prevents subnormal cancellation debris from stalling Jacobi.
    var lengths = zeros[DType.float64](Shape(k))
    for j in range(k):
        var length = norm(work, j)
        lengths.unsafe_set(j, length)
        if length != 0:
            for i in range(h):
                put(work, i, j, get(work, i, j) / length)
    # Sweep on a contiguous column-major copy: identical arithmetic and order
    # to per-element NDArray access, without per-access stride lookups.
    var w = List[Float64](length=h * k, fill=0)
    for i in range(h):
        for j in range(k):
            w[i + j * h] = get(work, i, j)
    var sweeps = 0
    var converged = k < 2
    for iteration in range(max_sweeps):
        var changed = False
        for p in range(k):
            for q in range(p + 1, k):
                var x = lengths.unsafe_get(p)
                var y = lengths.unsafe_get(q)
                if x == 0 or y == 0:
                    continue
                var dot: Float64 = 0
                for i in range(h):
                    dot += w[i + p * h] * w[i + q * h]
                if abs(dot) <= 8e-16 * Float64(max(h, 1)):
                    continue
                var ratio = min(x, y) / max(x, y)
                var t: Float64
                if ratio < 1e-150:
                    t = dot * ratio * (1.0 if x < y else -1.0)
                else:
                    var tau = (ratio - 1 / ratio) / (2 * dot)
                    if x < y:
                        tau = -tau
                    t = rotation(tau)
                var c = 1 / sqrt(1 + t * t)
                var sn = c * t
                var small_effect = sn * ratio
                # Dividing a rounded subnormal angle by its tiny ratio loses
                # the projection. Use the analytic limiting coefficient.
                var large_effect = (dot if x < y else -dot) if ratio < 1e-150 else sn / ratio
                var pp = large_effect if x < y else small_effect
                var qq = small_effect if x < y else large_effect
                for i in range(h):
                    var wp = w[i + p * h]
                    var wq = w[i + q * h]
                    var new_p = c * wp - pp * wq
                    var new_q = qq * wp + c * wq
                    if not isfinite(new_p) or not isfinite(new_q):
                        raise NumericalError("nonfinite_output", "factorization", i)
                    w[i + p * h] = new_p
                    w[i + q * h] = new_q
                var np = _column_norm(w, h, p)
                var nq = _column_norm(w, h, q)
                lengths.unsafe_set(p, x * np)
                lengths.unsafe_set(q, y * nq)
                if not isfinite(x * np) or not isfinite(y * nq):
                    raise NumericalError("nonfinite_output", "svd", iteration)
                for i in range(h):
                    if np != 0:
                        w[i + p * h] = w[i + p * h] / np
                    if nq != 0:
                        w[i + q * h] = w[i + q * h] / nq
                rotate(v, p, q, c, c * t)
                changed = True
        sweeps = iteration + 1
        if not changed:
            converged = True
            break
    for i in range(h):
        for j in range(k):
            put(work, i, j, w[i + j * h])
    if not converged:
        raise NumericalError("nonconvergence", "svd", sweeps)
    for j in range(k):
        var best = j
        for c in range(j + 1, k):
            if lengths.unsafe_get(c) > lengths.unsafe_get(best):
                best = c
        var tmp = lengths.unsafe_get(j)
        lengths.unsafe_set(j, lengths.unsafe_get(best))
        lengths.unsafe_set(best, tmp)
        for i in range(h):
            tmp = get(work, i, j)
            put(work, i, j, get(work, i, best))
            put(work, i, best, tmp)
        for i in range(k):
            tmp = get(v, i, j)
            put(v, i, j, get(v, i, best))
            put(v, i, best, tmp)
    var u = zeros[dtype](Shape(m, k))
    var s = zeros[dtype](Shape(k))
    var vt = zeros[dtype](Shape(k, n))
    for j in range(k):
        var length = lengths.unsafe_get(j)
        if length == 0:
            complete(work, j)
        var value = SIMD[dtype, 1](length)
        if not isfinite(value):
            raise NumericalError("nonfinite_output", "svd_singular_value", j)
        s.unsafe_set(j, value)
        for i in range(m):
            put(u, i, j, get(v, i, j) if wide else get(work, i, j))
        for i in range(n):
            put(vt, j, i, get(work, i, j) if wide else get(v, i, j))
    orthogonal(u)
    # Check V via the Float64 columns (or normalized wide workspace).
    if wide:
        orthogonal(work)
    else:
        orthogonal(v)
    return SVDFactor[dtype](u^, s^, vt^, sweeps)


def least_squares[dtype: DType](a: NDArray[dtype], b: NDArray[dtype], *, rtol: Float64, atol: Float64, max_sweeps: Int = 100) raises NumericalError -> LeastSquaresResult[dtype]:
    var factor = svd(a, max_sweeps=max_sweeps)
    return factor.solve(b, rtol=rtol, atol=atol)
