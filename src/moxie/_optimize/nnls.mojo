# Translated from SciPy 1.18.1 scipy/optimize/src/nnls.c (BSD-3-Clause,
# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers), itself a
# C port of Lawson & Hanson, "Solving Least Squares Problems", SIAM 1995.
# LAPACK dlarfgp/dlarf/dlartgp semantics follow reference LAPACK 3.12 (BSD).
"""Nonnegative least squares, argmin ||A x - b||_2 subject to x >= 0.

Pure-Mojo translation of SciPy's Lawson-Hanson active-set NNLS (`scipy.optimize.nnls`).
Column selection, Householder/Givens updates and termination follow the SciPy C
implementation step by step so that active sets and iteration counts agree.
"""
from numojo import NDArray, Shape, zeros
from std.math import abs, isfinite, sqrt, nextafter


comptime _SAFE_MIN = 2.2250738585072014e-308  # DLAMCH('S')
comptime _EPS = 1.1102230246251565e-16  # DLAMCH('E'), relative machine epsilon
comptime _PRECISION = 2.220446049250313e-16  # DLAMCH('P') = eps * base


@fieldwise_init
struct NNLSResult[dtype: DType](Movable):
    """NNLS solution in the input dtype, residual norm and termination record.

    `status` follows SciPy's info code: 1 converged (KKT certificate), 3 iteration
    limit reached (SciPy raises RuntimeError; the caller decides). `iterations`
    counts inner-loop passes exactly like the reference counter.
    """

    var x: NDArray[Self.dtype]
    var rnorm: Float64
    var iterations: Int
    var status: Int

    def converged(self) -> Bool:
        return self.status == 1


def _nrm2(values: List[Float64], start: Int, count: Int) -> Float64:
    """Scaled Euclidean norm of values[start:start+count] (avoids overflow)."""
    var scale = Float64(0)
    var ssq = Float64(1)
    for i in range(start, start + count):
        var v = values[i]
        if v != 0:
            var a = abs(v)
            if scale < a:
                ssq = 1 + ssq * (scale / a) * (scale / a)
                scale = a
            else:
                ssq += (a / scale) * (a / scale)
    return scale * sqrt(ssq)


def _sign(magnitude: Float64, reference: Float64) -> Float64:
    return abs(magnitude) if reference >= 0 else -abs(magnitude)


def _lapy2(x: Float64, y: Float64) -> Float64:
    var a = abs(x)
    var b = abs(y)
    var w = a if a > b else b
    var z = b if a > b else a
    if z == 0 or w > 1.7976931348623157e308:
        return w
    return w * sqrt(1 + (z / w) * (z / w))


def _larfgp(n: Int, mut alpha: Float64, mut x: List[Float64], start: Int) -> Float64:
    """LAPACK DLARFGP: H (alpha; x) = (beta; 0) with beta >= 0; returns tau.

    x occupies x[start : start + n - 1] (unit stride) and is overwritten by v(2:n).
    """
    if n <= 0:
        return 0
    var xnorm = _nrm2(x, start, n - 1)
    var tau: Float64
    if xnorm <= _PRECISION * abs(alpha):
        if alpha >= 0:
            tau = 0
        else:
            tau = 2
            for j in range(n - 1):
                x[start + j] = 0
            alpha = -alpha
        return tau
    var beta = _sign(_lapy2(alpha, xnorm), alpha)
    var smlnum = _SAFE_MIN / _EPS
    var knt = 0
    if abs(beta) < smlnum:
        var bignum = 1 / smlnum
        while True:
            knt += 1
            for j in range(n - 1):
                x[start + j] *= bignum
            beta *= bignum
            alpha *= bignum
            if not (abs(beta) < smlnum and knt < 20):
                break
        xnorm = _nrm2(x, start, n - 1)
        beta = _sign(_lapy2(alpha, xnorm), alpha)
    var savealpha = alpha
    alpha = alpha + beta
    if beta < 0:
        beta = -beta
        tau = -alpha / beta
    else:
        alpha = xnorm * (xnorm / alpha)
        tau = alpha / beta
        alpha = -alpha
    if abs(tau) <= smlnum:
        if savealpha >= 0:
            tau = 0
        else:
            tau = 2
            for j in range(n - 1):
                x[start + j] = 0
            beta = -savealpha
    else:
        var inverse = 1 / alpha
        for j in range(n - 1):
            x[start + j] *= inverse
    for _ in range(knt):
        beta *= smlnum
    alpha = beta
    return tau


def _larf_column(count: Int, v: List[Float64], v_start: Int, tau: Float64, mut c: List[Float64], c_start: Int):
    """LAPACK DLARF('L', count, 1): c := (I - tau v v^T) c for one column."""
    if tau == 0:
        return
    var w = Float64(0)
    for i in range(count):
        w += v[v_start + i] * c[c_start + i]
    var scale = tau * w
    for i in range(count):
        c[c_start + i] -= scale * v[v_start + i]


def _larf_within(count: Int, mut a: List[Float64], v_start: Int, tau: Float64, c_start: Int):
    """DLARF for a vector and target column stored in the same workspace."""
    if tau == 0:
        return
    var w = Float64(0)
    for i in range(count):
        w += a[v_start + i] * a[c_start + i]
    var scale = tau * w
    for i in range(count):
        a[c_start + i] -= scale * a[v_start + i]


@fieldwise_init
struct _Rotation(Copyable, Movable):
    var cs: Float64
    var sn: Float64
    var r: Float64


def _lartgp(f: Float64, g: Float64) -> _Rotation:
    """LAPACK DLARTGP: plane rotation with nonnegative r."""
    if g == 0:
        return _Rotation(_sign(1, f), 0, abs(f))
    if f == 0:
        return _Rotation(0, _sign(1, g), abs(g))
    # safmn2 = base ** int(log(safmin / eps) / log(base) / 2) = 2 ** -511.
    var safmn2 = 1.4916681462400413e-154
    var safmx2 = 1 / safmn2
    var f1 = f
    var g1 = g
    var scale = abs(f1) if abs(f1) > abs(g1) else abs(g1)
    var r: Float64
    var cs: Float64
    var sn: Float64
    if scale >= safmx2:
        var count = 0
        while True:
            count += 1
            f1 *= safmn2
            g1 *= safmn2
            scale = abs(f1) if abs(f1) > abs(g1) else abs(g1)
            if not (scale >= safmx2 and count < 20):
                break
        r = sqrt(f1 * f1 + g1 * g1)
        cs = f1 / r
        sn = g1 / r
        for _ in range(count):
            r *= safmx2
    elif scale <= safmn2:
        var count = 0
        while True:
            count += 1
            f1 *= safmx2
            g1 *= safmx2
            scale = abs(f1) if abs(f1) > abs(g1) else abs(g1)
            if not (scale <= safmn2):
                break
        r = sqrt(f1 * f1 + g1 * g1)
        cs = f1 / r
        sn = g1 / r
        for _ in range(count):
            r *= safmn2
    else:
        r = sqrt(f1 * f1 + g1 * g1)
        cs = f1 / r
        sn = g1 / r
    if r < 0:
        return _Rotation(-cs, -sn, -r)
    return _Rotation(cs, sn, r)


def nnls[
    dtype: DType
](A: NDArray[dtype], b: NDArray[dtype], max_iterations: Optional[Int] = None) raises -> NNLSResult[dtype]:
    """Solve argmin_x ||A x - b||_2 with x >= 0 (Lawson-Hanson active set).

    A is (m, n), b is (m,) or (m, 1); both may be strided views and must be
    finite. Work is done in Float64 on an internal column-major copy (SciPy
    casts to float64 too); x is returned in the input dtype. The default
    iteration budget is 3 * n, matching SciPy. n == 0 returns an empty x and
    ||b||. Raises Error for invalid shapes or nonfinite input; an exhausted budget
    is reported through `status == 3`, not raised.
    """
    comptime assert dtype == DType.float32 or dtype == DType.float64, "expected Float32 or Float64"
    if A.ndim != 2:
        raise Error(String("ValueError: nnls expects a 2-D A, got rank ", A.ndim))
    if b.ndim != 1 and not (b.ndim == 2 and b.shape[1] == 1):
        raise Error("ValueError: nnls expects b with shape (m,) or (m, 1)")
    var m = A.shape[0]
    var n = A.shape[1]
    if b.shape[0] != m:
        raise Error(String("ValueError: nnls: A has ", m, " rows but b has ", b.shape[0]))
    var maxiter = 3 * n
    if max_iterations:
        maxiter = max_iterations.value()
        if maxiter < 0:
            raise Error("ValueError: nnls max_iterations must be nonnegative")
        if maxiter == 0:
            maxiter = 3 * n  # SciPy: `if not maxiter: maxiter = 3*n`
    var a = List[Float64](length=m * n, fill=0)
    var row_stride = Int(A.strides[0])
    var col_stride = Int(A.strides[1])
    for i in range(m):
        for j in range(n):
            var value = Float64(A.unsafe_get(i * row_stride + j * col_stride))
            if not isfinite(value):
                raise Error(String("ValueError: nnls: A contains NaN or infinity at [", i, ", ", j, "]"))
            a[i + j * m] = value
    var bb = List[Float64](length=m, fill=0)
    var b_stride = Int(b.strides[0])
    for i in range(m):
        var value = Float64(b.unsafe_get(i * b_stride))
        if not isfinite(value):
            raise Error(String("ValueError: nnls: b contains NaN or infinity at index ", i))
        bb[i] = value
    var result = zeros[dtype](Shape(n))
    if n == 0:
        return NNLSResult[dtype](result^, _nrm2(bb, 0, m), 0, 1)
    if m == 0:
        return NNLSResult[dtype](result^, 0, 0, 2)
    var x = List[Float64](length=n, fill=0)
    var w = List[Float64](length=n, fill=0)
    var zz = List[Float64](length=m, fill=0)
    var indices = List[Int](length=n, fill=0)
    for i in range(n):
        indices[i] = i
    var info = 1
    var indz = 0
    var iteration = 0
    var iz = 0
    var izmax = 0
    var j = 0
    var jj = 0
    var tau = Float64(0)
    var pivot = Float64(1)
    var limit = m if m < n else n
    var terminated = False
    while indz < limit and not terminated:
        for i in range(indz, n):
            var column = indices[i]
            var total = Float64(0)
            for r in range(indz, m):
                total += a[r + column * m] * bb[r]
            w[column] = total
        var selected = False
        while True:
            var wmax = Float64(0)
            for k in range(indz, n):
                var column = indices[k]
                if w[column] > wmax:
                    wmax = w[column]
                    izmax = k
            if wmax <= 0:
                terminated = True
                break
            iz = izmax
            j = indices[iz]
            pivot = a[indz + j * m]
            tau = _larfgp(m - indz, pivot, a, indz + 1 + j * m)
            var unorm = _nrm2(a, j * m, indz) if indz > 0 else Float64(0)
            var spacing = nextafter(unorm, 2 * unorm) - unorm if unorm > 0 else Float64(0)
            if abs(pivot) > 100.0 * spacing:
                for i in range(m):
                    zz[i] = bb[i]
                var pivot2 = a[indz + j * m]
                a[indz + j * m] = 1
                _larf_column(m - indz, a, indz + j * m, tau, zz, indz)
                var ztest = zz[indz] / pivot
                if ztest > 0:
                    selected = True
                    break
                a[indz + j * m] = pivot2
            w[j] = 0
        if not selected:
            break
        for i in range(m):
            bb[i] = zz[i]
        indices[iz] = indices[indz]
        indices[indz] = j
        indz += 1
        if indz < n:
            var count = m - indz + 1
            for k in range(indz, n):
                var column = indices[k]
                _larf_within(count, a, indz - 1 + j * m, tau, indz - 1 + column * m)
        a[indz - 1 + j * m] = pivot
        if indz < m:
            for i in range(indz, m):
                a[j * m + i] = 0
        w[j] = 0
        for k in range(indz):
            var ip = indz - 1 - k
            if k != 0:
                for i in range(ip + 1):
                    zz[i] = zz[i] - a[i + jj * m] * zz[ip + 1]
            jj = indices[ip]
            zz[ip] = zz[ip] / a[ip + jj * m]
        while True:
            iteration += 1
            if iteration >= maxiter:
                info = 3
                terminated = True
                break
            var alpha = Float64(2)
            for ip in range(indz):
                var k = indices[ip]
                if zz[ip] <= 0:
                    var t = -x[k] / (zz[ip] - x[k])
                    if alpha > t:
                        alpha = t
                        jj = ip
            if alpha == 2:
                break
            for ip in range(indz):
                var k = indices[ip]
                x[k] = x[k] + alpha * (zz[ip] - x[k])
            var i = indices[jj]
            while True:
                x[i] = 0
                if jj != indz - 1:
                    jj += 1
                    for jcol in range(jj, indz):
                        var ii = indices[jcol]
                        indices[jcol - 1] = ii
                        var rotation = _lartgp(a[jcol - 1 + ii * m], a[jcol + ii * m])
                        a[jcol - 1 + ii * m] = rotation.r
                        a[jcol + ii * m] = 0
                        var cc = rotation.cs
                        var ss = rotation.sn
                        for k in range(n):
                            if k != ii:
                                var tmp = a[jcol - 1 + k * m]
                                a[jcol - 1 + k * m] = cc * tmp + ss * a[jcol + k * m]
                                a[jcol + k * m] = -ss * tmp + cc * a[jcol + k * m]
                        var tmp = bb[jcol - 1]
                        bb[jcol - 1] = cc * tmp + ss * bb[jcol]
                        bb[jcol] = -ss * tmp + cc * bb[jcol]
                indz -= 1
                indices[indz] = i
                var nobreak = False
                jj = 0
                while jj < indz:
                    i = indices[jj]
                    if x[i] <= 0:
                        break
                    if jj == indz - 1:
                        nobreak = True
                    jj += 1
                if nobreak or indz == 0:
                    # indz == 0 is vacuously feasible; the C reference would
                    # index indices[-1] here (unreachable in exact arithmetic).
                    break
            for r in range(m):
                zz[r] = bb[r]
            for k in range(indz):
                var ip = indz - 1 - k
                if k != 0:
                    for r in range(ip + 1):
                        zz[r] = zz[r] - a[r + jj * m] * zz[ip + 1]
                jj = indices[ip]
                zz[ip] = zz[ip] / a[ip + jj * m]
        if terminated:
            break
        for k in range(indz):
            x[indices[k]] = zz[k]
    var rnorm: Float64
    if indz < m:
        rnorm = _nrm2(bb, indz, m - indz)
    else:
        rnorm = 0
    for i in range(n):
        result.unsafe_set(i, x[i].cast[dtype]())
    return NNLSResult[dtype](result^, rnorm, iteration, info)
