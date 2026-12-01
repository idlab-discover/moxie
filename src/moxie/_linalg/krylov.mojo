# LSQR and CG translated from SciPy 1.18.1 scipy/sparse/linalg/_isolve/lsqr.py
# and iterative.py (BSD-3-Clause, Copyright (c) 2001-2002 Enthought, Inc.
# 2003, SciPy Developers). LSQR: C. C. Paige and M. A. Saunders, ACM TOMS 8(1)
# 1982. CG: Hestenes and Stiefel 1952.
"""Matrix-free Krylov solvers: conjugate gradients and damped LSQR.

Both solvers work in Float64 on rank-1 `NDArray[DType.float64]` vectors and
reach the matrix only through a `LinearOperator`. The iteration sequences,
stopping tests and returned diagnostics follow SciPy's `cg` and `lsqr`
statement by statement, so iteration counts agree with SciPy up to rounding.
"""
from numojo import NDArray, Shape, zeros
from std.math import abs, sqrt, isfinite
from ._storage import NumericalError, check_dtype, entry


comptime _EPS = 2.220446049250313e-16


trait LinearOperator(Movable):
    """A real (rows x columns) operator applied to Float64 vectors.

    `matvec` maps (columns,) to (rows,); `rmatvec` applies the transpose,
    (rows,) to (columns,). Implementations must fill every output entry and must
    not retain references to either argument.
    """

    def rows(self) -> Int:
        ...

    def columns(self) -> Int:
        ...

    def matvec(self, x: NDArray[DType.float64], mut y: NDArray[DType.float64]) raises:
        ...

    def rmatvec(self, x: NDArray[DType.float64], mut y: NDArray[DType.float64]) raises:
        ...


struct DenseOperator(LinearOperator):
    """A dense matrix as a `LinearOperator`, stored as a compact Float64 copy."""

    var _a: NDArray[DType.float64]
    var _m: Int
    var _n: Int

    def __init__[dtype: DType](out self, a: NDArray[dtype]) raises NumericalError:
        check_dtype[dtype]()
        if a.ndim != 2:
            raise NumericalError("shape", "DenseOperator", -1)
        self._m = a.shape[0]
        self._n = a.shape[1]
        self._a = zeros[DType.float64](Shape(self._m * self._n))
        for i in range(self._m):
            for j in range(self._n):
                var value = Float64(entry(a, i, j))
                if not isfinite(value):
                    raise NumericalError("nonfinite_input", "DenseOperator", i)
                self._a.unsafe_set(i * self._n + j, value)

    def rows(self) -> Int:
        return self._m

    def columns(self) -> Int:
        return self._n

    def matvec(self, x: NDArray[DType.float64], mut y: NDArray[DType.float64]) raises:
        for i in range(self._m):
            var total = Float64(0)
            var row = i * self._n
            for j in range(self._n):
                total += self._a.unsafe_get(row + j) * x.unsafe_get(j)
            y.unsafe_set(i, total)

    def rmatvec(self, x: NDArray[DType.float64], mut y: NDArray[DType.float64]) raises:
        for j in range(self._n):
            y.unsafe_set(j, 0)
        for i in range(self._m):
            var xi = x.unsafe_get(i)
            var row = i * self._n
            for j in range(self._n):
                y.unsafe_set(j, y.unsafe_get(j) + self._a.unsafe_get(row + j) * xi)


@fieldwise_init
struct CGResult(Movable):
    """`info` follows SciPy: 0 converged, otherwise the exhausted iteration limit."""

    var solution: NDArray[DType.float64]
    var info: Int
    var iterations: Int


@fieldwise_init
struct LSQRResult(Movable):
    """SciPy `lsqr` outputs (without `var`); `istop` codes 0-7 as documented there."""

    var solution: NDArray[DType.float64]
    var istop: Int
    var iterations: Int
    var r1norm: Float64
    var r2norm: Float64
    var anorm: Float64
    var acond: Float64
    var arnorm: Float64
    var xnorm: Float64


def _norm(x: NDArray[DType.float64], n: Int) -> Float64:
    var total = Float64(0)
    for i in range(n):
        var v = x.unsafe_get(i)
        total += v * v
    return sqrt(total)


def _dot(x: NDArray[DType.float64], y: NDArray[DType.float64], n: Int) -> Float64:
    var total = Float64(0)
    for i in range(n):
        total += x.unsafe_get(i) * y.unsafe_get(i)
    return total


def _vector(b: NDArray[DType.float64], n: Int, operation: String) raises NumericalError -> NDArray[DType.float64]:
    if b.ndim != 1 or b.shape[0] != n:
        raise NumericalError("shape", operation, -1)
    var result = zeros[DType.float64](Shape(n))
    for i in range(n):
        var value = b.unsafe_get(i * Int(b.strides[0]))
        if not isfinite(value):
            raise NumericalError("nonfinite_input", operation, i)
        result.unsafe_set(i, value)
    return result^


def conjugate_gradient[
    O: LinearOperator
](
    op: O,
    b: NDArray[DType.float64],
    *,
    rtol: Float64 = 1e-5,
    atol: Float64 = 0.0,
    max_iterations: Optional[Int] = None,
) raises -> CGResult:
    """Solve A x = b for symmetric positive definite A (scipy.sparse.linalg.cg, x0=0).

    Stops when ||r|| < max(atol, rtol * ||b||), checked before each iteration.
    The default limit is 10 * n. Raises on invalid shape/tolerances, nonfinite
    input or a nonfinite iterate (e.g. an indefinite operator).
    """
    var n = op.rows()
    if op.columns() != n:
        raise Error("NumericalError: shape in conjugate_gradient (operator must be square)")
    if not isfinite(rtol) or not isfinite(atol) or rtol < 0 or atol < 0:
        raise Error("NumericalError: invalid_tolerance in conjugate_gradient")
    var rhs: NDArray[DType.float64]
    try:
        rhs = _vector(b, n, "conjugate_gradient")
    except error:
        raise Error(String("NumericalError: ", error.kind, " in conjugate_gradient at ", error.index))
    var bnrm2 = _norm(rhs, n)
    var tolerance = atol if atol > rtol * bnrm2 else rtol * bnrm2
    if bnrm2 == 0:
        return CGResult(rhs^, 0, 0)
    var maxiter = 10 * n
    if max_iterations:
        maxiter = max_iterations.value()
        if maxiter < 0:
            raise Error("NumericalError: invalid_iterations in conjugate_gradient")
    var x = zeros[DType.float64](Shape(n))
    var r = rhs.copy()
    var p = zeros[DType.float64](Shape(n))
    var q = zeros[DType.float64](Shape(n))
    var rho_prev = Float64(0)
    for iteration in range(maxiter):
        if _norm(r, n) < tolerance:
            return CGResult(x^, 0, iteration)
        var rho_cur = _dot(r, r, n)
        if iteration > 0:
            var beta = rho_cur / rho_prev
            for i in range(n):
                p.unsafe_set(i, p.unsafe_get(i) * beta + r.unsafe_get(i))
        else:
            for i in range(n):
                p.unsafe_set(i, r.unsafe_get(i))
        op.matvec(p, q)
        var alpha = rho_cur / _dot(p, q, n)
        if not isfinite(alpha):
            raise Error(String("NumericalError: nonfinite_output in conjugate_gradient at iteration ", iteration))
        for i in range(n):
            x.unsafe_set(i, x.unsafe_get(i) + alpha * p.unsafe_get(i))
            r.unsafe_set(i, r.unsafe_get(i) - alpha * q.unsafe_get(i))
        rho_prev = rho_cur
    return CGResult(x^, maxiter, maxiter)


@fieldwise_init
struct _Ortho(Copyable, Movable):
    var c: Float64
    var s: Float64
    var r: Float64


def _sign(x: Float64) -> Float64:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def _sym_ortho(a: Float64, b: Float64) -> _Ortho:
    """SciPy `_sym_ortho`: stable Givens rotation (c, s, r) with [c s; -s c] [a; b] = [r; 0]."""
    if b == 0:
        return _Ortho(_sign(a), 0, abs(a))
    if a == 0:
        return _Ortho(0, _sign(b), abs(b))
    if abs(b) > abs(a):
        var tau = a / b
        var s = _sign(b) / sqrt(1 + tau * tau)
        return _Ortho(s * tau, s, b / s)
    var tau = b / a
    var c = _sign(a) / sqrt(1 + tau * tau)
    return _Ortho(c, c * tau, a / c)


def lsqr[
    O: LinearOperator
](
    op: O,
    b: NDArray[DType.float64],
    *,
    damp: Float64 = 0.0,
    atol: Float64 = 1e-6,
    btol: Float64 = 1e-6,
    conlim: Float64 = 1e8,
    iteration_limit: Optional[Int] = None,
) raises -> LSQRResult:
    """Minimize ||A x - b||^2 + damp^2 ||x||^2 (scipy.sparse.linalg.lsqr, x0=0).

    The default iteration limit is 2 * columns. Stopping tests and `istop`
    codes follow SciPy exactly (1/2 tolerance tests, 3 condition limit, 4-6
    machine-precision tests, 7 iteration limit, 0 exact zero solution).
    """
    var m = op.rows()
    var n = op.columns()
    if not isfinite(damp) or damp < 0 or not isfinite(atol) or atol < 0 or not isfinite(btol) or btol < 0 or not (conlim >= 0):
        raise Error("NumericalError: invalid_tolerance in lsqr")
    var u: NDArray[DType.float64]
    try:
        u = _vector(b, m, "lsqr")
    except error:
        raise Error(String("NumericalError: ", error.kind, " in lsqr at ", error.index))
    var iter_lim = 2 * n
    if iteration_limit:
        iter_lim = iteration_limit.value()
        if iter_lim < 0:
            raise Error("NumericalError: invalid_iterations in lsqr")
    var itn = 0
    var istop = 0
    var ctol = Float64(0)
    if conlim > 0:
        ctol = 1 / conlim
    var anorm = Float64(0)
    var acond = Float64(0)
    var dampsq = damp * damp
    var ddnorm = Float64(0)
    var res2 = Float64(0)
    var xnorm = Float64(0)
    var xxnorm = Float64(0)
    var z = Float64(0)
    var cs2 = Float64(-1)
    var sn2 = Float64(0)
    var bnorm = _norm(u, m)
    var x = zeros[DType.float64](Shape(n))
    var beta = bnorm
    var v = zeros[DType.float64](Shape(n))
    var alfa = Float64(0)
    if beta > 0:
        for i in range(m):
            u.unsafe_set(i, (1 / beta) * u.unsafe_get(i))
        op.rmatvec(u, v)
        alfa = _norm(v, n)
    if alfa > 0:
        for i in range(n):
            v.unsafe_set(i, (1 / alfa) * v.unsafe_get(i))
    var w = v.copy()
    var rhobar = alfa
    var phibar = beta
    var rnorm = beta
    var r1norm = rnorm
    var r2norm = rnorm
    var arnorm = alfa * beta
    if arnorm == 0:
        return LSQRResult(x^, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm)
    var Av = zeros[DType.float64](Shape(m))
    var Atu = zeros[DType.float64](Shape(n))
    while itn < iter_lim:
        itn += 1
        op.matvec(v, Av)
        for i in range(m):
            u.unsafe_set(i, Av.unsafe_get(i) - alfa * u.unsafe_get(i))
        beta = _norm(u, m)
        if beta > 0:
            for i in range(m):
                u.unsafe_set(i, (1 / beta) * u.unsafe_get(i))
            anorm = sqrt(anorm * anorm + alfa * alfa + beta * beta + dampsq)
            op.rmatvec(u, Atu)
            for i in range(n):
                v.unsafe_set(i, Atu.unsafe_get(i) - beta * v.unsafe_get(i))
            alfa = _norm(v, n)
            if alfa > 0:
                for i in range(n):
                    v.unsafe_set(i, (1 / alfa) * v.unsafe_get(i))
        var rhobar1: Float64
        var psi: Float64
        if damp > 0:
            rhobar1 = sqrt(rhobar * rhobar + dampsq)
            var cs1 = rhobar / rhobar1
            var sn1 = damp / rhobar1
            psi = sn1 * phibar
            phibar = cs1 * phibar
        else:
            rhobar1 = rhobar
            psi = 0
        var rot = _sym_ortho(rhobar1, beta)
        var cs = rot.c
        var sn = rot.s
        var rho = rot.r
        var theta = sn * alfa
        rhobar = -cs * alfa
        var phi = cs * phibar
        phibar = sn * phibar
        var tau = sn * phi
        var t1 = phi / rho
        var t2 = -theta / rho
        var dk_norm_sq = Float64(0)
        for i in range(n):
            var wi = w.unsafe_get(i)
            var dk = (1 / rho) * wi
            dk_norm_sq += dk * dk
            x.unsafe_set(i, x.unsafe_get(i) + t1 * wi)
            w.unsafe_set(i, v.unsafe_get(i) + t2 * wi)
        ddnorm = ddnorm + dk_norm_sq
        var delta = sn2 * rho
        var gambar = -cs2 * rho
        var rhs = phi - delta * z
        var zbar = rhs / gambar
        xnorm = sqrt(xxnorm + zbar * zbar)
        var gamma = sqrt(gambar * gambar + theta * theta)
        cs2 = gambar / gamma
        sn2 = theta / gamma
        z = rhs / gamma
        xxnorm = xxnorm + z * z
        acond = anorm * sqrt(ddnorm)
        var res1 = phibar * phibar
        res2 = res2 + psi * psi
        rnorm = sqrt(res1 + res2)
        arnorm = alfa * abs(tau)
        if damp > 0:
            var r1sq = rnorm * rnorm - dampsq * xxnorm
            r1norm = sqrt(abs(r1sq))
            if r1sq < 0:
                r1norm = -r1norm
        else:
            r1norm = rnorm
        r2norm = rnorm
        var test1 = rnorm / bnorm
        var test2 = arnorm / (anorm * rnorm + _EPS)
        var test3 = 1 / (acond + _EPS)
        t1 = test1 / (1 + anorm * xnorm / bnorm)
        var rtol = btol + atol * anorm * xnorm / bnorm
        if itn >= iter_lim:
            istop = 7
        if 1 + test3 <= 1:
            istop = 6
        if 1 + test2 <= 1:
            istop = 5
        if 1 + t1 <= 1:
            istop = 4
        if test3 <= ctol:
            istop = 3
        if test2 <= atol:
            istop = 2
        if test1 <= rtol:
            istop = 1
        if istop != 0:
            break
    for i in range(n):
        if not isfinite(x.unsafe_get(i)):
            raise Error(String("NumericalError: nonfinite_output in lsqr at ", i))
    return LSQRResult(x^, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm)
