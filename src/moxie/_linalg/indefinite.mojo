"""Scalar Bunch–Parlett symmetric complete-pivoting LDL.T factors."""
from numojo import NDArray, Shape, zeros
from std.math import abs, isfinite
from ._math import log
from ._determinant import SignedLogDet
from ._storage import NumericalError, square_order, check_triangle, rhs_columns, check_rhs_finite
from ._spectral import get, put, identity


def _swap(mut a: NDArray[DType.float64], mut l: NDArray[DType.float64], mut permutation: List[Int], p: Int, q: Int, done: Int) raises NumericalError:
    if p == q:
        return
    var n = a.shape[0]
    for i in range(n):
        var tmp = get(a, p, i)
        put(a, p, i, get(a, q, i))
        put(a, q, i, tmp)
    for i in range(n):
        var tmp = get(a, i, p)
        put(a, i, p, get(a, i, q))
        put(a, i, q, tmp)
    for i in range(done):
        var tmp = get(l, p, i)
        put(l, p, i, get(l, q, i))
        put(l, q, i, tmp)
    var old = permutation[p]
    permutation[p] = permutation[q]
    permutation[q] = old


@fieldwise_init
struct IndefiniteFactor[dtype: DType](Copyable, Movable):
    var _l: NDArray[Self.dtype]
    var _d: NDArray[Self.dtype]
    var _permutation: List[Int]
    var _blocks: List[Int]
    var _singular_index: Int

    def order(self) raises NumericalError -> Int:
        return self._l.shape[0]

    def lower_factor(self) -> NDArray[Self.dtype]:
        return self._l.copy()

    def diagonal_factor(self) -> NDArray[Self.dtype]:
        return self._d.copy()

    def permutation(self) -> List[Int]:
        return self._permutation.copy()

    def blocks(self) -> List[Int]:
        return self._blocks.copy()

    def singular_index(self) -> Int:
        return self._singular_index

    def is_singular(self) -> Bool:
        return self._singular_index >= 0

    def slogdet(self) raises NumericalError -> SignedLogDet:
        if self.is_singular():
            return SignedLogDet(0, log(Float64(0)))
        var n = self.order()
        var sign = 1
        var total: Float64 = 0
        var k = 0
        while k < n:
            if self._blocks[k] == 1:
                var diagonal = get(self._d, k, k)
                if diagonal < 0:
                    sign = -sign
                total += log(abs(diagonal))
                k += 1
            else:
                var aa = get(self._d, k, k)
                var bb = get(self._d, k + 1, k)
                var cc = get(self._d, k + 1, k + 1)
                var scale = max(abs(aa), max(abs(bb), abs(cc)))
                var determinant = (aa / scale) * (cc / scale) - (bb / scale) ** 2
                if determinant < 0:
                    sign = -sign
                total += 2 * log(scale) + log(abs(determinant))
                k += 2
        return SignedLogDet(sign, total)

    def solve(self, b: NDArray[Self.dtype]) raises NumericalError -> NDArray[Self.dtype]:
        var n = self.order()
        var cols = rhs_columns(b, n, "IndefiniteFactor.solve")
        check_rhs_finite(b, "IndefiniteFactor.solve")
        if self.is_singular():
            raise NumericalError("singular", "IndefiniteFactor.solve", self._singular_index)
        var work = zeros[DType.float64](Shape(n, cols))
        var stride = Int(b.strides[1]) if b.ndim == 2 else 0
        # Permute and solve L Y = P.T B.
        for i in range(n):
            for c in range(cols):
                var value = Float64(b.unsafe_get(self._permutation[i] * Int(b.strides[0]) + c * stride))
                for j in range(i):
                    value -= get(self._l, i, j) * get(work, j, c)
                put(work, i, c, value)
        var k = 0
        while k < n:
            if self._blocks[k] == 1:
                var diagonal = get(self._d, k, k)
                for c in range(cols):
                    put(work, k, c, get(work, k, c) / diagonal)
                k += 1
            else:
                var aa = get(self._d, k, k)
                var bb = get(self._d, k + 1, k)
                var cc = get(self._d, k + 1, k + 1)
                var scale = max(abs(aa), max(abs(bb), abs(cc)))
                aa /= scale
                bb /= scale
                cc /= scale
                var determinant = aa * cc - bb * bb
                for c in range(cols):
                    var x = get(work, k, c)
                    var y = get(work, k + 1, c)
                    var rhs_scale = max(abs(x), abs(y))
                    if rhs_scale == 0:
                        continue
                    x /= rhs_scale
                    y /= rhs_scale
                    var first = (cc * x - bb * y) / determinant
                    var second = (aa * y - bb * x) / determinant
                    var ratio = rhs_scale / scale
                    first = first * ratio if isfinite(ratio) and ratio != 0 else (first * rhs_scale) / scale
                    second = second * ratio if isfinite(ratio) and ratio != 0 else (second * rhs_scale) / scale
                    put(work, k, c, first)
                    put(work, k + 1, c, second)
                k += 2
        # Solve L.T Z = Y, then unpermute X = P Z.
        var result = zeros[Self.dtype](Shape(n) if b.ndim == 1 else Shape(n, cols))
        for reverse in range(n):
            var i = n - reverse - 1
            for c in range(cols):
                var value = get(work, i, c)
                for j in range(i + 1, n):
                    value -= get(self._l, j, i) * get(work, j, c)
                put(work, i, c, value)
                var output = SIMD[Self.dtype, 1](value)
                if not isfinite(output):
                    raise NumericalError("nonfinite_output", "IndefiniteFactor.solve", i)
                result.unsafe_set(self._permutation[i] * cols + c, output)
        return result^


def symmetric_indefinite[dtype: DType](a: NDArray[dtype], *, lower: Bool = True) raises NumericalError -> IndefiniteFactor[dtype]:
    var n = square_order(a, "symmetric_indefinite")
    check_triangle(a, lower, False, "symmetric_indefinite")
    var work = zeros[DType.float64](Shape(n, n))
    var l = identity(n, n)
    var d = zeros[dtype](Shape(n, n))
    var permutation = List[Int]()
    var blocks = List[Int]()
    for i in range(n):
        permutation.append(i)
        blocks.append(1)
        for j in range(i + 1):
            var value = get(a, i, j) if lower else get(a, j, i)
            put(work, i, j, value)
            put(work, j, i, value)
    var singular = -1
    var k = 0
    while k < n:
        var diagonal: Float64 = 0
        var off: Float64 = 0
        var pivot = k
        var row = k
        var col = k
        for i in range(k, n):
            if abs(get(work, i, i)) > diagonal:
                diagonal = abs(get(work, i, i))
                pivot = i
            for j in range(k, i):
                if abs(get(work, i, j)) > off:
                    off = abs(get(work, i, j))
                    row = i
                    col = j
        if max(diagonal, off) == 0:
            singular = k
            break # The entire remaining Schur complement is exactly zero.
        if diagonal >= 0.6403882032022076 * off:
            _swap(work, l, permutation, k, pivot, k)
            var value = get(work, k, k)
            put(d, k, k, value)
            if get(d, k, k) == 0:
                raise NumericalError("nonfinite_output", "indefinite_pivot_underflow", k)
            for i in range(k + 1, n):
                put(l, i, k, get(work, i, k) / value)
            for i in range(k + 1, n):
                for j in range(k + 1, i + 1):
                    var updated = get(work, i, j) - get(l, i, k) * get(work, j, k)
                    put(work, i, j, updated)
                    put(work, j, i, updated)
            k += 1
        else:
            # col < row, so moving col to k cannot move row.
            _swap(work, l, permutation, k, col, k)
            _swap(work, l, permutation, k + 1, row, k)
            blocks[k] = 2
            blocks[k + 1] = 0
            var aa = get(work, k, k)
            var bb = get(work, k + 1, k)
            var cc = get(work, k + 1, k + 1)
            put(d, k, k, aa)
            put(d, k + 1, k, bb)
            put(d, k, k + 1, bb)
            put(d, k + 1, k + 1, cc)
            if get(d, k + 1, k) == 0:
                raise NumericalError("nonfinite_output", "indefinite_pivot_underflow", k)
            var scale = abs(bb) # largest off-diagonal; diagonals < alpha*scale
            aa /= scale
            bb /= scale
            cc /= scale
            var determinant = aa * cc - bb * bb
            for i in range(k + 2, n):
                var x = get(work, i, k) / scale
                var y = get(work, i, k + 1) / scale
                put(l, i, k, (cc * x - bb * y) / determinant)
                put(l, i, k + 1, (aa * y - bb * x) / determinant)
            for i in range(k + 2, n):
                for j in range(k + 2, i + 1):
                    var updated = get(work, i, j) - get(l, i, k) * get(work, j, k) - get(l, i, k + 1) * get(work, j, k + 1)
                    put(work, i, j, updated)
                    put(work, j, i, updated)
            k += 2
    var output = zeros[dtype](Shape(n, n))
    for i in range(n):
        for j in range(i + 1):
            put(output, i, j, get(l, i, j))
    return IndefiniteFactor[dtype](output^, d^, permutation^, blocks^, singular)


def symmetric_slogdet[dtype: DType](a: NDArray[dtype], *, lower: Bool = True) raises NumericalError -> SignedLogDet:
    var factor = symmetric_indefinite(a, lower=lower)
    return factor.slogdet()
