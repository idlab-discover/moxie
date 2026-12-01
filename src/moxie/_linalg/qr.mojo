"""Column-pivoted Householder QR (Businger–Golub, recomputed norms)."""
from numojo import NDArray, Shape, zeros
from std.math import sqrt, abs
from ._storage import NumericalError
from ._spectral import matrix, get, put, norm, identity, orthogonal, cutoff


@fieldwise_init
struct QRFactor[dtype: DType](Copyable, Movable):
    var _q: NDArray[Self.dtype]
    var _r: NDArray[Self.dtype]
    var _permutation: List[Int]

    def q(self) -> NDArray[Self.dtype]:
        return self._q.copy()

    def r(self) -> NDArray[Self.dtype]:
        return self._r.copy()

    def permutation(self) -> List[Int]:
        return self._permutation.copy()

    def rows(self) raises NumericalError -> Int:
        return self._q.shape[0]

    def columns(self) raises NumericalError -> Int:
        return self._r.shape[1]

    def rank(self, *, rtol: Float64, atol: Float64) raises NumericalError -> Int:
        var largest: Float64 = 0
        for i in range(self._r.shape[0]):
            largest = max(largest, abs(get(self._r, i, i)))
        var threshold = cutoff(largest, rtol, atol)
        var result = 0
        for i in range(self._r.shape[0]):
            if abs(get(self._r, i, i)) > threshold:
                result += 1
        return result


def qr[dtype: DType](a: NDArray[dtype]) raises NumericalError -> QRFactor[dtype]:
    matrix(a)
    var m = a.shape[0]
    var n = a.shape[1]
    var k = min(m, n)
    var work = zeros[DType.float64](Shape(m, n))
    var reflectors = zeros[DType.float64](Shape(m, k))
    var permutation = List[Int]()
    for j in range(n):
        permutation.append(j)
        for i in range(m):
            put(work, i, j, get(a, i, j))
    for j in range(k):
        var pivot = j
        var largest: Float64 = -1
        for c in range(j, n):
            var length = norm(work, c, j)
            if length > largest:
                largest = length
                pivot = c
        var old = permutation[j]
        permutation[j] = permutation[pivot]
        permutation[pivot] = old
        for i in range(m):
            var tmp = get(work, i, j)
            put(work, i, j, get(work, i, pivot))
            put(work, i, pivot, tmp)
        if largest == 0:
            continue
        for i in range(j, m):
            put(reflectors, i, j, get(work, i, j) / largest)
        var first = get(reflectors, j, j)
        put(reflectors, j, j, first + (1.0 if first >= 0 else -1.0))
        var length = norm(reflectors, j, j)
        for i in range(j, m):
            put(reflectors, i, j, get(reflectors, i, j) / length)
        for c in range(j, n):
            # Scale each application, avoiding intermediate 2*dot overflow.
            var scale: Float64 = 0
            for i in range(j, m):
                scale = max(scale, abs(get(work, i, c)))
            if scale == 0:
                continue
            var dot: Float64 = 0
            for i in range(j, m):
                dot += get(reflectors, i, j) * (get(work, i, c) / scale)
            for i in range(j, m):
                put(work, i, c, (get(work, i, c) / scale - 2 * get(reflectors, i, j) * dot) * scale)
        for i in range(j + 1, m):
            put(work, i, j, 0)
    var qwork = identity(m, k)
    for back in range(k):
        var j = k - 1 - back
        for c in range(k):
            var dot: Float64 = 0
            for i in range(j, m):
                dot += get(reflectors, i, j) * get(qwork, i, c)
            for i in range(j, m):
                put(qwork, i, c, get(qwork, i, c) - 2 * get(reflectors, i, j) * dot)
    var q = zeros[dtype](Shape(m, k))
    var r = zeros[dtype](Shape(k, n))
    for i in range(m):
        for j in range(k):
            put(q, i, j, get(qwork, i, j))
    for i in range(k):
        for j in range(i, n):
            put(r, i, j, get(work, i, j))
    orthogonal(q)
    return QRFactor[dtype](q^, r^, permutation^)
