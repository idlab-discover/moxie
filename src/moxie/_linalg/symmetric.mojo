# The eigensolver adapts JAMA 1.0.3 tred2 and tql2 (MathWorks and NIST, public
# domain): https://math.nist.gov/javanumerics/jama/
"""Symmetric eigenfactors (Householder tridiagonalization + implicit QL) and signed pseudoinverses.

One engine serves `symmetric_eigh` (full spectrum, ascending) and
`leading_symmetric_eigenpairs` (top `count`, descending). It replaced a
cyclic Jacobi `symmetric_eigh`: on 21 matrices up to n=150 both agree with
`scipy.linalg.eigh` to 1e-14 relative, tred2/tql2 keeps orthogonality ~3x
tighter and runs 100-750x faster from n=20
(`docs/private/linalg/eigh-compare/`). Eigenvector signs are arbitrary, as in
LAPACK; callers that need a sign convention apply it themselves.
"""
from numojo import NDArray, Shape, zeros
from std.math import abs, sqrt, isfinite
from ._storage import NumericalError, square_order, check_triangle, entry
from ._spectral import get, put, orthogonal, cutoff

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


def _tridiagonalize(
    n: Int, mut vectors: NDArray[DType.float64],
    mut diag: List[Float64], mut off: List[Float64],
):
    """Reduce to tridiagonal form and accumulate Householder reflectors."""
    # Store the basis transposed so each Householder and QL update streams rows.
    var last = (n - 1) * n
    for j in range(n):
        diag[j] = vectors.unsafe_get(j * n + n - 1)
    for i in range(n - 1, 0, -1):
        var scale: Float64 = 0
        var norm_squared: Float64 = 0
        for k in range(i):
            scale += abs(diag[k])
        if scale == 0:
            off[i] = diag[i - 1]
            for j in range(i):
                diag[j] = vectors.unsafe_get(j * n + i - 1)
                vectors.unsafe_set(j * n + i, 0)
                vectors.unsafe_set(i * n + j, 0)
        else:
            for k in range(i):
                diag[k] /= scale
                norm_squared += diag[k] * diag[k]
            var tail = diag[i - 1]
            var reflected = sqrt(norm_squared)
            if tail > 0:
                reflected = -reflected
            off[i] = scale * reflected
            norm_squared -= tail * reflected
            diag[i - 1] = tail - reflected
            for j in range(i):
                off[j] = 0

            # Multiply the symmetric leading block by the reflector.
            for j in range(i):
                var u = diag[j]
                var row = j * n
                vectors.unsafe_set(i * n + j, u)
                var product = off[j] + vectors.unsafe_get(row + j) * u
                for k in range(j + 1, i):
                    var value = vectors.unsafe_get(row + k)
                    product += value * diag[k]
                    off[k] += value * u
                off[j] = product
            var correction: Float64 = 0
            for j in range(i):
                off[j] /= norm_squared
                correction += off[j] * diag[j]
            correction /= 2 * norm_squared
            for j in range(i):
                off[j] -= correction * diag[j]
            for j in range(i):
                var row = j * n
                var u = diag[j]
                var v = off[j]
                for k in range(j, i):
                    vectors.unsafe_set(
                        row + k, vectors.unsafe_get(row + k) - (u * off[k] + v * diag[k])
                    )
                diag[j] = vectors.unsafe_get(row + i - 1)
                vectors.unsafe_set(row + i, 0)
        diag[i] = norm_squared

    for i in range(n - 1):
        var reflector = (i + 1) * n
        vectors.unsafe_set(i * n + n - 1, vectors.unsafe_get(i * n + i))
        vectors.unsafe_set(i * n + i, 1)
        if diag[i + 1] != 0:
            for k in range(i + 1):
                diag[k] = vectors.unsafe_get(reflector + k) / diag[i + 1]
            for j in range(i + 1):
                var row = j * n
                var product: Float64 = 0
                for k in range(i + 1):
                    product += vectors.unsafe_get(reflector + k) * vectors.unsafe_get(row + k)
                for k in range(i + 1):
                    vectors.unsafe_set(row + k, vectors.unsafe_get(row + k) - product * diag[k])
        for k in range(i + 1):
            vectors.unsafe_set(reflector + k, 0)
    for j in range(n):
        diag[j] = vectors.unsafe_get(j * n + n - 1)
        vectors.unsafe_set(j * n + n - 1, 0)
    vectors.unsafe_set(last + n - 1, 1)
    for i in range(n - 1):
        off[i] = off[i + 1]
    off[n - 1] = 0


def _implicit_ql(
    n: Int, mut vectors: NDArray[DType.float64],
    mut diag: List[Float64], mut off: List[Float64], max_iterations: Int,
) -> Int:
    """Diagonalize the tridiagonal matrix with implicit shifts.

    Returns the most QL iterations any eigenvalue needed, or -1 when one
    needs more than `max_iterations`.
    """
    comptime eps = 2.220446049250313e-16
    var cumulative_shift: Float64 = 0
    var scale: Float64 = 0
    var most = 0
    for left in range(n):
        scale = max(scale, abs(diag[left]) + abs(off[left]))
        var threshold = eps * scale
        var right = left
        while right < n - 1 and abs(off[right]) > threshold:
            right += 1
        var iterations = 0
        while abs(off[left]) > threshold:
            iterations += 1
            if iterations > max_iterations:
                return -1
            most = max(most, iterations)
            var previous = diag[left]
            var half_gap = (diag[left + 1] - previous) * 0.5
            var coupling = off[left]
            var shift_scale = max(abs(half_gap), abs(coupling))
            var gap_scaled = half_gap / shift_scale
            var coupling_scaled = coupling / shift_scale
            var root = shift_scale * sqrt(gap_scaled * gap_scaled + coupling_scaled * coupling_scaled)
            if half_gap < 0 or (half_gap == 0 and coupling < 0):
                root = -root
            var next_diag = half_gap + root
            diag[left] = coupling * (coupling / next_diag)
            diag[left + 1] = next_diag
            var shift = previous - diag[left]
            for i in range(left + 2, n):
                diag[i] -= shift
            cumulative_shift += shift

            var bulge = diag[right]
            var cosine: Float64 = 1
            var previous_cosine: Float64 = 1
            var earlier_cosine: Float64 = 1
            var sine: Float64 = 0
            var previous_sine: Float64 = 0
            var next_off = off[left + 1]
            for i in range(right - 1, left - 1, -1):
                earlier_cosine = previous_cosine
                previous_cosine = cosine
                previous_sine = sine
                var rotated_off = cosine * off[i]
                var rotated_bulge = cosine * bulge
                var rotation_scale = max(abs(bulge), abs(off[i]))
                var length: Float64 = 0
                if rotation_scale == 0:
                    sine = 0
                    cosine = 1
                else:
                    var x = bulge / rotation_scale
                    var y = off[i] / rotation_scale
                    var norm = sqrt(x * x + y * y)
                    length = rotation_scale * norm
                    sine = y / norm
                    cosine = x / norm
                off[i + 1] = previous_sine * length
                bulge = cosine * diag[i] - sine * rotated_off
                diag[i + 1] = rotated_bulge + sine * (cosine * rotated_off + sine * diag[i])
                var first = i * n
                var second = first + n
                for k in range(n):
                    var x = vectors.unsafe_get(first + k)
                    var y = vectors.unsafe_get(second + k)
                    vectors.unsafe_set(second + k, sine * x + cosine * y)
                    vectors.unsafe_set(first + k, cosine * x - sine * y)
            bulge = -sine * previous_sine * earlier_cosine * next_off * (off[left] / next_diag)
            off[left] = sine * bulge
            diag[left] = cosine * bulge
        diag[left] += cumulative_shift
        off[left] = 0
    return most


def _decompose[dtype: DType](
    a: NDArray[dtype], n: Int, lower: Bool, max_iterations: Int,
    mut vectors: NDArray[DType.float64], mut diag: List[Float64],
) raises NumericalError -> Tuple[Int, Float64]:
    """Fill the transposed Float64 basis from one triangle, scaled by its largest
    magnitude, and diagonalize. Returns (QL iterations or -1, scale)."""
    if n == 0:
        return (0, 0.0)
    var scale: Float64 = 0
    for i in range(n):
        for j in range(i + 1):
            var value = Float64(entry(a, i, j) if lower else entry(a, j, i))
            scale = max(scale, abs(value))
            vectors.unsafe_set(j * n + i, value)
    if scale != 0:
        for i in range(vectors.size):
            vectors.unsafe_set(i, vectors.unsafe_get(i) / scale)
    var off = List[Float64](length=n, fill=0)
    _tridiagonalize(n, vectors, diag, off)
    return (_implicit_ql(n, vectors, diag, off, max_iterations), scale)


def symmetric_eigh[dtype: DType](a: NDArray[dtype], *, lower: Bool = True, max_sweeps: Int = 100) raises NumericalError -> SymmetricEigenFactor[dtype]:
    """Ascending eigenvalues and orthonormal eigenvector columns of the matrix
    held in one triangle. `max_sweeps` caps the implicit QL iterations per
    eigenvalue; `sweeps` reports the most any eigenvalue used."""
    var n = square_order(a, "symmetric_eigh")
    check_triangle(a, lower, False, "symmetric_eigh")
    if max_sweeps < 0:
        raise NumericalError("invalid_iterations", "symmetric_eigh", -1)
    var vectors = zeros[DType.float64](Shape(n, n))
    var diag = List[Float64](length=n, fill=0)
    var outcome = _decompose(a, n, lower, max_sweeps, vectors, diag)
    var sweeps = outcome[0]
    if sweeps < 0:
        raise NumericalError("nonconvergence", "symmetric_eigh", max_sweeps)
    var order = List[Int]()
    for i in range(n):
        order.append(i)
    for i in range(n):
        var best = i
        for j in range(i + 1, n):
            if diag[order[j]] < diag[order[best]]:
                best = j
        var old = order[i]
        order[i] = order[best]
        order[best] = old
    var values = zeros[dtype](Shape(n))
    var output = zeros[dtype](Shape(n, n))
    for j in range(n):
        var value = SIMD[dtype, 1](diag[order[j]] * outcome[1])
        if not isfinite(value):
            raise NumericalError("nonfinite_output", "symmetric_eigh", j)
        values.unsafe_set(j, value)
        var row = order[j] * n
        for i in range(n):
            output.unsafe_set(i * n + j, SIMD[dtype, 1](vectors.unsafe_get(row + i)))
    orthogonal(output)
    return SymmetricEigenFactor[dtype](values^, output^, sweeps)


@fieldwise_init
struct SymmetricEigenpairs[dtype: DType](Movable):
    var values: NDArray[Self.dtype]
    var vectors: NDArray[Self.dtype]


def leading_symmetric_eigenpairs[dtype: DType](
    matrix: NDArray[dtype], count: Int,
) raises -> SymmetricEigenpairs[dtype]:
    """Return the `count` largest eigenvalues, descending, and their eigenvectors
    as columns. Reads the lower triangle of a nonempty symmetric matrix and
    computes the full spectrum in Float64 before selecting."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise Error("ValueError: symmetric eigensolver requires a square matrix")
    var n = matrix.shape[0]
    if count < 1 or count > n:
        raise Error("ValueError: invalid symmetric eigenpair count")
    for i in range(n):
        for j in range(i + 1):
            if not isfinite(entry(matrix, i, j)):
                raise Error("ValueError: symmetric eigensolver requires finite entries")
    var vectors = zeros[DType.float64](Shape(n, n))
    var diag = List[Float64](length=n, fill=0)
    var outcome = _decompose(matrix, n, True, 100, vectors, diag)
    if outcome[0] < 0:
        raise Error("ValueError: symmetric eigensolver did not converge")
    for i in range(n):
        if not isfinite(diag[i]):
            raise Error("ValueError: symmetric eigensolver produced a nonfinite spectrum")
    var values = zeros[dtype](Shape(count))
    var basis = zeros[dtype](Shape(n, count))
    for j in range(count):
        var largest = 0
        for i in range(1, n):
            if diag[i] > diag[largest]:
                largest = i
        var value = Scalar[dtype](diag[largest] * outcome[1])
        if not isfinite(value):
            raise Error("ValueError: symmetric eigenvalue exceeds output dtype")
        values.unsafe_set(j, value)
        for i in range(n):
            basis.unsafe_set(i * count + j, Scalar[dtype](vectors.unsafe_get(largest * n + i)))
        diag[largest] = -Float64.MAX
    return SymmetricEigenpairs(values^, basis^)


def symmetric_pinv[dtype: DType](a: NDArray[dtype], *, rtol: Float64, atol: Float64, lower: Bool = True, max_sweeps: Int = 100) raises NumericalError -> PseudoinverseResult[dtype]:
    var factor = symmetric_eigh(a, lower=lower, max_sweeps=max_sweeps)
    return factor.pseudoinverse(rtol=rtol, atol=atol)
