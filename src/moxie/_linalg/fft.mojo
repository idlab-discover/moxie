"""Complex discrete Fourier transforms on split real/imaginary NuMojo storage.

Definitions follow `numpy.fft` exactly:

    forward  X[k] = sum_j x[j] * exp(-2 pi i j k / n)
    inverse  x[j] = sum_k X[k] * exp(+2 pi i j k / n)

with the `norm` scaling of NumPy: "backward" (inverse divided by n),
"ortho" (both divided by sqrt(n)) or "forward" (forward divided by n).

Power-of-two lengths use an iterative radix-2 Cooley-Tukey transform. Any
other length uses Bluestein's chirp-z algorithm, which rewrites the DFT as a
circular convolution of power-of-two length M >= 2n - 1, evaluated with the
same radix-2 kernel. Twiddle and chirp factors are evaluated directly in
Float64 (chirp angles reduced exactly as pi * (k^2 mod 2n) / n) and then
rounded to the working dtype, so Float32 transforms compute in Float32 like
NumPy 2's pocketfft, and no recurrence error accumulates.
"""
from numojo import NDArray, Shape, zeros
from std.math import sqrt, cos, sin, isfinite
from ._storage import NumericalError, check_dtype

comptime _TWO_PI = 6.283185307179586476925286766559


@fieldwise_init
struct ComplexArray[dtype: DType](Copyable, Movable):
    """Split-complex result: independent real and imaginary arrays of equal shape."""

    var real: NDArray[Self.dtype]
    var imag: NDArray[Self.dtype]


def _is_power_of_two(n: Int) -> Bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: Int) -> Int:
    var m = 1
    while m < n:
        m *= 2
    return m


def _radix2[
    dtype: DType
](
    mut re: List[Scalar[dtype]],
    mut im: List[Scalar[dtype]],
    twiddle_re: List[Scalar[dtype]],
    twiddle_im: List[Scalar[dtype]],
):
    """In-place unnormalized forward DFT of power-of-two length len(re).

    `twiddle_*[k] = exp(-2 pi i k / m)` for k < m/2.
    """
    var m = len(re)
    debug_assert(_is_power_of_two(m), "radix-2 length must be a power of two")
    # Bit-reversal permutation.
    var j = 0
    for i in range(1, m):
        var bit = m >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            var tr = re[i]
            re[i] = re[j]
            re[j] = tr
            var ti = im[i]
            im[i] = im[j]
            im[j] = ti
    var length = 2
    while length <= m:
        var half = length // 2
        var step = m // length
        for start in range(0, m, length):
            for k in range(half):
                var wr = twiddle_re[k * step]
                var wi = twiddle_im[k * step]
                var a = start + k
                var b = a + half
                var tr = re[b] * wr - im[b] * wi
                var ti = re[b] * wi + im[b] * wr
                re[b] = re[a] - tr
                im[b] = im[a] - ti
                re[a] = re[a] + tr
                im[a] = im[a] + ti
        length *= 2


struct FFTPlan[dtype: DType](Copyable, Movable):
    """Reusable unnormalized length-n complex DFT (radix-2 or Bluestein).

    `execute(re, im, inverse)` transforms two Lists of length n in place and
    applies no scaling; the public `fft`/`ifft` functions add NumPy's `norm`.
    A plan owns O(n) (radix-2) or O(M) (Bluestein, M = next power of two
    >= 2n-1) precomputed factors plus O(M) scratch reused by every call, so a
    single plan must not execute concurrently from several threads; copy it
    per thread instead.
    """

    var n: Int
    var _m: Int
    var _bluestein: Bool
    var _twiddle_re: List[Scalar[Self.dtype]]
    var _twiddle_im: List[Scalar[Self.dtype]]
    var _chirp_re: List[Scalar[Self.dtype]]
    var _chirp_im: List[Scalar[Self.dtype]]
    var _filter_re: List[Scalar[Self.dtype]]
    var _filter_im: List[Scalar[Self.dtype]]
    var _work_re: List[Scalar[Self.dtype]]
    var _work_im: List[Scalar[Self.dtype]]

    def __init__(out self, n: Int) raises NumericalError:
        """Plan a length-n transform; n must be positive (NumPy rejects 0 points)."""
        check_dtype[Self.dtype]()
        if n < 1:
            raise NumericalError("shape", "FFTPlan: number of data points must be positive", n)
        self.n = n
        self._bluestein = not _is_power_of_two(n)
        self._m = _next_power_of_two(2 * n - 1) if self._bluestein else n
        var m = self._m
        self._twiddle_re = List[Scalar[Self.dtype]](capacity=m // 2 + 1)
        self._twiddle_im = List[Scalar[Self.dtype]](capacity=m // 2 + 1)
        for k in range(max(m // 2, 1)):
            var angle = _TWO_PI * Float64(k) / Float64(m)
            self._twiddle_re.append(Scalar[Self.dtype](cos(angle)))
            self._twiddle_im.append(Scalar[Self.dtype](-sin(angle)))
        self._chirp_re = List[Scalar[Self.dtype]]()
        self._chirp_im = List[Scalar[Self.dtype]]()
        self._filter_re = List[Scalar[Self.dtype]]()
        self._filter_im = List[Scalar[Self.dtype]]()
        self._work_re = List[Scalar[Self.dtype]]()
        self._work_im = List[Scalar[Self.dtype]]()
        if not self._bluestein:
            return
        # Chirp w[k] = exp(-i pi k^2 / n); k^2 is reduced modulo 2n exactly.
        for k in range(n):
            var reduced = (k * k) % (2 * n)
            var angle = 0.5 * _TWO_PI * Float64(reduced) / Float64(n)
            self._chirp_re.append(Scalar[Self.dtype](cos(angle)))
            self._chirp_im.append(Scalar[Self.dtype](-sin(angle)))
        # Circular filter b[j] = conj(w[|j|]) for j in (-n, n), transformed once.
        self._filter_re = List[Scalar[Self.dtype]](length=m, fill=0)
        self._filter_im = List[Scalar[Self.dtype]](length=m, fill=0)
        for k in range(n):
            self._filter_re[k] = self._chirp_re[k]
            self._filter_im[k] = -self._chirp_im[k]
            if k > 0:
                self._filter_re[m - k] = self._chirp_re[k]
                self._filter_im[m - k] = -self._chirp_im[k]
        _radix2(self._filter_re, self._filter_im, self._twiddle_re, self._twiddle_im)
        self._work_re = List[Scalar[Self.dtype]](length=m, fill=0)
        self._work_im = List[Scalar[Self.dtype]](length=m, fill=0)

    def execute(mut self, mut re: List[Scalar[Self.dtype]], mut im: List[Scalar[Self.dtype]], inverse: Bool = False):
        """Unnormalized in-place DFT of length n (inverse uses exp(+2 pi i jk/n)).

        The inverse is computed as conj(DFT(conj(x))), exact in floating point.
        """
        debug_assert(len(re) == self.n and len(im) == self.n, "FFTPlan.execute: length mismatch")
        if inverse:
            for k in range(self.n):
                im[k] = -im[k]
        if not self._bluestein:
            _radix2(re, im, self._twiddle_re, self._twiddle_im)
        else:
            var m = self._m
            for k in range(m):
                self._work_re[k] = 0
                self._work_im[k] = 0
            for k in range(self.n):
                var cr = self._chirp_re[k]
                var ci = self._chirp_im[k]
                self._work_re[k] = re[k] * cr - im[k] * ci
                self._work_im[k] = re[k] * ci + im[k] * cr
            _radix2(self._work_re, self._work_im, self._twiddle_re, self._twiddle_im)
            # Pointwise product with the filter spectrum, then inverse via conjugation.
            for k in range(m):
                var ar = self._work_re[k]
                var ai = self._work_im[k]
                var br = self._filter_re[k]
                var bi = self._filter_im[k]
                self._work_re[k] = ar * br - ai * bi
                self._work_im[k] = -(ar * bi + ai * br)
            _radix2(self._work_re, self._work_im, self._twiddle_re, self._twiddle_im)
            var scale = Scalar[Self.dtype](1.0 / Float64(m))
            for k in range(self.n):
                var yr = self._work_re[k] * scale
                var yi = -self._work_im[k] * scale
                var cr = self._chirp_re[k]
                var ci = self._chirp_im[k]
                re[k] = yr * cr - yi * ci
                im[k] = yr * ci + yi * cr
        if inverse:
            for k in range(self.n):
                im[k] = -im[k]


def _norm_scale(norm: String, n: Int, inverse: Bool, operation: String) raises NumericalError -> Float64:
    if norm == "backward":
        return 1.0 / Float64(n) if inverse else 1.0
    if norm == "ortho":
        return 1.0 / sqrt(Float64(n))
    if norm == "forward":
        return 1.0 if inverse else 1.0 / Float64(n)
    raise NumericalError("invalid_norm", operation + ": norm must be backward, ortho or forward", -1)


def _transform[
    dtype: DType
](
    real: NDArray[dtype], imag: NDArray[dtype], n: Optional[Int], norm: String, inverse: Bool, operation: String
) raises NumericalError -> ComplexArray[dtype]:
    check_dtype[dtype]()
    if real.ndim != 1 and real.ndim != 2:
        raise NumericalError("shape", operation + ": expected a vector or matrix (transform along the last axis)", -1)
    if imag.ndim != real.ndim or imag.shape[0] != real.shape[0] or (real.ndim == 2 and imag.shape[1] != real.shape[1]):
        raise NumericalError("shape", operation + ": real and imaginary parts must have the same shape", -1)
    var rows = real.shape[0] if real.ndim == 2 else 1
    var length = real.shape[real.ndim - 1]
    var points = n.value() if n else length
    if points < 1:
        raise NumericalError("shape", operation + ": number of data points must be positive", points)
    var scale = Scalar[dtype](_norm_scale(norm, points, inverse, operation))
    var row_stride = Int(real.strides[0]) if real.ndim == 2 else 0
    var col_stride = Int(real.strides[real.ndim - 1])
    var irow_stride = Int(imag.strides[0]) if imag.ndim == 2 else 0
    var icol_stride = Int(imag.strides[imag.ndim - 1])
    var out_re = zeros[dtype](Shape(rows, points)) if real.ndim == 2 else zeros[dtype](Shape(points))
    var out_im = zeros[dtype](Shape(rows, points)) if real.ndim == 2 else zeros[dtype](Shape(points))
    var plan = FFTPlan[dtype](points)
    var re = List[Scalar[dtype]](length=points, fill=0)
    var im = List[Scalar[dtype]](length=points, fill=0)
    var copied = min(points, length)  # NumPy crops or zero-pads to n points.
    for r in range(rows):
        for k in range(points):
            re[k] = 0
            im[k] = 0
        for k in range(copied):
            var x = real.unsafe_get(r * row_stride + k * col_stride)
            var y = imag.unsafe_get(r * irow_stride + k * icol_stride)
            if not isfinite(x) or not isfinite(y):
                raise NumericalError("nonfinite_input", operation, r)
            re[k] = x
            im[k] = y
        plan.execute(re, im, inverse)
        for k in range(points):
            var yr = re[k] * scale
            var yi = im[k] * scale
            if not isfinite(yr) or not isfinite(yi):
                raise NumericalError("nonfinite_output", operation, r)
            out_re.unsafe_set(r * points + k, yr)
            out_im.unsafe_set(r * points + k, yi)
    return ComplexArray[dtype](out_re^, out_im^)


def fft[
    dtype: DType
](real: NDArray[dtype], imag: NDArray[dtype], n: Optional[Int] = None, norm: String = "backward") raises NumericalError -> ComplexArray[dtype]:
    """Forward DFT along the last axis of a vector or matrix (numpy.fft.fft, axis=-1).

    `n` crops or zero-pads each row to n points. Inputs may be strided views
    and are unchanged; outputs are new C-contiguous arrays with n columns.
    """
    return _transform(real, imag, n, norm, False, "fft")


def fft[
    dtype: DType
](real: NDArray[dtype], n: Optional[Int] = None, norm: String = "backward") raises NumericalError -> ComplexArray[dtype]:
    """Forward DFT of real data along the last axis (full complex spectrum, like numpy.fft.fft)."""
    var imag = zeros[dtype](real.shape)
    return _transform(real, imag, n, norm, False, "fft")


def ifft[
    dtype: DType
](real: NDArray[dtype], imag: NDArray[dtype], n: Optional[Int] = None, norm: String = "backward") raises NumericalError -> ComplexArray[dtype]:
    """Inverse DFT along the last axis (numpy.fft.ifft, axis=-1)."""
    return _transform(real, imag, n, norm, True, "ifft")


def fft_plan[dtype: DType](n: Int) raises NumericalError -> FFTPlan[dtype]:
    """Factory for a reusable length-n plan.

    Prefer this over the direct constructor from functions that raise a
    generic `Error`: on Mojo 1.0 implicitly converting the constructor's
    `NumericalError` there can crash the compiler (see docs/api.md).
    """
    return FFTPlan[dtype](n)
