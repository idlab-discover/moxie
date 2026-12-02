"""Native FFT contracts: analytic transforms, round trips, norms, shapes and errors."""
from numojo import Shape, zeros, NDArray, NDArrayStrides
from moxie._linalg import fft, ifft, FFTPlan, fft_plan, NumericalError
from std.testing import assert_equal, assert_true, assert_almost_equal
from std.math import cos, sin, sqrt


def expect_kind[dtype: DType](real: NDArray[dtype], imag: NDArray[dtype], n: Optional[Int], norm: String, kind: String) raises:
    try:
        _ = fft(real, imag, n, norm)
    except e:
        assert_equal(e.kind, kind)
        return
    raise Error("expected NumericalError " + kind)


def check[dtype: DType]() raises:
    comptime tol = 2e-5 if dtype == DType.float32 else 1e-12
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 64, 100, 127]:
        # Unit impulse at position s transforms to exp(-2 pi i s k / n).
        var s = (3 * n) // 4
        var re = zeros[dtype](Shape(2, n))
        var im = zeros[dtype](Shape(2, n))
        re.unsafe_set(s, 1)
        # Second row: a complex exponential of frequency f transforms to n * delta_f.
        var f = n // 3
        for j in range(n):
            var angle = 6.283185307179586 * Float64(f * j) / Float64(n)
            re.unsafe_set(n + j, Scalar[dtype](cos(angle)))
            im.unsafe_set(n + j, Scalar[dtype](sin(angle)))
        var y = fft(re, im)
        assert_equal(y.real.shape[0], 2)
        assert_equal(y.real.shape[1], n)
        for k in range(n):
            var angle = -6.283185307179586 * Float64((s * k) % n) / Float64(n)
            assert_almost_equal(Float64(y.real.unsafe_get(k)), cos(angle), atol=tol)
            assert_almost_equal(Float64(y.imag.unsafe_get(k)), sin(angle), atol=tol)
            var expected = Float64(n) if k == f else 0.0
            assert_almost_equal(Float64(y.real.unsafe_get(n + k)), expected, atol=tol * Float64(n))
            assert_almost_equal(Float64(y.imag.unsafe_get(n + k)), 0.0, atol=tol * Float64(n))
        # Round trip under every norm; ortho is unitary (Parseval).
        for norm in [String("backward"), "ortho", "forward"]:
            var z = fft(re, im, norm=norm)
            var back = ifft(z.real, z.imag, norm=norm)
            for k in range(2 * n):
                assert_almost_equal(Float64(back.real.unsafe_get(k)), Float64(re.unsafe_get(k)), atol=tol)
                assert_almost_equal(Float64(back.imag.unsafe_get(k)), Float64(im.unsafe_get(k)), atol=tol)
        var ortho = fft(re, im, norm="ortho")
        var energy_in = 0.0
        var energy_out = 0.0
        for k in range(n, 2 * n):
            energy_in += Float64(re.unsafe_get(k)) ** 2 + Float64(im.unsafe_get(k)) ** 2
            energy_out += Float64(ortho.real.unsafe_get(k)) ** 2 + Float64(ortho.imag.unsafe_get(k)) ** 2
        assert_almost_equal(energy_in, energy_out, atol=tol * Float64(n))
    # Real-input overload equals zero imaginary part; vectors stay vectors.
    var v = zeros[dtype](Shape(5))
    for k in range(5):
        v.unsafe_set(k, Scalar[dtype](k * k))
    var a = fft(v)
    var b = fft(v, zeros[dtype](Shape(5)))
    assert_equal(a.real.ndim, 1)
    for k in range(5):
        assert_equal(a.real.unsafe_get(k), b.real.unsafe_get(k))
        assert_equal(a.imag.unsafe_get(k), b.imag.unsafe_get(k))
    # n crops or zero-pads like NumPy.
    var padded = fft(v, n=8)
    assert_equal(padded.real.shape[0], 8)
    assert_almost_equal(Float64(padded.real.unsafe_get(0)), 30.0, atol=tol)
    var cropped = fft(v, n=2)
    assert_almost_equal(Float64(cropped.real.unsafe_get(1)), -1.0, atol=tol)
    # Strided views are read logically and left unchanged.
    var backing = zeros[dtype](Shape(3, 4))
    for k in range(12):
        backing.unsafe_set(k, Scalar[dtype](k))
    var view = backing.view_with_layout(Shape(2, 3), NDArrayStrides(4, -1), 3)
    var dense = zeros[dtype](Shape(2, 3))
    for i in range(2):
        for j in range(3):
            dense.unsafe_set(i * 3 + j, Scalar[dtype](3 + 4 * i - j))
    var from_view = fft(view)
    var from_dense = fft(dense)
    for k in range(6):
        assert_equal(from_view.real.unsafe_get(k), from_dense.real.unsafe_get(k))
    assert_equal(backing.unsafe_get(3), 3)
    # Plans are reusable and unnormalized.
    var plan = fft_plan[dtype](3)
    var pr: List[Scalar[dtype]] = [1, 1, 1]
    var pi: List[Scalar[dtype]] = [0, 0, 0]
    plan.execute(pr, pi)
    assert_almost_equal(Float64(pr[0]), 3.0, atol=tol)
    plan.execute(pr, pi, inverse=True)
    assert_almost_equal(Float64(pr[1]), 3.0, atol=tol)
    # Errors: shapes, zero points, invalid norm, nonfinite input.
    var one = zeros[dtype](Shape(1, 3))
    expect_kind(one, zeros[dtype](Shape(1, 2)), None, "backward", "shape")
    expect_kind(one, zeros[dtype](Shape(1, 3)), Optional[Int](0), "backward", "shape")
    expect_kind(one, zeros[dtype](Shape(1, 3)), None, "unitary", "invalid_norm")
    expect_kind(zeros[dtype](Shape(1, 1, 1)), zeros[dtype](Shape(1, 1, 1)), None, "backward", "shape")
    var bad = zeros[dtype](Shape(1, 3))
    bad.unsafe_set(1, Scalar[dtype](1) / Scalar[dtype](0))
    expect_kind(bad, zeros[dtype](Shape(1, 3)), None, "backward", "nonfinite_input")
    try:
        _ = fft_plan[dtype](0)
        raise Error("expected shape error")
    except e:
        assert_true("positive" in String(e))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS FFT analytic transforms, round trips, norms, crop/pad, strides, plans and errors")
