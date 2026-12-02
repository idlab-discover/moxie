"""Scalar exp and pow with the platform libm's results (the one libm module).

Mojo 1.2 `std.math.exp` and `pow` are not libm-accurate (Float64 exp up to
2.6e6 ulp, wrong for subnormal results; pow up to 1.5e6 ulp). These lower to
LLVM's `llvm.exp` / `llvm.pow` intrinsics, which call the platform libm
(glibc on Linux) per lane. On 3,000 sampled Float64 inputs where glibc and
Numax `core.libm.exp` disagree, glibc is correctly rounded on 2,981 and Numax
on 19; Numax's exp falls back to `std.math.exp` below Float64. `std.math.log`,
`log1p`, `log10`, `expm1` and `erf` are accurate on 1.2 and are used directly.
Measurements: `docs/utils/numerics.md`, "Scalar transcendental imports".
"""
from std.sys import llvm_intrinsic


@always_inline
def exp[
    dtype: DType, width: SIMDLength, //
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """`e**x` through the platform libm, lane by lane; Float32 and Float64 only."""
    comptime assert (
        dtype == DType.float32 or dtype == DType.float64
    ), "exp: expected Float32 or Float64"
    return llvm_intrinsic["llvm.exp", SIMD[dtype, width], has_side_effect=False](x)


def pow_float64(base: Float64, exponent: Float64) -> Float64:
    """`base**exponent` for Float64 through the platform libm.

    Composing rounded `log`, multiplication and `exp` amplifies rounding for
    large products and needs extra logic for negative bases and signed zero.
    """
    return llvm_intrinsic["llvm.pow", Float64, has_side_effect=False](base, exponent)
