"""Correctly rounded-as-libm Float64 elementary functions.

On the pinned Mojo 1.0.0 toolchain `std.math.log`/`exp` use polynomial
approximations with relative errors up to about 2e-11 for Float64 (for example
std `log(0.01)` = -4.605170186073892 versus libm -4.605170185988091). The LLVM
intrinsics lower to the platform math runtime, matching NumPy/SciPy rounding.
"""
from std.sys import llvm_intrinsic


@always_inline
def log(x: Float64) -> Float64:
    """Natural logarithm through the platform libm (log(0) = -inf)."""
    return llvm_intrinsic["llvm.log", Float64, has_side_effect=False](x)


@always_inline
def exp(x: Float64) -> Float64:
    """Exponential through the platform libm."""
    return llvm_intrinsic["llvm.exp", Float64, has_side_effect=False](x)
