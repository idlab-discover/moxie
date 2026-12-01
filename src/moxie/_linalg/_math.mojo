"""Libm-rounded Float64 exponential.

Mojo 1.2 `std.math.exp` for Float64 is still up to about 3e-10 relative
(2.6e6 ulp) away from the platform libm that NumPy/SciPy use, and it
mishandles the subnormal range. The LLVM intrinsic lowers to that libm.
`std.math.log` is within 1 ulp on 1.2, so callers use it directly.
Measurement: `shared/numerics/docs/numerics.md`, "Scalar transcendental
functions".
"""
from std.sys import llvm_intrinsic


@always_inline
def exp(x: Float64) -> Float64:
    """Exponential through the platform libm."""
    return llvm_intrinsic["llvm.exp", Float64, has_side_effect=False](x)
