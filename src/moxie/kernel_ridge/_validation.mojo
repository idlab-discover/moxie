"""KernelRidge system checks and dtype promotion rules."""
import numojo as nm
from moxie.utils._dense import validate


def check_system[
    dtype: DType
](A: nm.NDArray[dtype], y: nm.NDArray[dtype]) raises:
    validate(A, "kernel", True)
    validate(y, "targets", True)
    if A.shape[0] != A.shape[1] or y.shape[0] != A.shape[0]:
        raise Error("ValueError: incompatible kernel-system shapes")


def floating_dtype(dtype: DType) -> DType:
    return DType.float32 if dtype == DType.float32 else DType.float64
