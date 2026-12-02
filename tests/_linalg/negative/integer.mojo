# expect-error: Float32 or Float64
from numojo import Shape, zeros
from moxie._linalg import cholesky


def main() raises:
    var a = zeros[DType.int32](Shape(1, 1))
    _ = cholesky(a)
