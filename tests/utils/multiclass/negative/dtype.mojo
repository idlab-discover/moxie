# expect-error: labels support Boolean, Int32, Int64, Float32 and Float64
from moxie.utils.multiclass import encode_column
from numojo import Shape
import numojo as nm

def main() raises:
    var unsupported = nm.zeros[DType.float16](Shape(2))
    _ = encode_column(unsupported)
