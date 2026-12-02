"""Validate dense data; no estimator is implemented."""
from numojo import full, Shape
from moxie.preprocessing._validation import validate_dense, require_dense_output

def main() raises:
    var x = full[DType.float64](Shape(3, 2), 1)
    require_dense_output(False)
    validate_dense(x)
    print(x.shape[0], x.shape[1])
