from std.testing import assert_almost_equal, assert_equal, assert_false

from moxie.base import clone
from moxie.linear_model import LassoLarsIC
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import Shape, zeros


def check[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 2))
    var y = zeros[dtype](Shape(6))
    for row in range(6):
        X.unsafe_set(row * 2, Scalar[dtype](row))
        X.unsafe_set(row * 2 + 1, Scalar[dtype]((row * 3) % 5))
        y.unsafe_set(row, Scalar[dtype](2 * row + 7))
    var pipe = make_pipeline(StandardScaler[dtype](), LassoLarsIC[dtype]("bic", noise_variance=0.25))
    assert_equal(pipe.fit(X, y).predict(X).shape, Shape(6))
    assert_almost_equal(pipe.score(X, y), 1.0, atol=1e-8)
    assert_false(clone(pipe).__sklearn_is_fitted__())


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: StandardScaler pipeline with LassoLarsIC in both dtypes")
