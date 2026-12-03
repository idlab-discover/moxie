from std.testing import assert_almost_equal, assert_equal, assert_false

from moxie.base import clone
from moxie.linear_model import Lars, LassoLars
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
    var lar = make_pipeline(StandardScaler[dtype](), Lars[dtype]())
    var lasso = make_pipeline(StandardScaler[dtype](), LassoLars[dtype](alpha=0))
    assert_equal(lar.fit(X, y).predict(X).shape, Shape(6))
    assert_almost_equal(lar.score(X, y), 1.0, atol=1e-8)
    assert_equal(lasso.fit(X, y).predict(X).shape, Shape(6))
    assert_almost_equal(lasso.score(X, y), 1.0, atol=1e-8)
    assert_false(clone(lasso).__sklearn_is_fitted__())


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: StandardScaler pipelines with Lars and LassoLars in both dtypes")
