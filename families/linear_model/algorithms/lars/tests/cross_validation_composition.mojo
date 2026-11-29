from std.testing import assert_almost_equal, assert_equal, assert_false
from numojo import Shape, zeros

from moxie.base import clone
from moxie.linear_model import LarsCV, LassoLarsCV, LinearCV
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def check[dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 2))
    var y = zeros[dtype](Shape(12))
    for row in range(12):
        X.unsafe_set(row * 2, Scalar[dtype](row))
        X.unsafe_set(row * 2 + 1, Scalar[dtype](row % 3))
        y.unsafe_set(row, Scalar[dtype](2 * row + 7))
    var lar = make_pipeline(StandardScaler[dtype](), LarsCV[dtype](cv=LinearCV(3)))
    var lasso = make_pipeline(
        StandardScaler[dtype](), LassoLarsCV[dtype](cv=LinearCV(3), positive=True),
    )
    assert_equal(lar.fit(X, y).predict(X).shape, Shape(12))
    assert_almost_equal(lar.score(X, y), 1.0, atol=1e-7)
    assert_equal(lasso.fit(X, y).predict(X).shape, Shape(12))
    assert_almost_equal(lasso.score(X, y), 1.0, atol=1e-7)
    assert_false(clone(lar).__sklearn_is_fitted__())
    assert_false(clone(lasso).__sklearn_is_fitted__())


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: StandardScaler pipelines with LarsCV and LassoLarsCV in both dtypes")
