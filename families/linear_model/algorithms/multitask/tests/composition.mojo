from std.testing import assert_almost_equal, assert_equal, assert_false

from moxie.base import clone
from moxie.linear_model import MultiTaskElasticNet, MultiTaskLasso
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import Shape, zeros


def check[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 2))
    var y = zeros[dtype](Shape(6, 2))
    for row in range(6):
        var first = Scalar[dtype](row)
        X.unsafe_set(row * 2, first)
        X.unsafe_set(row * 2 + 1, Scalar[dtype]((row * 3) % 5))
        y.unsafe_set(row * 2, 2 * first + 7)
        y.unsafe_set(row * 2 + 1, -3 * first + 2)
    var elastic = make_pipeline(StandardScaler[dtype](), MultiTaskElasticNet[dtype](alpha=0))
    var lasso = make_pipeline(StandardScaler[dtype](), MultiTaskLasso[dtype](alpha=0))
    assert_equal(elastic.fit(X, y).predict(X).shape[1], 2)
    assert_almost_equal(elastic.score(X, y), 1.0, atol=1e-8)
    assert_equal(lasso.fit(X, y).predict(X).shape[1], 2)
    assert_almost_equal(lasso.score(X, y), 1.0, atol=1e-8)
    assert_false(clone(lasso).__sklearn_is_fitted__())


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: StandardScaler pipelines with both multi-task estimators and dtypes")
