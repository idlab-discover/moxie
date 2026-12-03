from std.testing import assert_almost_equal, assert_equal, assert_false

from moxie.base import clone
from moxie.linear_model import MultiTaskElasticNet, MultiTaskLasso, lasso_path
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

    var scaler = StandardScaler[dtype]()
    var scaled = scaler.fit(X).transform(X)
    var grid = zeros[DType.float64](Shape(1))
    grid.unsafe_set(0, 0.25)
    var weights = zeros[dtype](Shape(6))
    weights.unsafe_set(1, 2)
    for i in range(2, 6):
        weights.unsafe_set(i, 1)
    var path = lasso_path(scaled, y, alphas=grid^, sample_weight=weights.view())
    var direct = MultiTaskLasso[dtype](alpha=0.25, fit_intercept=False)
    _ = direct.fit(scaled, y, sample_weight=weights)
    for i in range(direct.coef_.size):
        assert_equal(path.coefs.unsafe_get(i), direct.coef_.unsafe_get(i))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: StandardScaler with multi-task estimators and paths in both dtypes")
