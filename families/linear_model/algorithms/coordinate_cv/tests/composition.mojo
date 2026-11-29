from numojo import Shape, array
from std.testing import assert_almost_equal, assert_equal, assert_false

from moxie.base import clone
from moxie.linear_model import ElasticNetCV, LassoCV, MultiTaskElasticNetCV, MultiTaskLassoCV
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def check[dtype: DType]() raises:
    var X = array[dtype]("[[0,1],[1,0],[2,3],[3,2],[4,1],[5,4],[6,1],[7,2]]")
    var y = array[dtype]("[2,4,6,8,10,12,14,16]")
    var grid: List[Float64] = [0.125, 0.5, 0.25]
    var scaler = StandardScaler[dtype]()
    var scaled = scaler.fit(X).transform(X)
    var direct = ElasticNetCV[dtype](alphas=grid.copy(), cv=2)
    var elastic = make_pipeline(
        StandardScaler[dtype](), ElasticNetCV[dtype](alphas=grid.copy(), cv=2),
    )
    var lasso = make_pipeline(
        StandardScaler[dtype](), LassoCV[dtype](alphas=grid^, cv=2),
    )
    _ = direct.fit(scaled, y)
    var expected = direct.predict(scaled)
    var actual = elastic.fit(X, y).predict(X)
    assert_equal(actual.shape[0], expected.shape[0])
    for i in range(expected.size):
        assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))
    _ = lasso.fit(X, y)
    assert_almost_equal(lasso.score(X, y), 1.0, atol=0.001)
    assert_false(clone(lasso).__sklearn_is_fitted__())


def check_multitask[dtype: DType]() raises:
    var X = array[dtype]("[[0,1],[1,0],[2,3],[3,2],[4,1],[5,4],[6,1],[7,2]]")
    var y = array[dtype]("[[2,-1],[4,2],[6,-3],[8,0],[10,7],[12,4],[14,3],[16,6]]")
    var grid: List[Float64] = [0.125, 0.5, 0.25]
    var scaler = StandardScaler[dtype]()
    var scaled = scaler.fit(X).transform(X)
    var direct = MultiTaskElasticNetCV[dtype](alphas=grid.copy(), cv=2)
    var elastic = make_pipeline(
        StandardScaler[dtype](), MultiTaskElasticNetCV[dtype](alphas=grid.copy(), cv=2),
    )
    var lasso = make_pipeline(
        StandardScaler[dtype](), MultiTaskLassoCV[dtype](alphas=grid^, cv=2),
    )
    var expected = direct.fit(scaled, y).predict(scaled)
    var actual = elastic.fit(X, y).predict(X)
    assert_equal(actual.shape, Shape(8, 2))
    for i in range(expected.size):
        assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))
    assert_equal(lasso.fit(X, y).predict(X).shape, Shape(8, 2))
    assert_false(clone(lasso).__sklearn_is_fitted__())


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_multitask[DType.float32]()
    check_multitask[DType.float64]()
    print("PASS: StandardScaler with all four coordinate CV estimators in both dtypes")
