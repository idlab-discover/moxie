from numojo import NDArrayStrides, Shape, array, zeros
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.linear_model import ElasticNetCV, LassoCV, LinearCV
from moxie.model_selection import IndexSplit, KFold


def check[dtype: DType]() raises:
    var X = array[dtype]("[[0,1],[1,0],[2,3],[3,2],[4,1],[5,4],[6,1],[7,2]]")
    var y = array[dtype]("[2,4,6,8,10,12,14,16]")
    var grid: List[Float64] = [0.125, 0.5, 0.125]
    var model = LassoCV[dtype](alphas=grid^, cv=2)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    _ = model.fit(X, y)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.mse_path_.ndim, 2)
    assert_equal(model.mse_path_.shape[0], 3)
    assert_equal(model.mse_path_.shape[1], 2)
    assert_equal(model.alphas_.unsafe_get(0), 0.5)
    assert_equal(model.alphas_.unsafe_get(2), 0.125)
    assert_equal(model.alpha_, 0.125)
    var path = LassoCV[dtype].path(X, y, n_alphas=2)
    assert_equal(path.alphas.size, 2)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().alphas[List[Float64]][0], 0.125)
    var column = y.reshape(Shape(8, 1))
    _ = fresh.fit(X, column, sample_weight=3.0)
    assert_equal(fresh.predict(X).ndim, 1)
    assert_equal(fresh.alpha_, model.alpha_)
    assert_equal(fresh.coef_.unsafe_get(0), model.coef_.unsafe_get(0))

    var strided_X = X.view_with_layout(Shape(8, 2), NDArrayStrides(-2, 1), 14)
    var strided_y = y.view_with_layout(Shape(8, 1), NDArrayStrides(-1, 1), 7)
    var weights = array[dtype]("[1,2,3,4,5,6,7,8]")
    var strided_weights = weights.view_with_layout(Shape(8), NDArrayStrides(-1), 7)
    var shuffled = LinearCV.from_cursor(KFold(2, shuffle=True, random_state=42).split(8))
    var elastic = ElasticNetCV[dtype](alphas=3, cv=shuffled)
    _ = elastic.fit(strided_X, strided_y, sample_weight=strided_weights)
    var copied = clone(elastic)
    _ = copied.fit(
        array[dtype]("[[7,2],[6,1],[5,4],[4,1],[3,2],[2,3],[1,0],[0,1]]"),
        array[dtype]("[16,14,12,10,8,6,4,2]"),
        sample_weight=array[dtype]("[8,7,6,5,4,3,2,1]"),
    )
    assert_equal(elastic.alpha_, copied.alpha_)
    assert_equal(elastic.coef_.unsafe_get(0), copied.coef_.unsafe_get(0))

    _ = model.set_params(alphas=Int(1), fit_intercept=False).fit(X, y)
    assert_equal(model.mse_path_.ndim, 1)
    assert_equal(model.mse_path_.size, 2)
    assert_equal(model.intercept_.unsafe_get(0), Scalar[dtype](0))
    var prior_alpha = model.alpha_
    with assert_raises(contains="one-column"):
        _ = model.fit(X, X)
    with assert_raises(contains="positive mass"):
        _ = model.fit(X, y, sample_weight=zeros[dtype](Shape(8)))
    var zero_fold = array[dtype]("[0,0,0,0,1,1,1,1]")
    with assert_raises(contains="positive mass"):
        _ = model.fit(X, y, sample_weight=zero_fold)
    assert_equal(model.alpha_, prior_alpha)
    assert_equal(model.mse_path_.size, 2)

    var cursor = KFold(2).split(8)
    var splits = List[IndexSplit]()
    var first = cursor.next()
    splits.append(first.take())
    var single = LassoCV[dtype](alphas=1, cv=LinearCV(splits))
    _ = single.fit(X, y)
    assert_equal(single.mse_path_.ndim, 0)
    assert_almost_equal(Float64(single.mse_path_.unsafe_get(0)), 69.0, atol=1e-5)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: dense LassoCV and ElasticNetCV contracts in Float32 and Float64")
