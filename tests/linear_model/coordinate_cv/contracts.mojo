from numojo import NDArrayStrides, Shape, array, zeros
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.linear_model import (
    ElasticNetCV, LassoCV, LinearCV, MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskLassoCV,
)
from moxie.model_selection import IndexSplit, KFold


def check[dtype: DType]() raises:
    var X = array[dtype]("[[0,1],[1,0],[2,3],[3,2],[4,1],[5,4],[6,1],[7,2]]")
    var y = array[dtype]("[2,4,6,8,10,12,14,16]")
    var grid: List[Float64] = [0.125, 0.5, 0.125]
    var model = LassoCV[dtype](alphas=grid^, cv=2)
    with assert_raises(contains="NotFittedError: This LassoCV instance is not fitted yet."):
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


def check_multitask[dtype: DType]() raises:
    var X = array[dtype]("[[0,1],[1,0],[2,3],[3,2],[4,1],[5,4],[6,1],[7,2]]")
    var y = array[dtype]("[[2,-3],[4,-1],[6,2],[8,-2],[10,0],[12,4],[14,-1],[16,1]]")
    var weights = array[dtype]("[1,2,3,4,5,6,7,8]")
    var X_reversed = X.view_with_layout(Shape(8, 2), NDArrayStrides(-2, 1), 14)
    var y_reversed = y.view_with_layout(Shape(8, 2), NDArrayStrides(-2, 1), 14)
    var weights_reversed = weights.view_with_layout(Shape(8), NDArrayStrides(-1), 7)
    var ratios: List[Float64] = [0.4, 0.7]
    var model = MultiTaskElasticNetCV[dtype](l1_ratio=ratios^, alphas=4, cv=2)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    _ = model.fit(X_reversed, y_reversed, sample_weight=weights_reversed)
    assert_equal(model.alphas_.shape, Shape(2, 4))
    assert_equal(model.mse_path_.shape, Shape(2, 4, 2))
    assert_equal(model.coef_.shape, Shape(2, 2))
    assert_equal(model.intercept_.shape, Shape(2))
    var prediction = model.predict(X)
    assert_equal(prediction.shape, Shape(8, 2))
    var refit = MultiTaskElasticNet[dtype](alpha=model.alpha_, l1_ratio=model.l1_ratio_)
    _ = refit.fit(X_reversed, y_reversed, sample_weight=weights_reversed)
    for i in range(model.coef_.size):
        assert_equal(model.coef_.unsafe_get(i), refit.coef_.unsafe_get(i))
    assert_equal(model.dual_gap_, refit.dual_gap_)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    assert_equal(params.l1_ratio[List[Float64]][1], 0.7)
    params.fit_intercept = False
    _ = fresh.set_params(params).fit(X, y)
    assert_equal(fresh.intercept_.unsafe_get(1), Scalar[dtype](0))
    assert_equal(model.predict(X).unsafe_get(15), prediction.unsafe_get(15))

    var lasso = MultiTaskLassoCV[dtype](alphas=1, cv=2)
    _ = lasso.fit(X, y, sample_weight=3.0)
    assert_equal(lasso.l1_ratio_, 1.0)
    assert_equal(lasso.mse_path_.shape, Shape(2))
    var path = MultiTaskLassoCV[dtype].path(X, y, n_alphas=2, sample_weight=weights^)
    assert_equal(path.coefs.shape, Shape(2, 2, 2))
    var prior_alpha = lasso.alpha_
    var vector = array[dtype]("[2,4,6,8,10,12,14,16]")
    with assert_raises(contains="matrix target"):
        _ = lasso.fit(X, vector)
    var zero_fold = array[dtype]("[0,0,0,0,1,1,1,1]")
    with assert_raises(contains="positive mass"):
        _ = lasso.fit(X, y, sample_weight=zero_fold)
    with assert_raises(contains="does not support Gram or positive"):
        _ = lasso.set_params(positive=True).fit(X, y)
    assert_equal(lasso.alpha_, prior_alpha)
    assert_equal(lasso.predict(X).shape, Shape(8, 2))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_multitask[DType.float32]()
    check_multitask[DType.float64]()
    print("PASS: dense single-target and multi-task coordinate CV contracts in both dtypes")
