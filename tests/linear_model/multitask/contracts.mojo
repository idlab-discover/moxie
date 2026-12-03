from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true

from moxie.base import clone
from moxie.linear_model import MultiTaskElasticNet, MultiTaskLasso, enet_path, lasso_path
from numojo import NDArrayStrides, Shape, zeros


def check[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 2))
    var Y = zeros[dtype](Shape(6, 2))
    for row in range(6):
        var value = Scalar[dtype](row - 2)
        X.unsafe_set(row * 2, value)
        Y.unsafe_set(row * 2, value + 3)
        Y.unsafe_set(row * 2 + 1, 2 * value - 4)

    var model = MultiTaskElasticNet[dtype](alpha=0.0, copy_X=False, random_state=5)
    var rejected = False
    try:
        _ = model.predict(X)
    except:
        rejected = True
    assert_true(rejected)
    var prediction = model.fit(X, Y).predict(X)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.coef_.ndim, 2)
    assert_equal(model.coef_.shape[0], 2)
    assert_equal(model.coef_.shape[1], 2)
    assert_almost_equal(Float64(model.coef_.unsafe_get(0)), 1.0, atol=1e-6)
    assert_almost_equal(Float64(model.coef_.unsafe_get(2)), 2.0, atol=1e-6)
    assert_equal(X.unsafe_get(0), Scalar[dtype](-2))
    assert_equal(Y.unsafe_get(1), Scalar[dtype](-8))
    assert_almost_equal(Float64(prediction.unsafe_get(1)), -8.0, atol=1e-6)
    assert_almost_equal(model.score(X, Y), 1.0, atol=1e-8)

    var copied = model.copy()
    copied.coef_.unsafe_set(0, 99)
    assert_almost_equal(Float64(model.coef_.unsafe_get(0)), 1.0, atol=1e-6)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    assert_equal(params.copy_X, False)
    assert_equal(params.random_state.value(), 5)
    params.random_state = None
    _ = fresh.set_params(params)
    assert_false(Bool(fresh.get_params().random_state))

    var singleton = Y.view_with_layout(Shape(6, 1), strides=NDArrayStrides(2, 1), offset=1)
    var reversed_X = X.view_with_layout(Shape(6, 2), strides=NDArrayStrides(-2, 1), offset=10)
    var reversed_Y = Y.view_with_layout(Shape(6, 1), strides=NDArrayStrides(-2, 1), offset=11)
    _ = fresh.fit(reversed_X, reversed_Y)
    var reversed_pred = fresh.predict(reversed_X)
    assert_equal(reversed_pred.ndim, 2)
    assert_equal(reversed_pred.shape[1], 1)
    assert_almost_equal(Float64(reversed_pred.unsafe_get(5)), -8.0, atol=1e-6)
    _ = fresh.fit(X, singleton)
    assert_equal(fresh.intercept_.shape[0], 1)

    _ = model.set_params(warm_start=True)
    rejected = False
    try:
        _ = model.fit(X, singleton)
    except:
        rejected = True
    assert_true(rejected)
    assert_equal(model.coef_.shape[0], 2)
    assert_almost_equal(model.score(X, Y), 1.0, atol=1e-8)
    _ = model.set_params(warm_start=False).fit(X, singleton)
    assert_equal(model.coef_.shape[0], 1)

    var weights_backing = zeros[dtype](Shape(12))
    for i in range(6):
        weights_backing.unsafe_set(i * 2 + 1, Scalar[dtype](i + 1))
    var weights = weights_backing.view_with_layout(Shape(6), strides=NDArrayStrides(2), offset=1)
    var lasso = MultiTaskLasso[dtype](alpha=0.2, selection="random", random_state=12)
    _ = lasso.fit(X, Y, sample_weight=weights)
    var before = lasso.coef_.copy()
    var lasso_params = lasso.get_params()
    _ = lasso.set_params(lasso_params).fit(X, Y, sample_weight=weights)
    for i in range(before.size):
        assert_equal(lasso.coef_.unsafe_get(i), before.unsafe_get(i))
    assert_true(lasso.converged_)
    assert_false(clone(lasso).__sklearn_is_fitted__())
    var invalid_weights = zeros[dtype](Shape(6))
    for value in range(-1, 1):
        invalid_weights.unsafe_set(0, Scalar[dtype](value))
        rejected = False
        try:
            _ = lasso.fit(X, Y, sample_weight=invalid_weights)
        except:
            rejected = True
        assert_true(rejected)
        assert_equal(lasso.coef_.unsafe_get(0), before.unsafe_get(0))
    rejected = False
    try:
        _ = lasso.set_params(l1_ratio=0.5)
    except:
        rejected = True
    assert_true(rejected)


def check_group_update[dtype: DType](scale: Float64) raises:
    var X = zeros[dtype](Shape(2, 1))
    var y = zeros[dtype](Shape(2, 2))
    X.unsafe_set(0, Scalar[dtype](-scale))
    X.unsafe_set(1, Scalar[dtype](scale))
    y.unsafe_set(0, Scalar[dtype](-3 * scale))
    y.unsafe_set(1, Scalar[dtype](-4 * scale))
    y.unsafe_set(2, Scalar[dtype](3 * scale))
    y.unsafe_set(3, Scalar[dtype](4 * scale))
    var model = MultiTaskLasso[dtype](alpha=2 * scale * scale, fit_intercept=False)
    _ = model.fit(X, y)
    assert_true(model.converged_)
    assert_equal(model.n_iter_, 1)
    assert_almost_equal(Float64(model.coef_.unsafe_get(0)), 1.8, atol=5e-7)
    assert_almost_equal(Float64(model.coef_.unsafe_get(1)), 2.4, atol=5e-7)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_group_update[DType.float32](1e10)
    check_group_update[DType.float64](1e100)
    check_paths[DType.float32]()
    check_paths[DType.float64]()
    var default_elastic_net = MultiTaskElasticNet()
    var default_lasso = MultiTaskLasso()
    assert_equal(default_elastic_net.get_params().l1_ratio, 0.5)
    assert_equal(default_lasso.get_params().alpha, 1.0)
    print("PASS: multi-task estimators and paths in Float32 and Float64")


def check_paths[dtype: DType]() raises:
    var X = zeros[dtype](Shape(2, 1))
    X.unsafe_set(0, -1)
    X.unsafe_set(1, 1)
    var y = zeros[dtype](Shape(2, 2))
    y.unsafe_set(0, -3)
    y.unsafe_set(1, -4)
    y.unsafe_set(2, 3)
    y.unsafe_set(3, 4)
    var path = MultiTaskLasso[dtype].path(
        X, y, l1_ratio=1, n_alphas=2, eps=0.4, return_n_iter=True,
    )
    assert_equal(path.coefs.ndim, 3)
    assert_equal(path.coefs.shape[0], 2)
    assert_equal(path.coefs.shape[1], 1)
    assert_equal(path.coefs.shape[2], 2)
    assert_equal(path.alphas.unsafe_get(0), 5.0)
    assert_equal(path.alphas.unsafe_get(1), 2.0)
    assert_equal(path.coefs.unsafe_get(0), Scalar[dtype](0))
    assert_equal(path.coefs.unsafe_get(2), Scalar[dtype](0))
    assert_almost_equal(Float64(path.coefs.unsafe_get(1)), 1.8, atol=1e-6)
    assert_almost_equal(Float64(path.coefs.unsafe_get(3)), 2.4, atol=1e-6)
    assert_equal(path.n_iters.value()[0], 0)
    assert_equal(path.n_iters.value()[1], 1)

    var reverse_X = X.view_with_layout(Shape(2, 1), strides=NDArrayStrides(-1, 1), offset=1)
    var reverse_y = y.view_with_layout(Shape(2, 2), strides=NDArrayStrides(-2, 1), offset=2)
    var reversed = lasso_path(reverse_X, reverse_y, alphas=path.alphas.view())
    assert_false(Bool(reversed.n_iters))
    for i in range(path.coefs.size):
        assert_equal(reversed.coefs.unsafe_get(i), path.coefs.unsafe_get(i))

    var forced = MultiTaskElasticNet[dtype].path(
        X, y, n_alphas=1, early_stopping=False, return_n_iter=True,
    )
    assert_equal(forced.n_iters.value()[0], 1)
    var initial = zeros[dtype](Shape(2, 1))
    initial.unsafe_set(0, 3)
    _ = enet_path(X, y, coef_init=initial.view(), alphas=path.alphas.view())
    assert_equal(initial.unsafe_get(0), Scalar[dtype](3))
    with assert_raises():
        _ = enet_path(X, y, positive=True)
    with assert_raises():
        _ = enet_path(X, y, coef_init=zeros[dtype](Shape(1)))
    with assert_raises():
        _ = enet_path(X, y, Xy=zeros[dtype](Shape(2, 1)))
