from std.testing import assert_almost_equal, assert_equal, assert_true, assert_raises

from moxie.base import SupervisedEstimator, clone
from moxie.linear_model import (
    OMPCV,
    OMPGramResult,
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
    orthogonal_mp,
    orthogonal_mp_gram,
)
from moxie.model_selection import IndexArray, IndexSplit, KFold, TimeSeriesSplit
from numojo import NDArrayStrides, Shape, zeros


def contracts[dtype: DType]() raises:
    var system = zeros[dtype](Shape(4, 4))
    var gram = system.view_with_layout(Shape(2, 2), NDArrayStrides(8, 2), 5)
    gram.unsafe_set(0, 1)
    gram.unsafe_set(10, 1)
    var vector = zeros[dtype](Shape(5))
    var xy = vector.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    xy.unsafe_set(0, 3)
    vector.unsafe_set(1, -2)

    var result: OMPGramResult[dtype] = orthogonal_mp_gram(
        gram,
        xy,
        n_nonzero_coefs=2,
        return_path=True,
    )
    assert_equal(result.coef.ndim, 1)
    assert_equal(result.coef.shape[0], 2)
    assert_equal(result.coef.item(0), 3)
    assert_equal(result.coef.item(1), -2)
    assert_equal(result.paths[0].item(0, 0), 3)
    assert_equal(result.paths[0].item(1, 0), 0)
    assert_equal(result.paths[0].item(1, 1), -2)
    assert_equal(result.n_iters[0], 2)
    assert_true(not result.premature[0])

    result.coef.unsafe_set(0, 8)
    assert_equal(vector.item(3), 3)
    assert_equal(vector.item(1), -2)
    assert_equal(system.item(1, 1), 1)
    assert_equal(result.paths[0].item(0, 1), 3)

    var empty = zeros[dtype](Shape(2))
    var stopped = orthogonal_mp_gram(
        gram, empty, n_nonzero_coefs=2, return_path=True
    )
    assert_equal(stopped.n_iters[0], 0)
    assert_true(stopped.premature[0])
    assert_equal(stopped.paths[0].ndim, 2)
    assert_equal(stopped.paths[0].shape[0], 2)
    assert_equal(stopped.paths[0].shape[1], 0)

    var singleton = zeros[dtype](Shape(1, 1))
    singleton.unsafe_set(0, 1)
    var single = orthogonal_mp_gram(
        singleton, singleton, n_nonzero_coefs=1, return_path=True
    )
    assert_equal(single.coef.ndim, 1)
    assert_equal(single.coef.item(0), 1)
    assert_equal(single.paths[0].ndim, 2)
    assert_equal(single.paths[0].item(0, 0), 1)


def direct_contracts[dtype: DType]() raises:
    var backing = zeros[dtype](Shape(4, 4))
    var X = backing.view_with_layout(Shape(2, 2), NDArrayStrides(-8, 2), 9)
    X.unsafe_set(0, 1)
    X.unsafe_set(-6, 1)
    var labels = zeros[dtype](Shape(4))
    var y = labels.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    y.unsafe_set(0, 3)
    y.unsafe_set(-2, -2)

    var modes: List[Optional[Bool]] = [False, True, None]
    for precompute in modes:
        var result = orthogonal_mp(
            X, y, n_nonzero_coefs=2, precompute=precompute, return_path=True
        )
        assert_equal(result.coef.ndim, 1)
        assert_equal(result.coef.item(0), 3)
        assert_equal(result.coef.item(1), -2)
        assert_equal(result.paths[0].item(1, 0), 0)
        assert_equal(result.paths[0].item(1, 1), -2)
        assert_equal(result.n_iters[0], 2)
        assert_true(not result.premature[0])
        result.coef.unsafe_set(0, 9)
        assert_equal(result.paths[0].item(0, 1), 3)
        assert_equal(labels.item(3), 3)
        assert_equal(backing.item(2, 1), 1)

        var default_count = orthogonal_mp(X, y, precompute=precompute)
        assert_equal(default_count.n_iters[0], 1)
        assert_equal(default_count.coef.item(1), 0)

    comptime scale = Scalar[dtype](1e200 if dtype == DType.float64 else 1e20)
    y.unsafe_set(0, 2 * scale)
    y.unsafe_set(-2, scale)
    var large = orthogonal_mp(X, y, n_nonzero_coefs=2)
    assert_equal(large.coef.item(0), 2 * scale)
    assert_equal(large.coef.item(1), scale)


def fit_regressor[E: SupervisedEstimator](mut model: E, X: E.Input, y: E.Target) raises:
    _ = model.fit(X, y)


def estimator_contracts[dtype: DType]() raises:
    var X = zeros[dtype](Shape(3, 1))
    X.unsafe_set(0, 2)
    X.unsafe_set(1, 3)
    X.unsafe_set(2, 4)
    var y = zeros[dtype](Shape(3, 2))
    for row in range(3):
        y.unsafe_set(row * 2, Scalar[dtype](5 + 2 * row))
        y.unsafe_set(row * 2 + 1, Scalar[dtype](3 - row))
    var model = OrthogonalMatchingPursuit[dtype]()
    with assert_raises():
        _ = model.predict(X)
    fit_regressor(model, X, y)
    assert_equal(model.coef_.ndim, 2)
    assert_equal(model.coef_.shape[0], 2)
    assert_equal(model.coef_.shape[1], 1)
    assert_equal(model.n_iter_[0], 1)
    assert_equal(model.n_iter_[1], 1)
    assert_equal(model.n_nonzero_coefs_.value(), 1)
    assert_almost_equal(Float64(model.coef_.item(0, 0)), 2.0, atol=1e-5)
    assert_almost_equal(Float64(model.coef_.item(1, 0)), -1.0, atol=1e-5)
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-10)
    assert_equal(X.item(0, 0), 2)
    assert_equal(y.item(2, 1), 1)

    var saved = model.copy()
    var column = zeros[dtype](Shape(3, 1))
    _ = model.set_params(
        tol=0.0, n_nonzero_coefs=5, precompute=False, fit_intercept=False
    ).fit(X, column)
    assert_equal(model.coef_.ndim, 1)
    assert_equal(model.predict(X).ndim, 1)
    assert_equal(model.n_iter_[0], 0)
    assert_true(model.premature_[0])
    assert_true(not model.n_nonzero_coefs_)
    assert_equal(saved.predict(X).ndim, 2)
    var fresh = clone(model)
    assert_true(not fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().tol.value(), 0.0)
    assert_true(not fresh.get_params().precompute.or_else(True))
    assert_true(not fresh.get_params().fit_intercept)

    var params = model.get_params()
    params.tol = None
    params.precompute = None
    _ = model.set_params(params)
    assert_true(not model.precompute)
    with assert_raises():
        _ = model.fit(X, y)
    assert_equal(model.predict(X).ndim, 1)
    assert_equal(model.n_iter_[0], 0)
    with assert_raises():
        _ = model.predict(zeros[dtype](Shape(3, 2)))


def cv_contracts[dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 2))
    var y = zeros[dtype](Shape(12))
    for row in range(12):
        X.unsafe_set(2 * row, Scalar[dtype](row - 4))
        X.unsafe_set(2 * row + 1, Scalar[dtype](row % 3 - 1))
        y.unsafe_set(row, Scalar[dtype](3 * (row - 4) + 7))
    var design = X.view_with_layout(Shape(12, 2), NDArrayStrides(-2, 1), 22)
    var target = y.view_with_layout(Shape(12), NDArrayStrides(-1), 11)
    var model = OrthogonalMatchingPursuitCV[dtype](copy=False)
    with assert_raises():
        _ = model.predict(X)

    _ = model.fit(design, target)
    assert_equal(model.n_nonzero_coefs_, 1)
    assert_equal(model.n_iter_, 1)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.coef_.ndim, 1)
    assert_equal(model.intercept_.shape[0], 1)
    assert_almost_equal(Float64(model.intercept_.item(0)), 7, atol=1e-5)
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-10)
    assert_equal(X.item(0, 0), -4)
    assert_equal(y.item(0), -5)

    var saved = model.copy()
    var folds = OMPCV.from_cursor(TimeSeriesSplit(n_splits=3).split(12))
    var column = y.reshape(Shape(12, 1))
    assert_equal(
        model.set_params(cv=folds^, n_jobs=2, max_iter=1).fit(X, column).predict(X).ndim, 1
    )
    assert_almost_equal(model.score(X, column), 1.0, atol=1e-10)
    var fresh = clone(model)
    assert_true(not fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().n_jobs.value(), 2)
    _ = fresh.fit(X, y)
    assert_equal(fresh.n_nonzero_coefs_, 1)
    var params = fresh.get_params()
    assert_true(not params.copy_input)
    params.cv = None
    params.max_iter = None
    params.n_jobs = None
    _ = fresh.set_params(params).fit(X, y)
    assert_true(not fresh.get_params().cv)
    _ = fresh.set_params(cv=OMPCV(KFold(3, shuffle=True, random_state=13)))
    assert_equal(fresh.fit(X, y).n_nonzero_coefs_, 1)
    _ = fresh.set_params(cv=OMPCV(3))
    assert_equal(fresh.fit(X, y).n_nonzero_coefs_, 1)

    var train = IndexArray(Shape(1))
    train.unsafe_set(0, 12)
    var test = IndexArray(Shape(1))
    test.unsafe_set(0, 0)
    var invalid_splits = List[IndexSplit]()
    invalid_splits.append(IndexSplit(train^, test^))
    _ = model.set_params(cv=OMPCV(invalid_splits))
    with assert_raises():
        _ = model.fit(X, y)
    with assert_raises():
        _ = model.predict(zeros[dtype](Shape(12, 1)))
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-10)
    saved.coef_.unsafe_set(0, 9)
    assert_almost_equal(Float64(model.coef_.item(0)), 3.0, atol=1e-5)


def main() raises:
    contracts[DType.float32]()
    contracts[DType.float64]()
    direct_contracts[DType.float32]()
    direct_contracts[DType.float64]()
    estimator_contracts[DType.float32]()
    estimator_contracts[DType.float64]()
    cv_contracts[DType.float32]()
    cv_contracts[DType.float64]()
    print("PASS: public dense OMP contracts in Float32 and Float64")
