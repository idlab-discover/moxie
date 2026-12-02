"""Public least-angle estimator contracts and parity driver."""

from std.sys import argv
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.linear_model import Lars, LassoLars
from moxie.linear_model._lars_estimator import _LeastAngle
from numojo import NDArrayStrides, Shape, zeros

from parity_io import Fixture, ResultLine, fixture_lines, report_error


def contracts[dtype: DType]() raises:
    var storage = zeros[dtype](Shape(40))
    var X = storage.view_with_layout(Shape(4, 3), NDArrayStrides(-9, 2), 27)
    for i in range(3):
        X.unsafe_set(-7 * i, 1)
    var y = zeros[dtype](Shape(4))
    y.unsafe_set(0, 3)
    y.unsafe_set(1, -2)
    y.unsafe_set(2, 1)

    var model = Lars[dtype](fit_intercept=False, copy_X=False, eps=0)
    with assert_raises(contains="NotFittedError: This Lars instance is not fitted yet."):
        _ = model.predict(X)
    assert_equal(model.fit(X, y).predict(X).shape, Shape(4))
    assert_equal(model.coef_.shape, Shape(3))
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-8)
    assert_equal(model.active_[0], [0, 1, 2])
    assert_equal(model.n_iter_, [3])
    assert_equal(model.n_features_in_, 3)
    assert_equal(X.unsafe_get(-7), 1)
    assert_equal(y.unsafe_get(1), -2)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(fresh.get_params().copy_X)
    var copied = model.copy()
    model.coef_.unsafe_set(0, 9)
    assert_equal(copied.coef_.unsafe_get(0), 3)
    with assert_raises(contains="Xy must have shape"):
        _ = copied.fit(X, y, zeros[dtype](Shape(4)))
    assert_equal(copied.predict(X).unsafe_get(0), 3)

    var gram = zeros[dtype](Shape(3, 3))
    for i in range(3):
        gram.unsafe_set(i * 4, 1)
    var lasso = LassoLars[dtype](0.25, fit_intercept=False, gram=gram.view())
    gram.unsafe_set(0, 0)
    var Xy = zeros[dtype](Shape(3))
    Xy.unsafe_set(0, 3)
    Xy.unsafe_set(1, -2)
    Xy.unsafe_set(2, 1)
    _ = lasso.fit(X, y, Xy)
    assert_equal(lasso.coef_.unsafe_get(0), 2)
    var params = lasso.get_params()
    params.gram = None
    _ = lasso.set_params(params).set_params(fit_path=False, positive=True).fit(X, y)
    assert_equal(lasso.coef_.shape, Shape(1, 3))
    assert_equal(lasso.predict(X).shape, Shape(4, 1))
    assert_equal(len(lasso.coef_path_), 0)
    assert_equal(len(lasso.active_), 0)
    assert_equal(lasso.coef_.unsafe_get(1), 0)




def evaluate[dtype: DType, lasso: Bool](fixture: Fixture, var model: _LeastAngle[lasso, dtype]) raises:
    try:
        var X = fixture.array[dtype]("X")
        var y = fixture.array[dtype]("y")
        var params = model.get_params()
        params.fit_intercept = fixture.flag("fit_intercept")
        params.fit_path = fixture.flag("fit_path")
        params.copy_X = fixture.flag("copy_X")
        params.max_iter = fixture.integer("limit")
        params.n_nonzero_coefs = params.max_iter
        params.positive = fixture.flag("positive")
        params.alpha = fixture.number("alpha")
        params.eps = fixture.number("eps")
        var precompute = fixture.integer("precompute")
        if precompute >= 0:
            params.precompute = precompute == 1
        if precompute == 2:
            params.gram = fixture.array[dtype]("gram")
        if fixture.flag("jitter"):
            params.jitter = fixture.number("jitter_amount")
            params.random_state = 102
        _ = model.set_params(params)
        if fixture.flag("supplied_xy"):
            _ = model.fit(X, y, fixture.array[dtype]("xy"))
        else:
            _ = model.fit(X, y)
        var result = ResultLine(fixture.id)
        var prediction = model.predict(X)
        result.integer("bits", 32 if prediction.dtype == DType.float32 else 64)
        result.add("coef", model.coef_)
        result.add("intercept", model.intercept_)
        result.add("pred", prediction)
        if fixture.flag("score"):
            result.scalar("score", model.score(X, y, fixture.array[dtype]("weights")))
        result.integer("warnings", len(model.fit_warnings))
        result.integer("outputs", len(model.n_iter_))
        for i in range(len(model.n_iter_)):
            result.integer(String("n_iter_", i), model.n_iter_[i])
            result.add(String("alphas_", i), model.alphas_[i])
            if params.fit_path:
                result.add(String("path_", i), model.coef_path_[i])
                var active = zeros[DType.int64](Shape(len(model.active_[i])))
                for j in range(active.shape[0]):
                    active.unsafe_set(j, Int64(model.active_[i][j]))
                result.add(String("active_", i), active)
        result.emit()
    except err:
        report_error(fixture.id, err)


def dispatch[dtype: DType](fixture: Fixture) raises:
    if fixture.flag("lasso"):
        evaluate(fixture, LassoLars[dtype]())
    else:
        evaluate(fixture, Lars[dtype]())


def main() raises:
    if len(argv()) == 1:
        contracts[DType.float32]()
        contracts[DType.float64]()
        print("PASS: public Lars and LassoLars contracts (Float32 and Float64)")
        return
    for line in fixture_lines():
        var fixture = Fixture(line)
        if fixture.bits == 32:
            dispatch[DType.float32](fixture)
        else:
            dispatch[DType.float64](fixture)
