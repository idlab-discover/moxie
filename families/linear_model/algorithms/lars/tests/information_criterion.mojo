"""Public LassoLarsIC contracts and pinned-reference exchange."""

from std.math import isnan, nan
from std.sys import argv
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true

from moxie.base import clone
from moxie.linear_model import LassoLarsIC
from numojo import NDArrayStrides, Shape, zeros

from parity_io import Fixture, ResultLine, fixture_lines, report_error


def contracts[dtype: DType]() raises:
    var backing = zeros[dtype](Shape(57))
    var X = backing.view_with_layout(Shape(5, 2), NDArrayStrides(-8, 3), 32)
    X.unsafe_set(0, 1)
    X.unsafe_set(-5, 1)
    var y = zeros[dtype](Shape(5, 1))
    y.unsafe_set(0, 3)
    y.unsafe_set(1, 2)
    var gram = zeros[dtype](Shape(2, 2))
    gram.unsafe_set(0, 1)
    gram.unsafe_set(3, 1)

    var model = LassoLarsIC[dtype](
        fit_intercept=False,
        copy_X=False,
        precompute=False,
        gram=gram.view(),
        noise_variance=0.1,
    )
    gram.unsafe_set(0, nan[dtype]())
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    assert_equal(model.fit(X, y, copy_X=False).predict(X).shape, Shape(5))
    assert_equal(model.coef_.shape, Shape(2))
    assert_equal(model.intercept_.shape, Shape(1))
    assert_equal(model.criterion_.dtype, DType.float64)
    assert_equal(model.alphas_.dtype, dtype)
    assert_equal(model.n_iter_, 2)
    assert_equal(model.n_features_in_, 2)
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-8)
    assert_equal(X.unsafe_get(-5), 1)
    assert_equal(y.unsafe_get(1), 2)

    var fresh = clone(model)
    var params = fresh.get_params()
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(params.copy_X)
    assert_equal(params.gram.value().unsafe_get(0), 1)
    var copied = model.copy()
    model.coef_.unsafe_set(0, 9)
    assert_equal(copied.predict(X).unsafe_get(0), 3)
    var wrong_target = zeros[dtype](Shape(5, 2))
    with assert_raises(contains="one-column"):
        _ = copied.fit(X, wrong_target)
    assert_equal(copied.predict(X).unsafe_get(0), 3)
    with assert_raises(contains="ValueError: X has 3 features, but LassoLarsIC is expecting 2 features as input."):
        _ = copied.predict(zeros[dtype](Shape(5, 3)))
    var first_fit = copied.coef_.copy()
    _ = copied.fit(X, y, copy_X=True)
    assert_equal(copied.coef_.unsafe_get(0), first_fit.unsafe_get(0))
    _ = copied.set_params(max_iter=0).fit(X, y)
    assert_equal(copied.n_iter_, 0)
    assert_equal(copied.coef_.unsafe_get(0), 0)

    params.gram = None
    params.noise_variance = None
    _ = fresh.set_params(params).set_params(criterion="bic", max_iter=0).fit(X, y)
    assert_equal(fresh.criterion_.shape, Shape(1))
    assert_equal(fresh.n_iter_, 0)
    assert_equal(fresh.noise_variance_, 0)
    assert_true(isnan(fresh.criterion_.unsafe_get(0)))
    assert_equal(fresh.alpha_, fresh.alphas_.unsafe_get(0))
    assert_equal(fresh.predict(X).unsafe_get(0), 0)


def evaluate[dtype: DType](fixture: Fixture) raises:
    try:
        var X = fixture.array[dtype]("X")
        var y = fixture.array[dtype]("y")
        var model = LassoLarsIC[dtype]()
        var params = model.get_params()
        params.criterion = fixture.text("criterion")
        params.fit_intercept = fixture.flag("fit_intercept")
        params.copy_X = fixture.flag("copy_X")
        params.max_iter = fixture.integer("max_iter")
        params.positive = fixture.flag("positive")
        params.eps = fixture.number("eps")
        var precompute = fixture.integer("precompute")
        if precompute >= 0:
            params.precompute = precompute == 1
        if precompute == 2:
            params.gram = fixture.array[dtype]("gram")
        if fixture.flag("supplied_noise"):
            params.noise_variance = fixture.number("variance")
        _ = model.set_params(params).fit(X, y)
        var prediction = model.predict(X)
        var result = ResultLine(fixture.id)
        result.integer("bits", 32 if prediction.dtype == DType.float32 else 64)
        result.add("coef", model.coef_)
        result.add("intercept", model.intercept_)
        result.add("pred", prediction)
        result.add("alphas", model.alphas_)
        result.add("criterion", model.criterion_)
        result.scalar("noise_variance", model.noise_variance_)
        result.scalar("alpha", Float64(model.alpha_))
        result.scalar("score", model.score(X, y, fixture.array[dtype]("weights")))
        result.integer("n_iter", model.n_iter_)
        result.integer("warnings", len(model.fit_warnings))
        result.emit()
    except error:
        report_error(fixture.id, error)


def main() raises:
    var args = argv()
    if len(args) == 1:
        contracts[DType.float32]()
        contracts[DType.float64]()
        print("PASS: LassoLarsIC contracts (Float32 and Float64)")
        return
    for line in fixture_lines():
        var fixture = Fixture(line)
        if fixture.bits == 32:
            evaluate[DType.float32](fixture)
        else:
            evaluate[DType.float64](fixture)
