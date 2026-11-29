"""Native LarsCV and LassoLarsCV contracts and differential driver."""

from std.sys import argv
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises
from numojo import NDArrayStrides, Shape, zeros

from moxie.base import clone
from moxie.linear_model import LinearCV
from moxie.linear_model._lars_cv import _LeastAngleCV
from moxie.model_selection import KFold, TimeSeriesSplit
from moxie.model_selection._indices import IndexArray, IndexSplit

from parity_io import Fixture, ResultLine, fixture_lines, report_error


def contracts[lasso: Bool, dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 2))
    var y = zeros[dtype](Shape(12, 1))
    for row in range(12):
        X.unsafe_set(row * 2, Scalar[dtype](row))
        X.unsafe_set(row * 2 + 1, Scalar[dtype](row % 3))
        y.unsafe_set(row, Scalar[dtype](3 * row + 2))
    var reversed_X = X.view_with_layout(Shape(12, 2), NDArrayStrides(-2, 1), 22)
    var reversed_y = y.view_with_layout(Shape(12, 1), NDArrayStrides(-1, 1), 11)
    var model = _LeastAngleCV[lasso, dtype](copy_X=False)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    assert_equal(model.fit(reversed_X, reversed_y).predict(X).shape, Shape(12))
    assert_equal(model.coef_.shape, Shape(2))
    assert_equal(model.intercept_.shape, Shape(1))
    assert_equal(model.cv_alphas_.dtype, dtype)
    assert_equal(model.mse_path_.dtype, DType.float64)
    assert_equal(model.mse_path_.shape, Shape(model.cv_alphas_.shape[0], 5))
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-7)
    assert_equal(X.unsafe_get(22), 11)
    assert_equal(y.unsafe_get(11), 35)

    var saved = model.copy()
    model.coef_.unsafe_set(0, 10)
    assert_almost_equal(Float64(saved.predict(X).unsafe_get(4)), 14, atol=1e-5)
    var folds = LinearCV.from_cursor(TimeSeriesSplit(n_splits=3).split(12))
    _ = model.set_params(cv=folds^, n_jobs=2, max_iter=1).fit(X, y)
    assert_equal(model.mse_path_.shape[1], 3)
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-7)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().n_jobs.value(), 2)
    _ = fresh.set_params(n_jobs=1).fit(X, y)
    assert_equal(fresh.alpha_, model.alpha_)
    assert_equal(fresh.n_iter_, model.n_iter_)
    assert_equal(fresh.mse_path_.unsafe_get(0), model.mse_path_.unsafe_get(0))

    var train = IndexArray(Shape(1))
    train.unsafe_set(0, 12)
    var test = IndexArray(Shape(1))
    test.unsafe_set(0, 0)
    var valid_train = IndexArray(Shape(2))
    valid_train.unsafe_set(0, 0)
    valid_train.unsafe_set(1, 1)
    var valid_test = IndexArray(Shape(1))
    valid_test.unsafe_set(0, 2)
    var invalid: List[IndexSplit] = [
        IndexSplit(valid_train^, valid_test^), IndexSplit(train^, test^),
    ]
    _ = model.set_params(cv=LinearCV(invalid))
    with assert_raises():
        _ = model.fit(X, y)
    with assert_raises(contains="one-column"):
        _ = model.fit(X, zeros[dtype](Shape(12, 2)))
    with assert_raises(contains="features"):
        _ = model.predict(zeros[dtype](Shape(12, 1)))
    assert_almost_equal(model.score(X, y), 1.0, atol=1e-7)

    var params = fresh.get_params()
    params.cv = None
    params.n_jobs = None
    _ = fresh.set_params(params).set_params(max_iter=0, fit_intercept=False).fit(X, y)
    assert_equal(fresh.mse_path_.shape[1], 5)
    assert_equal(fresh.n_iter_, 0)
    assert_equal(fresh.predict(X).unsafe_get(4), 0)


def evaluate[lasso: Bool, dtype: DType](fixture: Fixture) raises:
    try:
        var X = fixture.array[dtype]("X")
        var y = fixture.array[dtype]("y")
        var model = _LeastAngleCV[lasso, dtype]()
        var params = model.get_params()
        params.fit_intercept = fixture.flag("fit_intercept")
        params.copy_X = fixture.flag("copy_X")
        params.max_iter = fixture.integer("max_iter")
        params.max_n_alphas = fixture.integer("max_n_alphas")
        params.positive = fixture.flag("positive")
        params.eps = fixture.number("eps")
        params.n_jobs = fixture.integer("n_jobs")
        var splits = fixture.integer("splits")
        if fixture.flag("shuffle"):
            params.cv = LinearCV(KFold(splits, shuffle=True, random_state=23))
        elif fixture.flag("time_series"):
            params.cv = LinearCV.from_cursor(TimeSeriesSplit(n_splits=splits).split(X.shape[0]))
        elif splits != 0:
            params.cv = LinearCV(splits)
        var precompute = fixture.integer("precompute")
        if precompute == 0 or precompute == 1:
            params.precompute = precompute == 1
        if precompute == 2:
            params.gram = fixture.array[dtype]("gram")
        _ = model.set_params(params).fit(X, y)
        var prediction = model.predict(X)
        var active = zeros[dtype](Shape(len(model.active_)))
        for i in range(len(model.active_)):
            active.unsafe_set(i, Scalar[dtype](model.active_[i]))
        var result = ResultLine(fixture.id)
        result.integer("bits", 32 if prediction.dtype == DType.float32 else 64)
        result.add("coef", model.coef_)
        result.add("intercept", model.intercept_)
        result.add("pred", prediction)
        result.add("alphas", model.alphas_)
        result.add("cv_alphas", model.cv_alphas_)
        result.add("mse_path", model.mse_path_)
        result.add("coef_path", model.coef_path_)
        result.add("active", active)
        result.scalar("alpha", Float64(model.alpha_))
        result.scalar("score", model.score(X, y, fixture.array[dtype]("weights")))
        result.integer("n_iter", model.n_iter_)
        result.integer("warnings", len(model.fit_warnings))
        result.emit()
    except error:
        report_error(fixture.id, error)


def run_fixture[dtype: DType](fixture: Fixture) raises:
    if fixture.flag("lasso"):
        evaluate[True, dtype](fixture)
    else:
        evaluate[False, dtype](fixture)


def main() raises:
    if len(argv()) == 1:
        contracts[False, DType.float32]()
        contracts[True, DType.float32]()
        contracts[False, DType.float64]()
        contracts[True, DType.float64]()
        print("PASS: LarsCV and LassoLarsCV contracts in Float32 and Float64")
        return
    for line in fixture_lines():
        var fixture = Fixture(line)
        if fixture.bits == 32:
            run_fixture[DType.float32](fixture)
        else:
            run_fixture[DType.float64](fixture)
