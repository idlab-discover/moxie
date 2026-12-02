from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import BaseEstimator, RegressorMixin, clone
from moxie.utils.validation import check_is_fitted
from multioutput_demo import DemoRegressor, DemoParams


def exercise_generic[
    E: RegressorMixin
](mut estimator: E, X: E.Input, y: E.Target) raises -> E.Prediction:
    _ = estimator.fit(X, y)
    return estimator.predict(X)

def main() raises:

    var model = DemoRegressor(offset=2.0)
    var X: List[Float64] = [1.0, 2.0]
    var y: List[Float64] = [3.0, 4.0]
    with assert_raises():
        _ = model.predict(X)
    var result = exercise_generic(model, X, y)
    assert_equal(result[0], 3.0)
    assert_equal(result[1], 4.0)
    check_is_fitted(model)
    var params = model.get_params()
    params.offset = 7.0
    assert_equal(model.offset, 2.0)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.offset, 2.0)
    _ = fresh.set_params(params)
    assert_equal(fresh.offset, 7.0)
    assert_equal(model.offset, 2.0)
    _ = fresh.fit(X, y)
    _ = fresh.fit(X, y)
    assert_equal(fresh.predict(X)[0], 8.0)
    with assert_raises():
        _ = fresh.score(X, y)
    print("Core estimator contract checks passed")
