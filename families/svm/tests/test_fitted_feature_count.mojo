"""Fitted input width for SVM regressors and outlier detection."""

from std.testing import assert_equal, assert_raises
from moxie._feature_metadata import InputFeatureCount
from moxie.base import BaseEstimator, SupervisedEstimator, clone
from moxie.frozen import FrozenEstimator
from moxie.svm import LinearSVR, NuSVR, OneClassSVM, SVR
from moxie.svm._contracts import Dense, KernelProvider
from numojo import Item, Shape, zeros


struct LinearKernel(KernelProvider):
    def __init__(out self):
        pass

    def evaluate(self, X: Dense, training: Dense) raises -> Dense:
        return X @ training.T()


def _report_fitted[E: BaseEstimator & Deinitable & InputFeatureCount](
    name: String, var model: E, width: Int,
) raises:
    assert_equal(model.get_n_features_in(), width)
    with assert_raises(contains="AttributeError"):
        _ = clone(model).get_n_features_in()
    var frozen = FrozenEstimator(model^)
    assert_equal(clone(frozen).get_n_features_in(), width)
    print(name, width, frozen.get_n_features_in())


def _regressor[E: SupervisedEstimator & Deinitable & InputFeatureCount](
    name: String, var model: E, X: E.Input, wider: E.Input, y: E.Target,
    invalid_y: E.Target,
) raises:
    with assert_raises(contains="AttributeError"):
        _ = model.get_n_features_in()
    _ = model.fit(X, y)
    assert_equal(model.get_n_features_in(), 1)
    with assert_raises():
        _ = model.fit(wider, invalid_y)
    assert_equal(model.get_n_features_in(), 1)
    _ = model.fit(wider, y)
    _report_fitted(name, model^, 2)


def main() raises:
    var X = zeros[DType.float64](Shape(6, 1))
    var wider = zeros[DType.float64](Shape(6, 2))
    var y = zeros[DType.float64](Shape(6))
    var invalid_y = zeros[DType.float64](Shape(1))
    for row in range(6):
        var x = Float64(row) - 2.5
        X[Item(row, 0)] = x
        wider[Item(row, 0)] = x
        wider[Item(row, 1)] = Float64(row % 2)
        y[Item(row)] = 2.0 * x

    _regressor("SVR", SVR(kernel="linear"), X, wider, y, invalid_y)
    _regressor("NuSVR", NuSVR(kernel="linear"), X, wider, y, invalid_y)
    _regressor("LinearSVR", LinearSVR(random_state=0), X, wider, y, invalid_y)

    var one_class = OneClassSVM()
    with assert_raises(contains="AttributeError"):
        _ = one_class.get_n_features_in()
    _ = one_class.fit(X)
    assert_equal(one_class.get_n_features_in(), 1)
    with assert_raises():
        _ = one_class.fit(zeros[DType.float64](Shape(0, 2)))
    assert_equal(one_class.get_n_features_in(), 1)
    _ = one_class.fit(wider)
    _report_fitted("OneClassSVM", one_class^, 2)

    var precomputed = SVR(kernel="precomputed")
    _ = precomputed.fit(X @ X.T(), y)
    _report_fitted("precomputed-SVR", precomputed^, 6)

    var native_callable = SVR(kernel="callable")
    _ = native_callable.fit_with_kernel(wider, y, LinearKernel())
    _report_fitted("callable-SVR", native_callable^, 2)
