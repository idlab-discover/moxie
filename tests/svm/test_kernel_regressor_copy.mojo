"""Fitted snapshots for the two kernel regressors."""

from std.testing import assert_equal, assert_raises, assert_true

from moxie.base import clone
from moxie.feature_selection import DenseFeatureImportance, SelectFromModel
from moxie.svm import NuSVR, SVR
from moxie.svm._contracts import Dense, KernelProvider
from numojo import Item, Shape


struct LinearKernel(KernelProvider):
    def __init__(out self):
        pass

    def evaluate(self, X: Dense, training: Dense) raises -> Dense:
        return X @ training.T()


def _svr_coefficients(model: SVR) raises -> Dense:
    return model.coef_()


def _check_prefit_selector(model: SVR, X: Dense, y: Dense) raises:
    comptime Importance = DenseFeatureImportance[
        SVR, DType.float64, coefficients=_svr_coefficients,
    ]
    var selector = SelectFromModel(Importance(model.copy()), prefit=True)
    _ = selector.fit(X, y.copy())
    var selected = selector.transform(X)
    assert_equal(selected.shape[1], 1)
    var retrieved = selector.estimator_()
    retrieved.model.dual_coef_[Item(0, 0)] = 99.0
    assert_true(selector.estimator_().model.dual_coef_[Item(0, 0)] != 99.0)
    for row in range(selected.shape[0]):
        print("SVR", "selected", selected[Item(row, 0)])


def _report(
    name: String, prediction: Dense, expected: Dense, coefficients: Dense,
) raises:
    assert_equal(prediction.shape[0], 8)
    assert_equal(coefficients.shape[0], 1)
    assert_equal(coefficients.shape[1], 2)
    for row in range(prediction.shape[0]):
        assert_equal(prediction[Item(row)], expected[Item(row)])
        print(name, "prediction", prediction[Item(row)])
    for column in range(coefficients.shape[1]):
        print(name, "coefficient", coefficients[Item(0, column)])


def _check_svr(X: Dense, y: Dense, shifted_y: Dense) raises:
    var model = SVR(kernel="linear", C=2.0, tol=1e-9)
    with assert_raises(contains="NotFittedError"):
        _ = model.copy().predict(X)
    var names: List[String] = ["position", "offset"]
    _ = model.set_fit_request(sample_weight=String("fit_weights"))
    _ = model.fit(X, y, feature_names=names)
    var expected = model.predict(X, feature_names=names)
    var snapshot = model.copy()

    with assert_raises(contains="NotFittedError"):
        _ = clone(model).predict(X)
    var first_support = snapshot.support_[Item(0)]
    model.support_[Item(0)] = -1
    assert_equal(snapshot.support_[Item(0)], first_support)
    _ = model.set_fit_request(sample_weight=False)
    var requests = snapshot.get_metadata_routing()
    assert_equal(requests.fit.requested_name().value(), String("fit_weights"))
    _ = model.fit(X, shifted_y)
    assert_true(model.predict(X)[Item(0)] > expected[Item(0)] + 5.0)
    assert_equal(snapshot.feature_names_in_.value(), names)
    _report(
        "SVR", snapshot.predict(X, feature_names=names), expected,
        snapshot.coef_(),
    )
    _check_prefit_selector(snapshot, X, y)


def _check_nu_svr(X: Dense, y: Dense, shifted_y: Dense) raises:
    var model = NuSVR(kernel="linear", C=2.0, tol=1e-9)
    with assert_raises(contains="NotFittedError"):
        _ = model.copy().predict(X)
    _ = model.fit(X, y)
    var expected = model.predict(X)
    var snapshot = model.copy()
    with assert_raises(contains="NotFittedError"):
        _ = clone(model).predict(X)
    var first_dual = snapshot.dual_coef_[Item(0, 0)]
    model.dual_coef_[Item(0, 0)] = first_dual + 1.0
    assert_equal(snapshot.dual_coef_[Item(0, 0)], first_dual)

    _ = model.set_params(kernel=String("callable"))
    var provider = LinearKernel()
    _ = model.fit_with_kernel(X, y, provider)
    _report("NuSVR", snapshot.predict(X), expected, snapshot.coef_())

    var callable_expected = model.predict(X, provider)
    var callable_snapshot = model.copy()
    _ = model.fit_with_kernel(X, shifted_y, provider)
    assert_true(model.predict(X, provider)[Item(0)] > callable_expected[Item(0)] + 5.0)
    var prediction = callable_snapshot.predict(X, provider)
    for row in range(prediction.shape[0]):
        assert_equal(prediction[Item(row)], callable_expected[Item(row)])
        print("callable-NuSVR", "prediction", prediction[Item(row)])


def main() raises:
    var X = Dense(Shape(8, 2))
    var y = Dense(Shape(8))
    var shifted_y = Dense(Shape(8))
    for row in range(8):
        var position = Float64(row) - 3.5
        var offset = Float64(row % 2)
        X[Item(row, 0)] = position
        X[Item(row, 1)] = offset
        y[Item(row)] = 2.0 * position - 0.5 * offset + Float64(row % 3) / 8.0
        shifted_y[Item(row)] = y[Item(row)] + 10.0
    _check_svr(X, y, shifted_y)
    _check_nu_svr(X, y, shifted_y)
