"""Dense multioutput estimators forward a borrowed, heterogeneous fit record."""
from numojo import NDArray, Item, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import Predictor, clone
from moxie.compose import ColumnTable
from moxie.multioutput import (
    ClassifierChain, MultiOutputClassifier, MultiOutputFitParameters,
    MultiOutputRegressor, RegressorChain,
)
from moxie.model_selection import KFold


@fieldwise_init
struct RowFitParams(Movable):
    var rows: List[Int]
    var last: Bool


# Exercise fitting and prediction without requiring a component copy.
struct SelectRow[label: DType](Movable, MultiOutputFitParameters, Predictor):
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime Params = NoneType
    comptime FitParams = RowFitParams

    var selected: Optional[Scalar[Self.label]]
    var first_prefix: Float64

    def __init__(out self):
        self.selected = None
        self.first_prefix = 0

    def __sklearn_clone__(self) -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.selected)

    def get_params(self, deep: Bool = True) -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self.fit_with_params(X, y, RowFitParams([0], False))
        return self

    def fit_with_params(
        mut self, X: Self.Input, y: Self.Target, fit_params: Self.FitParams,
    ) raises:
        if not len(fit_params.rows):
            raise Error("ValueError: specify at least one row")
        var index = len(fit_params.rows) - 1 if fit_params.last else 0
        var row = fit_params.rows[index]
        if row < 0 or row >= X.shape[0]:
            raise Error("ValueError: invalid row")
        var selected = y[Item(row)]
        if selected < 0:
            raise Error("ValueError: negative selected target")
        self.selected = selected
        if X.shape[1] > 1:
            self.first_prefix = X[Item(0, 1)]

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        if not self.selected:
            raise Error("NotFittedError: select a row first")
        var result = Self.Prediction(Shape(X.shape[0]))
        for i in range(X.shape[0]):
            result[Item(i)] = self.selected.value()
        return result^


def emit[label: DType](name: String, values: NDArray[label]) raises:
    for value in values.reshape(Shape(values.size)).tolist():
        print(name, value)


def main() raises:
    var X = NDArray[DType.float64](Shape(3, 1))
    var y = NDArray[DType.float64](Shape(3, 2))
    var labels = NDArray[DType.int64](Shape(3, 2))
    for i in range(3):
        X[Item(i, 0)] = Float64(i)
        y[Item(i, 0)] = Float64(10 + i)
        y[Item(i, 1)] = Float64(20 + i)
        labels[Item(i, 0)] = Int64(i)
        labels[Item(i, 1)] = Int64(2 - i)
    var table = ColumnTable(X, ["time"])
    var params = RowFitParams([1, 2], True)

    var regressor = MultiOutputRegressor(SelectRow[DType.float64](), n_jobs=2)
    var predictions = regressor.fit(table, y, fit_params=params).predict(table)
    emit("regressor", predictions)
    assert_equal(regressor.feature_names_in_.value(), ["time"])
    assert_false(regressor.estimator.__sklearn_is_fitted__())
    assert_false(clone(regressor).__sklearn_is_fitted__())

    # The second column fails after the first can fit. Keep the previous fit.
    y[Item(2, 1)] = -1
    with assert_raises(contains="negative selected target"):
        _ = regressor.fit(X, y, fit_params=params)
    assert_equal(regressor.feature_names_in_.value(), ["time"])
    assert_equal(regressor.predict(table).tolist(), predictions.tolist())

    _ = regressor.fit(X, y)
    emit("regressor_default", regressor.predict(X))
    assert_false(Bool(regressor.feature_names_in_))

    var classifier = MultiOutputClassifier(SelectRow[DType.int64]())
    with assert_raises(contains="NotFittedError"):
        _ = classifier.predict(X)
    _ = classifier.fit(X, labels, fit_params=params)
    emit("classifier", classifier.predict(X))
    assert_equal(classifier.score(X, labels), 1.0 / 3.0)
    assert_equal(classifier.classes_[0].tolist(), [0, 1, 2])
    assert_equal(classifier.classes_[1].tolist(), [0, 1, 2])
    assert_false(classifier.estimator.__sklearn_is_fitted__())
    assert_false(clone(classifier).__sklearn_is_fitted__())

    params.last = False
    _ = classifier.fit(table, labels, fit_params=params)
    emit("classifier_refit", classifier.predict(table))
    assert_equal(classifier.feature_names_in_.value(), ["time"])
    assert_equal(params.rows, [1, 2])

    params.last = True
    var order: List[Int] = [1, 0]
    y[Item(2, 1)] = 22
    var reg_chain = RegressorChain(SelectRow[DType.float64](), cv=KFold(3), order=order.copy())
    # The record selects row 2, which does not exist in any training fold.
    var chain_predictions = reg_chain.fit(table, y, fit_params=params).predict(table)
    emit("regressor_chain", chain_predictions)
    print("regressor_chain_cv_prefix", reg_chain.estimators_[1].first_prefix)
    assert_equal(reg_chain.feature_names_in_.copy().or_else([]), ["time"])
    assert_false(reg_chain.estimator.__sklearn_is_fitted__())
    assert_false(clone(reg_chain).__sklearn_is_fitted__())

    y[Item(2, 0)] = -1
    with assert_raises(contains="negative selected target"):
        _ = reg_chain.fit(X, y, fit_params=params)
    assert_equal(reg_chain.feature_names_in_.copy().or_else([]), ["time"])
    assert_equal(reg_chain.predict(table).tolist(), chain_predictions.tolist())
    _ = reg_chain.fit(X, y)
    emit("regressor_chain_default", reg_chain.predict(X))
    assert_false(Bool(reg_chain.feature_names_in_))

    for i in range(3):
        labels[Item(i, 0)] = Int64(i % 2)
        labels[Item(i, 1)] = Int64(1 - i % 2)
    var cls_chain = ClassifierChain(SelectRow[DType.int64](), order=order.copy())
    _ = cls_chain.fit(table, labels, fit_params=params)
    emit("classifier_chain", cls_chain.predict(table))
    print("classifier_chain_teacher_prefix", cls_chain.estimators_[1].first_prefix)
    assert_equal(cls_chain.feature_names_in_.copy().or_else([]), ["time"])
    assert_equal(cls_chain.classes_[0].tolist(), [0, 1])
    assert_false(clone(cls_chain).__sklearn_is_fitted__())

    var cls_cv = ClassifierChain(SelectRow[DType.int64](), cv=KFold(3), order=order.copy())
    _ = cls_cv.fit(X, labels, fit_params=params)
    emit("classifier_chain_cv", cls_cv.predict(X))
    print("classifier_chain_cv_prefix", cls_cv.estimators_[1].first_prefix)
