"""Independent wrappers forward a borrowed, heterogeneous fit argument record."""
from numojo import NDArray, Item, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import Predictor, clone
from moxie.compose import ColumnTable
from moxie.multioutput import (
    MultiOutputClassifier, MultiOutputFitParameters, MultiOutputRegressor,
)


@fieldwise_init
struct RowFitParams(Movable):
    var rows: List[Int]
    var last: Bool


struct SelectRow[label: DType](Copyable, MultiOutputFitParameters, Predictor):
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime Params = NoneType
    comptime FitParams = RowFitParams

    var selected: Optional[Scalar[Self.label]]

    def __init__(out self):
        self.selected = None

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
    _ = classifier.fit(X, labels, fit_params=params)
    emit("classifier", classifier.predict(X))
    assert_equal(classifier.classes_[0].tolist(), [0, 1, 2])
    assert_equal(classifier.classes_[1].tolist(), [0, 1, 2])
    assert_false(classifier.estimator.__sklearn_is_fitted__())
    assert_false(clone(classifier).__sklearn_is_fitted__())

    params.last = False
    _ = classifier.fit(table, labels, fit_params=params)
    emit("classifier_refit", classifier.predict(table))
    assert_equal(classifier.feature_names_in_.value(), ["time"])
    assert_equal(params.rows, [1, 2])
