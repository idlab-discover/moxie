"""Exercise typed incremental forwarding and emit exact sklearn comparisons."""
from numojo import NDArray, Item, Shape, array
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import ClassifierClasses, clone
from moxie.compose import ColumnTable
from moxie.multioutput import (
    MultiOutputClassifier, MultiOutputClassifierPartialFitParameters,
    MultiOutputRegressor, MultiOutputRegressorPartialFitParameters,
)


@fieldwise_init
struct BatchOptions(Movable):
    var rows: List[Int]
    var last: Bool


struct BatchRecorder[label: DType](
    Copyable,
    MultiOutputRegressorPartialFitParameters,
    MultiOutputClassifierPartialFitParameters,
    ClassifierClasses,
):
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime Classes = Self.Target
    comptime SampleWeight = Self.Input
    comptime Params = NoneType
    comptime PartialFitParams = BatchOptions

    var selected: Optional[Scalar[Self.label]]
    var classes: Self.Classes
    var updates: Int

    def __init__(out self) raises:
        self.selected = None
        self.classes = Self.Classes(Shape(0))
        self.updates = 0

    def get_params(self, deep: Bool = True) -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.selected)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self.updates = 0
        self.partial_fit_with_params(X, y, BatchOptions([0], False))
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self.partial_fit_with_params(X, y, BatchOptions([0], False))
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self:
        self.partial_fit_with_params(X, y, classes, BatchOptions([0], False))
        return self

    def partial_fit_with_params(
        mut self, X: Self.Input, y: Self.Target, partial_fit_params: Self.PartialFitParams,
    ) raises:
        var index = len(partial_fit_params.rows) - 1 if partial_fit_params.last else 0
        var selected = y[Item(partial_fit_params.rows[index])]
        if selected < 0:
            raise Error("ValueError: negative selected target")
        self.selected = selected
        self.updates += 1

    def partial_fit_with_params(
        mut self, X: Self.Input, y: Self.Target, classes: Optional[Self.Classes],
        partial_fit_params: Self.PartialFitParams,
    ) raises:
        if classes:
            self.classes = classes.value().copy()
        if self.classes.size == 0:
            raise Error("ValueError: component needs classes")
        self.partial_fit_with_params(X, y, partial_fit_params)

    def get_classes(self) raises -> Self.Target:
        return self.classes.copy()

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        if not self.selected:
            raise Error("NotFittedError: update the component first")
        var result = Self.Prediction(Shape(X.shape[0]))
        for i in range(X.shape[0]):
            result[Item(i)] = self.selected.value()
        return result^

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        raise Error("Test component does not implement standalone scoring")


def emit[dtype: DType](name: String, values: NDArray[dtype]) raises:
    for value in values.reshape(Shape(values.size)).tolist():
        print(name, value)


def main() raises:
    var X = NDArray[DType.float64](Shape(3, 1))
    var y = NDArray[DType.float64](Shape(3, 2))
    for i in range(3):
        X[Item(i, 0)] = Float64(i)
        y[Item(i, 0)] = Float64(10 + i)
        y[Item(i, 1)] = Float64(20 + i)
    var table = ColumnTable(X, ["time"])
    var wrong_names = ColumnTable(X, ["other"])
    var options = BatchOptions([1, 2], True)
    var regressor = MultiOutputRegressor(BatchRecorder[DType.float64](), n_jobs=2)

    y[Item(2, 1)] = -1
    with assert_raises(contains="negative selected target"):
        _ = regressor.partial_fit(table, y, partial_fit_params=options)
    assert_false(regressor.__sklearn_is_fitted__())
    assert_equal(len(regressor.estimators_), 0)
    assert_false(Bool(regressor.feature_names_in_))
    y[Item(2, 1)] = 22

    emit("reg_first", regressor.partial_fit(table, y, partial_fit_params=options).predict(table))
    assert_equal(regressor.feature_names_in_.value(), ["time"])
    with assert_raises():
        _ = regressor.partial_fit(wrong_names, y, partial_fit_params=options)
    options.last = False
    emit("reg_next", regressor.partial_fit(X, y, partial_fit_params=options).predict(X))
    for model in regressor.estimators_:
        assert_equal(model.updates, 2)
    assert_false(regressor.estimator.__sklearn_is_fitted__())
    assert_false(clone(regressor).__sklearn_is_fitted__())
    emit("reg_plain", regressor.partial_fit(X, y).predict(X))

    var labels = y.astype[DType.int64]()
    var classes: List[NDArray[DType.int64]] = [
        array[DType.int64]([12, 11, 10, 13], [4]),
        array[DType.int64]([22, 21, 20, 23], [4]),
    ]
    var classifier = MultiOutputClassifier(BatchRecorder[DType.int64](), n_jobs=2)
    with assert_raises(contains="first partial_fit requires classes"):
        _ = classifier.partial_fit(X, labels, partial_fit_params=options)
    options.last = True
    emit("clf_first", classifier.partial_fit(
        table, labels, classes.copy(), partial_fit_params=options,
    ).predict(table))
    assert_equal(classifier.feature_names_in_.value(), ["time"])
    options.last = False
    emit("clf_next", classifier.partial_fit(X, labels, partial_fit_params=options).predict(X))
    emit("clf_classes_0", classifier.classes_[0])
    emit("clf_classes_1", classifier.classes_[1])
    for model in classifier.estimators_:
        assert_equal(model.updates, 2)
    assert_false(classifier.estimator.__sklearn_is_fitted__())
    assert_false(clone(classifier).__sklearn_is_fitted__())
    assert_equal(options.rows, [1, 2])
