"""Exercise typed incremental forwarding and emit exact sklearn comparisons."""
from numojo import NDArray, Item, Shape, array
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import ClassifierClasses, clone
from moxie.compose import ColumnTable
from moxie.metadata_routing import MetadataRequest
from moxie.multioutput import (
    MultiOutputClassifier, MultiOutputClassifierPartialFitMetadata,
    MultiOutputRegressor, MultiOutputRegressorPartialFitMetadata,
)


@fieldwise_init
struct BatchOptions(Movable):
    var rows: List[Int]
    var last: Bool


@fieldwise_init
struct BatchMetadata(Movable):
    var rows: Dict[String, List[Int]]
    var flags: Dict[String, Bool]


struct BatchRecorder[label: DType](
    Copyable,
    MultiOutputRegressorPartialFitMetadata,
    MultiOutputClassifierPartialFitMetadata,
    ClassifierClasses,
):
    comptime Input = NDArray[DType.float64]
    comptime Target = NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime Classes = Self.Target
    comptime SampleWeight = Self.Input
    comptime Params = NoneType
    comptime PartialFitParams = BatchOptions
    comptime PartialFitMetadata = BatchMetadata

    var selected: Optional[Scalar[Self.label]]
    var classes: Self.Classes
    var updates: Int
    var rows_request: MetadataRequest["rows"]
    var last_request: MetadataRequest["last"]

    def __init__(out self) raises:
        self.selected = None
        self.classes = Self.Classes(Shape(0))
        self.updates = 0
        self.rows_request = MetadataRequest["rows"]()
        self.last_request = MetadataRequest["last"]()

    def route_partial_fit_metadata(self, metadata: Self.PartialFitMetadata) raises -> Self.PartialFitParams:
        var rows = self.rows_request.route(metadata.rows)
        var last = self.last_request.route(metadata.flags)
        if len(metadata.rows) != Int(Bool(rows)) or len(metadata.flags) != Int(Bool(last)):
            raise Error("TypeError: unexpected incremental metadata")
        return BatchOptions(rows^.or_else([0]), last.or_else(False))

    def get_params(self, deep: Bool = True) -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        var result = Self()
        result.rows_request = self.rows_request.copy()
        result.last_request = self.last_request.copy()
        return result^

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


def update_regressor[E: MultiOutputRegressorPartialFitMetadata](
    mut child: E, X: E.Input, y: E.Target, metadata: E.PartialFitMetadata,
) raises:
    var params = child.route_partial_fit_metadata(metadata)
    child.partial_fit_with_params(X, y, params)


def update_classifier[E: MultiOutputClassifierPartialFitMetadata](
    mut child: E, X: E.Input, y: E.Target, metadata: E.PartialFitMetadata,
    classes: Optional[E.Classes] = None,
) raises:
    var params = child.route_partial_fit_metadata(metadata)
    child.partial_fit_with_params(X, y, classes, params)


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

    var routed_regressor = clone(regressor)
    with assert_raises(contains="UnsetMetadataPassedError: rows"):
        _ = routed_regressor.partial_fit(table, y, partial_fit_metadata=BatchMetadata({"rows": [2]}, {}))
    assert_false(routed_regressor.__sklearn_is_fitted__())
    assert_false(Bool(routed_regressor.feature_names_in_))
    routed_regressor.estimator.rows_request.set("batch_rows")
    routed_regressor.estimator.last_request.set(True)
    var routed_first = BatchMetadata({"batch_rows": [1, 2]}, {"last": True})
    var routed_next = BatchMetadata({"batch_rows": [1, 2]}, {"last": False})
    emit("routed_reg_first", routed_regressor.partial_fit(
        table, y, partial_fit_metadata=routed_first,
    ).predict(table))
    with assert_raises(contains="unexpected incremental metadata"):
        _ = routed_regressor.partial_fit(
            X, y, partial_fit_metadata=BatchMetadata({"batch_rows": [0], "extra": [2]}, {}),
        )
    for model in routed_regressor.estimators_:
        assert_equal(model.updates, 1)
    assert_equal(routed_regressor.feature_names_in_.value(), ["time"])
    emit("routed_reg_after_rejection", routed_regressor.predict(table))
    emit("routed_reg_next", routed_regressor.partial_fit(
        X, y, partial_fit_metadata=routed_next,
    ).predict(X))
    emit("routed_reg_defaults", routed_regressor.partial_fit(
        X, y, partial_fit_metadata=BatchMetadata({}, {}),
    ).predict(X))

    classifier.estimator.rows_request.set("batch_rows")
    classifier.estimator.last_request.set(True)
    var routed_classifier = clone(classifier)
    assert_false(routed_classifier.__sklearn_is_fitted__())
    var dense_prediction = routed_classifier.partial_fit(
        X, labels, classes.copy(), partial_fit_metadata=routed_first,
    ).predict(X)
    emit("routed_clf_first", dense_prediction)
    var named_classifier = clone(classifier)
    var named_prediction = named_classifier.partial_fit(
        table, labels, classes.copy(), partial_fit_metadata=routed_first,
    ).predict(table)
    assert_equal(named_prediction.tolist(), dense_prediction.tolist())
    assert_equal(named_classifier.feature_names_in_.value(), ["time"])
    with assert_raises():
        _ = named_classifier.partial_fit(wrong_names, labels, partial_fit_metadata=routed_next)
    for model in named_classifier.estimators_:
        assert_equal(model.updates, 1)
    emit("routed_clf_next", named_classifier.partial_fit(
        table, labels, partial_fit_metadata=routed_next,
    ).predict(table))
    emit("routed_clf_classes_0", named_classifier.classes_[0])
    emit("routed_clf_classes_1", named_classifier.classes_[1])

    var child_regressor = clone(routed_regressor)
    with assert_raises(contains="unexpected incremental metadata"):
        update_regressor(
            child_regressor, X, y, BatchMetadata({"extra": [2]}, {}),
        )
    assert_false(child_regressor.__sklearn_is_fitted__())
    update_regressor(child_regressor, X, y, routed_first)
    emit("parent_reg_first", child_regressor.predict(X))
    update_regressor(child_regressor, X, y, routed_next)
    emit("parent_reg_next", child_regressor.predict(X))
    for model in child_regressor.estimators_:
        assert_equal(model.updates, 2)

    var child_classifier = clone(named_classifier)
    with assert_raises(contains="first partial_fit requires classes"):
        update_classifier(child_classifier, X, labels, routed_first)
    assert_false(child_classifier.__sklearn_is_fitted__())
    update_classifier(child_classifier, X, labels, routed_first, classes^)
    emit("parent_clf_first", child_classifier.predict(X))
    with assert_raises(contains="unexpected incremental metadata"):
        update_classifier(
            child_classifier, X, labels, BatchMetadata({}, {"extra": False}),
        )
    for model in child_classifier.estimators_:
        assert_equal(model.updates, 1)
    update_classifier(child_classifier, X, labels, routed_next)
    emit("parent_clf_next", child_classifier.predict(X))
    emit("parent_clf_classes_0", child_classifier.classes_[0])
    emit("parent_clf_classes_1", child_classifier.classes_[1])
