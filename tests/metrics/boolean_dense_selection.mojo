"""Exercise Boolean adapters through named scoring, prediction and search."""
from moxie.base import ClassifierMixin
from moxie.metrics import NamedScorer, accuracy_score, get_scorer
from moxie.model_selection import (
    DenseSupervisedAdapter, ErrorPolicy, GridSearchCV, IndexSplit,
    cross_val_predict, cross_val_score,
)
from moxie.svm import SVC
from numojo import Item, NDArray, Shape, Strides, array
from std.testing import assert_equal, assert_false, assert_raises

comptime Dense = NDArray[DType.float64]
comptime Labels = NDArray[DType.bool]
comptime BooleanList = List[Scalar[DType.bool]]
comptime ListModel = SVC[Scalar[DType.bool]]
comptime ListAdapter = DenseSupervisedAdapter[ListModel, BooleanList, S=NamedScorer[ListModel]]


struct MostFrequent(ClassifierMixin):
    """Test estimator that learns one Boolean majority per target column."""

    comptime Input = Dense
    comptime Target = Labels
    comptime Prediction = Labels
    comptime Params = Int
    comptime SampleWeight = Dense

    var _majorities: BooleanList

    def __init__(out self):
        self._majorities = []

    def get_params(self, deep: Bool = True) raises -> Int:
        return 0

    def set_params[origin: MutOrigin, p_origin: ImmOrigin](
        ref[origin] self, ref[p_origin] params: Int,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return len(self._majorities) > 0

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Dense, ref[y_origin] y: Labels,
    ) raises -> ref[self] Self:
        var columns = 1 if y.ndim == 1 else y.shape[1]
        self._majorities.clear()
        for column in range(columns):
            var positive = 0
            for row in range(X.shape[0]):
                var value = y[Item(row)] if y.ndim == 1 else y[Item(row, column)]
                positive += Int(value)
            self._majorities.append(positive > X.shape[0] - positive)
        return self

    def predict(self, X: Dense) raises -> Labels:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: call fit before predict")
        var n = X.shape[0]
        var columns = len(self._majorities)
        var result = Labels(Shape(n, columns) if columns > 1 else Shape(n))
        for row in range(n):
            for column in range(columns):
                if columns > 1:
                    result[Item(row, column)] = self._majorities[column]
                else:
                    result[Item(row)] = self._majorities[column]
        return result^

    def score(self, X: Dense, y: Labels, sample_weight: Optional[Dense] = None) raises -> Float64:
        return accuracy_score(y, self.predict(X), sample_weight=sample_weight)


comptime ArrayAdapter = DenseSupervisedAdapter[MostFrequent, Labels, S=NamedScorer[MostFrequent]]


def emit_folds(name: String, folds: List[IndexSplit]) raises:
    for fold in range(len(folds)):
        var line = String(name, "_split_", fold)
        for row in range(folds[fold].test.size):
            line += String(" ", folds[fold].test[Item(row)])
        print(line)


def emit[dtype: DType](name: String, values: NDArray[dtype]) raises:
    var line = name.copy()
    for value in values.tolist():
        line += String(" ", Float64(value))
    print(line)


def check_arrays(X: Dense, y: BooleanList, weights: Dense) raises:
    var model = MostFrequent()
    var adapter = ArrayAdapter(n_splits=3, scoring=get_scorer[MostFrequent]("f1"))
    var values = BooleanList(capacity=len(y))
    for value in y:
        values.append(not Bool(value))
    var vector = array[DType.bool](values, [len(y)])
    var column = array[DType.bool](values, [len(y), 1]).view_with_layout(
        Shape(len(y), 1), Strides(-1, 1), len(y) - 1,
    )
    emit_folds("vector", adapter.default_cv(X, vector))
    emit_folds("column", adapter.default_cv(X, column))

    var column_rows = adapter.target_rows(column, array[DType.int64]([2, 0], [2]))
    assert_equal(column_rows.shape.tolist(), [2, 1])
    assert_equal(column_rows[Item(0, 0)], column[Item(2, 0)])
    assert_equal(column_rows[Item(1, 0)], column[Item(0, 0)])
    column_rows[Item(1, 0)] = not Bool(column_rows[Item(1, 0)])
    assert_equal(column[Item(0, 0)], vector[Item(len(y) - 1)])

    emit("vector_f1", cross_val_score[ArrayAdapter](
        model, X, vector, adapter, error_score=ErrorPolicy(True, 0),
    ))
    emit("column_weighted_f1", cross_val_score[ArrayAdapter](
        model, X, column, adapter, fit_metadata=None, score_metadata=weights.copy(),
        error_score=ErrorPolicy(True, 0),
    ))
    var matrix = Labels(Shape(len(y), 2))
    for row in range(len(y)):
        matrix[Item(row, 0)] = vector[Item(row)]
        matrix[Item(row, 1)] = row < 8
    emit_folds("multilabel", adapter.default_cv(X, matrix))
    emit("multilabel_f1", cross_val_score[ArrayAdapter](
        model, X, matrix, adapter, scoring=get_scorer[MostFrequent]("f1_micro"),
        error_score=ErrorPolicy(True, 0),
    ))
    var predictions = cross_val_predict[ArrayAdapter](model, X, matrix, adapter)
    assert_equal(predictions.shape.tolist(), [len(y), 2])
    emit("multilabel_predict", predictions)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [12, 11]"):
        _ = adapter.default_cv(X, Labels(Shape(len(y) - 1)))
    with assert_raises(contains="rank-one or rank-two"):
        _ = adapter.default_cv(X, Labels(Shape(len(y), 1, 1)))


def set_candidate(mut model: ListModel, params: Dict[String, Float64]) raises:
    assert_equal(len(params), 1)
    _ = model.set_params(C=params["C"])


def check_lists(X: Dense, y: BooleanList, weights: Dense) raises:
    var model = ListModel(kernel="linear", tol=1e-8)
    var adapter = ListAdapter(set_candidate, n_splits=3, scoring=get_scorer[ListModel]("f1"))
    emit_folds("list", adapter.default_cv(X, y))
    emit("list_auc", cross_val_score[ListAdapter](
        model, X, y, adapter, scoring=get_scorer[ListModel]("roc_auc"),
        fit_metadata=weights.copy(), score_metadata=weights.copy(),
        error_score=ErrorPolicy(True, 0),
    ))
    var predictions = cross_val_predict[ListAdapter](model, X, y, adapter)
    emit("list_predict", array[DType.bool](predictions, [len(predictions)]))

    var grid = Dict[String, List[Float64]]()
    grid["C"] = [0.02, 1.0, 10.0]
    var search = GridSearchCV[ListAdapter](model, grid, adapter, error_score=ErrorPolicy(True, 0))
    with assert_raises(contains="NotFittedError"):
        _ = search.predict(X)
    _ = search.fit(X, y)
    assert_equal(search.n_splits_(), 3)
    print("search_best_index", search.best_index_())
    print("search_best_score", search.best_score_())
    emit("search_mean_score", search.cv_results_().mean_test_score)
    var refit = search.predict(X)
    emit("search_predict", array[DType.bool](refit, [len(refit)]))
    assert_false(model.__sklearn_is_fitted__())


def main() raises:
    var X = array[DType.float64](
        [2.2, -3.1, 1.23, 0.31, -2.4, -1.28, 3.3, 1.08, -2.2, 2.4, -1.18, -0.23],
        [12, 1],
    )
    var y: BooleanList = [
        True, False, True, True, False, False, True, False, False, True, False, False,
    ]
    var weights = array[DType.float64]([2, 1, 3, 1, 2, 3, 4, 2, 1, 5, 2, 1], [12])
    check_arrays(X, y, weights)
    check_lists(X, y, weights)
