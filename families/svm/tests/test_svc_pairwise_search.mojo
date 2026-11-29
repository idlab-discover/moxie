"""Check precomputed SVC fold selection and emit results for sklearn parity."""
from std.testing import assert_equal, assert_raises, assert_true
from numojo import Item, Shape
from moxie.model_selection import (
    ErrorPolicy, GridSearchCV, IndexArray, IndexSplit, cross_val_score, select_rows,
)
from moxie.svm import SVC
from model_selection_adapter import Dense, Labels, PrecomputedSVCSearch


def main() raises:
    var X = Dense(Shape(12, 2))
    var y = Labels()
    var fit_weights = Dense(Shape(12))
    var score_weights = Dense(Shape(12))
    for row in range(12):
        var label = row % 2
        y.append(Float64(2 * label - 1))
        X[Item(row, 0)] = Float64(row % 5 - 2 + label)
        X[Item(row, 1)] = Float64(row % 3 - label)
        fit_weights[Item(row)] = Float64(1 + row % 3)
        score_weights[Item(row)] = Float64(1 + row % 5)
    var gram = X @ X.T()
    var model = SVC(kernel="precomputed", tol=1e-9)
    var adapter = PrecomputedSVCSearch(n_splits=3)
    var folds = List[IndexSplit]()
    for fold in range(3):
        var train = IndexArray(Shape(8))
        var test = IndexArray(Shape(4))
        var position = 0
        for row in range(11, -1, -1):
            if row // 4 == fold:
                test[Item(row % 4)] = Int64(row)
            else:
                train[Item(position)] = Int64(row)
                position += 1
        folds.append(IndexSplit(train^, test^))

    assert_equal(len(adapter.default_cv(gram, y)), 3)
    with assert_raises(contains="square kernel matrix"):
        _ = adapter.default_cv(X, y)
    with assert_raises(contains="sample weights require one value per sample"):
        _ = cross_val_score[PrecomputedSVCSearch](
            model, gram, y, adapter, adapter.default_scorer(), folds, None, Dense(Shape(1)),
        )
    with assert_raises(contains="requires SVC"):
        _ = cross_val_score[PrecomputedSVCSearch](
            SVC(), gram, y, adapter, adapter.default_scorer(), folds, None, None,
            error_score=ErrorPolicy(True, 0.0),
        )
    var scores = cross_val_score[PrecomputedSVCSearch](
        model, gram, y, adapter, adapter.default_scorer(), folds, fit_weights.copy(), score_weights.copy(),
        error_score=ErrorPolicy(True, 0.0),
    )
    for fold in range(3):
        ref train = folds[fold].train
        ref test = folds[fold].test
        var block = adapter.input_rows(gram, test, train)
        assert_equal(block.shape, Shape(4, 8))
        for row in range(4):
            for column in range(8):
                var original_row = Int(test[Item(row)])
                var original_column = Int(train[Item(column)])
                assert_equal(block[Item(row, column)], gram[Item(original_row, original_column)])
        var linear = SVC(kernel="linear", tol=1e-9)
        _ = linear.fit(select_rows(X, train), select_rows(y, train), select_rows(fit_weights, train))
        assert_equal(scores[Item(fold)], linear.score(
            select_rows(X, test), select_rows(y, test), select_rows(score_weights, test),
        ))
        print("cv", scores[Item(fold)])
    assert_true(not model.__sklearn_is_fitted__())

    var grid = Dict[String, List[Float64]]()
    grid["C"] = [0.05, 0.5, 2.0]
    var search = GridSearchCV[PrecomputedSVCSearch](
        model, grid, adapter, cv=folds^, return_train_score=True, error_score=ErrorPolicy(True, 0.0),
    )
    _ = search.fit(gram, y, fit_weights^, score_weights^)
    var results = search.cv_results_()
    ref train_scores = results.scores.train_scores.value()
    for candidate in range(3):
        print("rank", results.rank_test_score[Item(candidate, 0)])
        for fold in range(3):
            print("test", results.scores.test_scores[Item(candidate, fold, 0)])
            print("train", train_scores[Item(candidate, fold, 0)])
    print("best", search.best_params_()["C"])
    var query_rows = IndexArray(Shape(4))
    for row in range(4):
        query_rows[Item(row)] = Int64(3 * row + 1)
    var query = select_rows(gram, query_rows)
    for label in search.predict(query):
        print("predict", label)
    var decisions = search.decision_function(query)
    for row in range(decisions.size):
        print("decision", decisions[Item(row)])
