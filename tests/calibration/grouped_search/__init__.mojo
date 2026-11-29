# SPDX-License-Identifier: BSD-3-Clause
"""Shared search and curve contracts for the grouped calibration fixtures."""

from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_raises
from moxie.base import ProbabilityPredictor
from moxie.calibration import CalibrationSearchValue, GroupedCalibrationMetadata
from moxie.model_selection import (
    ErrorPolicy, GridSearchCV, GroupKFold, IndexArray, ParameterGrid,
    RandomizedSearchCV, RoutedSearchScoringAdapter, SearchAdapter, learning_curve, validation_curve,
)

comptime Array = NDArray[DType.float64]


def check_search[A: SearchAdapter, E: ProbabilityPredictor & Deinitable](
    model: A.Scorer.Estimator, X: A.Scorer.Input, y: A.Scorer.Target,
    adapter: A, outer: IndexArray, fit: A.Scorer.Metadata, score: A.Scorer.Metadata,
    split_target: IndexArray, wide_X: E.Input,
) raises where (
    A.Value == CalibrationSearchValue
    and A.Scorer.Metadata == GroupedCalibrationMetadata
    and not conforms_to(A, RoutedSearchScoringAdapter)
    and A.Scorer.Estimator == E
    and E.Input == Array
    and E.Probabilities == Array
):
    var methods: List[A.Value] = [
        rebind_var[A.Value](CalibrationSearchValue("sigmoid")),
        rebind_var[A.Value](CalibrationSearchValue("isotonic")),
    ]
    var cv = GroupKFold(3)
    var policy = ErrorPolicy(True, 0.0)
    var grid = GridSearchCV[A](
        model, {"method": methods.copy()}, adapter,
        return_train_score=True, error_score=policy,
    )
    var ungrouped_fit = rebind[GroupedCalibrationMetadata](fit).copy()
    ungrouped_fit.groups = None
    with assert_raises(contains="groups are required"):
        _ = grid.fit(
            X, y, rebind[A.Scorer.Metadata](ungrouped_fit), score,
            cv=cv, groups=outer.copy(), split_target=split_target.copy(),
        )
    _ = grid.fit(X, y, fit, score, cv=cv, groups=outer.copy(), split_target=split_target.copy())
    var results = grid.cv_results_()
    ref train = results.scores.train_scores.value()
    ref test = results.scores.test_scores
    assert_equal(test.shape, Shape(2, 3, 1))
    for candidate in range(2):
        for fold in range(3):
            print("grid", train[Item(candidate, fold, 0)], test[Item(candidate, fold, 0)])
    print("best", grid.best_index_(), grid.score(X, y, metadata=score))
    ref fitted = rebind[E](grid.best_estimator_())
    var p = rebind_var[Array](fitted.predict_proba(wide_X))
    assert_equal(p.shape[1], 2)
    for row in range(p.shape[0]):
        print("refit", p[Item(row, 0)], p[Item(row, 1)])

    var distribution = ParameterGrid[A.Value]({"method": [methods[1].copy()]})
    var random = RandomizedSearchCV[A](
        model, distribution, adapter, n_iter=1, random_state=13,
        return_train_score=True, error_score=policy,
    )
    _ = random.fit(X, y, fit, score, cv=cv, groups=outer.copy(), split_target=split_target.copy())
    var random_results = random.cv_results_()
    for fold in range(3):
        print(
            "random", random_results.scores.train_scores.value()[Item(0, fold, 0)],
            random_results.scores.test_scores[Item(0, fold, 0)],
        )
    print("random_best", random.best_index_(), random.score(X, y, metadata=score))

    var validation = validation_curve[A](
        model, X, y, adapter, param_name="method", param_range=methods, cv=cv,
        groups=outer.copy(), split_target=split_target.copy(),
        fit_metadata=fit, score_metadata=score, error_score=policy,
    )
    for candidate in range(2):
        for fold in range(3):
            print("validation", validation[0][Item(candidate, fold)], validation[1][Item(candidate, fold)])

    var sizes = Array(Shape(2))
    sizes[Item(0)] = 0.5
    sizes[Item(1)] = 1.0
    var learning = learning_curve[A](
        model, X, y, adapter, cv=cv, groups=outer.copy(), split_target=split_target.copy(),
        train_sizes=sizes^, fit_metadata=fit, score_metadata=score, error_score=policy,
    )
    for size in range(2):
        print("size", learning.train_sizes[Item(size)])
        for fold in range(3):
            print("learning", learning.train_scores[Item(size, fold)], learning.test_scores[Item(size, fold)])
