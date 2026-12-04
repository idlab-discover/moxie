# SPDX-License-Identifier: BSD-3-Clause
"""Calibration cross-validation with independently routed accuracy scorers."""

from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.calibration._model_selection import _CalibratedAccuracy
from moxie.utils.multiclass import StringTarget
from moxie.base import SupervisedScorer
from moxie.metadata_routing import FitScoreMetadataRequestProvider
from moxie.calibration import (
    CalibratedCVAdapter,
    CalibratedClassifierCV,
    CalibratedNumericCVAdapter,
    CalibratedStringCVAdapter,
    CalibratedStringClassifierCV,
    CalibrationSearchValue,
    adapt_classifier,
    make_numeric_calibrator,
)
from moxie.model_selection import (
    ErrorPolicy, GridSearchCV, KFold, ParameterGrid, RandomizedSearchCV, cross_validate,
)
from moxie.model_selection._validation import _RoutedMultimetricScoringAdapter
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from numojo import Item, NDArray, Shape


comptime Array = NDArray[DType.float64]
comptime Weights = Dict[String, Array]


def make_scorers[
    E: SupervisedScorer & FitScoreMetadataRequestProvider & Deinitable,
    Y: Movable & Deinitable,
    dtype: DType,
](scorer: _CalibratedAccuracy[E, Y, dtype]) raises -> List[_CalibratedAccuracy[E, Y, dtype]]:
    var first = scorer.copy()
    var second = scorer.copy()
    var plain = scorer.copy()
    var unset = scorer.copy()
    _ = first.set_score_request(sample_weight="first_weight")
    _ = second.set_score_request(sample_weight="training_weight")
    _ = plain.set_score_request(sample_weight=False)
    _ = unset.set_score_request(sample_weight=None)
    return [first^, second^, plain^, unset^]


def check_cv[A: _RoutedMultimetricScoringAdapter](
    model: A.Scorer.Estimator, X: A.Scorer.Input, y: A.Scorer.Target,
    adapter: A, weights: Weights, var scorers: List[A.Scorer],
) raises where A.ScoringMetadataValue == Array and conforms_to(A.Scorer, Copyable) and conforms_to(A.Scorer.Metadata, Defaultable):
    comptime Metadata = Dict[String, A.ScoringMetadataValue]
    ref metadata = rebind[Metadata](weights)
    var unset = scorers.pop()
    var first = scorers[0].copy()
    var names: List[String] = ["first", "second", "plain"]
    var error = ErrorPolicy(True, 0.0)
    var splitter = KFold(3, shuffle=True, random_state=17)
    var result = cross_validate[A](
        model, X, y, adapter, scorers, names, cv=splitter, metadata=metadata,
        return_train_score=True, return_estimator=True, return_indices=True, error_score=error,
    )
    var indices = result.indices.take()
    assert_equal(len(indices), 3)
    assert_equal(len(result.estimators.value()), 3)
    var materialized = cross_validate[A](
        model, X, y, adapter, scorers, names, cv=indices^, metadata=metadata,
        return_train_score=True, error_score=error,
    )
    var default = cross_validate[A](
        model, X, y, adapter, scorers, names, metadata=metadata,
        return_train_score=True, error_score=error,
    )

    var single = cross_validate[A](
        model, X, y, adapter, cv=splitter, scoring=first^, metadata=metadata,
        error_score=error,
    )
    for fold in range(3):
        assert_false(result.status[fold].failed)
        assert_true(result.estimators.value()[fold].__sklearn_is_fitted__())
        assert_equal(single.scores.test_scores[Item(0, fold, 0)], result.scores.test_scores[Item(0, fold, 0)])
        for metric in range(3):
            var cell = Item(0, fold, metric)
            assert_equal(result.scores.test_scores[cell], materialized.scores.test_scores[cell])
            assert_equal(
                result.scores.train_scores.value()[cell], materialized.scores.train_scores.value()[cell],
            )
            print(result.scores.train_scores.value()[cell], result.scores.test_scores[cell])
    for fold in range(5):
        for metric in range(3):
            var cell = Item(0, fold, metric)
            print(default.scores.train_scores.value()[cell], default.scores.test_scores[cell])
    assert_false(model.__sklearn_is_fitted__())

    var invalid = weights.copy()
    invalid["estimator_score_only"] = weights["first_weight"].copy()
    with assert_raises(contains="unexpected metadata: estimator_score_only"):
        _ = cross_validate[A](model, X, y, adapter, scorers, names, metadata=rebind[Metadata](invalid))
    _ = invalid.pop("estimator_score_only")
    invalid["first_weight"] = Array(Shape(2))
    with assert_raises(contains="inconsistent cross-validation sample weights for first_weight"):
        _ = cross_validate[A](model, X, y, adapter, scorers, names, metadata=rebind[Metadata](invalid))
    scorers[2] = unset^
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_validate[A](model, X, y, adapter, scorers, names, metadata=metadata)


def main() raises:
    var n = 30
    var X = NDArray[DType.float32](Shape(n, 2))
    var y = Array(Shape(n))
    var ints = NDArray[DType.int64](Shape(n))
    var strings = List[String](capacity=n)
    var calibration = Array(Shape(n))
    var training = Array(Shape(n))
    var scoring = Array(Shape(n))
    for i in range(n):
        var label = i % 3
        X[Item(i, 0)] = Float32(2 * label + i % 7)
        X[Item(i, 1)] = Float32(i % 5 - label)
        y[Item(i)] = Float64(5 * label - 7)
        ints[Item(i)] = Int64((1 << 54) + label)
        strings.append(String(label))
        calibration[Item(i)] = Float64(1 + (i * 5) % 11)
        training[Item(i)] = Float64(1 + (i * 2) % 7)
        scoring[Item(i)] = Float64(1 + (i * 7) % 13)
    var metadata = {
        "sample_weight": calibration^,
        "training_weight": training^,
        "first_weight": scoring^,
    }

    var base = GaussianNB()
    _ = base.set_fit_request(sample_weight="training_weight")
    var model = CalibratedClassifierCV(adapt_classifier(base^), cv=2)
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="estimator_score_only")
    var X64 = X.astype[DType.float64]()
    var adapter = CalibratedCVAdapter(model, X64)
    # The second scorer shares the base's training alias. Its weights are sliced
    # by scored rows, while the base gets the same vector sliced by training rows.
    check_cv[type_of(adapter)](model, X64, y, adapter, metadata, make_scorers(adapter.default_scorer()))

    comptime Adapter = type_of(adapter)
    var scorers = make_scorers(adapter.default_scorer())
    _ = scorers.pop()
    var names: List[String] = ["first", "second", "plain"]
    var methods: List[CalibrationSearchValue] = [CalibrationSearchValue("sigmoid")]
    var grid = ParameterGrid[CalibrationSearchValue]({"method": methods^})
    var error = ErrorPolicy(True, 0.0)
    var search = GridSearchCV[Adapter](
        model, grid, adapter, scoring=scorers.copy(), metric_names=names.copy(),
        refit=String("first"), return_train_score=True, error_score=error,
    )
    var random = RandomizedSearchCV[Adapter](
        model, grid, adapter, scoring=scorers.copy(), metric_names=names.copy(), n_iter=1,
        random_state=17, refit=String("second"), return_train_score=True, error_score=error,
    )
    var first_weights = {"first_weight": metadata["first_weight"].copy()}
    var second_weights = {"training_weight": metadata["training_weight"].copy()}
    var fit_only_weights = {"sample_weight": metadata["sample_weight"].copy()}
    var short_first = {"first_weight": Array(Shape(1))}
    var short_second = {"training_weight": Array(Shape(1))}
    with assert_raises(contains="NotFittedError"):
        _ = search.score(X64, y, metadata=first_weights)
    with assert_raises(contains="NotFittedError"):
        _ = random.score(X64, y, metadata=second_weights)
    _ = search.fit(X64, y, metadata=metadata)
    _ = random.fit(X64, y, metadata=metadata)
    with assert_raises(contains="unexpected metadata"):
        _ = search.score(X64, y, metadata=second_weights)
    with assert_raises(contains="unexpected metadata"):
        _ = random.score(X64, y, metadata=first_weights)
    with assert_raises(contains="unexpected metadata"):
        _ = search.score(X64, y, metadata=fit_only_weights)
    with assert_raises(contains="inconsistent cross-validation sample weights"):
        _ = search.score(X64, y, metadata=short_first)
    with assert_raises(contains="inconsistent cross-validation sample weights"):
        _ = random.score(X64, y, metadata=short_second)
    var first_score = search.score(X64, y, metadata=first_weights)
    var second_score = random.score(X64, y, metadata=second_weights)
    assert_equal(search.score(X64, y), search.score(X64, y, metadata=Weights()))
    assert_equal(random.score(X64, y), random.score(X64, y, metadata=Weights()))
    assert_true(first_score != second_score)
    print(first_score, second_score)
    var cv = cross_validate[Adapter](
        model, X64, y, adapter, scorers, names, metadata=metadata,
        return_train_score=True, error_score=error,
    )
    var grid_scores = search.cv_results_().scores.copy()
    var random_scores = random.cv_results_().scores.copy()
    for fold in range(5):
        for metric in range(3):
            var cell = Item(0, fold, metric)
            assert_equal(grid_scores.test_scores[cell], cv.scores.test_scores[cell])
            assert_equal(random_scores.test_scores[cell], cv.scores.test_scores[cell])
            assert_equal(grid_scores.train_scores.value()[cell], cv.scores.train_scores.value()[cell])
            assert_equal(random_scores.train_scores.value()[cell], cv.scores.train_scores.value()[cell])

    var int_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = int_base.set_fit_request(sample_weight="training_weight")
    var numeric = make_numeric_calibrator(int_base^, cv=2)
    _ = numeric.set_fit_request(sample_weight=True).set_score_request(sample_weight="estimator_score_only")
    var int_adapter = CalibratedNumericCVAdapter(numeric, X)
    check_cv[type_of(int_adapter)](numeric, X, ints, int_adapter, metadata, make_scorers(int_adapter.default_scorer()))

    var string_base = GaussianNB[StringDomain]()
    _ = string_base.set_fit_request(sample_weight="training_weight")
    var string_model = CalibratedStringClassifierCV(string_base^, cv=2)
    _ = string_model.set_fit_request(sample_weight=True).set_score_request(sample_weight="estimator_score_only")
    var string_adapter = CalibratedStringCVAdapter(string_model, X)
    check_cv[type_of(string_adapter)](string_model, X, StringTarget(strings^), string_adapter, metadata, make_scorers(string_adapter.default_scorer()))
