# SPDX-License-Identifier: BSD-3-Clause
"""Calibrated classifiers in model selection with independent fit weights."""

from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.utils.multiclass import StringTarget
from moxie.calibration import (
    CalibratedClassifierCV, CalibratedCVAdapter, CalibratedNumericClassifierCV,
    CalibratedNumericCVAdapter, CalibratedStringClassifierCV, CalibratedStringCVAdapter,
    CalibrationSearchValue, adapt_classifier, make_numeric_calibrator,
)
from moxie.base import ClassifierClasses
from moxie.model_selection import (
    ErrorPolicy, GridSearchCV, IndexArray, KFold, ParameterGrid, RandomizedSearchCV,
    RoutedSearchScoringAdapter,
    StratifiedKFold,
    cross_val_predict, cross_val_score, learning_curve, select_rows, validation_curve,
)
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain

comptime Array = NDArray[DType.float64]


def main() raises:
    var n = 30
    var X = Array(Shape(n, 2))
    var y = Array(Shape(n, 1))
    var calibration = Array(Shape(n))
    var scoring = Array(Shape(n))
    var training_backing = Array(Shape(2 * n))
    var training = training_backing.view_with_layout(
        Shape(n), NDArrayStrides(-2), 2 * (n - 1),
    )
    for i in range(n):
        var label = i % 3
        X[Item(i, 0)] = Float64(2 * label + i % 7)
        X[Item(i, 1)] = Float64(i % 5 - label)
        y[Item(i, 0)] = Float64(5 * label - 7)
        calibration[Item(i)] = Float64(1 + (i * 5) % 11)
        training[Item(i)] = Float64(1 + (i * 2) % 7)
        scoring[Item(i)] = Float64(1 + (i * 7) % 13)

    check_float_labels(X, y, calibration, training, scoring)
    check_strings(X, calibration, training, scoring, column=True)
    var integer_labels = NDArray[DType.int64](Shape(n, 1))
    var list_labels = List[Int](capacity=n)
    var float_backing = NDArray[DType.float32](Shape(n * 2))
    var float_labels = float_backing.view_with_layout(
        Shape(n, 1), NDArrayStrides(-2, 1), 2 * (n - 1),
    )
    for i in range(n):
        var label = (1 << 54) + i % 3
        integer_labels[Item(i, 0)] = Int64(label)
        list_labels.append(label)
        float_labels[Item(i, 0)] = Float32(5 * (i % 3) - 7)

    var int_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = int_base.set_fit_request(sample_weight="training_weight")
    var int_model = make_numeric_calibrator(int_base^, cv=2)
    check_numeric[run_search=True](int_model^, X, integer_labels, calibration, training, scoring)

    var list_base = GaussianNB()
    _ = list_base.set_fit_request(sample_weight="training_weight")
    check_numeric(make_numeric_calibrator(list_base^, cv=2), X, list_labels, calibration, training, scoring)

    var float_base = GaussianNB[NumericDomain[DType.float32]]()
    _ = float_base.set_fit_request(sample_weight="training_weight")
    var float_model = make_numeric_calibrator(float_base^, cv=2)
    check_numeric(float_model^, X, float_labels, calibration, training, scoring)

    var double_base = GaussianNB[NumericDomain[DType.float64]]()
    _ = double_base.set_fit_request(sample_weight="training_weight")
    check_numeric(make_numeric_calibrator(double_base^, cv=2), X, y, calibration, training, scoring)


    var feature_backing = NDArray[DType.float32](Shape(4 * n))
    var float_X = feature_backing.view_with_layout(
        Shape(n, 2), NDArrayStrides(-4, 2), 4 * (n - 1),
    )
    for i in range(n):
        for j in range(2):
            float_X[Item(i, j)] = Float32(X[Item(i, j)])
    check_float_labels(float_X, y.reshape(Shape(n)), calibration, training, scoring)
    check_strings(float_X, calibration, training, scoring)
    var wide_label_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = wide_label_base.set_fit_request(sample_weight="training_weight")
    check_numeric[run_search=True](
        make_numeric_calibrator(wide_label_base^, cv=2), float_X, integer_labels.reshape(Shape(n)),
        calibration, training, scoring,
    )
    var wide_list_base = GaussianNB()
    _ = wide_list_base.set_fit_request(sample_weight="training_weight")
    check_numeric(
        make_numeric_calibrator(wide_list_base^, cv=2), float_X, list_labels,
        calibration, training, scoring,
    )


def check_float_labels[feature_dtype: DType](
    X: NDArray[feature_dtype], y: Array, mut calibration: Array, mut training: Array,
    mut scoring: Array,
) raises:
    var n = X.shape[0]
    var base = GaussianNB()
    _ = base.set_fit_request(sample_weight="training_weight")
    var model = CalibratedClassifierCV(adapt_classifier(base^), cv=2)
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var adapter = CalibratedCVAdapter(model, X)
    comptime if feature_dtype == DType.float64:
        comptime assert type_of(adapter) == type_of(CalibratedCVAdapter(model))
    comptime Adapter = type_of(adapter)
    var metadata = {
        "sample_weight": calibration.view(),
        "training_weight": training.view(),
    }

    var prediction = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    assert_equal(prediction.ndim, 1)
    assert_equal(adapter.split_target(y).ndim, 1)
    var folds = adapter.default_cv(X, y)
    var explicit = cross_val_predict[Adapter](
        model, X, y, adapter, cv=adapter.default_cv(X, y), metadata=metadata,
    )
    var unweighted = cross_val_predict[Adapter](model, X, y, adapter, metadata=Dict[String, Array]())
    var shuffled = cross_val_predict[Adapter](
        model, X, y, adapter, cv=KFold(3, shuffle=True, random_state=17), metadata=metadata,
    )
    for i in range(n):
        assert_equal(prediction[Item(i)], explicit[Item(i)])
        print(prediction[Item(i)], unweighted[Item(i)], shuffled[Item(i)])
    assert_false(model.__sklearn_is_fitted__())

    var score_metadata = {"scoring_weight": scoring.view()}
    var all_weights = metadata.copy()
    all_weights["scoring_weight"] = scoring.view()
    var routed_scores = cross_val_score[Adapter](
        model, X, y, adapter, metadata=all_weights, error_score=ErrorPolicy(True, 0.0),
    )
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, fit_metadata=adapter.route_fit_metadata(model, metadata),
        score_metadata=score_metadata, error_score=ErrorPolicy(True, 0.0),
    )
    for fold_index in range(len(folds)):
        ref fold = folds[fold_index]
        var manual = model.__sklearn_clone__()
        _ = manual.fit(
            select_rows(X, fold.train).astype[DType.float64](), select_rows(y, fold.train),
            metadata={
                "sample_weight": select_rows(calibration, fold.train),
                "training_weight": select_rows(training, fold.train),
            },
        )
        var test_X = select_rows(X, fold.test).astype[DType.float64]()
        var expected = manual.predict(test_X)
        for i in range(fold.test.size):
            assert_equal(prediction[Item(Int(fold.test[Item(i)]))], expected[Item(i)])
        var score = manual.score(
            test_X, select_rows(y, fold.test), sample_weight=select_rows(scoring, fold.test),
        )
        assert_equal(scores[Item(fold_index)], score)
        assert_equal(routed_scores[Item(fold_index)], score)
        print(scores[Item(fold_index)])

    check_search[Adapter, randomized=True](model, X, y, adapter, all_weights, adapter.split_target(y))
    var configuration = model.__sklearn_clone__()
    adapter.configure(configuration, {
        "cv": CalibrationSearchValue(3), "n_jobs": CalibrationSearchValue(1),
        "ensemble": CalibrationSearchValue(False),
    })
    assert_equal(configuration.cv[Int], 3)
    assert_equal(configuration.n_jobs.value(), 1)
    assert_false(configuration.ensemble[Bool])
    adapter.configure(configuration, {
        "cv": CalibrationSearchValue(None), "n_jobs": CalibrationSearchValue(None),
        "ensemble": CalibrationSearchValue("auto"),
    })
    assert_true(configuration.cv.isa[type_of(None)]())
    assert_false(Bool(configuration.n_jobs))
    assert_equal(configuration.ensemble[String], "auto")
    with assert_raises(contains="unsupported calibration search parameter or value type"):
        adapter.configure(configuration, {"method": CalibrationSearchValue(1)})
    with assert_raises(contains="unsupported calibration search parameter or value type"):
        adapter.configure(configuration, {"unknown": CalibrationSearchValue("isotonic")})
    assert_equal(configuration.method, "sigmoid")

    var unknown = {"scoring_weight": calibration.view()}
    with assert_raises(contains="unexpected metadata"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=unknown)
    var short = {"training_weight": Array(Shape(3))}
    with assert_raises(contains="inconsistent cross-validation sample weights"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=short)
    with assert_raises(contains="expected a feature matrix and one label per row"):
        _ = cross_val_predict[Adapter](model, X, calibration.reshape(Shape(3, 10)), adapter, metadata=metadata)
    with assert_raises(contains="one label per row"):
        _ = adapter.split_target(Array(Shape(n, 0)))
    with assert_raises(contains="expected a feature matrix and one label per row"):
        _ = cross_val_predict[Adapter](
            model, NDArray[feature_dtype](Shape(n * 2)), y, adapter, metadata=metadata,
        )
    _ = model.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = learning_curve[Adapter](model, X, y, adapter, metadata=all_weights)

def check_numeric[
    E: ClassifierClasses & Deinitable, label_dtype: DType, feature_dtype: DType,
    *, run_search: Bool = False,
](
    var model: CalibratedNumericClassifierCV[E, label_dtype],
    X: NDArray[feature_dtype], y: CalibratedNumericClassifierCV[E, label_dtype].Target,
    calibration: Array, training: Array, scoring: Array,
) raises:
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var adapter = CalibratedNumericCVAdapter(model, X)
    comptime Adapter = type_of(adapter)
    var fit_weights = {
        "sample_weight": calibration.copy(),
        "training_weight": training.copy(),
    }
    var predicted: NDArray[label_dtype] = cross_val_predict[Adapter](
        model, X, y, adapter, metadata=fit_weights,
    )
    var splitter = StratifiedKFold(3, shuffle=True, random_state=17)
    var shuffled = cross_val_predict[Adapter](
        model, X, y, adapter, cv=splitter, split_target=adapter.split_target(y),
        metadata=fit_weights,
    )
    assert_equal(predicted.ndim, 1)
    assert_equal(predicted.size, X.shape[0])
    for i in range(predicted.size):
        print(predicted[Item(i)], shuffled[Item(i)])

    var all_weights = fit_weights.copy()
    all_weights["scoring_weight"] = scoring.copy()
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, metadata=all_weights, error_score=ErrorPolicy(True, 0.0),
    )
    assert_equal(scores.size, 5)
    for i in range(scores.size):
        print(scores[Item(i)])
    comptime if run_search:
        check_search[Adapter](model, X, y, adapter, all_weights, adapter.split_target(y))
    assert_false(model.__sklearn_is_fitted__())

    with assert_raises(contains="unexpected metadata"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=all_weights)
    with assert_raises(contains="inconsistent cross-validation sample weights"):
        _ = cross_val_predict[Adapter](
            model, X, y, adapter, metadata={"training_weight": Array(Shape(3))},
        )
    comptime if Adapter.Target == NDArray[label_dtype]:
        var columns = NDArray[label_dtype](Shape(X.shape[0], 2))
        with assert_raises(contains="one label per row"):
            _ = cross_val_predict[Adapter](
                model, X, rebind[Adapter.Target](columns), adapter, metadata=fit_weights,
            )
        with assert_raises(contains="one label per row"):
            _ = adapter.split_target(rebind[Adapter.Target](columns))
    _ = model.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_score[Adapter](model, X, y, adapter, metadata=all_weights)


def check_strings[feature_dtype: DType](
    X: NDArray[feature_dtype], calibration: Array, training: Array, scoring: Array,
    *, column: Bool = False,
) raises:
    var n = X.shape[0]
    var names = ["éland", "ant", "yak"]
    var labels = List[String](capacity=n)
    for i in range(n):
        labels.append(names[i % 3].copy())
    var y = StringTarget(labels, n, 1) if column else StringTarget(labels)
    var base = GaussianNB[StringDomain]()
    _ = base.set_fit_request(sample_weight="training_weight")
    var model = CalibratedStringClassifierCV(base^, cv=2)
    _ = model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    var adapter = CalibratedStringCVAdapter(model, X)
    comptime Adapter = type_of(adapter)
    var metadata = {
        "sample_weight": calibration.copy(),
        "training_weight": training.copy(),
    }
    var predicted = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    var explicit = cross_val_predict[Adapter](
        model, X, y, adapter, cv=adapter.default_cv(X, y), metadata=metadata,
    )
    var fit_weights = adapter.route_fit_metadata(model, metadata)
    var resolved = cross_val_predict[Adapter](model, X, y, adapter, fit_metadata=fit_weights)
    var shuffled = cross_val_predict[Adapter](
        model, X, y, adapter,
        cv=StratifiedKFold(3, shuffle=True, random_state=17), split_target=adapter.split_target(y),
        metadata=metadata,
    )
    assert_equal(predicted.rank(), 1)
    assert_equal(predicted.rows(), n)
    assert_false(model.__sklearn_is_fitted__())
    for i in range(n):
        assert_equal(predicted.get(i), explicit.get(i))
        assert_equal(predicted.get(i), resolved.get(i))
        print(predicted.get(i), shuffled.get(i))

    metadata["scoring_weight"] = scoring.copy()
    var scores = cross_val_score[Adapter](
        model, X, y, adapter, metadata=metadata, error_score=ErrorPolicy(True, 0.0),
    )
    for i in range(scores.size):
        print(scores[Item(i)])
    check_search[Adapter](model, X, y, adapter, metadata, adapter.split_target(y))

    # One alias may feed both fit and score. Verify the score route retains it.
    _ = model.set_score_request(sample_weight="training_weight")
    var shared = {"sample_weight": calibration.copy(), "training_weight": training.copy()}
    var routed = adapter.route_scoring_metadata(model, shared, None)
    assert_equal(len(routed[0]), 2)
    assert_equal(len(routed[1]), 1)
    assert_equal(routed[1]["training_weight"][Item(4)], training[Item(4)])

    with assert_raises(contains="unexpected metadata"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=metadata)
    with assert_raises(contains="unexpected metadata"):
        _ = cross_val_score[Adapter](model, X, y, adapter, metadata=metadata)
    with assert_raises(contains="consistent cross-validation sample weights"):
        _ = cross_val_predict[Adapter](
            model, X, y, adapter, metadata={"training_weight": Array(Shape(3))},
        )
    with assert_raises(contains="expected a feature matrix and one label per row"):
        _ = cross_val_predict[Adapter](model, X, StringTarget(labels, n // 2, 2), adapter)
    with assert_raises(contains="one label per row"):
        _ = adapter.split_target(StringTarget([], n, 0))
    _ = model.set_score_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_score[Adapter](model, X, y, adapter, metadata=shared)
    _ = model.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cross_val_predict[Adapter](model, X, y, adapter, metadata=shared)


def check_search[A: RoutedSearchScoringAdapter, *, randomized: Bool = False](
    model: A.Scorer.Estimator, X: A.Scorer.Input, y: A.Scorer.Target, adapter: A,
    weights: Dict[String, A.ScoringMetadataValue], var split_target: IndexArray,
) raises where A.Value == CalibrationSearchValue and A.ScoringMetadataValue == Array:
    var methods: List[A.Value] = [
        rebind_var[A.Value](CalibrationSearchValue("sigmoid")),
        rebind_var[A.Value](CalibrationSearchValue("isotonic")),
    ]
    var inner_folds: List[A.Value] = [
        rebind_var[A.Value](CalibrationSearchValue(2)),
        rebind_var[A.Value](CalibrationSearchValue(3)),
    ]
    var grid = {
        "method": methods.copy(),
        "cv": inner_folds^,
    }
    var search = GridSearchCV[A](
        model, grid, adapter, return_train_score=True, error_score=ErrorPolicy(True, 0.0),
    )
    var score_weights = Dict[String, A.ScoringMetadataValue]()
    score_weights["scoring_weight"] = weights["scoring_weight"].copy()
    with assert_raises(contains="NotFittedError"):
        _ = search.score(X, y, metadata=score_weights)
    _ = search.fit(X, y, metadata=weights)
    with assert_raises(contains="unexpected metadata"):
        _ = search.score(X, y, metadata=weights)
    var short: Dict[String, A.ScoringMetadataValue] = {
        "scoring_weight": rebind_var[A.ScoringMetadataValue](Array(Shape(1))),
    }
    with assert_raises(contains="inconsistent cross-validation sample weights"):
        _ = search.score(X, y, metadata=short)
    var results = search.cv_results_()
    ref test_scores = results.scores.test_scores
    ref train_scores = results.scores.train_scores.value()
    for candidate in range(test_scores.shape[0]):
        for fold in range(test_scores.shape[1]):
            print(train_scores[Item(candidate, fold, 0)], test_scores[Item(candidate, fold, 0)])
    print(search.best_index_(), search.score(X, y, metadata=score_weights))

    comptime if randomized:
        var distributions: Dict[String, List[A.Value]] = {
            "method": [rebind_var[A.Value](CalibrationSearchValue("isotonic"))],
            "cv": [rebind_var[A.Value](CalibrationSearchValue(3))],
        }
        var random_search = RandomizedSearchCV[A](
            model, ParameterGrid[A.Value](distributions), adapter, n_iter=1, random_state=13,
            return_train_score=True, error_score=ErrorPolicy(True, 0.0),
        )
        _ = random_search.fit(X, y, metadata=weights)
        with assert_raises(contains="unexpected metadata"):
            _ = random_search.score(X, y, metadata=weights)
        var random_results = random_search.cv_results_()
        ref random_test = random_results.scores.test_scores
        ref random_train = random_results.scores.train_scores.value()
        for fold in range(random_test.shape[1]):
            print(random_train[Item(0, fold, 0)], random_test[Item(0, fold, 0)])
        print(random_search.best_index_(), random_search.score(X, y, metadata=score_weights))

        var unknown = weights.copy()
        unknown["unknown_weight"] = weights["scoring_weight"].copy()
        with assert_raises(contains="unexpected metadata"):
            _ = validation_curve[A](
                model, X, y, adapter, param_name="method", param_range=methods,
                metadata=unknown,
            )
        with assert_raises(contains="inconsistent cross-validation sample weights"):
            _ = learning_curve[A](model, X, y, adapter, metadata=short)

    var policy = ErrorPolicy(True, 0.0)
    var splits = adapter.default_cv(X, y)
    var splitter = KFold(3, shuffle=True, random_state=17)
    var scores = validation_curve[A](
        model, X, y, adapter, param_name="method", param_range=methods,
        metadata=weights, error_score=policy,
    )
    var split_scores = validation_curve[A](
        model, X, y, adapter, param_name="method", param_range=methods,
        cv=splitter, split_target=split_target.copy(), metadata=weights, error_score=policy,
    )
    for candidate in range(scores[0].shape[0]):
        for fold in range(scores[0].shape[1]):
            print(scores[0][Item(candidate, fold)], scores[1][Item(candidate, fold)])
        for fold in range(split_scores[0].shape[1]):
            print(split_scores[0][Item(candidate, fold)], split_scores[1][Item(candidate, fold)])

    var train_sizes = Array(Shape(2))
    train_sizes[Item(0)] = 0.5
    train_sizes[Item(1)] = 1.0
    var learning = learning_curve[A](
        model, X, y, adapter, cv=splits^, metadata=weights, train_sizes=train_sizes.copy(),
        error_score=policy,
    )
    var shuffled = learning_curve[A](
        model, X, y, adapter, cv=splitter, split_target=split_target^, metadata=weights,
        train_sizes=train_sizes^, shuffle=True, random_state=31, return_times=True,
        error_score=policy,
    )
    assert_true(Bool(shuffled.fit_times))
    assert_true(Bool(shuffled.score_times))
    for candidate in range(learning.train_sizes.size):
        print(learning.train_sizes[Item(candidate)], shuffled.train_sizes[Item(candidate)])
        for fold in range(learning.train_scores.shape[1]):
            print(learning.train_scores[Item(candidate, fold)], learning.test_scores[Item(candidate, fold)])
        for fold in range(shuffled.train_scores.shape[1]):
            print(shuffled.train_scores[Item(candidate, fold)], shuffled.test_scores[Item(candidate, fold)])
