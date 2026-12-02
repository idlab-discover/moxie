from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.utils.multiclass import StringTarget
from moxie.utils._random import RandomState
from moxie.base import clone
from moxie.frozen import FrozenEstimator
from moxie.metrics._classification import accuracy_score
from moxie.gaussian_process import GaussianProcessClassifier
from moxie.model_selection import (
    FixedThresholdClassifier, GroupShuffleSplit, IndexSplit, SplitSize, StratifiedKFold,
    ThresholdCVResults, TunedThresholdClassifierCV, select_rows,
)
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.svm import SVC
from numojo import Item, NDArray, Shape, Strides, array


comptime Weights = Optional[NDArray[DType.float64]]


def string_accuracy(y: StringTarget, predicted: StringTarget, weights: Weights) raises -> Float64:
    return accuracy_score(y, predicted, sample_weight=weights)


def constant_objective(y: StringTarget, predicted: StringTarget, weights: Weights) raises -> Float64:
    return 1.0


def emit(name: String, results: ThresholdCVResults, cutoff: Float64, score: Float64) raises:
    for point in range(results.thresholds.size):
        print(name, results.thresholds[Item(point)], results.scores[Item(point)])
    print(name + "_best", cutoff, score)

def emit_predictions[CV: Copyable & Deinitable](
    name: String, model: TunedThresholdClassifierCV[GaussianNB[StringDomain], CV],
    X: NDArray[DType.float64],
) raises:
    emit(name, model.cv_results_(), model.best_threshold_(), model.best_score_())
    var response = model.predict_proba(X)
    var labels = model.predict(X)
    for row in range(X.shape[0]):
        print(name + "_refit", response[Item(row, 1)])
        print(name + "_predict", Int(labels.get(row) == "zebra"))


def boolean_array_cases(X: NDArray[DType.float64], y: StringTarget) raises:
    comptime Labels = NDArray[DType.bool]
    var storage = Labels(Shape(y.rows(), 1))
    for row in range(y.rows()):
        storage[Item(y.rows() - 1 - row, 0)] = y.get(row) == "zebra"
    var labels = storage.view_with_layout(storage.shape, Strides(-1, 1), y.rows() - 1)
    var grid = array[DType.float64]([0.0, 0.25, 0.5, 0.75, 1.0], [5])
    var model = TunedThresholdClassifierCV(
        GaussianNB[NumericDomain[DType.bool]](),
        cv=3, thresholds=grid^, store_cv_results=True,
    )
    var params = model.get_params()
    for name in ["f1", "adjusted_rand_score", "neg_mean_squared_error"]:
        params.scoring = name.copy()
        var predicted: Labels = model.set_params(params).fit(X, labels).predict(X)
        var classes: Labels = model.classes_()
        assert_equal(predicted.shape.tolist(), [y.rows()])
        assert_equal(classes.tolist(), [False, True])
        var prefix = "boolean_array_" + name
        emit(prefix, model.cv_results_(), model.best_threshold_(), model.best_score_())
        var response = model.predict_proba(X)
        for row in range(y.rows()):
            print(prefix + "_refit", response[Item(row, 1)])
            print(prefix + "_predict", Int(predicted[Item(row)]))


def probability_cases(folds: List[IndexSplit]) raises:
    var X = array[DType.float64]([-2.9, -1.5, -0.4, 0.3, 0.8, 2.2, -2.1, -0.7, 0.1, 0.9, 1.7, 3.2], [12, 1])
    var y = StringTarget(["ant", "ant", "zebra", "ant", "zebra", "zebra",
                          "ant", "zebra", "ant", "zebra", "ant", "zebra"])
    boolean_array_cases(X, y)
    var fit_weights: List[Float64] = [1, 1, 2, 4, 1, 3, 1, 2, 3, 1, 5, 2]
    var score_weights = array[DType.float64]([2, 1, 3, 1, 4, 1, 4, 1, 3, 1, 2, 5], [12])
    var model = FixedThresholdClassifier(GaussianNB[StringDomain]())

    var automatic = TunedThresholdClassifierCV(
        GaussianNB[StringDomain](), cv=folds, thresholds=13,
        scoring=string_accuracy, store_cv_results=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = automatic.predict(X)
    var predicted = automatic.fit(
        X, y, fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
    ).predict(X)
    emit("automatic", automatic.cv_results_(), automatic.best_threshold_(), automatic.best_score_())
    ref fitted = automatic.estimator_()
    assert_true(fitted.__sklearn_is_fitted__())
    assert_equal(automatic.classes_().get(0), "ant")
    assert_equal(automatic.classes_().get(1), "zebra")
    var full_response = automatic.predict_proba(X)
    for row in range(X.size):
        print("automatic_refit", full_response[Item(row, 1)])
        print("automatic_predict", Int(predicted.get(row) == "zebra"))

    var requested = GaussianNB[StringDomain]()
    var routed = TunedThresholdClassifierCV(
        requested.copy(), cv=folds, thresholds=13,
        scoring=string_accuracy, store_cv_results=True,
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = routed.fit(X, y, metadata={"sample_weight": fit_weights.copy()})
    assert_false(routed.__sklearn_is_fitted__())
    _ = requested.set_fit_request(sample_weight="train_weights")
    routed = TunedThresholdClassifierCV(
        requested^, cv=folds, thresholds=13,
        scoring=string_accuracy, store_cv_results=True,
    )
    _ = routed.set_tuning_score_request(sample_weight="validation_weights")
    var metadata = {
        "train_weights": fit_weights.copy(), "validation_weights": score_weights.tolist(),
    }
    emit_predictions("routed", routed.fit(X, y, metadata=metadata), X)
    assert_equal(routed.best_threshold_(), automatic.best_threshold_())
    assert_equal(routed.best_score_(), automatic.best_score_())
    assert_equal(routed.cv_results_().scores.tolist(), automatic.cv_results_().scores.tolist())
    with assert_raises(contains="only once"):
        _ = routed.fit(X, y, metadata=metadata, score_weights=score_weights.view())
    with assert_raises(contains="one score weight per sample"):
        _ = routed.fit(X, y, metadata={"validation_weights": [1.0]})
    with assert_raises(contains="ASCII identifier"):
        _ = routed.set_tuning_score_request(sample_weight="invalid alias")
    assert_equal(routed.best_score_(), automatic.best_score_())

    var configured = routed.get_params()
    var cloned = clone(routed)
    assert_false(cloned.__sklearn_is_fitted__())
    _ = cloned.set_params(configured).fit(X, y, metadata=metadata)
    assert_equal(cloned.best_score_(), routed.best_score_())
    _ = cloned.set_tuning_score_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = cloned.fit(X, y, metadata=metadata)

    var column = StringTarget(y.values(), X.shape[0], 1)
    _ = automatic.fit(
        X, column, fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
    )
    emit_predictions("column", automatic, X)

    var single = List[IndexSplit]()
    single.append(folds[0].copy())
    var grid = array[DType.float32]([0.0, 0.27, 0.5, 0.5, 0.72, 1.0], [6])
    named_scoring_cases(X, y, score_weights, grid)
    binary_scoring_cases(X, score_weights, grid)
    var explicit = TunedThresholdClassifierCV(
        GaussianNB[StringDomain](), cv=single, thresholds=grid.copy(), refit=False,
        scoring=string_accuracy, store_cv_results=True, pos_label=String("ant"),
    )
    _ = explicit.fit(X, y, fit_weights=fit_weights.copy(), score_weights=score_weights.copy())
    grid[Item(0)] = -1
    emit("explicit", explicit.cv_results_(), explicit.best_threshold_(), explicit.best_score_())
    var recorded = explicit.cv_results_()
    recorded.thresholds[Item(0)] = -1
    assert_equal(explicit.cv_results_().thresholds[Item(0)], 0)
    var train_response = explicit.predict_proba(X)
    var reversed_predictions = explicit.predict(X)
    for row in range(X.size):
        print("explicit_refit", train_response[Item(row, 0)])
        print("explicit_predict", Int(reversed_predictions.get(row) == "zebra"))

    fractional_cases(X, y, fit_weights, score_weights)
    prefit_cases(X, y, score_weights, folds[0])
    splitter_cases(X, y, fit_weights, score_weights)

    var defaults = TunedThresholdClassifierCV(GaussianNB[StringDomain](), store_cv_results=True)
    _ = defaults.fit(X, y, sample_weight=fit_weights)
    emit("default", defaults.cv_results_(), defaults.best_threshold_(), defaults.best_score_())
    print("default_accuracy", defaults.score(X, y))
    var threshold = defaults.best_threshold_()
    var params = defaults.get_params()
    var fresh = clone(defaults)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.thresholds[Int], 100)
    params.cv = 1
    _ = defaults.set_params(params)
    with assert_raises(contains="n_splits"):
        _ = defaults.fit(X, y)
    assert_equal(defaults.best_threshold_(), threshold)
    params.cv = 5
    params.store_cv_results = False
    _ = defaults.set_params(params).fit(X, y)
    with assert_raises(contains="store_cv_results"):
        _ = defaults.cv_results_()

    with assert_raises(contains="several folds require refit=True"):
        _ = model._fit_tuned_threshold[DType.float64](X, y, folds, string_accuracy, refit=False)
    with assert_raises(contains="one score weight per sample"):
        _ = model._fit_tuned_threshold[DType.float64](
            X, y, folds, string_accuracy, score_weights=NDArray[DType.float64](Shape(1)),
        )
    with assert_raises(contains="one fit weight per sample"):
        _ = model._fit_tuned_threshold[DType.float64](
            X, y, single, string_accuracy, refit=False, fit_weights=List[Float64](length=1, fill=1.0),
        )
    with assert_raises(contains="only binary classification is supported"):
        var multioutput = StringTarget(y.values() + y.values(), X.shape[0], 2)
        _ = model._fit_tuned_threshold[DType.float64](
            X, multioutput, single, string_accuracy, refit=False,
        )
    with assert_raises(contains="sample index out of bounds"):
        single[0].test[Item(0)] = 12
        _ = model._fit_tuned_threshold[DType.float64](X, y, single, string_accuracy)


def named_scoring_cases(
    X: NDArray[DType.float64], y: StringTarget, weights: NDArray[DType.float64],
    grid: NDArray[DType.float32],
) raises:
    var model = TunedThresholdClassifierCV(
        GaussianNB[StringDomain](), cv=StratifiedKFold(3), scoring="accuracy",
        thresholds=grid.copy(), store_cv_results=True,
    )
    _ = model.fit(X, y, fit_weights=None, score_weights=weights.copy())
    emit_predictions("named_accuracy", model, X)

    var params = model.get_params()
    params.scoring = "matthews_corrcoef"
    _ = model.set_params(params)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X, y, fit_weights=None, score_weights=weights.copy())
    emit_predictions("named_matthews_corrcoef", fresh, X)

    params.scoring = "balanced_accuracy"
    _ = model.set_params(params).fit(X, y, fit_weights=None, score_weights=weights.copy())
    emit_predictions("named_balanced_accuracy", model, X)

    var averaged_names: List[String] = [
        "precision_macro", "precision_micro", "precision_weighted",
        "recall_macro", "recall_micro", "recall_weighted",
        "f1_macro", "f1_micro", "f1_weighted",
        "jaccard_macro", "jaccard_micro", "jaccard_weighted",
    ]
    for name in averaged_names:
        params.scoring = name.copy()
        _ = model.set_params(params).fit(X, y, fit_weights=None, score_weights=weights.copy())
        emit_predictions("named_" + name, model, X)

    var unweighted_names: List[String] = [
        "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
        "adjusted_mutual_info_score", "adjusted_rand_score", "completeness_score",
        "fowlkes_mallows_score", "homogeneity_score", "mutual_info_score",
        "normalized_mutual_info_score", "rand_score", "v_measure_score",
    ]
    for name in unweighted_names:
        params.scoring = name.copy()
        _ = model.set_params(params).fit(X, y)
        emit_predictions("named_" + name, model, X)
        var fitted_cutoff = model.best_threshold_()
        var fitted_score = model.best_score_()
        with assert_raises(contains="does not accept sample_weight"):
            _ = model.fit(X, y, fit_weights=None, score_weights=weights.copy())
        assert_equal(model.best_threshold_(), fitted_cutoff)
        assert_equal(model.best_score_(), fitted_score)

    var cutoff = model.best_threshold_()
    params.scoring = "not_a_scorer"
    _ = model.set_params(params)
    with assert_raises(contains="unsupported threshold scorer"):
        _ = model.fit(X, y)
    assert_equal(model.best_threshold_(), cutoff)

    params.scoring = "f1"
    with assert_raises(contains="requires numeric positive label 1"):
        _ = model.set_params(params).fit(X, y)

    params.scoring = "average_precision"
    with assert_raises(contains="requires numeric positive label 1"):
        _ = model.set_params(params).fit(X, y)
    params.scoring = "roc_auc"
    with assert_raises(contains="requires numeric predicted labels"):
        _ = model.set_params(params).fit(X, y)
    params.scoring = "neg_brier_score"
    with assert_raises(contains="requires numeric predicted labels"):
        _ = model.set_params(params).fit(X, y)
    assert_equal(model.best_threshold_(), cutoff)

    params.scoring = "top_k_accuracy"
    with assert_raises(contains="requires numeric predicted labels"):
        _ = model.set_params(params).fit(X, y)
    assert_equal(model.best_threshold_(), cutoff)

    var numeric_text = StringTarget(["0", "0", "1", "0", "1", "1",
                                     "0", "1", "0", "1", "0", "1"])
    for name in ["neg_log_loss", "d2_log_loss_score", "neg_mean_squared_error"]:
        params.scoring = name.copy()
        _ = model.set_params(params).fit(X, numeric_text, score_weights=weights.copy())
        var key = "named_string_" + name
        var fitted_cutoff = model.best_threshold_()
        emit(key, model.cv_results_(), fitted_cutoff, model.best_score_())
        var response = model.predict_proba(X)
        var labels = model.predict(X)
        for row in range(numeric_text.rows()):
            print(key + "_refit", response[Item(row, 1)])
            print(key + "_predict", Int(labels.get(row) == "1"))
        with assert_raises():
            _ = model.fit(X, y, score_weights=weights.copy())
        assert_equal(model.best_threshold_(), fitted_cutoff)

    for name in ["neg_max_error", "neg_median_absolute_error"]:
        params.scoring = name.copy()
        with assert_raises(contains="requires numeric labels"):
            _ = model.set_params(params).fit(X, numeric_text)

    for name in ["precision_samples", "recall_samples", "f1_samples", "jaccard_samples"]:
        params.scoring = name.copy()
        var fitted_cutoff = model.best_threshold_()
        with assert_raises(contains="samplewise metrics are not available"):
            _ = model.set_params(params).fit(X, y)
        assert_equal(model.best_threshold_(), fitted_cutoff)


def binary_scoring_cases(
    X: NDArray[DType.float64], weights: NDArray[DType.float64], grid: NDArray[DType.float32],
) raises:
    var y = array[DType.int64]([1, 1, 7, 1, 7, 7, 1, 7, 1, 7, 1, 7], [12])
    var model = TunedThresholdClassifierCV(
        GaussianNB[NumericDomain[DType.int64]](), cv=StratifiedKFold(3), scoring="f1",
        thresholds=grid.copy(), store_cv_results=True,
    )
    var params = model.get_params()
    var names: List[String] = ["precision", "recall", "f1", "jaccard"]
    for name in names:
        params.scoring = name.copy()
        _ = model.set_params(params).fit(X, y, score_weights=weights.copy())
        assert_false(Bool(model.get_params().pos_label))
        var key = "named_" + name
        emit(key, model.cv_results_(), model.best_threshold_(), model.best_score_())
        var response = model.predict_proba(X)
        var labels = model.predict(X)
        for row in range(y.size):
            print(key + "_refit", response[Item(row, 0)])
            print(key + "_predict", Int(labels[Item(row)] == 1))

    var ranking_names: List[String] = [
        "roc_auc", "roc_auc_ovr", "roc_auc_ovo", "roc_auc_ovr_weighted",
        "roc_auc_ovo_weighted", "average_precision",
    ]
    for name in ranking_names:
        params.scoring = name.copy()
        _ = model.set_params(params).fit(X, y, score_weights=weights.copy())
        var key = "named_" + name
        emit(key, model.cv_results_(), model.best_threshold_(), model.best_score_())
        var response = model.predict_proba(X)
        var labels = model.predict(X)
        var column = 0 if name == "average_precision" else 1
        for row in range(y.size):
            print(key + "_refit", response[Item(row, column)])
            print(key + "_predict", Int(labels[Item(row)] == 1))

    var predictions = model.predict(X)
    params.pos_label = Int64(7)
    with assert_raises(contains="requires pos_label=1"):
        _ = model.set_params(params).fit(X, y)
    var retained = model.predict(X)
    for row in range(y.size):
        assert_equal(retained[Item(row)], predictions[Item(row)])

    params.pos_label = None
    _ = model.set_params(params)
    with assert_raises(contains="pos_label is not a fitted class"):
        _ = model.fit(X, array[DType.int64]([2, 2, 7, 2, 7, 7, 2, 7, 2, 7, 2, 7], [12]))

    var zero_one = array[DType.int64]([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], [12])
    var regression_names: List[String] = [
        "d2_absolute_error_score", "explained_variance", "neg_max_error",
        "neg_mean_absolute_error", "neg_mean_absolute_percentage_error",
        "neg_mean_gamma_deviance", "neg_mean_poisson_deviance",
        "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error",
        "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "r2",
    ]
    for name in regression_names:
        params.scoring = name.copy()
        var score_weights: Weights = None
        if name != "neg_max_error":
            score_weights = weights.copy()
        _ = model.set_params(params).fit(X, y, score_weights=score_weights^)
        var key = "named_" + name
        var cutoff = model.best_threshold_()
        emit(key, model.cv_results_(), cutoff, model.best_score_())
        var response = model.predict_proba(X)
        var labels = model.predict(X)
        for row in range(y.size):
            print(key + "_refit", response[Item(row, 1)])
            print(key + "_predict", labels[Item(row)])
        if name == "neg_max_error":
            with assert_raises(contains="does not accept sample_weight"):
                _ = model.fit(X, y, score_weights=weights.copy())
        elif name == "neg_mean_gamma_deviance" or name == "neg_mean_poisson_deviance":
            with assert_raises(contains="Tweedie power"):
                _ = model.fit(X, zero_one, score_weights=weights.copy())
        assert_equal(model.best_threshold_(), cutoff)

    for name in ["neg_brier_score", "d2_brier_score", "neg_log_loss", "d2_log_loss_score", "top_k_accuracy"]:
        params.scoring = name.copy()
        _ = model.set_params(params).fit(X, zero_one, score_weights=weights.copy())
        var key = "named_" + name
        var cutoff = model.best_threshold_()
        emit(key, model.cv_results_(), cutoff, model.best_score_())
        var response = model.predict_proba(X)
        var labels = model.predict(X)
        for row in range(zero_one.size):
            print(key + "_refit", response[Item(row, 1)])
            print(key + "_predict", labels[Item(row)])
        if name != "top_k_accuracy":
            with assert_raises(contains="y_proba values must be finite and in [0, 1]"):
                _ = model.fit(X, y, score_weights=weights.copy())
            assert_equal(model.best_threshold_(), cutoff)
        else:
            assert_equal(cutoff, Float64(grid[Item(0)]))
            assert_equal(model.best_score_(), 1.0)

    var float_labels = array[DType.float32]([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], [12])
    var float_model = TunedThresholdClassifierCV(
        GaussianNB[NumericDomain[DType.float32]](), cv=StratifiedKFold(3), scoring="neg_log_loss",
        thresholds=grid.copy(), store_cv_results=True,
    )
    var float_params = float_model.get_params()
    for name in ["neg_log_loss", "d2_log_loss_score"]:
        float_params.scoring = name.copy()
        _ = float_model.set_params(float_params).fit(X, float_labels, score_weights=weights.copy())
        var key = "named_float32_" + name
        emit(key, float_model.cv_results_(), float_model.best_threshold_(), float_model.best_score_())
        var response = float_model.predict_proba(X)
        var labels = float_model.predict(X)
        for row in range(float_labels.size):
            print(key + "_refit", response[Item(row, 1)])
            print(key + "_predict", labels[Item(row)])


def splitter_cases(
    X: NDArray[DType.float64], y: StringTarget, fit_weights: List[Float64],
    score_weights: NDArray[DType.float64],
) raises:
    var stratified = TunedThresholdClassifierCV(
        GaussianNB[StringDomain](), cv=StratifiedKFold(3, shuffle=True, random_state=17),
        thresholds=9, scoring=string_accuracy, store_cv_results=True,
    )
    _ = stratified.fit(X, y, fit_weights=fit_weights.copy(), score_weights=score_weights.copy())
    emit_predictions("splitter_stratified", stratified, X)
    var fresh = clone(stratified)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().cv.n_splits, 3)
    var codes = array[DType.int64]([9, 9, 3, 9, 3, 3, 9, 3, 9, 3, 9, 3], [12])
    _ = fresh.fit(
        X, y, groups=None, split_target=codes.view(),
        fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
    )
    assert_equal(fresh.best_threshold_(), stratified.best_threshold_())
    var params = fresh.get_params()
    params.refit = False
    _ = fresh.set_params(params)
    with assert_raises(contains="several folds require refit=True"):
        _ = fresh.fit(X, y)
    assert_equal(fresh.best_threshold_(), stratified.best_threshold_())

    var groups = array[DType.int64]([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], [12])
    var grouped = TunedThresholdClassifierCV(
        GaussianNB[StringDomain](),
        cv=GroupShuffleSplit(1, test_size=SplitSize(2), random_state=17), refit=False,
        thresholds=9, scoring=string_accuracy, store_cv_results=True,
    )
    with assert_raises(contains="groups"):
        _ = grouped.fit(X, y)
    _ = grouped.fit(
        X, y, groups=groups.view(), fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
    )
    emit_predictions("splitter_grouped", grouped, X)
    with assert_raises(contains="groups"):
        _ = grouped.fit(X, y, groups=array[DType.int64]([0, 1], [2]))
    assert_true(grouped.__sklearn_is_fitted__())


def prefit_cases(
    X: NDArray[DType.float64], y: StringTarget, score_weights: NDArray[DType.float64],
    fold: IndexSplit,
) raises:
    var train = select_rows(X, fold.train)
    var validation = select_rows(X, fold.test)
    var labels = y.values()
    var train_target = StringTarget(select_rows(labels, fold.train))
    var target = StringTarget(select_rows(labels, fold.test))
    var weights = select_rows(score_weights, fold.test)
    var estimator = GaussianNB[StringDomain]()
    _ = estimator.fit(train, train_target)
    var frozen_tuner = TunedThresholdClassifierCV(
        FrozenEstimator(estimator.copy()), cv="prefit", refit=False, thresholds=9,
        scoring=string_accuracy,
    )
    var tuner = TunedThresholdClassifierCV(
        estimator^, cv="prefit", refit=False, thresholds=9,
        scoring=string_accuracy, store_cv_results=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = tuner.estimator_()
    _ = tuner.fit(validation, target, score_weights=weights.copy())
    emit_predictions("prefit_automatic", tuner, X)
    var threshold = tuner.best_threshold_()
    var frozen_clone = clone(frozen_tuner)
    assert_false(frozen_clone.__sklearn_is_fitted__())
    _ = frozen_clone.set_tuning_score_request(sample_weight="validation_weights")
    _ = frozen_clone.fit(validation, target, metadata={"validation_weights": weights.tolist()})
    assert_equal(frozen_clone.best_score_(), tuner.best_score_())
    assert_equal(frozen_clone.best_threshold_(), threshold)

    var fresh = clone(tuner)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(
        contains="NotFittedError: This GaussianNB instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator."
    ):
        _ = fresh.fit(validation, target)
    with assert_raises(contains="accepts score_weights only"):
        _ = tuner.fit(validation, target, sample_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    with assert_raises(contains="one score weight per sample"):
        _ = tuner.fit(validation, target, score_weights=score_weights.copy())
    var params = tuner.get_params()
    params.refit = True
    with assert_raises(contains="requires refit=False"):
        _ = tuner.set_params(params).fit(validation, target)
    params.refit = False
    params.cv = "unknown"
    with assert_raises(contains="only named CV mode"):
        _ = tuner.set_params(params).fit(validation, target)
    assert_equal(tuner.best_threshold_(), threshold)

    params.cv = "prefit"
    params.thresholds = array[DType.float32]([0.0, 0.25, 0.5, 0.75, 1.0], [5])
    _ = tuner.set_params(params).fit(validation, target, score_weights=weights.copy())
    emit_predictions("prefit_explicit", tuner, X)


def fractional_cases(
    X: NDArray[DType.float64], y: StringTarget,
    fit_weights: List[Float64], score_weights: NDArray[DType.float64],
) raises:
    var tuner = TunedThresholdClassifierCV(
        GaussianNB[StringDomain](), cv=0.4, random_state=42,
        refit=False, thresholds=9, scoring=string_accuracy, store_cv_results=True,
    )
    var fresh = clone(tuner)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    assert_equal(params.random_state.or_else(-1), 42)
    assert_equal(params.cv.fraction.or_else(-1), 0.4)
    for name in ["fractional_train", "fractional_full"]:
        _ = tuner.set_params(params).fit(
            X, y, fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
        )
        emit_predictions(name, tuner, X)
        params.refit = True

    var rng = RandomState(42)
    with assert_raises(contains="either the configured seed or an application-owned RNG"):
        _ = tuner.fit(X, y, rng)
    params.random_state = None
    params.refit = False
    _ = fresh.set_params(params)
    with assert_raises(contains="fractional CV requires a seed"):
        _ = fresh.fit(X, y)
    for name in ["fractional_stream_first", "fractional_stream_second"]:
        _ = fresh.set_params(params).fit(
            X, y, rng, fit_weights=fit_weights.copy(), score_weights=score_weights.copy(),
        )
        emit_predictions(name, fresh, X)
        params.refit = True

    var threshold = fresh.best_threshold_()
    params.random_state = 42
    for fraction in [0.0, 1.0, -0.3]:
        params.cv = fraction
        _ = fresh.set_params(params)
        with assert_raises(contains="size fraction must be in (0, 1)"):
            _ = fresh.fit(X, y)
    params.cv = 0.01
    with assert_raises(contains="train and test size must cover every class"):
        _ = fresh.set_params(params).fit(X, y)
    assert_equal(fresh.best_threshold_(), threshold)
    params.cv = 5
    with assert_raises(contains="application-owned RNG requires fractional CV"):
        _ = fresh.set_params(params).fit(X, y, rng)


def decision_case(folds: List[IndexSplit]) raises:
    var x: List[Float64] = [-2.9, -1.5, -0.4, 0.3, 0.8, 2.2, -2.1, -0.7, 0.1, 0.9, 1.7, 3.2]
    var gram = NDArray[DType.float64](Shape(len(x), len(x)))
    for row in range(len(x)):
        for column in range(len(x)):
            gram[Item(row, column)] = x[row] * x[column]
    var y: List[Float64] = [-3, -3, 7, -3, 7, 7, -3, 7, -3, 7, -3, 7]
    var model = TunedThresholdClassifierCV(
        SVC(kernel="precomputed"),
        cv=folds, thresholds=11, scoring="accuracy", store_cv_results=True,
    )
    _ = model.fit(gram, y)
    emit("pairwise", model.cv_results_(), model.best_threshold_(), model.best_score_())
    var response = model.decision_function(gram)
    var predicted = model.predict(gram)
    for row in range(len(x)):
        print("pairwise_refit", response[Item(row)])
        print("pairwise_predict", Int(predicted[row] == 7))

    var params = model.get_params()
    params.response_method = "predict_proba"
    _ = model.set_params(params)
    var cutoff = model.best_threshold_()
    with assert_raises(contains="predict_proba"):
        _ = model.fit(gram, y)
    assert_equal(model.best_threshold_(), cutoff)
    params.response_method = "auto"
    _ = model.set_params(params)
    assert_equal(model.predict(gram), predicted)

    var features = array[DType.float64](x, [len(x), 1])
    var calibrated = TunedThresholdClassifierCV(
        SVC(kernel="linear", probability=True, random_state=23),
        cv=folds, thresholds=11, scoring="accuracy", store_cv_results=True,
    )
    _ = calibrated.fit(features, y)
    emit("svc_probability", calibrated.cv_results_(), calibrated.best_threshold_(), calibrated.best_score_())
    var proba = calibrated.predict_proba(features)
    var calibrated_predictions = calibrated.predict(features)
    for row in range(len(x)):
        print("svc_probability_refit", proba[Item(row, 1)])
        print("svc_probability_predict", Int(calibrated_predictions[row] == 7))

    var labels: List[Int64] = [-3, -3, 7, -3, 7, 7, -3, 7, -3, 7, -3, 7]
    var averaged = TunedThresholdClassifierCV(
        SVC[Int64](kernel="precomputed"), response_method="decision_function",
        cv=folds, thresholds=11, scoring="f1_macro", store_cv_results=True,
    )
    _ = averaged.fit(gram, labels)
    emit("pairwise_f1", averaged.cv_results_(), averaged.best_threshold_(), averaged.best_score_())
    var averaged_response = averaged.decision_function(gram)
    var averaged_predictions = averaged.predict(gram)
    for row in range(len(x)):
        print("pairwise_f1_refit", averaged_response[Item(row)])
        print("pairwise_f1_predict", Int(averaged_predictions[row] == 7))

    var params_averaged = averaged.get_params()
    params_averaged.scoring = "roc_auc"
    _ = averaged.set_params(params_averaged).fit(gram, labels)
    emit("pairwise_auc", averaged.cv_results_(), averaged.best_threshold_(), averaged.best_score_())
    var ranked_response = averaged.decision_function(gram)
    var ranked_predictions = averaged.predict(gram)
    for row in range(len(x)):
        print("pairwise_auc_refit", ranked_response[Item(row)])
        print("pairwise_auc_predict", Int(ranked_predictions[row] == 7))


def mixed_dtype_case() raises:
    comptime Model = GaussianNB[StringDomain, DType.float32]
    var X = array[DType.float32]([-2, -1, 1, 2, -3, -0.4, 0.3, 3], [8, 1])
    var y = StringTarget(["ant", "ant", "zebra", "zebra", "ant", "ant", "zebra", "zebra"])
    var train_X = array[DType.float32]([-2, -1, 1, 2], [4, 1])
    var train_y = StringTarget(["ant", "ant", "zebra", "zebra"])
    var classifier = Model()
    _ = classifier.fit(train_X, train_y)
    var response = classifier.predict_proba(X)[Item(5, 1)]
    var cutoff = Float64(response) + 1e-12
    assert_equal(Float32(cutoff), response)
    var grid = array[DType.float64]([cutoff, 1.0], [2])
    var single = List[IndexSplit]()
    single.append(IndexSplit(array[DType.int64]([0, 1, 2, 3], [4]),
                            array[DType.int64]([4, 5, 6, 7], [4])))
    var model = TunedThresholdClassifierCV(
        Model(), cv=single, thresholds=grid^, scoring=constant_objective, refit=False,
    )
    _ = model.fit(X, y)
    assert_equal(model.best_threshold_(), cutoff)
    assert_equal(model.predict(X).get(5), "ant")


def score_only_requests() raises:
    var X = array[DType.float64]([0.0, 0.3, 0.6, 1.2, 1.5, 1.8], [6, 1])
    var y = array[DType.int64]([0, 0, 0, 1, 1, 1], [6])
    var weight = array[DType.float64]([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [6])
    var model = TunedThresholdClassifierCV(
        GaussianProcessClassifier(optimizer=None), cv=2, thresholds=5,
        scoring="accuracy", store_cv_results=True,
    )
    _ = model.fit(X, y, score_weights=weight.view())
    var expected = model.cv_results_()
    _ = model.set_tuning_score_request(sample_weight=True)
    _ = model.fit(X, y, metadata={"sample_weight": weight.view()})
    assert_equal(model.cv_results_().scores.tolist(), expected.scores.tolist())
    _ = model.set_tuning_score_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, y, metadata={"sample_weight": weight.view()})
    assert_equal(model.cv_results_().scores.tolist(), expected.scores.tolist())


def main() raises:
    score_only_requests()
    var folds = List[IndexSplit]()
    folds.append(IndexSplit(array[DType.int64]([11, 0, 10, 7, 5, 3], [6]),
                            array[DType.int64]([2, 1, 8, 6, 4, 9], [6])))
    folds.append(IndexSplit(folds[0].test.copy(), folds[0].train.copy()))
    probability_cases(folds)
    decision_case(folds)
    mixed_dtype_case()
