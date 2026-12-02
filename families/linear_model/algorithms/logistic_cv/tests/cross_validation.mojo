from std.math import inf, isnan, nan
from std.sys import argv, get_defined_int
from std.testing import assert_almost_equal, assert_equal, assert_raises, assert_true
from numojo import NDArray, NDArrayStrides, Shape, full, zeros

from moxie.base import clone
from moxie.linear_model import (
    ClassWeight, LinearCV, LogisticRegressionCV, LogisticRegressionCVLegacyAttributes,
    LogisticRegressionCVScorer,
)
from moxie.model_selection._indices import IndexSplit
from parity_io import Fixture, ResultLine, fixture_lines, report_error


def contract[dtype: DType](solver: String) raises:
    var classes = 2 if solver in ("newton-cd", "liblinear") else 3
    var outputs = 1 if classes == 2 else classes
    var mixed = solver in ("newton-cd", "newton-cd-gram", "saga")
    var ratios: List[Float64] = [0.25, 0.0] if mixed else [0.0]
    var data = zeros[dtype](Shape(15, 4))
    var y = zeros[DType.int32](Shape(15, 1))
    for i in range(15):
        y.unsafe_set(i, Int32(i % classes * 7 - 3))
        data.unsafe_set(i * 4, Scalar[dtype](i % classes))
        data.unsafe_set(i * 4 + 2, Scalar[dtype](i) / 15)
    var X = data.view_with_layout(Shape(15, 2), NDArrayStrides(4, 2), 0)
    var model = LogisticRegressionCV[dtype, DType.int32](
        Cs=[0.02, 1.0, 2.0], cv=3, solver=solver.copy(), l1_ratios=ratios.copy(),
        random_state=937, dual=solver == "liblinear", intercept_scaling=2.0,
    )
    with assert_raises():
        _ = model.predict(X)
    var prediction = model.fit(X, y, sample_weight=2.0).predict(X)
    assert_equal(prediction.ndim, 1)
    assert_equal(model.classes_.unsafe_get(0), Int32(-3))
    assert_equal(model.classes_.unsafe_get(classes - 1), Int32((classes - 1) * 7 - 3))
    assert_equal(model.get_n_features_in(), 2)
    assert_equal(model.coefs_paths_.shape, Shape(3, len(ratios), 3, outputs, 3))
    assert_equal(model.n_iter_.shape, Shape(3, len(ratios), 3))
    assert_equal(model.scores_.shape, Shape(3, len(ratios), 3))
    assert_equal(model.predict_log_proba(X).shape, Shape(15, classes))
    var unfitted = clone(model)
    assert_true(not unfitted.__sklearn_is_fitted__())
    var opts = unfitted.get_params()
    assert_equal(opts.solver, solver)
    assert_equal(opts.random_state.or_else(-1), 937)
    assert_equal(opts.dual, solver == "liblinear")
    assert_equal(opts.intercept_scaling, 2.0)
    assert_equal(opts.l1_ratios.value()[0], ratios[0])
    assert_equal(model.l1_ratios_.unsafe_get(0), ratios[0])
    _ = unfitted.set_params(n_jobs=2)
    assert_equal(unfitted.get_params().n_jobs.value(), 2)
    var weights = full[dtype](Shape(30), 2)
    var weight_view = weights.view_with_layout(Shape(15), NDArrayStrides(2), 1)
    _ = unfitted.fit(X, y, sample_weight=weight_view)
    assert_equal(unfitted.C_, model.C_)
    for i in range(model.coefs_paths_.size):
        assert_equal(unfitted.coefs_paths_.unsafe_get(i), model.coefs_paths_.unsafe_get(i))
    for i in range(model.scores_.size):
        assert_equal(unfitted.scores_.unsafe_get(i), model.scores_.unsafe_get(i))
    var single_class = zeros[DType.int32](Shape(15))
    with assert_raises():
        _ = model.fit(X, single_class)
    assert_equal(model.predict(X).unsafe_get(2), prediction.unsafe_get(2))
    var unsupported = model.get_params()
    _ = model.set_params(solver="unsupported")
    with assert_raises():
        _ = model.fit(X, y)
    assert_equal(model.predict(X).unsafe_get(2), prediction.unsafe_get(2))
    unsupported.solver = solver.copy()
    unsupported.l1_ratios = List[Float64]()
    _ = model.set_params(unsupported)
    with assert_raises():
        _ = model.fit(X, y)
    assert_equal(model.predict(X).unsafe_get(2), prediction.unsafe_get(2))
    if solver == "liblinear":
        opts.Cs = List[Float64](length=1, fill=inf[DType.float64]())
        _ = model.set_params(opts)
        with assert_raises():
            _ = model.fit(X, y)
        assert_equal(model.predict(X).unsafe_get(2), prediction.unsafe_get(2))
    if solver in ("liblinear", "sag", "saga"):
        opts.random_state = None
    _ = model.set_params(opts).set_params(Cs=1, cv=3, fit_intercept=False).fit(X, y)
    assert_equal(model.C_, Float64(Scalar[dtype](0.0001)))
    assert_equal(model.coefs_paths_.shape, Shape(3, len(ratios), 1, outputs, 2))
    assert_equal(model.intercept_.unsafe_get(0), Scalar[dtype](0))
    assert_equal(data.unsafe_get(2 * 4 + 2), Scalar[dtype](2) / 15)


def penalty_contract[dtype: DType]() raises:
    var model = LogisticRegressionCV[dtype](
        Cs=2, cv=2, solver="newton-cd", penalty="l1", refit=False,
    )
    var X = zeros[dtype](Shape(8, 2))
    var y = zeros[DType.int64](Shape(8))
    for i in range(8):
        y.unsafe_set(i, Int64(i % 2))
        X.unsafe_set(2 * i, Scalar[dtype](i % 2))
    _ = model.fit(X, y)
    assert_equal(model.l1_ratio_, 1.0)
    assert_equal(model.l1_ratios_.unsafe_get(0), 1.0)
    var legacy: LogisticRegressionCVLegacyAttributes[dtype, DType.int64] = model.legacy_attributes()
    assert_equal(legacy.l1_ratio_[0].or_else(-1), 0.0)
    assert_true(not legacy.l1_ratios_[0])
    assert_equal(legacy.coefs_paths_[1].shape, Shape(2, 2, 3))
    assert_equal(legacy.scores_[1].shape, Shape(2, 2))
    assert_equal(legacy.n_iter_.shape, Shape(1, 2, 2))
    legacy.coefs_paths_[1].unsafe_set(0, Scalar[dtype](42))
    assert_true(model.coefs_paths_.unsafe_get(0) != Scalar[dtype](42))
    var unfitted = clone(model)
    var params = unfitted.get_params()
    assert_equal(params.penalty, String("l1"))
    assert_true(not unfitted.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError: This LogisticRegressionCV instance is not fitted yet."):
        _ = unfitted.legacy_attributes()
    params.penalty = "elasticnet"
    _ = model.set_params(params)
    with assert_raises():
        _ = model.fit(X, y)
    assert_equal(model.l1_ratio_, 1.0)
    var ratios: List[Float64] = [1.0]
    params.l1_ratios = ratios^
    _ = model.set_params(params)
    assert_equal(model.legacy_attributes().n_iter_.shape, Shape(1, 2, 2))
    _ = model.set_params(params).fit(X, y)
    assert_equal(model.l1_ratio_, 1.0)
    assert_equal(model.legacy_attributes().n_iter_.shape, Shape(1, 2, 2, 1))
    params.penalty = "l1"
    _ = model.set_params(params).fit(X, y)
    assert_equal(model.l1_ratio_, 0.0)


def missing_class_contract[dtype: DType](solver: String) raises:
    var X = zeros[dtype](Shape(12, 2))
    var y = zeros[DType.int64](Shape(12))
    var permuted = zeros[DType.int64](Shape(12))
    var train = zeros[DType.int64](Shape(8))
    var test = zeros[DType.int64](Shape(4))
    for i in range(12):
        var label = i % 3
        y.unsafe_set(i, Int64(label))
        permuted.unsafe_set(i, Int64((label + 2) % 3))
        X.unsafe_set(i * 2, Scalar[dtype](i % 5))
        X.unsafe_set(i * 2 + 1, Scalar[dtype](label))
        if label == 0:
            test.unsafe_set(i // 3, Int64(i))
        else:
            train.unsafe_set(i // 3 * 2 + label - 1, Int64(i))
    var splits = List[IndexSplit]()
    splits.append(IndexSplit(train^, test^))
    var model = LogisticRegressionCV[dtype](
        Cs=[0.1, 0.8], cv=LinearCV(splits^), solver=solver.copy(),
        refit=False, max_iter=2, tol=0, random_state=937,
    )
    var first = model.fit(X, y).predict_proba(X)
    var last = model.fit(X, permuted).predict_proba(X)
    assert_equal(last.shape, Shape(12, 3))
    assert_equal(model.coefs_paths_.shape, Shape(1, 1, 2, 3, 3))
    for i in range(12):
        for k in range(3):
            assert_almost_equal(
                Float64(first.unsafe_get(i * 3 + k)),
                Float64(last.unsafe_get(i * 3 + (k + 2) % 3)),
                atol=1e-7,
            )


def scoring_contract[dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 2))
    var y = zeros[DType.int32](Shape(12, 1))
    for i in range(12):
        X.unsafe_set(i * 2, Scalar[dtype](i))
        y.unsafe_set(i, Int32(-3 if i < 6 else 8))
    var model = LogisticRegressionCV[dtype, DType.int32](
        Cs=3, cv=3, scoring="neg_log_loss", n_jobs=2,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.score(X, y)
    _ = model.fit(X, y)
    var fresh = clone(model)
    assert_equal(fresh.get_params().scoring.value(), "neg_log_loss")
    assert_true(not fresh.__sklearn_is_fitted__())
    var weights = zeros[dtype](Shape(12))
    var backing = zeros[dtype](Shape(24))
    for i in range(12):
        var weight = Scalar[dtype](1 + i % 3)
        weights.unsafe_set(i, weight)
        backing.unsafe_set(2 * i + 1, weight)
    var view = backing.view_with_layout(Shape(12), NDArrayStrides(2), 1)
    var score = model.score(X, y, sample_weight=weights^)
    assert_true(score < 0)
    assert_equal(model.score(X, y, sample_weight=view^), score)
    with assert_raises():
        _ = model.score(X, y, sample_weight=zeros[dtype](Shape(12)))
    with assert_raises():
        _ = model.score(X, zeros[DType.int32](Shape(12)))

    var params = model.get_params()
    params.scoring = "unsupported"
    _ = model.set_params(params)
    var strength = model.C_
    with assert_raises(contains="unsupported LogisticRegressionCV scorer"):
        _ = model.fit(X, y)
    assert_equal(model.C_, strength)
    params.scoring = "accuracy"
    _ = model.set_params(params)
    assert_equal(model.score(X, y), 1.0)

    # The fitted decision rule predicts six of each class. Relabel one
    # negative example to make overall accuracy and class recall differ.
    y.unsafe_set(5, 8)
    params.scoring = "balanced_accuracy"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), (1.0 + 6.0 / 7.0) / 2.0)
    params.scoring = "matthews_corrcoef"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), 0.8451542547285166)
    with assert_raises(contains="sample_weight"):
        _ = model.score(X, y, sample_weight=zeros[dtype](Shape(12, 1)))
    with assert_raises(contains="sample_weight must contain a nonzero value"):
        _ = model.score(X, y, sample_weight=zeros[dtype](Shape(12)))

    # Numeric loss uses the original -3/8 label gap in public scoring.
    params.scoring = "neg_mean_absolute_error"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), -11.0 / 12.0, atol=1e-12)
    var regression_weights = backing.view_with_layout(Shape(12), NDArrayStrides(2), 1)
    assert_almost_equal(
        model.score(X, y, sample_weight=regression_weights^), -33.0 / 24.0, atol=1e-12,
    )
    with assert_raises(contains="sample_weight must contain a nonzero value"):
        _ = model.score(X, y, sample_weight=zeros[dtype](Shape(12)))
    params.scoring = "neg_max_error"
    _ = model.set_params(params)
    assert_equal(model.score(X, y), -11.0)
    with assert_raises(contains="TypeError: scorer 'neg_max_error' does not accept sample_weight"):
        _ = model.score(X, y, sample_weight=full[dtype](Shape(12), 1))
    params.scoring = "neg_mean_squared_log_error"
    _ = model.set_params(params)
    with assert_raises(contains="logarithmic error"):
        _ = model.score(X, y)

    params.scoring = "positive_likelihood_ratio"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), 1.0)
    with assert_raises(contains="TypeError: scorer 'positive_likelihood_ratio' does not accept sample_weight"):
        _ = model.score(X, y, sample_weight=full[dtype](Shape(12), 1))
    params.scoring = "neg_negative_likelihood_ratio"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), -1.0 / 7.0)

    params.scoring = "rand_score"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), 5.0 / 6.0)
    var previous_scores = model.scores_.copy()
    with assert_raises(contains="TypeError: scorer 'rand_score' does not accept sample_weight"):
        _ = model.fit(X, y, sample_weight=1.0)
    assert_equal(model.C_, strength)
    for i in range(previous_scores.size):
        assert_equal(model.scores_.unsafe_get(i), previous_scores.unsafe_get(i))
    with assert_raises(contains="TypeError: scorer 'rand_score' does not accept sample_weight"):
        _ = model.score(X, y, sample_weight=full[dtype](Shape(12), 1))

    # Fit scores encoded binary labels, while score() uses the original
    # labels and the named scorer's positive label 1.
    var binary = clone(model)
    params.scoring = "f1"
    _ = binary.set_params(params).fit(X, y)
    with assert_raises(contains="pos_label=1 must be one of the fitted classes"):
        _ = binary.score(X, y)
    params.scoring = "f1_macro"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), (10.0 / 11.0 + 12.0 / 13.0) / 2.0)
    with assert_raises(contains="sample_weight must contain a nonzero value"):
        _ = model.score(X, y, sample_weight=zeros[dtype](Shape(12)))
    params.scoring = "precision_samples"
    _ = model.set_params(params)
    with assert_raises(contains="samples averaging requires multilabel targets"):
        _ = model.score(X, y)

    params.scoring = "roc_auc"
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), 1.0)
    assert_true(isnan(model.score(X, zeros[DType.int32](Shape(12)))))

    # Extreme margins still give an ordering after probabilities saturate.
    var extreme = zeros[dtype](Shape(2, 2))
    extreme.unsafe_set(0, 1000)
    extreme.unsafe_set(2, 2000)
    var pair = zeros[DType.int32](Shape(2))
    pair.unsafe_set(0, -3)
    pair.unsafe_set(1, 8)
    assert_equal(model.score(extreme, pair), 1.0)
    params.scoring = "roc_auc_ovr"
    _ = model.set_params(params)
    assert_equal(model.score(extreme, pair), 0.5)

    # ROC AUC on a single-class validation fold is undefined. Fit must
    # preserve its previous state when a candidate score is nonfinite.
    var train = zeros[DType.int64](Shape(8))
    var test = zeros[DType.int64](Shape(4))
    for i in range(8):
        train.unsafe_set(i, Int64(i))
    for i in range(4):
        test.unsafe_set(i, Int64(i + 8))
    params.cv = LinearCV([IndexSplit(train^, test^)])
    params.scoring = "roc_auc"
    _ = model.set_params(params)
    with assert_raises(contains="requires finite validation scores"):
        _ = model.fit(X, y)
    assert_equal(model.C_, strength)
    assert_almost_equal(model.score(X, y), 1.0)

    params.scoring = "neg_brier_score"
    var brier = clone(model)
    _ = brier.set_params(params).fit(X, y)
    assert_true(brier.scores_.unsafe_get(0) < 0)
    assert_true(brier.score(X, y) < 0)
    params.scoring = "d2_brier_score"
    _ = model.set_params(params)
    with assert_raises(contains="requires finite validation scores"):
        _ = model.fit(X, y)
    assert_equal(model.C_, strength)
    assert_true(model.score(X, y) > 0)
    assert_true(isnan(model.score(extreme[Slice(0, 1), Slice(0, 2)], pair[Slice(0, 1)])))

    params.scoring = "average_precision"
    _ = model.set_params(params).fit(X, y)
    assert_almost_equal(model.scores_.unsafe_get(0), 1.0)
    with assert_raises(contains="pos_label=1 must be one of the fitted classes"):
        _ = model.score(X, y)
    for i in range(12):
        y.unsafe_set(i, Int32(1 if i < 6 else 8))
    _ = model.fit(X, y)
    assert_almost_equal(model.score(X, y), 1.0)
    with assert_raises(contains="sample_weight must contain a nonzero value"):
        _ = model.score(X, y, sample_weight=zeros[dtype](Shape(12)))

    for i in range(12):
        y.unsafe_set(i, Int32(i % 3))
    var multiclass = LogisticRegressionCV[dtype, DType.int32](
        Cs=[0.1, 1.0], cv=3, scoring="roc_auc_ovo", n_jobs=2,
    )
    _ = multiclass.fit(X, y)
    with assert_raises(contains="sample_weight is unsupported for one-vs-one ROC AUC"):
        _ = multiclass.score(X, y, sample_weight=full[dtype](Shape(12), 1))
    with assert_raises(contains="one column per class"):
        _ = multiclass.score(X, zeros[DType.int32](Shape(12)))
    var multi_params = multiclass.get_params()
    multi_params.scoring = "recall"
    _ = multiclass.set_params(multi_params)
    with assert_raises(contains="binary averaging requires binary targets"):
        _ = multiclass.score(X, y)
    multi_params.scoring = "top_k_accuracy"
    multi_params.fit_intercept = False
    _ = multiclass.set_params(multi_params).fit(X, y)
    # Equal decision values favor the two higher class indices. Weights
    # remove one of the four misses from the top-two fraction.
    var tied = zeros[dtype](X.shape)
    var tie_weights = full[dtype](Shape(12), 1)
    tie_weights.unsafe_set(0, 0)
    assert_almost_equal(multiclass.score(tied, y, sample_weight=tie_weights^), 8.0 / 11.0)
    with assert_raises(contains="expected a vector or a one-column matrix"):
        _ = multiclass.score(tied, zeros[DType.int32](Shape(12)))
    multi_params.scoring = "average_precision"
    _ = multiclass.set_params(multi_params)
    with assert_raises(contains="one column per class"):
        _ = multiclass.score(tied, zeros[DType.int32](Shape(12)))


def add_legacy_array[dtype: DType](
    mut result: ResultLine, name: String, values: NDArray[dtype],
) raises:
    var shape = zeros[DType.int32](Shape(values.ndim))
    for axis in range(values.ndim):
        shape.unsafe_set(axis, Int32(values.shape[axis]))
    result.add(name + "_shape", shape)
    result.add(name, values.reshape(Shape(values.size)))


def add_optional_ratios(mut result: ResultLine, name: String, ratios: List[Optional[Float64]]) raises:
    var values = zeros[DType.float64](Shape(len(ratios)))
    for i in range(len(ratios)):
        values.unsafe_set(i, ratios[i].or_else(nan[DType.float64]()))
    result.add(name, values)


def run[
    dtype: DType, S: LogisticRegressionCVScorer = LogisticRegressionCV[].Scorer,
    label_dtype: DType = DType.int64,
](fx: Fixture, var scorer: Optional[S] = None) raises:
    var model = LogisticRegressionCV[dtype, label_dtype, S]()
    if fx.has("Cs"):
        var grid = fx.array[DType.float64]("Cs")
        var values = List[Float64](capacity=grid.size)
        for i in range(grid.size):
            values.append(grid.unsafe_get(i))
        _ = model.set_params(Cs=values^)
    else:
        _ = model.set_params(Cs=fx.integer("count"))
    var class_weight = Optional[ClassWeight](None)
    if fx.text("class_weight") == "balanced":
        class_weight = ClassWeight.balanced_weights()
    elif fx.text("class_weight") == "explicit":
        var weights: Dict[Int, Float64] = {-3: 1.7}
        class_weight = ClassWeight.explicit(weights^)
    if fx.has("folds"):
        _ = model.set_params(cv=fx.integer("folds"))
    if fx.has("train_a"):
        var splits = List[IndexSplit]()
        var suffixes = ["_a", "_b"]
        for suffix in suffixes:
            if not fx.has("train" + suffix):
                continue
            splits.append(IndexSplit(
                fx.array[DType.int64]("train" + suffix), fx.array[DType.int64]("test" + suffix),
            ))
        _ = model.set_params(cv=LinearCV(splits))
    _ = model.set_params(
        scorer=scorer^, class_weight=class_weight^, fit_intercept=fx.flag("intercept"),
        refit=fx.flag("refit"), tol=fx.number("tol"), max_iter=fx.integer("max_iter"),
    )
    if fx.has("solver"):
        _ = model.set_params(solver=fx.text("solver"))
    if fx.has("scoring"):
        _ = model.set_params(scoring=fx.text("scoring"))
    if fx.has("dual"):
        _ = model.set_params(dual=fx.flag("dual"))
    if fx.has("intercept_scaling"):
        _ = model.set_params(intercept_scaling=fx.number("intercept_scaling"))
    if fx.has("random_state"):
        _ = model.set_params(random_state=fx.integer("random_state"))
    if fx.has("penalty"):
        _ = model.set_params(penalty=fx.text("penalty"))
    if fx.has("l1_ratios"):
        var grid = fx.array[DType.float64]("l1_ratios")
        var ratios = List[Float64](capacity=grid.size)
        for i in range(grid.size):
            ratios.append(grid.unsafe_get(i))
        _ = model.set_params(l1_ratios=ratios^)
    var X = fx.array[dtype]("X")
    var y = fx.array[label_dtype]("y")
    var sw = Optional[NDArray[dtype]](None)
    if fx.has("sw"):
        sw = fx.array[dtype]("sw")
        _ = model.fit(X, y, sample_weight=sw.value())
    else:
        _ = model.fit(X, y)
    var Z = fx.array[dtype]("Z")
    var result = ResultLine(fx.id)
    result.add("Cs", model.Cs_)
    result.scalar("C", model.C_)
    result.scalar("l1_ratio", model.l1_ratio_)
    result.add("l1_ratios", model.l1_ratios_)
    result.add("classes", model.classes_)
    result.add("coef", model.coef_)
    result.add("intercept", model.intercept_)
    result.add("path", model.coefs_paths_.reshape(Shape(model.coefs_paths_.size)))
    result.add("scores", model.scores_.reshape(Shape(model.scores_.size)))
    result.add("iterations", model.n_iter_.reshape(Shape(model.n_iter_.size)))
    result.add("decision", model.decision_function(Z))
    result.add("predictions", model.predict(Z))
    result.add("probability", model.predict_proba(Z))
    result.scalar("score", model.score(X, y, sample_weight=sw))
    if fx.has("legacy"):
        var legacy = model.legacy_attributes()
        result.add("legacy_C", legacy.C_)
        add_optional_ratios(result, "legacy_l1_ratio", legacy.l1_ratio_)
        add_optional_ratios(result, "legacy_l1_ratios", legacy.l1_ratios_)
        add_legacy_array(result, "legacy_iterations", legacy.n_iter_)
        for label in legacy.coefs_paths_.keys():
            add_legacy_array(result, String("legacy_path_", label), legacy.coefs_paths_[label])
        for label in legacy.scores_.keys():
            add_legacy_array(result, String("legacy_scores_", label), legacy.scores_[label])
    result.emit()


def boolean_label_contract[dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 1))
    var y = zeros[DType.bool](Shape(12))
    for i in range(12):
        X.unsafe_set(i, Scalar[dtype](i) - 5.5)
        y.unsafe_set(i, Scalar[DType.bool](i >= 6))
    var model = LogisticRegressionCV[dtype, DType.bool](Cs=[1.0], cv=3)
    assert_equal(model.get_params().solver, "lbfgs")
    var prediction: NDArray[DType.bool] = model.fit(X, y).predict(X)
    assert_equal(prediction.shape, Shape(12))
    assert_true(not Bool(model.classes_.unsafe_get(0)))
    assert_true(Bool(model.classes_.unsafe_get(1)))
    var legacy = model.legacy_attributes()
    assert_equal(len(legacy.coefs_paths_), 1)
    assert_true(Scalar[DType.bool](True) in legacy.coefs_paths_)
    var fresh = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(X)
    with assert_raises(contains="at least two classes"):
        _ = model.fit(X, zeros[DType.bool](Shape(12)))
    assert_equal(model.score(X, y), 1.0)
    _ = model.set_params(scoring="neg_mean_squared_error").fit(X, y)
    assert_equal(model.score(X, y), 0.0)


def main() raises:
    comptime bits = get_defined_int["MOXIE_LOGISTIC_CV_TEST_BITS", 64]()
    comptime dtype = DType.float32 if bits == 32 else DType.float64
    comptime boolean_labels = get_defined_int["MOXIE_LOGISTIC_CV_BOOLEAN_LABELS", 0]() == 1
    if len(argv()) == 1:
        comptime if boolean_labels:
            boolean_label_contract[dtype]()
            print("PASS: Boolean LogisticRegressionCV contracts for Float", bits, sep="")
        else:
            for solver in ["lbfgs", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "liblinear", "sag", "saga"]:
                contract[dtype](solver)
            for solver in ["sag", "saga"]:
                missing_class_contract[dtype](solver)
            penalty_contract[dtype]()
            scoring_contract[dtype]()
            print("PASS: LogisticRegressionCV contracts for Float", bits, sep="")
        return
    for line in fixture_lines():
        var fx = Fixture(line)
        try:
            comptime if boolean_labels:
                run[dtype, label_dtype=DType.bool](fx)
            else:
                run[dtype](fx)
        except error:
            report_error(fx.id, error)
