from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises, assert_true
from numojo import NDArrayStrides, Shape, full, zeros

from moxie.base import clone
from moxie.linear_model import ClassWeight, LinearCV, RidgeCV, RidgeClassifierCV
from moxie.linear_model._ridge import ScalarOrVector
from moxie.model_selection import IndexArray, IndexSplit
from callable_scorer import ClassifierValidationScorer, ValidationScorer


def check[dtype: DType]() raises:
    var storage = full[dtype](Shape(8, 4), -999)
    var x = storage.view_with_layout(Shape(8, 2), NDArrayStrides(-4, 2), 28)
    var label_storage = full[dtype](Shape(16), -999)
    var y = label_storage.view_with_layout(Shape(8), NDArrayStrides(2), 1)
    var weight_storage = full[dtype](Shape(16), -999)
    var w = weight_storage.view_with_layout(Shape(8), NDArrayStrides(-2), 14)
    for i in range(8):
        x.unsafe_set(-4 * i, Scalar[dtype](i))
        x.unsafe_set(-4 * i + 2, Scalar[dtype](i % 3))
        y.unsafe_set(2 * i, Scalar[dtype](2 * i + 3))
        w.unsafe_set(-2 * i, 2)

    var model = RidgeCV[dtype](store_cv_results=True)
    with assert_raises():
        _ = model.predict(x)
    var defaults = model.get_params()
    assert_equal(len(defaults.alphas[List[Float64]]), 3)
    assert_equal(defaults.alphas[List[Float64]][0], 0.1)
    assert_equal(defaults.alphas[List[Float64]][1], 1.0)
    assert_equal(defaults.alphas[List[Float64]][2], 10.0)
    assert_true(defaults.fit_intercept)
    assert_false(Bool(defaults.gcv_mode))
    assert_false(Bool(defaults.cv))
    assert_false(Bool(defaults.scoring))
    var pred = model.fit(x, y, sample_weight=w).predict(x)
    assert_equal(pred.shape, Shape(8))
    assert_equal(model.coef_.shape, Shape(2))
    assert_equal(model.intercept_.shape, Shape(1))
    assert_equal(model.cv_results_.value().shape, Shape(8, 3))
    assert_equal(model.alpha_[Float64], 0.1)
    assert_equal(model.n_features_in_, 2)
    assert_true(model.score(x, y) > 0.999)
    assert_equal(x.unsafe_get(-4), 1)
    assert_equal(y.unsafe_get(2), 5)
    assert_equal(w.unsafe_get(-2), 2)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(Bool(fresh.cv_results_))
    _ = fresh.fit(x, y, sample_weight=2.0)
    assert_equal(fresh.alpha_[Float64], model.alpha_[Float64])
    assert_almost_equal(fresh.best_score_[Float64], model.best_score_[Float64], atol=1e-14)
    _ = fresh.set_params(alphas=ScalarOrVector(3.0), store_cv_results=False).fit(x, y)
    assert_equal(fresh.alpha_[Float64], 3.0)
    assert_true(fresh.best_score_[Float64] < model.best_score_[Float64])
    assert_false(Bool(fresh.cv_results_))
    assert_equal(model.cv_results_.value().shape, Shape(8, 3))

    var before = fresh.predict(x)
    _ = fresh.set_params(alphas=ScalarOrVector(0.0))
    with assert_raises():
        _ = fresh.fit(x, y)
    assert_equal(fresh.alpha_[Float64], 3.0)
    assert_equal(fresh.predict(x).unsafe_get(0), before.unsafe_get(0))
    _ = fresh.set_params(defaults)
    with assert_raises():
        _ = fresh.fit(x, zeros[dtype](Shape(7)))
    with assert_raises():
        _ = fresh.fit(x, y, sample_weight=zeros[dtype](Shape(8)))
    with assert_raises():
        _ = fresh.fit(x, y, sample_weight=-1.0)
    with assert_raises():
        _ = fresh.fit(x, y, sample_weight=zeros[dtype](Shape(8, 1)))
    with assert_raises():
        _ = fresh.predict(zeros[dtype](Shape(8, 3)))

    _ = model.set_params(cv=4, store_cv_results=False)
    _ = model.fit(x, y, sample_weight=w)
    assert_false(Bool(model.cv_results_))
    var fold_clone = clone(model)
    assert_false(fold_clone.__sklearn_is_fitted__())
    assert_true(Bool(fold_clone.get_params().cv))
    _ = fold_clone.fit(x, y, sample_weight=2.0)
    assert_equal(fold_clone.alpha_[Float64], model.alpha_[Float64])
    assert_equal(fold_clone.best_score_[Float64], model.best_score_[Float64])
    assert_true(fold_clone.score(x, y) > 0.999)
    var by_count = RidgeCV[dtype](cv=4)
    assert_equal(by_count.fit(x, y, sample_weight=w).alpha_[Float64], model.alpha_[Float64])

    var train = IndexArray(Shape(1))
    train.unsafe_set(0, 8)
    var test = IndexArray(Shape(1))
    test.unsafe_set(0, 0)
    var invalid = List[IndexSplit]()
    invalid.append(IndexSplit(train^, test^))
    _ = model.set_params(cv=LinearCV(invalid))
    with assert_raises():
        _ = model.fit(x, y)
    assert_equal(model.predict(x).unsafe_get(0), fold_clone.predict(x).unsafe_get(0))
    _ = fold_clone.set_params(defaults).fit(x, y)
    assert_true(Bool(fold_clone.cv_results_))

    _ = fold_clone.set_params(scoring=String("neg_mean_absolute_error")).fit(x, y, sample_weight=w)
    var named_clone = clone(fold_clone)
    assert_false(named_clone.__sklearn_is_fitted__())
    assert_equal(named_clone.get_params().scoring.value(), String("neg_mean_absolute_error"))
    _ = named_clone.fit(x, y, sample_weight=2.0)
    assert_equal(named_clone.alpha_[Float64], fold_clone.alpha_[Float64])
    assert_equal(named_clone.best_score_[Float64], fold_clone.best_score_[Float64])
    var held_out = named_clone.cv_results_.value().unsafe_get(0)
    assert_true(held_out > 3)
    _ = named_clone.set_params(scoring=String("neg_max_error"))
    with assert_raises():
        _ = named_clone.fit(x, y, sample_weight=w)
    assert_equal(named_clone.cv_results_.value().unsafe_get(0), held_out)
    _ = named_clone.set_params(defaults).fit(x, y)
    assert_true(named_clone.cv_results_.value().unsafe_get(0) < 1)


def check_callable[dtype: DType]() raises:
    var x = zeros[dtype](Shape(8, 1))
    var y = zeros[dtype](Shape(8))
    for i in range(8):
        x.unsafe_set(i, Scalar[dtype](i))
        y.unsafe_set(i, Scalar[dtype](i * 2 + 3))
    var model = RidgeCV[dtype, ValidationScorer](
        scorer=ValidationScorer(0, False), store_cv_results=True,
    )
    _ = model.fit(x, y, sample_weight=2.0)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(x, y, sample_weight=2.0)
    assert_equal(fresh.best_score_[Float64], model.best_score_[Float64])
    var before = fresh.predict(x)
    _ = fresh.set_params(scorer=ValidationScorer(0, True))
    with assert_raises(contains="callable failed"):
        _ = fresh.fit(x, y, sample_weight=2.0)
    assert_equal(fresh.predict(x).unsafe_get(0), before.unsafe_get(0))
    _ = fresh.set_params(scoring=String("r2"))
    with assert_raises(contains="provide either scoring or scorer"):
        _ = fresh.fit(x, y)
    var params = fresh.get_params()
    params.scoring = None
    params.scorer = None
    _ = fresh.set_params(params).fit(x, y)
    assert_true(fresh.cv_results_.value().unsafe_get(0) < model.cv_results_.value().unsafe_get(0))
    _ = fresh.set_params(cv=4, scorer=ValidationScorer(1, False), store_cv_results=False)
    _ = fresh.fit(x, y)
    var scored = RidgeCV[dtype, ValidationScorer](cv=4, scorer=ValidationScorer(1, False))
    _ = scored.fit(x, y)
    assert_equal(scored.best_score_[Float64], fresh.best_score_[Float64])
    assert_true(scored.score(x, y) > 0.99)


def check_classifier[dtype: DType]() raises:
    var x = zeros[dtype](Shape(8, 1))
    var storage = zeros[DType.int32](Shape(16))
    var y = storage.view_with_layout(Shape(8, 1), NDArrayStrides(-2, 1), 14)
    var weight_storage = full[dtype](Shape(16), -1)
    var weights = weight_storage.view_with_layout(Shape(8), NDArrayStrides(2), 0)
    for i in range(8):
        x.unsafe_set(i, Scalar[dtype](i) - 3.5)
        y.unsafe_set(-2 * i, Int32(-4 if i < 4 else 7))
        weights.unsafe_set(2 * i, 2)
    var model = RidgeClassifierCV[dtype, DType.int32](
        class_weight=ClassWeight.balanced_weights(), store_cv_results=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.get_classes()
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(x)
    var predicted = model.fit(x, y, sample_weight=weights).predict(x)
    assert_equal(predicted.shape, Shape(8))
    assert_equal(model.class_weight.value().balanced, True)
    assert_equal(model.get_classes().unsafe_get(0), -4)
    assert_equal(model.get_classes().unsafe_get(1), 7)
    assert_equal(model.decision_function(x).shape, Shape(8))
    assert_equal(model.cv_results_.value().shape, Shape(8, 1, 3))
    assert_equal(model.score(x, y, sample_weight=weights.copy()), 1.0)
    assert_equal(y.unsafe_get(0), -4)
    assert_equal(weight_storage.unsafe_get(1), -1)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(Bool(fresh.cv_results_))
    _ = fresh.fit(x, y, sample_weight=2.0)
    assert_equal(fresh.alpha_, model.alpha_)
    assert_equal(fresh.best_score_, model.best_score_)
    _ = fresh.set_params(alphas=ScalarOrVector(3.0), store_cv_results=False).fit(x, y)
    assert_equal(fresh.alpha_, 3.0)
    assert_false(Bool(fresh.cv_results_))
    assert_equal(model.cv_results_.value().shape, Shape(8, 1, 3))
    var previous = fresh.predict(x)
    with assert_raises(contains="ValueError"):
        _ = fresh.fit(x, y, sample_weight=zeros[dtype](Shape(8)))
    with assert_raises(contains="ValueError"):
        _ = fresh.fit(x, y, sample_weight=zeros[dtype](Shape(8, 1)))
    with assert_raises(contains="ValueError"):
        _ = fresh.fit(x, zeros[DType.int32](Shape(7)))
    with assert_raises(contains="ValueError"):
        _ = fresh.predict(zeros[dtype](Shape(8, 2)))
    _ = fresh.set_params(cv=3, store_cv_results=True)
    with assert_raises(contains="explicit folds"):
        _ = fresh.fit(x, y)
    assert_equal(fresh.predict(x).unsafe_get(0), previous.unsafe_get(0))
    _ = fresh.set_params(store_cv_results=False, scoring=String("accuracy"))
    _ = fresh.fit(x, y, sample_weight=weights)
    var folded = RidgeClassifierCV[dtype, DType.int32](cv=3, alphas=ScalarOrVector(3.0))
    _ = folded.fit(x, y, sample_weight=2.0)
    assert_equal(folded.alpha_, fresh.alpha_)
    assert_equal(folded.best_score_, fresh.best_score_)
    assert_equal(fresh.get_classes().unsafe_get(0), -4)
    assert_equal(fresh.score(x, y), 1.0)
    assert_false(Bool(fresh.cv_results_))
    var folded_clone = clone(folded)
    assert_false(folded_clone.__sklearn_is_fitted__())
    _ = folded_clone.fit(x, y)
    assert_equal(folded_clone.best_score_, folded.best_score_)
    _ = folded_clone.set_params(scoring=String("roc_auc")).fit(x, y, sample_weight=weights)
    assert_equal(folded_clone.best_score_, 1.0)
    assert_equal(folded_clone.get_params().scoring.value(), "roc_auc")
    assert_equal(folded_clone.get_classes().unsafe_get(1), 7)
    _ = folded_clone.set_params(scoring=String("neg_log_loss"))
    with assert_raises(contains="requires predict_proba"):
        _ = folded_clone.fit(x, y)
    assert_equal(folded_clone.best_score_, 1.0)
    assert_equal(folded_clone.predict(x).unsafe_get(0), -4)
    _ = folded_clone.set_params(scoring=String("invalid"))
    with assert_raises(contains="unknown scorer"):
        _ = folded_clone.fit(x, y)
    _ = model.set_params(cv=LinearCV(3), store_cv_results=False).fit(x, y)
    assert_false(Bool(model.cv_results_))
    var model_params = model.get_params()
    model_params.cv = None
    model_params.store_cv_results = True
    _ = model.set_params(model_params).fit(x, y)
    var params = model.get_params()
    params.scoring = String("accuracy")
    _ = fresh.set_params(params).fit(x, y)
    assert_equal(fresh.alpha_, 0.1)
    assert_equal(fresh.best_score_, 1.0)
    assert_true(fresh.cv_results_.value().unsafe_get(0) < 0)
    assert_equal(fresh.score(x, y), 1.0)
    var scored_clone = clone(fresh)
    assert_false(scored_clone.__sklearn_is_fitted__())
    assert_equal(scored_clone.get_params().scoring.value(), "accuracy")
    _ = fresh.set_params(scoring=String("neg_log_loss"))
    with assert_raises(contains="requires predict_proba"):
        _ = fresh.fit(x, y)
    assert_equal(fresh.best_score_, 1.0)
    _ = fresh.set_params(model.get_params()).fit(x, y)
    assert_true(Bool(fresh.cv_results_))
    assert_true(fresh.cv_results_.value().unsafe_get(0) >= 0)


def check_classifier_callable[dtype: DType]() raises:
    var x = zeros[dtype](Shape(8, 1))
    var y = zeros[DType.int32](Shape(8))
    for i in range(8):
        x.unsafe_set(i, Scalar[dtype](i) - 3.5)
        y.unsafe_set(i, Int32(-4 if i < 4 else 7))
    var model = RidgeClassifierCV[dtype, DType.int32, ClassifierValidationScorer](
        scorer=ClassifierValidationScorer(2, False), store_cv_results=True,
    )
    _ = model.fit(x, y)
    var diagnostics = model.cv_results_.value().copy()
    assert_equal(diagnostics.shape, Shape(8, 1, 3))
    assert_true(diagnostics.unsafe_get(0) < 0)
    assert_true(model.best_score_ > 2)
    assert_equal(model.score(x, y), 1.0)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(x, y)
    assert_equal(fresh.best_score_, model.best_score_)
    _ = fresh.set_params(scorer=ClassifierValidationScorer(0, True))
    with assert_raises(contains="classifier callable failed"):
        _ = fresh.fit(x, y)
    assert_equal(fresh.best_score_, model.best_score_)
    assert_equal(fresh.cv_results_.value().unsafe_get(0), diagnostics.unsafe_get(0))
    _ = fresh.set_params(scoring=String("accuracy"))
    with assert_raises(contains="provide either scoring or scorer"):
        _ = fresh.fit(x, y)
    var params = fresh.get_params()
    params.scoring = None
    params.scorer = None
    _ = fresh.set_params(params).fit(x, y)
    assert_true(fresh.cv_results_.value().unsafe_get(0) >= 0)
    _ = fresh.set_params(cv=2, scorer=ClassifierValidationScorer(3, False), store_cv_results=False)
    _ = fresh.fit(x, y)
    var folded = RidgeClassifierCV[dtype, DType.int32, ClassifierValidationScorer](
        cv=2, scorer=ClassifierValidationScorer(2, False),
    )
    _ = folded.fit(x, y)
    assert_equal(folded.alpha_, fresh.alpha_)
    assert_almost_equal(folded.best_score_ + 1, fresh.best_score_, atol=1e-14)
    assert_equal(fresh.predict(x).unsafe_get(0), -4)
    assert_equal(fresh.get_classes().unsafe_get(1), 7)
    assert_false(Bool(fresh.cv_results_))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_callable[DType.float32]()
    check_callable[DType.float64]()
    check_classifier[DType.float32]()
    check_classifier[DType.float64]()
    check_classifier_callable[DType.float32]()
    check_classifier_callable[DType.float64]()
    print("PASS: RidgeCV and RidgeClassifierCV contracts in Float32 and Float64")
