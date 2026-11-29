"""Public RidgeCV through the dense StandardScaler pipeline."""
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_true
from numojo import Shape, zeros

from moxie.base import clone
from moxie.linear_model import LinearCV, RidgeCV, RidgeClassifierCV
from moxie.linear_model._ridge import ScalarOrVector
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from callable_scorer import ClassifierValidationScorer, ValidationScorer


def check[dtype: DType]() raises:
    var x = zeros[dtype](Shape(12, 2))
    var y = zeros[dtype](Shape(12))
    for i in range(12):
        x.unsafe_set(i * 2, Scalar[dtype](i))
        x.unsafe_set(i * 2 + 1, Scalar[dtype](i % 3))
        y.unsafe_set(i, Scalar[dtype](3 * i + 2 * (i % 3)))
    var alphas: List[Float64] = [0.1, 1.0, 10.0]
    var pipe = make_pipeline(
        StandardScaler[dtype](), RidgeCV[dtype](alphas=alphas^, store_cv_results=True),
    )
    var predicted = pipe.fit(x, y).predict(x)
    assert_equal(predicted.shape, Shape(12))
    assert_equal(pipe.estimator.alpha_[Float64], 0.1)

    var custom = make_pipeline(
        StandardScaler[dtype](),
        RidgeCV[dtype, ValidationScorer](cv=3, scorer=ValidationScorer(1, False)),
    )
    _ = custom.fit(x, y)
    var custom_clone = clone(custom)
    assert_false(custom_clone.__sklearn_is_fitted__())
    var custom_params = custom_clone.get_params()
    custom_params.estimator.scorer = ValidationScorer(2, False)
    _ = custom_clone.set_params(custom_params).fit(x, y)
    assert_equal(custom_clone.estimator.alpha_[Float64], custom.estimator.alpha_[Float64])
    assert_almost_equal(
        custom_clone.estimator.best_score_[Float64],
        custom.estimator.best_score_[Float64] + 1, atol=2e-7,
    )
    assert_equal(pipe.estimator.cv_results_.value().shape, Shape(12, 3))
    assert_almost_equal(pipe.score(x, y), 0.9999375086599169, atol=2e-7)

    var loo = clone(pipe)
    var loo_params = loo.get_params()
    loo_params.estimator.scoring = String("neg_mean_absolute_error")
    _ = loo.set_params(loo_params).fit(x, y)
    assert_equal(loo.estimator.alpha_[Float64], 0.1)
    assert_almost_equal(loo.estimator.best_score_[Float64], -0.10681829529359972, atol=2e-7)
    assert_almost_equal(
        Float64(loo.estimator.cv_results_.value().unsafe_get(0)), 0.20268790457340558, atol=2e-7,
    )

    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.estimator.alphas = ScalarOrVector(2.0)
    params.estimator.cv = LinearCV(3)
    params.estimator.store_cv_results = False
    params.estimator.scoring = String("neg_mean_squared_error")
    _ = fresh.set_params(params).fit(x, y)
    assert_equal(fresh.estimator.alpha_[Float64], 2.0)
    assert_false(Bool(fresh.estimator.cv_results_))
    assert_equal(fresh.predict(x).shape, Shape(12))
    assert_almost_equal(fresh.score(x, y), 0.9814581528896589, atol=2e-7)
    assert_equal(pipe.estimator.alpha_[Float64], 0.1)


def check_classifier[dtype: DType]() raises:
    var x = zeros[dtype](Shape(8, 1))
    var y = zeros[DType.int64](Shape(8))
    for i in range(8):
        x.unsafe_set(i, Scalar[dtype](i) - 3.5)
        y.unsafe_set(i, Int64(-7 if i < 4 else 3))
    var pipe = make_pipeline(
        StandardScaler[dtype](), RidgeClassifierCV[dtype, DType.int64, ClassifierValidationScorer](),
    )
    var predicted = pipe.fit(x, y).predict(x)
    assert_equal(predicted.unsafe_get(0), -7)
    assert_equal(predicted.unsafe_get(7), 3)
    assert_equal(pipe.score(x, y), 1.0)
    var loo = clone(pipe)
    var loo_params = loo.get_params()
    loo_params.estimator.scoring = String("accuracy")
    loo_params.estimator.store_cv_results = True
    _ = loo.set_params(loo_params).fit(x, y)
    assert_equal(loo.estimator.alpha_, 0.1)
    assert_equal(loo.estimator.best_score_, 1.0)
    assert_equal(loo.estimator.cv_results_.value().shape, Shape(8, 1, 3))
    assert_true(loo.estimator.cv_results_.value().unsafe_get(0) < 0)
    assert_equal(loo.score(x, y), 1.0)
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.estimator.alphas = ScalarOrVector(2.0)
    params.estimator.cv = LinearCV(2)
    params.estimator.scoring = String("roc_auc")
    _ = fresh.set_params(params).fit(x, y)
    assert_equal(fresh.estimator.alpha_, 2.0)
    assert_equal(fresh.estimator.best_score_, 1.0)
    assert_equal(fresh.score(x, y), 1.0)
    params.estimator.scoring = None
    params.estimator.scorer = ClassifierValidationScorer(2, False)
    _ = fresh.set_params(params).fit(x, y)
    var callable_clone = clone(fresh)
    assert_false(callable_clone.__sklearn_is_fitted__())
    _ = callable_clone.fit(x, y)
    assert_equal(callable_clone.estimator.best_score_, fresh.estimator.best_score_)
    assert_true(fresh.estimator.best_score_ > 2)
    assert_equal(fresh.score(x, y), 1.0)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_classifier[DType.float32]()
    check_classifier[DType.float64]()
    print("PASS: StandardScaler with RidgeCV and RidgeClassifierCV in both dtypes")
