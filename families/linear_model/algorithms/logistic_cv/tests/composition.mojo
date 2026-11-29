"""Exercise the public logistic CV estimator as a StandardScaler pipeline step."""
from numojo import NDArray, Shape, zeros
from std.testing import assert_almost_equal, assert_equal, assert_false

from moxie.base import NumericClassifierClasses, clone
from moxie.linear_model import (
    LogisticRegressionCV, LogisticRegressionCVScorer, ProbabilisticLinearClassifier,
)
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def check[dtype: DType](solver: String, var scoring: Optional[String] = None) raises:
    var X = zeros[dtype](Shape(18, 2))
    var y = zeros[DType.int64](Shape(18))
    for i in range(18):
        X.unsafe_set(i * 2, Scalar[dtype](i))
        X.unsafe_set(i * 2 + 1, Scalar[dtype]((i * 3) % 5))
        y.unsafe_set(i, Int64(1 if i % 6 > 1 else -3))
    var pipeline = make_pipeline(
        StandardScaler[dtype](),
        LogisticRegressionCV[dtype](
            Cs=[0.04, 0.6, 2.0], cv=3, tol=1e-9, solver=solver.copy(), random_state=937,
            scoring=scoring^,
        ),
    )
    var probabilities = pipeline.fit(X, y).predict_proba(X)
    assert_equal(probabilities.shape, Shape(18, 2))
    assert_equal(pipeline.decision_function(X).shape, Shape(18))
    var scoring_name = pipeline.estimator.get_params().scoring
    if scoring_name:
        var score = pipeline.score(X, y)
        assert_equal(score, pipeline.estimator.score(pipeline.transformer.transform(X), y))
        if scoring_name.value() in ("neg_log_loss", "neg_brier_score", "neg_mean_absolute_error"):
            assert_false(score >= 0)
        elif scoring_name.value() == "neg_negative_likelihood_ratio":
            assert_false(score > 0)
        elif scoring_name.value() == "top_k_accuracy":
            assert_equal(score, 1.0)
        else:
            assert_false(score <= 0 or score >= 1)
        return
    var liblinear = solver == "liblinear"
    assert_almost_equal(pipeline.score(X, y), (13.0 if liblinear else 12.0) / 18, atol=1e-12)
    assert_equal(pipeline.estimator.C_, Float64(Scalar[dtype](0.04)))
    var expected_probability = 0.50130285 if liblinear else 0.3576671991236384
    assert_almost_equal(Float64(probabilities.unsafe_get(0)), expected_probability, atol=2e-6)

    var fresh = clone(pipeline)
    assert_false(fresh.__sklearn_is_fitted__())
    var strengths: List[Float64] = [2.0]
    _ = fresh.estimator.set_params(Cs=strengths^)
    _ = fresh.fit(X, y)
    assert_equal(fresh.estimator.C_, 2.0)
    var params = fresh.get_params()
    var other_strengths: List[Float64] = [0.6]
    params.estimator.Cs = other_strengths^
    _ = fresh.set_params(params).fit(X, y)
    assert_equal(fresh.estimator.C_, Float64(Scalar[dtype](0.6)))
    assert_equal(pipeline.estimator.C_, Float64(Scalar[dtype](0.04)))



struct _LowestClass(LogisticRegressionCVScorer, Copyable):
    def __init__(out self):
        pass

    def score[E: ProbabilisticLinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        var labels = rebind_var[NDArray[E.ClassLabelDType]](estimator.get_classes())
        return Float64(labels.unsafe_get(0))


def check_custom[dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 1))
    var y = zeros[DType.int64](Shape(12))
    for i in range(12):
        X.unsafe_set(i, Scalar[dtype](i))
        y.unsafe_set(i, Int64(-3 if i < 6 else 8))
    var pipeline = make_pipeline(
        StandardScaler[dtype](),
        LogisticRegressionCV[dtype, DType.int64, _LowestClass](
            Cs=[0.5, 1.0], cv=2, scorer=_LowestClass(),
        ),
    )
    _ = pipeline.fit(X, y)
    assert_equal(pipeline.estimator.C_, 0.5)
    assert_equal(pipeline.estimator.scores_.unsafe_get(0), Scalar[dtype](0))
    assert_equal(pipeline.score(X, y), -3.0)


def main() raises:
    for solver in ["lbfgs", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "liblinear", "sag", "saga"]:
        check[DType.float32](solver)
        check[DType.float64](solver)
    check[DType.float32]("lbfgs", scoring="neg_log_loss")
    check[DType.float64]("lbfgs", scoring="neg_log_loss")
    check[DType.float32]("lbfgs", scoring="roc_auc")
    check[DType.float64]("lbfgs", scoring="roc_auc_ovr")
    check[DType.float32]("lbfgs", scoring="f1_macro")
    check[DType.float64]("lbfgs", scoring="jaccard_weighted")
    check[DType.float32]("lbfgs", scoring="neg_brier_score")
    check[DType.float64]("lbfgs", scoring="neg_brier_score")
    check[DType.float32]("lbfgs", scoring="average_precision")
    check[DType.float64]("lbfgs", scoring="average_precision")
    check[DType.float32]("lbfgs", scoring="top_k_accuracy")
    check[DType.float64]("lbfgs", scoring="top_k_accuracy")
    check[DType.float32]("lbfgs", scoring="neg_negative_likelihood_ratio")
    check[DType.float64]("lbfgs", scoring="neg_negative_likelihood_ratio")
    check[DType.float32]("lbfgs", scoring="rand_score")
    check[DType.float64]("lbfgs", scoring="rand_score")
    check[DType.float32]("lbfgs", scoring="neg_mean_absolute_error")
    check[DType.float64]("lbfgs", scoring="neg_mean_absolute_error")
    check_custom[DType.float32]()
    check_custom[DType.float64]()
    print("PASS: StandardScaler and LogisticRegressionCV pipelines in both dtypes")
