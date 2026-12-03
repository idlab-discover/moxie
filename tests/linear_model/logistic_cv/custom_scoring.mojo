"""Custom scoring contracts and a pinned-oracle fixture entry point."""
from numojo import NDArray, Shape, zeros
from std.math import inf
from std.sys import argv, get_defined_int
from std.testing import assert_almost_equal, assert_equal, assert_raises, assert_true

from moxie.base import NumericClassifierClasses, clone
from moxie.linear_model import (
    LogisticRegressionCV, LogisticRegressionCVScorer, ProbabilisticLinearClassifier,
)
from cross_validation import run
from parity_io import Fixture, fixture_lines, report_error


@fieldwise_init
struct _ClassProbability[dtype: DType](LogisticRegressionCVScorer, Copyable):
    var offset: Float64

    def score[E: ProbabilisticLinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        var labels = rebind_var[NDArray[E.ClassLabelDType]](estimator.get_classes())
        ref targets = rebind[NDArray[E.ClassLabelDType]](y)
        var probabilities = rebind_var[NDArray[Self.dtype]](estimator.predict_proba(X))
        if targets.size != probabilities.shape[0]:
            raise Error("ValueError: custom scorer requires one label per sample")
        if sample_weight and sample_weight.value().size != targets.size:
            raise Error("ValueError: custom scorer requires one weight per sample")
        var total: Float64 = 0
        var correct: Float64 = 0
        for i in range(targets.size):
            var label = targets.unsafe_get(i)
            var found = False
            for k in range(labels.size):
                if label == labels.unsafe_get(k):
                    var weight = 1.0
                    if sample_weight:
                        weight = sample_weight.value().unsafe_get(i)
                    total += weight
                    correct += weight * Float64(probabilities.unsafe_get(i * labels.size + k))
                    found = True
                    break
            if not found:
                raise Error("ValueError: target absent from fitted scorer classes")
        var unweighted_bonus = 0.0 if sample_weight else 0.02
        return correct / total + 0.01 * Float64(labels.unsafe_get(0)) + unweighted_bonus + self.offset


def custom_scoring_contract[dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 1))
    var y = zeros[DType.int64](Shape(12, 1))
    for i in range(12):
        X.unsafe_set(i, Scalar[dtype](i) - 5.5)
        y.unsafe_set(i, Int64(-8 if i < 6 else 2))
    var model = LogisticRegressionCV[dtype, DType.int64, _ClassProbability[dtype]](
        Cs=[0.1, 1.0, 10.0], cv=3, n_jobs=2, scorer=_ClassProbability[dtype](0),
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.score(X, y)
    _ = model.fit(X, y)
    assert_equal(model.C_, 10.0)
    var score = model.score(X, y)
    assert_true(score > 0.85)
    var fresh = clone(model)
    assert_true(not fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X, y)
    assert_equal(fresh.score(X, y), score)

    var params = model.get_params()
    params.scorer = _ClassProbability[dtype](0.5)
    _ = model.set_params(params)
    assert_almost_equal(model.score(X, y), score + 0.5, atol=1e-12)
    params.scoring = "accuracy"
    _ = model.set_params(params)
    with assert_raises(contains="provide either scoring or scorer"):
        _ = model.fit(X, y)
    assert_equal(model.C_, 10.0)
    params.scoring = None
    params.scorer = _ClassProbability[dtype](inf[DType.float64]())
    _ = model.set_params(params)
    with assert_raises(contains="requires finite validation scores"):
        _ = model.fit(X, y)
    assert_equal(model.C_, 10.0)
    assert_equal(model.predict(X).unsafe_get(0), Int64(-8))
    params.scorer = None
    _ = model.set_params(params)
    assert_equal(model.score(X, y), 1.0)


def main() raises:
    comptime bits = get_defined_int["MOXIE_LOGISTIC_CV_TEST_BITS", 64]()
    comptime dtype = DType.float32 if bits == 32 else DType.float64
    if len(argv()) == 1:
        custom_scoring_contract[dtype]()
        print("PASS: LogisticRegressionCV custom scorer contracts for Float", bits, sep="")
        return
    for line in fixture_lines():
        var fx = Fixture(line)
        try:
            run[dtype, _ClassProbability[dtype]](fx, _ClassProbability[dtype](0))
        except error:
            report_error(fx.id, error)
