"""Conditional probability discovery and response selection with SVC."""
import numojo as nm
from std.testing import assert_equal, assert_raises
from moxie.base import DecisionFunction, LogProbabilityPredictor, ProbabilityAvailability, clone
from moxie.multioutput import ClassifierChain, MultiOutputClassifier
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import SVC


def report[E: ProbabilityAvailability](key: String, model: E) raises:
    print(key, Int(model.has_predict_proba()))


def decisions[E: DecisionFunction](model: E, X: E.Input) raises -> E.Decision:
    return model.decision_function(X)


def log_probabilities[E: LogProbabilityPredictor](model: E, X: E.Input) raises -> E.Probabilities:
    return model.predict_log_proba(X)


def report_matrix(key: String, values: nm.NDArray[DType.float64]) raises:
    assert_equal(values.shape, nm.Shape(8, 2))
    for i in range(values.size):
        print(key, values.unsafe_get(i))


def main() raises:
    var X = nm.array[DType.float64]([0, 1, 2, 3, 4, 5, 6, 7], [8, 1])
    var y = nm.array[DType.int64]([0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1], [8, 2])
    var model = MultiOutputClassifier(SVC[Int](kernel="linear", probability=False, random_state=4))
    var methods: List[String] = ["predict_log_proba", "predict_proba", "predict"]
    var chain = ClassifierChain(
        SVC[Int](kernel="linear", probability=False, random_state=4), chain_method=methods^,
    )
    report("independent_unfitted_disabled", model)
    report("chain_unfitted_disabled", chain)
    _ = model.fit(X, y)
    _ = chain.fit(X, y)
    report("independent_fitted_disabled", model)
    report("chain_fitted_disabled", chain)
    report_matrix("chain_decisions", decisions(chain, X))
    print("disabled_falls_back", Int(chain.chain_method_ == "predict"))
    var prediction = chain.predict(X)
    for i in range(y.size):
        print("fallback_labels", prediction.unsafe_get(i))
    with assert_raises(contains="requires probability=True"):
        _ = model.predict_proba(X)
    with assert_raises(contains="requires probability=True"):
        _ = chain.predict_proba(X)

    var required = ClassifierChain(chain.estimator.copy(), chain_method="predict_proba")
    with assert_raises(contains="unavailable chain_method 'predict_proba'"):
        _ = required.fit(X, y)
    print("disabled_required_rejected", Int(not required.__sklearn_is_fitted__()))

    model.estimator.probability = True
    chain.estimator.probability = True
    report("independent_still_fitted_disabled", model)
    report("chain_configured_enabled", chain)
    var fresh = clone(model)
    report("independent_unfitted_enabled", fresh)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict_proba(X)

    _ = model.fit(X, y)
    _ = chain.fit(X, y)
    report("independent_fitted_enabled", model)
    report("chain_fitted_enabled", chain)
    print("enabled_selects_log_proba", Int(chain.chain_method_ == "predict_log_proba"))
    assert_equal(model.predict_proba(X)[0].shape[1], 2)
    assert_equal(chain.predict_proba(X).shape[1], 2)

    var pipeline = make_pipeline(StandardScaler(), clone(chain))
    with assert_raises(contains="NotFittedError"):
        _ = log_probabilities(pipeline, X)
    _ = pipeline.fit(X, y)
    report_matrix("pipeline_log_probabilities", log_probabilities(pipeline, X))
    report_matrix("pipeline_decisions", decisions(pipeline, X))

    model.estimator.probability = False
    chain.estimator.probability = False
    report("independent_uses_fitted_links", model)
    report("chain_uses_fitted_links", chain)
    model.estimators_[1].probability = False
    chain.estimators_[1].probability = False
    report("independent_requires_every_link", model)
    report("chain_requires_every_link", chain)
