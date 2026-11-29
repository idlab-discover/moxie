"""Probability availability through pipelines, searches and threshold classifiers."""

from moxie.base import ProbabilityAvailability, clone
from moxie.model_selection import (
    DenseSupervisedAdapter, FixedThresholdClassifier, GridSearchCV,
    ParameterGrid, RandomizedSearchCV, TunedThresholdClassifierCV,
)
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import Probability, SVC
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

comptime Dense = NDArray[DType.float64]
comptime Labels = List[Float64]
comptime Adapter = DenseSupervisedAdapter[SVC[], Labels, V=Bool]


def column(values: List[Float64]) raises -> Dense:
    var result = Dense(Shape(len(values), 1))
    for i in range(len(values)):
        result[Item(i, 0)] = values[i]
    return result^


def configure(mut estimator: SVC[], params: Dict[String, Bool]) raises:
    _ = estimator.set_params(probability=Probability(params["probability"]))


def check_pipeline(X: Dense, y: Labels, query: Dense, probability: Bool) raises:
    var pipe = make_pipeline(
        StandardScaler(), StandardScaler(),
        SVC(kernel="linear", probability=probability, random_state=23),
    )
    assert_equal(pipe.has_predict_proba(), probability)
    _ = pipe.fit(X, y)
    assert_equal(pipe.has_predict_proba(), probability)
    assert_equal(clone(pipe).has_predict_proba(), probability)
    var fixed = FixedThresholdClassifier(clone(pipe), threshold=0.6)
    _ = fixed.fit(X, y)
    print("pipeline", probability, fixed.predict(query))
    if not probability:
        _ = fixed.set_params(response_method="predict_proba")
        with assert_raises(contains="predict_proba"):
            _ = fixed.predict(query)
        var tuned = TunedThresholdClassifierCV(
            clone(pipe), cv=3, thresholds=11, scoring="accuracy",
        )
        _ = tuned.fit(X, y)
        print("tuned-pipeline", tuned.best_threshold_(), tuned.best_score_(), tuned.predict(query))


def check_searches(X: Dense, y: Labels, query: Dense, probability: Bool) raises:
    var grid = Dict[String, List[Bool]]()
    grid["probability"] = [probability]
    var svc = SVC(kernel="linear", probability=not probability, random_state=23)
    var search = GridSearchCV[Adapter](svc, grid, Adapter(n_splits=3, apply_params=configure))
    assert_equal(search.has_predict_proba(), not probability)
    _ = search.fit(X, y)
    assert_equal(search.has_predict_proba(), probability)
    assert_equal(clone(search).has_predict_proba(), not probability)
    var fixed = FixedThresholdClassifier(clone(search), threshold=0.6)
    _ = fixed.fit(X, y)
    assert_equal(fixed.has_predict_proba(), probability)
    print("grid", probability, fixed.predict(query))

    var random = RandomizedSearchCV[Adapter](
        svc, ParameterGrid[Bool](grid), Adapter(n_splits=3, apply_params=configure),
        n_iter=1, random_state=23,
    )
    assert_equal(random.has_predict_proba(), not probability)
    _ = random.fit(X, y)
    assert_equal(random.has_predict_proba(), probability)
    assert_equal(clone(random).has_predict_proba(), not probability)
    var random_fixed = FixedThresholdClassifier(clone(random), threshold=0.6)
    _ = random_fixed.fit(X, y)
    print("random", probability, random_fixed.predict(query))

    var no_refit = GridSearchCV[Adapter](
        SVC(kernel="linear", probability=True, random_state=23),
        grid, Adapter(n_splits=3, apply_params=configure), refit=False,
    )
    assert_false(no_refit.has_predict_proba())
    _ = no_refit.fit(X, y)
    assert_false(no_refit.has_predict_proba())


def main() raises:
    comptime assert conforms_to(GridSearchCV[Adapter], ProbabilityAvailability)
    comptime assert conforms_to(RandomizedSearchCV[Adapter], ProbabilityAvailability)
    var X = column([-4.0, -3.0, -2.0, -0.8, -0.4, -0.25, 0.25, 0.4, 0.8, 2.0, 3.0, 4.0])
    var y: Labels = [-3, -3, -3, -3, -3, -3, 7, 7, 7, 7, 7, 7]
    var query = column([-3.0, -1.0, 0.0, 0.15, 0.45, 1.0, 3.0])
    check_pipeline(X, y, query, False)
    check_pipeline(X, y, query, True)
    check_searches(X, y, query, False)
    check_searches(X, y, query, True)
