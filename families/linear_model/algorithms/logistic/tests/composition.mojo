"""The public dense classifier as the final step of a standardization pipeline."""

from moxie.base import clone
from moxie.linear_model import LogisticRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import Shape, zeros
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises


def check_pipeline(solver: String) raises:
    var X = zeros[DType.float64](Shape(8, 2))
    var y = zeros[DType.int64](Shape(8))
    for i in range(8):
        X.unsafe_set(2 * i, Float64(i))
        X.unsafe_set(2 * i + 1, Float64((i * 3) % 5))
        y.unsafe_set(i, Int64(i % 3))

    var model = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver=solver.copy(), tol=1e-9, random_state=42, max_iter=1000),
    )
    var probability = model.fit(X, y).predict_proba(X)
    var scores = model.decision_function(X)
    var predictions = model.predict(X)
    assert_equal(model.score(X, y), 0.5)
    assert_equal(probability.shape[0], 8)
    assert_equal(probability.shape[1], 3)

    # Pinned LogisticRegression fitted by sklearn's StandardScaler pipeline.
    var expected = [0.3129830836953335, 0.24086251574162415, 0.44615440056304234]
    var expected_scores = [-0.03086436385503641, -0.2927872106256095, 0.32365157448064547]
    var expected_labels = [2, 0, 0, 0, 1, 2, 1, 1]
    for i in range(8):
        assert_equal(Int(predictions.unsafe_get(i)), expected_labels[i])
    for k in range(3):
        assert_almost_equal(probability.unsafe_get(k), expected[k], atol=2e-7)
        assert_almost_equal(scores.unsafe_get(k), expected_scores[k], atol=2e-7)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.estimator.C = 2.0
    var changed = fresh.set_params(params).fit(X, y).predict_proba(X)
    assert_equal(fresh.estimator.C, 2.0)
    assert_equal(model.estimator.C, 1.0)
    assert_false(abs(changed.unsafe_get(0) - probability.unsafe_get(0)) < 1e-5)
    assert_equal(fresh.estimator.solver, solver)


def check_binary_pipeline(solver: String, expected_probability: Float64, expected_score: Float64) raises:
    var X = zeros[DType.float64](Shape(8, 2))
    var y = zeros[DType.int64](Shape(8))
    for i in range(8):
        X.unsafe_set(2 * i, Float64(i))
        X.unsafe_set(2 * i + 1, Float64((i * 3) % 5))
        y.unsafe_set(i, Int64(i % 2))
    var model = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver=solver.copy(), C=2.0, l1_ratio=1.0, random_state=42, tol=1e-9),
    )
    var probability = model.fit(X, y).predict_proba(X)
    assert_equal(model.score(X, y), 0.5)
    assert_equal(probability.shape[1], 2)
    assert_almost_equal(probability.unsafe_get(0), expected_probability, atol=2e-7)
    assert_almost_equal(model.decision_function(X).unsafe_get(0), expected_score, atol=2e-7)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.estimator.get_params().l1_ratio.value(), 1.0)
    assert_equal(fresh.estimator.solver, solver)


def check_routed_weights[dtype: DType]() raises:
    var X = zeros[dtype](Shape(8, 2))
    var y = zeros[DType.int64](Shape(8))
    var scale = zeros[dtype](Shape(8))
    var train = zeros[dtype](Shape(8))
    var evaluation = zeros[dtype](Shape(8))
    for i in range(8):
        X.unsafe_set(2 * i, Scalar[dtype](i))
        X.unsafe_set(2 * i + 1, Scalar[dtype]((3 * i) % 5))
        y.unsafe_set(i, Int64(i % 3))
        scale.unsafe_set(i, Scalar[dtype](1 + i % 3))
        train.unsafe_set(i, Scalar[dtype](1 + (3 * i) % 7))
        evaluation.unsafe_set(i, Scalar[dtype](1 + (5 * i) % 9))

    var model = make_pipeline(StandardScaler[dtype](), LogisticRegression[dtype](tol=1e-8))
    _ = model.transformer.set_fit_request(sample_weight=True)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, y, metadata={"sample_weight": scale.view()})
    assert_false(model.transformer.__sklearn_is_fitted__())

    _ = model.transformer.set_fit_request(sample_weight="scale")
    _ = model.estimator.set_fit_request(sample_weight="train").set_score_request(sample_weight=True)
    var requests = model.estimator.get_metadata_routing()
    with assert_raises(contains="metadata alias"):
        _ = model.estimator.set_fit_request(sample_weight="bad alias")
    _ = model.estimator.set_fit_request()

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = model.estimator.set_fit_request(sample_weight=False)
    assert_equal(requests.fit.requested_name().or_else(""), "train")
    assert_false(Bool(model.estimator.get_metadata_routing().fit.requested_name()))
    with assert_raises(contains="unexpected metadata"):
        _ = fresh.fit(X, y, metadata={"typo": train.view()})
    _ = fresh.fit(X, y, metadata={"scale": scale.view(), "train": train.view()})

    # Pinned sklearn StandardScaler and default LogisticRegression with routed weights.
    ref mean = fresh.transformer.mean_.value()
    assert_almost_equal(Float64(mean.unsafe_get(0)), 3.6, atol=2e-7)
    assert_almost_equal(Float64(mean.unsafe_get(1)), 22.0 / 15.0, atol=2e-7)
    assert_equal(fresh.predict(X).tolist(), [2, 1, 2, 0, 1, 2, 0, 1])
    var probability = fresh.predict_proba(X)
    comptime if dtype == DType.float32:
        # The pinned Float32 objective can stop earlier than the widened native fit.
        var expected = [0.0035456246696412563, 0.08497408032417297, 0.9114802479743958]
        for k in range(3):
            assert_almost_equal(Float64(probability.unsafe_get(k)), expected[k], atol=4e-5)
    else:
        var expected = [0.003546087681094343, 0.08494677291266205, 0.9115071394062437]
        for k in range(3):
            assert_almost_equal(Float64(probability.unsafe_get(k)), expected[k], atol=2e-7)
    assert_equal(fresh.score(X, y, metadata={"sample_weight": evaluation.view()}), 0.975)
    assert_equal(fresh.score(X, y), 0.875)

    _ = fresh.estimator.set_score_request(sample_weight="evaluation")
    assert_equal(fresh.score(X, y, metadata={"evaluation": evaluation.view()}), 0.975)
    _ = fresh.estimator.set_score_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh.score(X, y, metadata={"sample_weight": evaluation.view()})


def main() raises:
    check_pipeline("lbfgs")
    check_pipeline("newton-cholesky")
    check_pipeline("newton-cg")
    check_pipeline("newton-cd-gram")
    check_pipeline("sag")
    check_pipeline("saga")
    check_binary_pipeline("liblinear", 0.6012536814646721, -0.410691522876241)
    check_binary_pipeline("newton-cd", 0.6013460108157476, -0.4110766483882662)
    check_binary_pipeline("newton-cd-gram", 0.6013460108157476, -0.4110766483882662)
    check_routed_weights[DType.float32]()
    check_routed_weights[DType.float64]()
    print("PASS: eight dense LogisticRegression solvers through StandardScaler pipeline")
    print("PASS: independent routed fit and score weights with the default solver in both dtypes")
