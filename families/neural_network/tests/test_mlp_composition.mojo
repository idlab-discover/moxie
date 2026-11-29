"""Dense MLP composition through the public pipeline and CV adapters."""

from numojo import NDArray, Shape, arange, ones, zeros
from std.math import isfinite
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.base import clone
from moxie.model_selection import DenseSupervisedAdapter, cross_val_score
from moxie.neural_network import MLPClassifier, MLPRegressor
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def pipelines[label_dtype: DType](
    X: NDArray[DType.float32], y: NDArray[label_dtype],
) raises:
    var model = MLPClassifier[DType.float32, label_dtype](
        [4], solver="lbfgs", random_state=1, max_iter=4,
    )
    var pipe = make_pipeline(StandardScaler[DType.float32](), clone(model))
    assert_equal(pipe.transformer_name, "standardscaler")
    assert_equal(pipe.estimator_name, "mlpclassifier")
    _ = pipe.fit(X, y)
    var X_scaled = pipe.transformer.transform(X)
    _ = model.fit(X_scaled, y)
    var actual = pipe.predict_proba(X)
    var expected = model.predict_proba(X_scaled)
    assert_equal(actual.shape, expected.shape)
    for i in range(actual.size):
        assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))
    var log_probabilities = pipe.predict_log_proba(X)
    var expected_logs = model.predict_log_proba[DType.float64](X_scaled).astype[DType.float32]()
    assert_equal(log_probabilities.shape, expected_logs.shape)
    for i in range(log_probabilities.size):
        assert_equal(log_probabilities.unsafe_get(i), expected_logs.unsafe_get(i))
    assert_equal(pipe.predict(X).shape, y.shape)
    var actual_classes: NDArray[label_dtype] = pipe.classes_()
    var expected_classes = model.classes_()
    assert_equal(actual_classes.shape, expected_classes.shape)
    for i in range(actual_classes.size):
        assert_equal(actual_classes.unsafe_get(i), expected_classes.unsafe_get(i))
    assert_equal(pipe.score(X, y), model.score(X_scaled, y))
    assert_equal(pipe.n_features_in_(), 2)
    var fresh = clone(pipe)
    assert_false(fresh.estimator.__sklearn_is_fitted__())
    assert_false(fresh.transformer.__sklearn_is_fitted__())


def cross_validation() raises:
    comptime Array = NDArray[DType.float64]
    comptime Estimator = MLPRegressor[DType.float64]
    comptime Adapter = DenseSupervisedAdapter[Estimator, Array, DType.float64]
    var X = arange[DType.float64](24).reshape(Shape(12, 2))
    var y = arange[DType.float64](12)
    var model = Estimator(
        hidden_layer_sizes=[3], random_state=0, max_iter=2,
        early_stopping=True, validation_fraction=0.25,
    )
    var weights = Optional(ones[DType.float64](Shape(12)))
    var scores = cross_val_score[Adapter](
        model, X, y, Adapter(), fit_metadata=weights, score_metadata=weights,
    )
    assert_equal(scores.size, 5)
    for i in range(scores.size):
        assert_true(isfinite(scores.unsafe_get(i)))
    assert_false(model.__sklearn_is_fitted__())


def routed_weights(X: NDArray[DType.float64], labels: NDArray[DType.int64]) raises:
    var weights = ones[DType.float64](Shape(X.shape[0]))
    weights.unsafe_set(0, 8)
    var fit_metadata = {"training_weight": weights.copy()}
    var score_metadata = {"evaluation_weight": weights.copy()}
    var classifier = MLPClassifier([3], solver="sgd", random_state=0, max_iter=2)
    var unset = make_pipeline(StandardScaler(), clone(classifier))
    var standard = {"sample_weight": weights.copy()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit(X, labels, metadata=standard)
    _ = unset.fit(X, labels)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.score(X, labels, metadata=standard)

    _ = classifier.set_fit_request(sample_weight="training_weight")
    _ = classifier.set_score_request(sample_weight="evaluation_weight")
    _ = classifier.set_fit_request()
    with assert_raises(contains="ASCII identifier"):
        _ = classifier.set_score_request(sample_weight="invalid alias")

    var classification = make_pipeline(StandardScaler(), clone(classifier))
    _ = classification.fit(X, labels, metadata=fit_metadata)
    assert_false(classifier.__sklearn_is_fitted__())
    var scaled = classification.transformer.transform(X)
    _ = classifier.fit(scaled, labels, sample_weight=weights)
    assert_equal(classification.estimator.loss_(), classifier.loss_())
    var classification_score = classification.score(X, labels, metadata=score_metadata)
    assert_equal(classification_score, classifier.score(scaled, labels, sample_weight=weights.copy()))
    assert_true(classification_score != classification.score(X, labels))

    var snapshot = classification.estimator.get_metadata_routing()
    snapshot.fit.set(False)
    snapshot.score.set(False)
    var fresh = clone(classification)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.estimator.get_metadata_routing().fit.requested_name().value(), "training_weight")
    assert_equal(fresh.estimator.get_metadata_routing().score.requested_name().value(), "evaluation_weight")
    _ = classification.estimator.set_score_request(sample_weight=True)
    assert_equal(classification.score(X, labels, metadata=standard), classification_score)
    _ = classification.estimator.set_score_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = classification.score(X, labels, metadata=standard)

    var regressor = MLPRegressor(hidden_layer_sizes=[3], solver="sgd", random_state=0, max_iter=2)
    _ = regressor.set_fit_request(sample_weight="training_weight")
    _ = regressor.set_score_request(sample_weight="evaluation_weight")
    var regression = make_pipeline(StandardScaler(), clone(regressor))
    var targets = arange[DType.float64](Float64(X.shape[0]))
    _ = regression.fit(X, targets, metadata=fit_metadata)
    assert_false(regressor.__sklearn_is_fitted__())
    _ = regressor.fit(scaled, targets, sample_weight=weights)
    assert_equal(regression.estimator.loss_(), regressor.loss_())
    var regression_score = regression.score(X, targets, metadata=score_metadata)
    assert_equal(regression_score, regressor.score(scaled, targets, sample_weight=weights.copy()))
    assert_true(regression_score != regression.score(X, targets))
    print("routed-result", classifier.loss_(), classification_score)
    print("routed-result", regressor.loss_(), regression_score)


def main() raises:
    var X = arange[DType.float32](24).reshape(Shape(12, 2))
    var labels = zeros[DType.int64](Shape(12))
    var boolean_labels = zeros[DType.bool](Shape(12))
    var indicators = zeros[DType.int64](Shape(12, 2))
    for row in range(12):
        labels.unsafe_set(row, Int64(row % 3))
        boolean_labels.unsafe_set(row, row % 2 == 0)
        indicators.unsafe_set(2 * row, Int64(row % 2 == 0))
        indicators.unsafe_set(2 * row + 1, Int64(row % 3 == 0))
    pipelines(X, labels)
    pipelines(X, indicators)
    pipelines(X, boolean_labels)
    pipelines(X, labels.astype[DType.float64]())
    cross_validation()
    routed_weights(X.astype[DType.float64](), labels)
    print("PASS StandardScaler MLP pipeline, clone and weighted MLP cross-validation")
