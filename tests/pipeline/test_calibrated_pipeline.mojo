"""Train and calibrate StandardScaler → SVC as a single fold estimator."""
from numojo import NDArray, Item, Shape, ones
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.base import ClassifierMixin, clone
from moxie.calibration import CalibratedClassifierCV, adapt_classifier, make_numeric_calibrator
from moxie.frozen import FrozenEstimator
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import SVC
from parity_io import encode

comptime Dense = NDArray[DType.float64]
comptime ScaledSVC = Pipeline[StandardScaler[], SVC[]]
comptime LabelOffset: Int64 = 9007199254740992


def multiclass_fixture(start: Int, size: Int) raises -> Tuple[Dense, List[Int64]]:
    var X = Dense(Shape(size, 2))
    var y = List[Int64](capacity=size)
    for row in range(size):
        var i = start + row
        var label = i % 3
        X[Item(row, 0)] = Float64(8 * label + i % 11) / 4
        X[Item(row, 1)] = Float64(3 * label + i * i % 17) / 4
        y.append(LabelOffset + Int64(label))
    return (X^, y^)


def label_offsets(labels: List[Int64]) raises -> Dense:
    var offsets = Dense(Shape(len(labels)))
    for i in range(len(labels)):
        offsets[Item(i)] = Float64(labels[i] - LabelOffset)
    return offsets^


def check_multiclass_pipeline() raises:
    var train = multiclass_fixture(0, 45)
    var calibration = multiclass_fixture(45, 30)
    var query = multiclass_fixture(75, 12)
    var base = make_pipeline(StandardScaler(), StandardScaler(), SVC[Int64](tol=1e-8))
    _ = base.fit(train[0], train[1])
    var model = make_numeric_calibrator(FrozenEstimator(base^), cv=3)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(query[0])
    _ = model.fit(calibration[0], calibration[1])
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var classes = model.get_classes()
    assert_equal(len(classes), 3)
    for label in range(3):
        assert_equal(classes[label], LabelOffset + Int64(label))
    var predictions = model.predict(query[0])
    print(String(
        "result|frozen_multiclass|", encode("classes", label_offsets(classes)), "|",
        encode("probabilities", model.predict_proba(query[0])), "|",
        encode("predictions", label_offsets(predictions)), "|",
        "accuracy=", model.score(query[0], query[1]),
    ))

    # Three pairwise columns can otherwise look like three class columns.
    var flat = CalibratedClassifierCV(
        adapt_classifier(make_pipeline(StandardScaler(), SVC(decision_function_shape="ovo"))),
        cv=3,
    )
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = flat.fit(calibration[0], label_offsets(calibration[1]))

    var bad_base = make_pipeline(
        StandardScaler(), StandardScaler(), SVC[Int64](decision_function_shape="ovo"),
    )
    var bad_model = make_numeric_calibrator(bad_base.copy(), cv=3)
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = bad_model.fit(calibration[0], calibration[1])
    assert_false(bad_model.__sklearn_is_fitted__())
    _ = bad_base.fit(train[0], train[1])
    var bad_frozen = make_numeric_calibrator(FrozenEstimator(bad_base^), cv=3)
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = bad_frozen.fit(calibration[0], calibration[1])
    assert_false(bad_frozen.__sklearn_is_fitted__())


def check_routed_score(X: Dense, y: Dense, query: Dense) raises:
    var model = CalibratedClassifierCV(cv=3, ensemble=False)
    _ = model.set_score_request(sample_weight=String("evaluation_weight"))
    var snapshot = model.get_metadata_routing()
    assert_false(Bool(snapshot.fit.requested_name()))
    snapshot.score.set(False)
    assert_equal(model.get_metadata_routing().score.requested_name().value(), "evaluation_weight")
    var parent = make_pipeline(StandardScaler(), clone(model))
    assert_false(parent.__sklearn_is_fitted__())
    _ = parent.fit(X, y)
    var predicted = parent.predict(query)
    var labels = predicted.copy()
    labels[Item(0)] = 9.0 if predicted.item(0) == -3.0 else -3.0
    var weights = ones[DType.float64](Shape(labels.size))
    weights[Item(0)] = 8.0
    var aliased = {"evaluation_weight": weights.copy()}
    var standard = {"sample_weight": weights.copy()}
    var weighted = parent.score(query, labels, sample_weight=weights.copy())
    assert_equal(weighted, parent.score(query, labels, metadata=aliased))
    assert_true(weighted < parent.score(query, labels))
    with assert_raises(contains="unexpected metadata"):
        _ = parent.score(query, labels, metadata=standard)
    with assert_raises(contains="ASCII identifier"):
        _ = parent.estimator.set_score_request(sample_weight=String("invalid alias"))
    assert_equal(weighted, parent.score(query, labels, metadata=aliased))

    _ = parent.estimator.set_score_request(sample_weight=True)
    assert_equal(weighted, parent.score(query, labels, metadata=standard))
    _ = parent.estimator.set_score_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = parent.score(query, labels, metadata=standard)
    _ = parent.estimator.set_score_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = parent.score(query, labels, metadata=standard)
    print(String("result|routed_score|weighted=", weighted, "|",
                 encode("predictions", predicted), "|", encode("labels", labels), "|",
                 encode("weights", weights)))


def main() raises:
    comptime assert conforms_to(ScaledSVC, ClassifierMixin)
    comptime assert conforms_to(Pipeline[StandardScaler[], ScaledSVC], ClassifierMixin)
    var X = Dense(Shape(36, 2))
    var y = Dense(Shape(36))
    for i in range(36):
        var label = Float64(i % 2)
        X[Item(i, 0)] = label * 1.5 + Float64((i * 7) % 11) / 4
        X[Item(i, 1)] = Float64((i * 5) % 13) / 2 - label
        y[Item(i)] = 9.0 if label == 0.0 else -3.0

    var query = Dense(Shape(8, 2))
    for i in range(8):
        query[Item(i, 0)] = Float64(i) / 2
        query[Item(i, 1)] = Float64((i * 7) % 9) / 2

    check_routed_score(X, y, query)
    check_multiclass_pipeline()
    for ensemble in [True, False]:
        var estimator = make_pipeline(
            StandardScaler(), SVC(tol=1e-8, decision_function_shape="ovr" if ensemble else "ovo"),
        )
        var model = CalibratedClassifierCV(
            adapt_classifier(estimator^), cv=3, n_jobs=2, ensemble=ensemble,
        )
        with assert_raises():
            _ = model.predict_proba(query)
        _ = model.fit(X, y)
        assert_false(model.estimator.__sklearn_is_fitted__())
        assert_equal(len(model.calibrated_classifiers_), 3 if ensemble else 1)
        assert_equal(model.classes_.item(0), -3.0)
        assert_equal(model.classes_.item(1), 9.0)
        var means = Dense(Shape(len(model.calibrated_classifiers_), 2))
        for i in range(means.shape[0]):
            ref fitted = model.calibrated_classifiers_[i].estimator.estimator()
            ref mean = fitted.transformer.mean_.value()
            for j in range(means.shape[1]):
                means[Item(i, j)] = mean.item(j)
        var probabilities = model.predict_proba(query)
        assert_equal(probabilities.ndim, 2)
        assert_equal(probabilities.shape[0], 8)
        assert_equal(probabilities.shape[1], 2)
        _ = model.fit(X, y, sample_weight=ones[DType.float64](Shape(36)))
        var weighted = model.predict_proba(query)
        for i in range(probabilities.size):
            assert_equal(weighted.item(i), probabilities.item(i))
        assert_equal(model.classes_.item(0), -3.0)
        var fresh = clone(model)
        assert_false(fresh.__sklearn_is_fitted__())
        _ = fresh.fit(X, y)
        var cloned = fresh.predict_proba(query)
        for i in range(probabilities.size):
            assert_equal(probabilities.item(i), cloned.item(i))
        var labels = model.predict(query)
        var shifted = y + 2.0
        _ = model.fit(X, shifted)
        assert_equal(model.classes_.item(0), -1.0)
        assert_equal(model.classes_.item(1), 11.0)
        assert_equal(fresh.classes_.item(0), -3.0)
        var refit = model.predict(query)
        for i in range(refit.size):
            assert_equal(refit.item(i), labels.item(i) + 2.0)
            assert_true(labels.item(i) == -3.0 or labels.item(i) == 9.0)
        var name = "ensemble" if ensemble else "pooled"
        print(String(
            "result|", name, "|", encode("means", means), "|",
            encode("probabilities", probabilities), "|",
            encode("predictions", labels), "|", encode("refit_classes", model.classes_),
        ))
