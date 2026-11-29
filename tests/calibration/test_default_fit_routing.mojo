# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the implicit classifier's fit-weight request."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import WeightedSupervisedEstimator, clone
from moxie.calibration import CalibratedClassifierCV, adapt_classifier
from moxie.calibration_serialization import CalibratedClassifierCVSchema
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.serialization import dumps, loads
from moxie.svm import LinearSVC

comptime Array = nm.NDArray[DType.float64]
comptime Schema = CalibratedClassifierCVSchema


def fit_weighted[E: WeightedSupervisedEstimator](
    mut model: E, X: E.Input, y: E.Target, weights: E.SampleWeight,
) raises:
    _ = model.fit(X, y, sample_weight=weights)


def main() raises:
    var X = Array(nm.Shape(24, 2))
    var y = Array(nm.Shape(24))
    var weights = Array(nm.Shape(24))
    var scale_weights = Array(nm.Shape(24))
    for i in range(24):
        var label = i % 2
        X[nm.Item(i, 0)] = Float64(2 * label + i % 7)
        X[nm.Item(i, 1)] = Float64(i % 5)
        y[nm.Item(i)] = Float64(5 * label - 7)
        weights[nm.Item(i)] = Float64(1 + (i * 5) % 11)
        scale_weights[nm.Item(i)] = Float64(1 + (i * 2) % 7)

    var metadata = {"sample_weight": weights.copy()}
    var explicit = CalibratedClassifierCV(
        adapt_classifier(LinearSVC(random_state=0)), cv=2, ensemble=False,
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = explicit.fit(X, y, metadata=metadata)
    assert_false(explicit.__sklearn_is_fitted__())

    var model = CalibratedClassifierCV(cv=2, ensemble=False)
    assert_equal(
        model.get_estimator_fit_request().value().requested_name().or_else(""),
        "sample_weight",
    )
    model = clone(model)
    model = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_false(model.__sklearn_is_fitted__())
    var X32 = X.astype[DType.float32]()
    _ = model.fit(X32, y, metadata=metadata)
    var direct = model.predict_proba(X32)
    model = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_equal(model.predict_proba(X32).tolist(), direct.tolist())
    _ = model.fit(X32, y, metadata=metadata)
    assert_equal(model.predict_proba(X32).tolist(), direct.tolist())
    _ = explicit.fit(X32, y, sample_weight=weights.copy())
    assert_equal(explicit.predict_proba(X32).tolist(), direct.tolist())

    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight=String("scale_weight"))
    var pipeline = make_pipeline(scaler^, CalibratedClassifierCV(cv=2))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipeline.fit(X, y, metadata=metadata)
    assert_false(pipeline.transformer.__sklearn_is_fitted__())
    _ = pipeline.estimator.set_fit_request(sample_weight=True)
    metadata["scale_weight"] = scale_weights^
    _ = pipeline.fit(X, y, metadata=metadata)
    assert_equal(model.classes_.tolist(), [-7.0, -2.0])
    assert_equal(pipeline.estimator.classes_.tolist(), [-7.0, -2.0])

    var direct_pipeline = make_pipeline(StandardScaler(), CalibratedClassifierCV(cv=2))
    var weight_storage = Array(nm.Shape(2 * y.size))
    var strided_weights = weight_storage.view_with_layout(
        weights.shape, nm.NDArrayStrides(-2), 2 * y.size - 1,
    )
    for i in range(y.size):
        strided_weights[nm.Item(i)] = weights[nm.Item(i)]
    fit_weighted(direct_pipeline, X, y, strided_weights)
    assert_equal(direct_pipeline.get_classes().tolist(), [-7.0, -2.0])

    var direct_prediction = model.predict(X32)
    var pipeline_prediction = pipeline.predict(X)
    var pipeline_prob = pipeline.predict_proba(X)
    var direct_pipeline_prediction = direct_pipeline.predict(X)
    var direct_pipeline_prob = direct_pipeline.predict_proba(X)
    for i in range(y.size):
        print(
            direct_prediction[nm.Item(i)], direct[nm.Item(i, 0)], direct[nm.Item(i, 1)],
            pipeline_prediction[nm.Item(i)], pipeline_prob[nm.Item(i, 0)],
            pipeline_prob[nm.Item(i, 1)],
            direct_pipeline_prediction[nm.Item(i)],
            direct_pipeline_prob[nm.Item(i, 0)], direct_pipeline_prob[nm.Item(i, 1)],
        )
