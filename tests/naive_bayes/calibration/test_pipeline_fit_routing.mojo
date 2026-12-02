# SPDX-License-Identifier: BSD-3-Clause
"""Route separate scaler, calibration and base-classifier fit weights."""
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.base import clone
from moxie.calibration import (
    CalibratedClassifierCV, CalibratedNumericClassifierCV, CalibratedStringClassifierCV,
    adapt_classifier,
)
from moxie.calibration_serialization import (
    CalibratedGaussianNBSchema, CalibratedNumericGaussianNBSchema,
)
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.pipeline import Passthrough, make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.serialization import dumps, loads

comptime Array = NDArray[DType.float64]
comptime Labels = NDArray[DType.int64]
comptime Wide = Int64(9007199254740992)
comptime Schema = CalibratedNumericGaussianNBSchema[]
comptime ArraySchema = CalibratedGaussianNBSchema[NumericDomain[DType.float64]]


def main() raises:
    var X = Array(Shape(24, 2))
    var numeric_y = Labels(Shape(24))
    var codes = Array(Shape(24))
    var strings = List[String](capacity=24)
    var scale = Array(Shape(24))
    var training = Array(Shape(24))
    var calibration = Array(Shape(24))
    for i in range(24):
        var label = i % 2
        X[Item(i, 0)] = Float64(2 * label + i % 7)
        X[Item(i, 1)] = Float64(i % 5)
        numeric_y[Item(i)] = Wide + Int64(label)
        codes[Item(i)] = Float64(label)
        strings.append("ant" if label == 0 else "zèbre")
        scale[Item(i)] = Float64(1 + (i * 2) % 7)
        training[Item(i)] = Float64(1 + (i * 3) % 8)
        calibration[Item(i)] = Float64(1 + (i * 5) % 11)
    var text_y = StringTarget(strings^)

    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight=String("scale_weight"))
    var numeric_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = numeric_base.set_fit_request(sample_weight=String("training_weight"))
    var numeric_model = CalibratedNumericClassifierCV(numeric_base^, cv=2)
    _ = numeric_model.set_score_request(sample_weight=String("evaluation_weight"))
    var numeric = make_pipeline(scaler.copy(), numeric_model^)
    var standard = {"sample_weight": calibration.copy()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = numeric.fit(X, numeric_y, metadata=standard)
    assert_false(numeric.transformer.__sklearn_is_fitted__())

    _ = numeric.estimator.set_fit_request(sample_weight=String("calibration_weight"))
    var requests = numeric.estimator.get_fit_weight_requests()
    requests[0].set(False)
    numeric = clone(numeric)
    numeric.estimator = Schema.decode(loads(dumps(Schema.encode(numeric.estimator))))
    assert_equal(
        numeric.estimator.get_metadata_routing().fit.requested_name().value(),
        "calibration_weight",
    )
    var metadata = {
        "scale_weight": scale.copy(),
        "training_weight": training.copy(),
        "calibration_weight": calibration.copy(),
    }
    var bad_metadata = metadata.copy()
    bad_metadata["typo"] = scale.copy()
    with assert_raises(contains="unexpected metadata"):
        _ = numeric.fit(X, numeric_y, metadata=bad_metadata)
    assert_false(numeric.transformer.__sklearn_is_fitted__())
    _ = numeric.fit(X, numeric_y, metadata=metadata)
    var initial = numeric.predict_proba(X)
    numeric.estimator = Schema.decode(loads(dumps(Schema.encode(numeric.estimator))))
    assert_equal(numeric.predict_proba(X).tolist(), initial.tolist())
    assert_equal(
        numeric.estimator.get_metadata_routing().score.requested_name().value(),
        "evaluation_weight",
    )
    _ = numeric.fit(X, numeric_y, metadata=metadata)
    assert_equal(numeric.predict_proba(X).tolist(), initial.tolist())
    assert_equal(numeric.get_classes().tolist(), [Wide, Wide + 1])

    var text_base = GaussianNB[StringDomain]()
    _ = text_base.set_fit_request(sample_weight=True)
    var text_model = CalibratedStringClassifierCV(text_base^, cv=2)
    _ = text_model.set_fit_request(sample_weight=True)
    var text = make_pipeline(
        Passthrough[Array, StringTarget](), make_pipeline(scaler.copy(), text_model^),
    )
    standard["scale_weight"] = scale.copy()
    _ = text.fit(X, text_y, metadata=standard)
    assert_equal(text.get_classes().values(), ["ant", "zèbre"])

    var array_base = GaussianNB[NumericDomain[DType.float64]]()
    _ = array_base.set_fit_request(sample_weight=String("training_weight"))
    var array_model = CalibratedClassifierCV(adapt_classifier(array_base^), cv=2)
    _ = array_model.set_fit_request(sample_weight=False)
    var malformed = ArraySchema.encode(array_model)
    assert_equal(malformed.schema_version, 4)
    malformed.manifest[len(malformed.manifest) - 8] = 2
    with assert_raises(contains="size limit exceeded"):
        _ = ArraySchema.decode(malformed)
    var array_pipe = make_pipeline(Passthrough[Array](), array_model^)
    _ = array_pipe.fit(X, codes, metadata={"training_weight": training.copy()})
    # A calibration alias and the base's standard key carry different vectors.
    var standard_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = standard_base.set_fit_request(sample_weight=True)
    var aliased_model = CalibratedNumericClassifierCV(standard_base^, cv=2)
    _ = aliased_model.set_fit_request(sample_weight=String("calibration_weight"))
    numeric.estimator = Schema.decode(loads(dumps(Schema.encode(aliased_model))))
    assert_false(Bool(numeric.estimator.get_metadata_routing().score.requested_name()))
    _ = numeric.fit(X, numeric_y, metadata={
        "scale_weight": scale.copy(),
        "sample_weight": training.copy(),
        "calibration_weight": calibration.copy(),
    })
    assert_equal(numeric.predict_proba(X).tolist(), initial.tolist())
    var numeric_prediction = numeric.predict(X)
    var text_prediction = text.predict(X)
    var text_prob = text.predict_proba(X)
    var array_prediction = array_pipe.predict(X)
    var array_prob = array_pipe.predict_proba(X)
    for i in range(24):
        print(
            Int(numeric_prediction[Item(i)] - Wide), initial[Item(i, 1)],
            Int(text_prediction.get(i) == "zèbre"), text_prob[Item(i, 1)],
            Int(array_prediction[Item(i)]), array_prob[Item(i, 1)],
        )
