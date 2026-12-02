# SPDX-License-Identifier: BSD-3-Clause
"""Exercise independent fit-weight streams with native Naive Bayes labels."""
from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.base import clone
from moxie.calibration import CalibratedNumericClassifierCV, CalibratedStringClassifierCV
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain

comptime Array = NDArray[DType.float64]
comptime Wide = Int64(9007199254740992)
comptime TrainingKey = "training_weight"


def main() raises:
    var X = Array(Shape(24, 2))
    var y = NDArray[DType.int64](Shape(24))
    var list_y = List[Int](capacity=y.size)
    var strings = List[String](capacity=y.size)
    var training = Array(Shape(24))
    var backing = Array(Shape(48))
    var calibration = backing.view_with_layout(Shape(24), NDArrayStrides(-2), 46)
    for i in range(y.size):
        var label = i % 2
        X[Item(i, 0)] = Float64(2 * label + i % 7)
        X[Item(i, 1)] = Float64(i % 5)
        y[Item(i)] = Wide + Int64(label)
        list_y.append(Int(y[Item(i)]))
        strings.append("ant" if label == 0 else "zèbre")
        training[Item(i)] = Float64(1 + (i * 3) % 8)
        calibration[Item(i)] = Float64(1 + (i * 5) % 11)

    var text_y = StringTarget(strings)
    var numeric_base = GaussianNB[NumericDomain[DType.int64]]()
    var list_base = GaussianNB()
    var text_base = GaussianNB[StringDomain]()
    var calibration_only = {"sample_weight": calibration.copy()}

    var unset = CalibratedNumericClassifierCV(numeric_base.copy(), cv=2)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit(X, y, metadata=calibration_only)
    assert_false(unset.__sklearn_is_fitted__())

    _ = numeric_base.set_fit_request(sample_weight=String(TrainingKey))
    _ = list_base.set_fit_request(sample_weight=String(TrainingKey))
    _ = text_base.set_fit_request(sample_weight=String(TrainingKey))
    var X32 = X.astype[DType.float32]()
    var training_only = {String(TrainingKey): training.copy()}
    var both = calibration_only.copy()
    both[TrainingKey] = training.copy()
    for metadata in [both.copy(), training_only.copy(), calibration_only.copy()]:
        var numeric = CalibratedNumericClassifierCV(numeric_base.copy(), cv=2)
        var list_numeric = CalibratedNumericClassifierCV(list_base.copy(), cv=2)
        var text = CalibratedStringClassifierCV(text_base.copy(), cv=2)
        numeric = clone(numeric)
        assert_equal(numeric.get_estimator_fit_request().value().requested_name().value(), TrainingKey)
        _ = numeric.fit(X, y, metadata=metadata)
        _ = list_numeric.fit(X32, list_y, metadata=metadata)
        _ = text.fit(X32, text_y, metadata=metadata)
        var numeric_prob = numeric.predict_proba(X)
        assert_equal(list_numeric.predict_proba(X).tolist(), numeric_prob.tolist())
        var text_prob = text.predict_proba(X32)
        assert_equal(numeric.get_classes().tolist(), [Wide, Wide + 1])
        assert_equal(list_numeric.get_classes(), [Int(Wide), Int(Wide + 1)])
        assert_equal(text.get_classes().values(), ["ant", "zèbre"])
        var numeric_predictions = numeric.predict(X)
        var text_predictions = text.predict(X32)
        for i in range(y.size):
            print(
                Int(numeric_predictions[Item(i)] - Wide),
                Int(text_predictions.get(i) == "zèbre"),
                numeric_prob[Item(i, 1)],
                text_prob[Item(i, 1)],
            )
        with assert_raises(contains="unexpected metadata"):
            _ = text.fit(X32, text_y, metadata={"unknown": training.copy()})
        with assert_raises(contains="inconsistent classifier sample weights"):
            _ = numeric.fit(X, y, metadata={String(TrainingKey): Array(Shape(1))})
        with assert_raises(contains="inconsistent classifier sample weights"):
            _ = list_numeric.fit(X, list_y, metadata={String(TrainingKey): Array(Shape(1))})
        assert_equal(text.predict_proba(X32).tolist(), text_prob.tolist())
        assert_equal(numeric.predict_proba(X).tolist(), numeric_prob.tolist())
