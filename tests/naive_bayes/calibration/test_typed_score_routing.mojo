# SPDX-License-Identifier: BSD-3-Clause
"""Route evaluation weights through a Pipeline with typed Naive Bayes calibration."""
from numojo import Item, NDArray, Shape, ones
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils.multiclass import StringTarget
from moxie.base import ClassifierMixin, clone
from moxie.calibration import CalibratedNumericClassifierCV, CalibratedStringClassifierCV
from moxie.calibration_serialization import (
    CalibratedNumericGaussianNBSchema, CalibratedStringGaussianNBSchema,
)
from moxie.metadata_routing import FitScoreMetadataRequestProvider
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.serialization import ModelSchema, dumps, loads

comptime Array = NDArray[DType.float64]
comptime Labels = NDArray[DType.int64]
comptime Wide = Int64(9007199254740992)
comptime Alias = "evaluation_weight"


def fit_and_restore[
    Schema: ModelSchema,
    E: ClassifierMixin & FitScoreMetadataRequestProvider & Copyable & Deinitable,
](
    configured: E, X: Array, y: E.Target,
) raises -> Pipeline[StandardScaler[], E] where E.Input == Array:
    var model = clone(configured)
    assert_false(model.__sklearn_is_fitted__())
    var snapshot = model.get_metadata_routing()
    assert_false(Bool(snapshot.fit.requested_name()))
    snapshot.score.set(False)
    assert_equal(model.get_metadata_routing().score.requested_name().value(), Alias)

    # An unfitted archive must retain the request for the next fit.
    var archive = dumps(Schema.encode(rebind[Schema.Model](model)))
    model = rebind_var[E](Schema.decode(loads(archive)))
    var parent = make_pipeline(StandardScaler(), model^)
    _ = parent.fit(X, y)
    _ = parent.fit(X, y)
    assert_equal(parent.estimator.get_metadata_routing().score.requested_name().value(), Alias)

    # Restore only the calibrator and compose it with the fitted prefix.
    archive = dumps(Schema.encode(rebind[Schema.Model](parent.estimator)))
    parent.estimator = rebind_var[E](Schema.decode(loads(archive)))
    assert_equal(dumps(Schema.encode(rebind[Schema.Model](parent.estimator))), archive)

    return parent^

def main() raises:
    var X = Array(Shape(24, 2))
    var y = Labels(Shape(24))
    var strings = List[String](capacity=y.size)
    for i in range(y.size):
        var label = i % 2
        X[Item(i, 0)] = Float64(label * 12 + i % 3)
        X[Item(i, 1)] = Float64(i % 5)
        y[Item(i)] = Wide + Int64(label)
        strings.append("ant" if label == 0 else "zèbre")
    var query = X[:4, :]
    var expected = y[:4]
    expected[Item(0)] = Wide + 1

    var weights = ones[DType.float64](Shape(query.shape[0]))
    weights[Item(0)] = 5.0
    var aliased = {String(Alias): weights.copy()}
    var standard = {"sample_weight": weights.copy()}

    var numeric = CalibratedNumericClassifierCV(GaussianNB[NumericDomain[DType.int64]](), cv=2)
    _ = numeric.set_score_request(sample_weight=String(Alias))
    var numeric_pipe = fit_and_restore[CalibratedNumericGaussianNBSchema[], _](numeric, X, y)
    assert_equal(numeric_pipe.score(query, expected), 0.75)
    var numeric_weighted = numeric_pipe.score(query, expected, metadata=aliased)
    assert_equal(numeric_weighted, numeric_pipe.score(query, expected, sample_weight=weights.copy()))
    with assert_raises(contains="unexpected metadata"):
        _ = numeric_pipe.score(query, expected, metadata=standard)
    print(numeric_weighted)

    var textual = CalibratedStringClassifierCV(GaussianNB[StringDomain](), cv=2)
    _ = textual.set_score_request(sample_weight=String(Alias))
    with assert_raises(contains="ASCII identifier"):
        _ = textual.set_score_request(sample_weight=String("invalid alias"))
    var text_pipe = fit_and_restore[CalibratedStringGaussianNBSchema[], _](textual, X, StringTarget(strings))
    var text_expected = StringTarget(["zèbre", "zèbre", "ant", "zèbre"])
    assert_equal(text_pipe.score(query, text_expected), 0.75)
    var text_weighted = text_pipe.score(query, text_expected, metadata=aliased)
    assert_equal(text_weighted, text_pipe.score(query, text_expected, sample_weight=weights.copy()))
    with assert_raises(contains="unexpected metadata"):
        _ = text_pipe.score(query, text_expected, metadata=standard)
    print(text_weighted)
