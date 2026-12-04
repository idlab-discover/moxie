# SPDX-License-Identifier: BSD-3-Clause
"""Grouped calibration and native configuration round trips."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.utils._categorical import categorical_column
from moxie.utils.multiclass import StringTarget
from moxie.base import clone
from moxie.calibration import (
    CalibratedClassifierCV, CalibratedNumericClassifierCV,
    CalibratedStringClassifierCV, CalibrationCV, adapt_classifier,
)
from moxie.calibration_serialization import (
    CalibratedGaussianNBSchema,
    CalibratedNumericGaussianNBSchema,
    CalibratedStringGaussianNBSchema,
)
from moxie.compose import ColumnTable
from moxie.cross_decomposition import PLSRegression
from moxie.model_selection import GroupKFold, SplitLabels, StratifiedGroupKFold
from moxie.naive_bayes import GaussianNB, NumericDomain, StringDomain
from moxie.pipeline import Passthrough, Pipeline
from moxie.preprocessing import StandardScaler, TargetEncoder
from moxie.serialization import dumps, loads

comptime Array = nm.NDArray[DType.float64]
comptime IntArray = nm.NDArray[DType.int64]
comptime Wide = Int64(9007199254740992)


def emit(name: String, probabilities: Array) raises:
    for i in range(probabilities.shape[0]):
        print(name, probabilities.item(i, 0), probabilities.item(i, 1))


def check_grouped_weighted_prefix(
    y: Array, groups: IntArray, weight: Array, train_weight: Array,
) raises:
    var first = List[Optional[String]]()
    var second = List[Optional[String]]()
    for i in range(y.shape[0]):
        first.append(String((i + i // 5) % 3))
        second.append(String((i * i + i // 4) % 5))
    var X: TargetEncoder[].Input = [categorical_column(first), categorical_column(second)]
    var prefix = Pipeline(
        TargetEncoder(cv=GroupKFold(3), smooth=1.0),
        Pipeline(StandardScaler(), PLSRegression(n_components=1, scale=False)),
    )
    _ = prefix.estimator.transformer.set_fit_request(sample_weight="scaler_weight")
    var base = GaussianNB[NumericDomain[DType.float64]]()
    _ = base.set_fit_request(sample_weight="training_weight")
    var calibration = CalibratedClassifierCV(
        adapt_classifier(base^), cv=GroupKFold(3, shuffle=True, random_state=17),
    )
    _ = calibration.set_fit_request(sample_weight="calibration_weight")
    var pipe = Pipeline(
        Pipeline(Passthrough[TargetEncoder[].Input, Array](), prefix^),
        calibration^,
    )
    var grouped = {"groups": SplitLabels(groups)}
    var weights: Dict[String, Array] = {
        "scaler_weight": weight.copy(),
        "calibration_weight": weight.copy(),
        "training_weight": train_weight.copy(),
    }
    var unexpected = weights.copy()
    unexpected["unused"] = weight.copy()
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(X, y, groups_metadata=grouped, metadata=unexpected)
    var unexpected_groups = grouped.copy()
    unexpected_groups["unused"] = SplitLabels(groups)
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(X, y, groups_metadata=unexpected_groups, metadata=weights)
    assert_false(pipe.transformer.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.transformer.estimator.estimator.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.__sklearn_is_fitted__())
    var unset = clone(pipe)
    _ = unset.transformer.estimator.estimator.transformer.set_fit_request(sample_weight=None)
    var standard_weight: Dict[String, Array] = {"sample_weight": weight.copy()}
    with assert_raises(contains="sample_weight was not requested"):
        _ = unset.fit(X, y, groups_metadata=grouped, metadata=standard_weight)
    assert_false(unset.transformer.estimator.transformer.__sklearn_is_fitted__())

    var encoder = clone(pipe.transformer.estimator.transformer)
    var scaler = clone(pipe.transformer.estimator.estimator.transformer)
    var pls = clone(pipe.transformer.estimator.estimator.estimator)
    var expected = clone(pipe.estimator)
    var encoded = encoder.fit_transform(X, y, groups=grouped["groups"])
    var scaled = scaler.fit_transform(encoded, sample_weight=weight)
    var projected = pls.fit_transform(scaled, Optional[Array](y.copy()))
    _ = expected.fit(
        projected, y, groups=SplitLabels(groups),
        metadata={"sample_weight": weight.copy(), "training_weight": train_weight.copy()},
    )
    var query = pls.transform(scaler.transform(encoder.transform(X)))
    var expected_probabilities = expected.predict_proba(query)
    _ = pipe.fit(X, y, groups_metadata=grouped, metadata=weights)
    var probabilities = pipe.predict_proba(X)
    assert_equal(probabilities.tolist(), expected_probabilities.tolist())
    _ = pipe.fit(X, y, groups_metadata=grouped, metadata=weights)
    assert_equal(pipe.predict_proba(X).tolist(), probabilities.tolist())
    emit("grouped_weighted_prefix", probabilities)


def main() raises:
    var X = Array(nm.Shape(24, 2))
    var y = Array(nm.Shape(24, 1))
    var numeric = IntArray(nm.Shape(24, 1))
    var groups = IntArray(nm.Shape(24))
    var labels = List[String]()
    var weight = Array(nm.Shape(24))
    var train_weight = Array(nm.Shape(24))
    for i in range(24):
        var label = i % 2
        X[nm.Item(i, 0)] = Float64((i * 17) % 29 + 5 * label) / 8
        X[nm.Item(i, 1)] = Float64((i * 11) % 19 + 3 * label) / 4
        y[nm.Item(i, 0)] = Float64(label)
        numeric[nm.Item(i, 0)] = Wide + Int64(label)
        groups[nm.Item(i)] = Wide + Int64(i // 4)
        labels.append("ant" if label == 0 else "zebra")
        weight[nm.Item(i)] = Float64(1 + i % 5)
        train_weight[nm.Item(i)] = Float64(1 + i % 7)

    comptime Schema = CalibratedGaussianNBSchema[NumericDomain[DType.float64]]
    var base = GaussianNB[NumericDomain[DType.float64]]()
    _ = base.set_fit_request(sample_weight=String("training_weight"))
    var grouped = GroupKFold(3, shuffle=True, random_state=17)
    var model = CalibratedClassifierCV(adapt_classifier(base^), cv=grouped^, n_jobs=2)
    _ = model.set_fit_request(sample_weight=String("calibration_weight"))
    _ = model.set_score_request(sample_weight=True)
    var archive = Schema.encode(model)
    assert_equal(archive.schema_version, 5)
    var unfitted = Schema.decode(loads(dumps(archive)))
    assert_equal(unfitted.get_metadata_routing().fit.value()[String], "calibration_weight")
    assert_equal(unfitted.get_metadata_routing().score.value()[Bool], True)
    archive.schema_version = 4
    with assert_raises():
        _ = Schema.decode(archive)
    assert_false(unfitted.__sklearn_is_fitted__())
    assert_equal(unfitted.cv[GroupKFold].random_state.or_else(-1), 17)
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(cloned.get_params().cv[GroupKFold].n_splits, 3)
    var metadata: Dict[String, Array] = {
        "sample_weight": weight.copy(), "training_weight": train_weight.copy(),
    }
    _ = model.fit(X, y, groups=SplitLabels(groups), metadata=metadata)
    assert_equal(len(model.calibrated_classifiers_), 3)
    var p = model.predict_proba(X)
    var restored = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_equal(restored.cv[GroupKFold].n_splits, 3)
    var restored_p = restored.predict_proba(X)
    for i in range(X.shape[0]):
        assert_equal(restored_p.item(i, 1), p.item(i, 1))
    emit("float", p)

    var grouped_metadata = {"groups": SplitLabels(groups)}
    var nested = Pipeline(
        StandardScaler(with_mean=False, with_std=False),
        Pipeline(StandardScaler(), clone(model)),
        transformer_name="identity_scaler", estimator_name="calibration_pipeline",
    )
    var unexpected = grouped_metadata.copy()
    unexpected["unused"] = SplitLabels(groups)
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = nested.fit(X, y, groups_metadata=unexpected)
    assert_false(nested.transformer.__sklearn_is_fitted__())
    var missing = Dict[String, SplitLabels]()
    with assert_raises(contains="groups are required"):
        _ = nested.fit(X, y, groups_metadata=missing)
    _ = nested.fit(X, y, groups_metadata=grouped_metadata)
    emit("nested_float", nested.predict_proba(X))
    var weighted_nested = clone(nested)
    _ = weighted_nested.estimator.transformer.set_fit_request(sample_weight="scaler_weight")
    var weights: Dict[String, Array] = {
        "scaler_weight": weight.copy(),
        "calibration_weight": weight.copy(),
        "training_weight": train_weight.copy(),
    }
    var unexpected_weights = weights.copy()
    unexpected_weights["unused"] = weight.copy()
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = weighted_nested.fit(X, y, groups_metadata=grouped_metadata, metadata=unexpected_weights)
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = weighted_nested.fit(X, y, groups_metadata=unexpected, metadata=weights)
    assert_false(weighted_nested.transformer.__sklearn_is_fitted__())
    assert_false(weighted_nested.estimator.transformer.__sklearn_is_fitted__())
    _ = weighted_nested.fit(X, y, groups_metadata=grouped_metadata, metadata=weights)
    var weighted_probabilities = weighted_nested.predict_proba(X)
    assert_true(weighted_probabilities.tolist() != nested.predict_proba(X).tolist())
    _ = weighted_nested.fit(X, y, groups_metadata=grouped_metadata, metadata=weights)
    assert_equal(weighted_nested.predict_proba(X).tolist(), weighted_probabilities.tolist())
    emit("weighted_nested_float", weighted_probabilities)
    var changed_cv = clone(nested)
    _ = changed_cv.estimator.estimator.set_params(cv=CalibrationCV(3))
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = changed_cv.fit(X, y, groups_metadata=grouped_metadata)
    assert_false(changed_cv.transformer.__sklearn_is_fitted__())
    _ = changed_cv.fit(X, y, groups_metadata=missing)
    assert_true(changed_cv.estimator.estimator.__sklearn_is_fitted__())
    _ = cloned.fit(X, y, groups=SplitLabels(groups), metadata=metadata)
    assert_equal(cloned.predict_proba(X).tolist(), p.tolist())
    var regrouped = IntArray(nm.Shape(24))
    for i in range(24):
        regrouped[nm.Item(i)] = Int64((i // 2) % 6)
    _ = cloned.fit(X, y, groups=SplitLabels(regrouped), metadata=metadata)
    assert_true(cloned.predict_proba(X).tolist() != p.tolist())

    with assert_raises(contains="groups are required"):
        _ = model.fit(X, y)
    with assert_raises(contains="matching length"):
        _ = model.fit(X, y, groups=SplitLabels(["a", "b"]))
    with assert_raises(contains="groups must be rank one"):
        _ = model.fit(X, y, groups=SplitLabels(numeric))
    var single_group = nm.zeros[DType.int64](nm.Shape(24))
    with assert_raises(contains="exceeds group count"):
        _ = model.fit(X, y, groups=SplitLabels(single_group))
    _ = model.set_params(cv=CalibrationCV(3))
    with assert_raises(contains="unexpected metadata: groups"):
        _ = model.fit(X, y, groups=SplitLabels(groups))
    assert_equal(model.predict_proba(X).item(0, 1), p.item(0, 1))

    var stratified = StratifiedGroupKFold(3)
    var numeric_base = GaussianNB[NumericDomain[DType.int64]]()
    _ = numeric_base.set_fit_request(sample_weight=False)
    var numeric_model = CalibratedNumericClassifierCV(
        numeric_base^, cv=stratified^,
        method="isotonic", ensemble=False,
    )
    var table = ColumnTable(X.astype[DType.float32](), ["first", "second"])
    _ = numeric_model.fit(table, numeric, groups=SplitLabels(groups), sample_weight=weight.copy())
    assert_equal(numeric_model.get_classes().item(1), Wide + 1)
    comptime NumericSchema = CalibratedNumericGaussianNBSchema[]
    var numeric_restored = NumericSchema.decode(loads(dumps(NumericSchema.encode(numeric_model))))
    assert_equal(numeric_restored.get_params().cv[StratifiedGroupKFold].n_splits, 3)
    assert_equal(numeric_restored.feature_names_in_().value(), ["first", "second"])
    var numeric_p = numeric_model.predict_proba(table)
    var numeric_restored_p = numeric_restored.predict_proba(table)
    for i in range(X.shape[0]):
        assert_equal(numeric_restored_p.item(i, 1), numeric_p.item(i, 1))
    emit("numeric", numeric_p)
    var numeric_pipeline = Pipeline(StandardScaler(), clone(numeric_model))
    _ = numeric_pipeline.fit(X, numeric, groups_metadata=grouped_metadata)
    assert_equal(numeric_pipeline.estimator.get_classes().item(1), Wide + 1)
    emit("pipeline_numeric", numeric_pipeline.predict_proba(X))

    var string_groups = List[String]()
    for i in range(24):
        string_groups.append(String(i // 4))
    var string_base = GaussianNB[StringDomain]()
    _ = string_base.set_fit_request(sample_weight=True)
    var string_model = CalibratedStringClassifierCV(
        string_base^, cv=GroupKFold(3), method="temperature",
    )
    var strings = StringTarget(labels, 24, 1)
    var x32 = X.astype[DType.float32]()
    _ = string_model.fit(x32, strings, groups=SplitLabels(string_groups), sample_weight=weight.copy())
    assert_equal(string_model.get_classes().get(0), "ant")
    comptime StringSchema = CalibratedStringGaussianNBSchema[]
    var string_restored = StringSchema.decode(loads(dumps(StringSchema.encode(string_model))))
    assert_equal(string_restored.get_params().cv[GroupKFold].n_splits, 3)
    emit("string", string_restored.predict_proba(x32))
    var string_pipeline = Pipeline(StandardScaler(), clone(string_model))
    _ = string_pipeline.fit(X, strings, groups_metadata={"groups": SplitLabels(string_groups)})
    assert_equal(string_pipeline.estimator.get_classes().get(0), "ant")
    emit("pipeline_string", string_pipeline.predict_proba(X))

    _ = numeric_pipeline.transformer.set_fit_request(sample_weight=False)
    _ = numeric_pipeline.estimator.set_fit_request(sample_weight=True)
    _ = numeric_pipeline.fit(X, numeric, groups_metadata=grouped_metadata, metadata={"sample_weight": weight.copy()})
    assert_equal(numeric_pipeline.estimator.get_classes().item(1), Wide + 1)
    emit("weighted_pipeline_numeric", numeric_pipeline.predict_proba(X))

    _ = string_pipeline.transformer.set_fit_request(sample_weight=False)
    _ = string_pipeline.estimator.set_fit_request(sample_weight=True)
    _ = string_pipeline.fit(
        X, strings, groups_metadata={"groups": SplitLabels(string_groups)},
        metadata={"sample_weight": weight.copy()},
    )
    assert_equal(string_pipeline.estimator.get_classes().get(0), "ant")
    emit("weighted_pipeline_string", string_pipeline.predict_proba(X))
    check_grouped_weighted_prefix(y.reshape(nm.Shape(24)), groups, weight, train_weight)
