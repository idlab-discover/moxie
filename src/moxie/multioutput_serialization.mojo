# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in schemas for dense multioutput models."""

from .base import Predictor, SupervisedEstimator
from .multioutput import MultiOutputRegressor
from .serialization import BinaryReader, BinaryWriter, ModelArchive, ModelSchema


def _write_component(
    mut writer: BinaryWriter, mut archive: ModelArchive, index: Int,
    var component: ModelArchive,
) raises:
    component.validate()
    writer.string(component.type_id)
    writer.integer(component.schema_version)
    writer.bytes(Span(component.manifest))
    writer.uint(UInt64(len(component.payloads)))
    var prefix = String(index) + "/"
    for payload in component.payloads:
        var array = payload.copy()
        array.name = prefix + array.name
        archive.payloads.append(array^)


def _read_component(
    mut reader: BinaryReader[_], archive: ModelArchive, index: Int,
    mut array_index: Int,
) raises -> ModelArchive:
    var component = ModelArchive(reader.string(4096), reader.integer())
    component.manifest.extend(reader.bytes(reader.remaining()))
    var count = reader.count(len(archive.payloads) - array_index)
    var prefix = String(index) + "/"
    for _ in range(count):
        var array = archive.payloads[array_index].copy()
        if not array.name.startswith(prefix):
            raise Error("ModelSchemaError: unexpected multioutput component array")
        var local_name = String(array.name.removeprefix(prefix))
        array.name = local_name^
        component.payloads.append(array^)
        array_index += 1
    component.validate()
    return component^


def _validate_layout(
    features: Int, names: Optional[List[String]], outputs: Int,
) raises:
    if features < 0 or (features == 0) != (outputs == 0):
        raise Error("ModelSchemaError: inconsistent multioutput fitted state")
    if names:
        ref columns = names.value()
        if features == 0 or len(columns) != features:
            raise Error("ModelSchemaError: invalid multioutput feature names count")
        var seen = Dict[String, Bool]()
        for name in columns:
            if name in seen:
                raise Error("ModelSchemaError: duplicate multioutput feature name")
            seen[name] = True


struct MultiOutputRegressorSchema[
    E: SupervisedEstimator & Predictor & Deinitable,
    Component: ModelSchema,
    dtype: DType = DType.float64,
    label: DType = dtype,
](ModelSchema) where Component.Model == E:
    """Persist the configured regressor and one learned component per output."""

    comptime Model = MultiOutputRegressor[Self.E, Self.dtype, Self.label]
    comptime _type_id = "moxie.multioutput.MultiOutputRegressor"

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        var features = model.n_features_in_.or_else(0)
        if model.n_features_in_ and features == 0:
            raise Error("ModelSchemaError: invalid multioutput feature count")
        _validate_layout(features, model.feature_names_in_, len(model.estimators_))

        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        writer.string(String(Self.dtype))
        writer.string(String(Self.label))
        writer.boolean(Bool(model.n_jobs))
        if model.n_jobs:
            writer.integer(model.n_jobs.value())
        writer.integer(features)
        writer.boolean(Bool(model.feature_names_in_))
        if model.feature_names_in_:
            for name in model.feature_names_in_.value():
                writer.string(name)
        writer.uint(UInt64(len(model.estimators_)))
        var configured = Self.Component.encode(rebind[Self.Component.Model](model.estimator))
        _write_component(writer, archive, 0, configured^)
        for i in range(len(model.estimators_)):
            ref component = model.estimators_[i]
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted multioutput component")
            _write_component(writer, archive, i + 1, Self.Component.encode(rebind[Self.Component.Model](component)))
        archive.manifest = writer^.finish()
        archive.validate()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.validate()
        archive.expect(Self._type_id, 1)
        var reader = BinaryReader(Span(archive.manifest))
        if reader.string() != String(Self.dtype) or reader.string() != String(Self.label):
            raise Error("ModelSchemaError: multioutput dtype mismatch")
        var jobs = Optional[Int]()
        if reader.boolean():
            jobs = reader.integer()
        var features = reader.integer()
        var names = Optional[List[String]]()
        if reader.boolean():
            if features <= 0 or features > reader.remaining() // 8:
                raise Error("ModelSchemaError: invalid multioutput feature names count")
            var columns = List[String](capacity=features)
            for _ in range(features):
                columns.append(reader.string(reader.remaining()))
            names = columns^
        # Every component header uses at least four eight-byte fields.
        var outputs = reader.count(reader.remaining() // 32)
        _validate_layout(features, names, outputs)
        var array_index = 0
        var estimator = Self.Component.decode(_read_component(reader, archive, 0, array_index))
        var model = Self.Model(rebind_var[Self.E](estimator^), n_jobs=jobs)
        for i in range(outputs):
            var state = _read_component(reader, archive, i + 1, array_index)
            var component = rebind_var[Self.E](Self.Component.decode(state))
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted multioutput component")
            model.estimators_.append(component^)
        reader.finish()
        if array_index != len(archive.payloads):
            raise Error("ModelSchemaError: unexpected multioutput arrays")
        if features > 0:
            model.n_features_in_ = features
        model.feature_names_in_ = names^
        return model^
