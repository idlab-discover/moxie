# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in schemas for dense multioutput models."""

import numojo as nm
from numojo import NDArray, Shape
from std.math import floor, isfinite

from .base import Predictor, SupervisedEstimator
from .multioutput import MultiOutputClassifier, MultiOutputRegressor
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


@fieldwise_init
struct _Layout(Movable):
    var jobs: Optional[Int]
    var features: Int
    var names: Optional[List[String]]
    var outputs: Int


def _write_layout[dtype: DType, label: DType](
    mut writer: BinaryWriter, jobs: Optional[Int], feature_count: Optional[Int],
    names: Optional[List[String]], outputs: Int,
) raises:
    var features = feature_count.or_else(0)
    if feature_count and features == 0:
        raise Error("ModelSchemaError: invalid multioutput feature count")
    _validate_layout(features, names, outputs)
    writer.string(String(dtype))
    writer.string(String(label))
    writer.boolean(Bool(jobs))
    if jobs:
        writer.integer(jobs.value())
    writer.integer(features)
    writer.boolean(Bool(names))
    if names:
        for name in names.value():
            writer.string(name)
    writer.uint(UInt64(outputs))


def _read_layout[dtype: DType, label: DType](
    mut reader: BinaryReader[_],
) raises -> _Layout:
    if reader.string() != String(dtype) or reader.string() != String(label):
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
    return _Layout(jobs, features, names^, outputs)


def _finish_components(
    mut reader: BinaryReader[_], archive: ModelArchive, array_index: Int,
) raises:
    reader.finish()
    if array_index != len(archive.payloads):
        raise Error("ModelSchemaError: unexpected multioutput arrays")


def _validate_classes[label: DType](classes: NDArray[label]) raises:
    if classes.ndim != 1 or classes.shape[0] == 0:
        raise Error("ModelSchemaError: classes must be a nonempty vector")
    for i in range(classes.shape[0]):
        var value = classes.item(i)
        comptime if label.is_floating_point():
            var widened = Float64(value)
            if not isfinite(widened) or widened != floor(widened):
                raise Error("ModelSchemaError: classes must be finite and discrete")
        if i > 0 and not classes.item(i - 1) < value:
            raise Error("ModelSchemaError: classes must be sorted and unique")


def _write_classes[label: DType](
    mut writer: BinaryWriter, classes: NDArray[label],
) raises:
    _validate_classes(classes)
    writer.uint(UInt64(classes.shape[0]))
    for i in range(classes.shape[0]):
        var value = classes.item(i)
        comptime if label.is_floating_point():
            writer.scalar[DType.float64](Float64(value))
        elif label == DType.uint64:
            writer.uint(UInt64(value))
        else:
            writer.integer(Int(value))


def _read_classes[label: DType](
    mut reader: BinaryReader[_],
) raises -> NDArray[label]:
    var count = reader.count(reader.remaining() // 8)
    var classes = nm.zeros[label](Shape(count))
    for i in range(count):
        comptime if label.is_floating_point():
            var stored = reader.scalar[DType.float64]()
            var value = Scalar[label](stored)
            if Float64(value) != stored:
                raise Error("ModelSchemaError: class is not representable in label dtype")
            classes.unsafe_set(i, value)
        elif label == DType.uint64:
            classes.unsafe_set(i, Scalar[label](reader.uint()))
        else:
            var stored = reader.integer()
            var value = Scalar[label](stored)
            if Int(value) != stored:
                raise Error("ModelSchemaError: class is not representable in label dtype")
            classes.unsafe_set(i, value)
    _validate_classes(classes)
    return classes^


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
        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        _write_layout[Self.dtype, Self.label](
            writer, model.n_jobs, model.n_features_in_, model.feature_names_in_,
            len(model.estimators_),
        )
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
        var layout = _read_layout[Self.dtype, Self.label](reader)
        var array_index = 0
        var estimator = Self.Component.decode(_read_component(reader, archive, 0, array_index))
        var model = Self.Model(rebind_var[Self.E](estimator^), n_jobs=layout.jobs)
        for i in range(layout.outputs):
            var state = _read_component(reader, archive, i + 1, array_index)
            var component = rebind_var[Self.E](Self.Component.decode(state))
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted multioutput component")
            model.estimators_.append(component^)
        _finish_components(reader, archive, array_index)
        if layout.features > 0:
            model.n_features_in_ = layout.features
        if layout.names:
            model.feature_names_in_ = layout.names.take()
        return model^


struct MultiOutputClassifierSchema[
    E: SupervisedEstimator & Predictor & Deinitable,
    Component: ModelSchema,
    dtype: DType = DType.float64,
    label: DType = DType.int64,
](ModelSchema) where Component.Model == E:
    """Persist a dense classifier and the fitted components and classes in output order."""

    comptime Model = MultiOutputClassifier[Self.E, Self.dtype, Self.label]
    comptime _type_id = "moxie.multioutput.MultiOutputClassifier"

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        var outputs = len(model.estimators_)
        if len(model.classes_) != outputs:
            raise Error("ModelSchemaError: expected one class vector per output")
        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        _write_layout[Self.dtype, Self.label](
            writer, model.n_jobs, model.n_features_in_, model.feature_names_in_, outputs,
        )
        _write_component(
            writer, archive, 0, Self.Component.encode(rebind[Self.Component.Model](model.estimator)),
        )
        for i in range(outputs):
            ref component = model.estimators_[i]
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted multioutput component")
            _write_classes(writer, model.classes_[i])
            _write_component(
                writer, archive, i + 1, Self.Component.encode(rebind[Self.Component.Model](component)),
            )
        archive.manifest = writer^.finish()
        archive.validate()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.validate()
        archive.expect(Self._type_id, 1)
        var reader = BinaryReader(Span(archive.manifest))
        var layout = _read_layout[Self.dtype, Self.label](reader)
        var array_index = 0
        var estimator = Self.Component.decode(_read_component(reader, archive, 0, array_index))
        var model = Self.Model(rebind_var[Self.E](estimator^), n_jobs=layout.jobs)
        for i in range(layout.outputs):
            var classes = _read_classes[Self.label](reader)
            var state = _read_component(reader, archive, i + 1, array_index)
            var component = rebind_var[Self.E](Self.Component.decode(state))
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted multioutput component")
            model.classes_.append(classes^)
            model.estimators_.append(component^)
        _finish_components(reader, archive, array_index)
        if layout.features > 0:
            model.n_features_in_ = layout.features
        if layout.names:
            model.feature_names_in_ = layout.names.take()
        return model^
