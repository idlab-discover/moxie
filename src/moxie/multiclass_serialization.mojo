# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in native model schemas for dense multiclass estimators."""

from numojo import NDArray, Item, Shape, zeros
from ._multiclass_labels import MulticlassLabels, NumericLabels, StringLabels
from .base import ClassifierClasses, DecisionFunction, Predictor, SupervisedEstimator
from .multiclass import BinaryComponent, OutputCodeClassifier
from .serialization import BinaryReader, BinaryWriter, ModelArchive, ModelSchema


def _write_optional_int(mut writer: BinaryWriter, value: Optional[Int]):
    writer.boolean(Bool(value))
    if value:
        writer.integer(value.or_else(0))


def _read_optional_int(mut reader: BinaryReader[_]) raises -> Optional[Int]:
    if reader.boolean():
        return reader.integer()
    return None


def _write_child(
    mut writer: BinaryWriter, mut archive: ModelArchive, prefix: String,
    child: ModelArchive,
) raises:
    child.validate()
    writer.string(child.type_id)
    writer.integer(child.schema_version)
    writer.bytes(Span(child.manifest))
    writer.uint(UInt64(len(child.payloads)))
    for payload in child.payloads:
        var array = payload.copy()
        array.name = prefix + array.name
        archive.payloads.append(array^)


def _read_child(
    mut reader: BinaryReader[_], archive: ModelArchive, prefix: String,
    mut array_index: Int,
) raises -> ModelArchive:
    var child = ModelArchive(reader.string(4096), reader.integer())
    child.manifest.extend(reader.bytes(reader.remaining()))
    var count = reader.count(len(archive.payloads) - array_index)
    for _ in range(count):
        var array = archive.payloads[array_index].copy()
        if not array.name.startswith(prefix):
            raise Error("ModelSchemaError: unexpected multiclass component array")
        var local_name = String(array.name.removeprefix(prefix))
        array.name = local_name^
        child.payloads.append(array^)
        array_index += 1
    child.validate()
    return child^


def _check_names(names: List[String], features: Int) raises:
    if len(names) != features:
        raise Error("ModelSchemaError: OutputCode feature names must match feature count")
    var seen = Dict[String, Bool]()
    for name in names:
        if name in seen:
            raise Error("ModelSchemaError: duplicate OutputCode feature name")
        seen[name] = True


struct OutputCodeClassifierSchema[
    E: SupervisedEstimator & Predictor & Copyable & Deinitable,
    Component: ModelSchema,
    dtype: DType = DType.float64,
    label: DType = DType.int64,
    kind: MulticlassLabels = NumericLabels[label],
](ModelSchema) where Component.Model == E:
    """Persist a configured template and the learned codebook and components."""

    comptime Model = OutputCodeClassifier[Self.E, Self.dtype, Self.label, Self.kind]
    comptime _type_id = "moxie.multiclass.OutputCodeClassifier"
    comptime _negative = -1 if conforms_to(Self.E, DecisionFunction) else 0

    @staticmethod
    def _domain_tag() -> String:
        comptime if Self.kind == StringLabels:
            return "string"
        else:
            comptime assert Self.kind == NumericLabels[Self.label], "OutputCode persistence needs a built-in label domain"
            return String(Self.label)

    @staticmethod
    def _write_classes(mut writer: BinaryWriter, classes: Self.kind.Classes) raises:
        writer.uint(UInt64(Self.kind.count(classes)))
        comptime if Self.kind == StringLabels:
            for value in rebind[List[String]](classes):
                writer.string(value)
        else:
            ref values = rebind[NDArray[Self.label]](classes)
            if values.ndim != 1:
                raise Error("ModelSchemaError: OutputCode classes must be a vector")
            for i in range(values.size):
                writer.scalar[Self.label](values.item(i))

    @staticmethod
    def _read_classes(mut reader: BinaryReader[_]) raises -> Self.kind.Classes:
        comptime if Self.kind == StringLabels:
            var count = reader.count(reader.remaining() // 8)
            var classes = List[String](capacity=count)
            for _ in range(count):
                classes.append(reader.string(reader.remaining()))
            return rebind_var[Self.kind.Classes](classes^)
        else:
            comptime size = 4 if Self.label == DType.float32 else 8
            var count = reader.count(reader.remaining() // size)
            var classes = zeros[Self.label](Shape(count))
            for i in range(count):
                classes[Item(i)] = reader.scalar[Self.label]()
            return rebind_var[Self.kind.Classes](classes^)

    @staticmethod
    def _encoding(classes: Self.kind.Classes) raises -> Self.kind.Encoding:
        var encoding = Self.kind.from_classes(classes)
        if Self.kind.count(classes) == 0 or not Self.kind.same(classes, Self.kind.classes(encoding)):
            raise Error("ModelSchemaError: OutputCode classes must be nonempty, sorted and unique")
        return encoding^

    @staticmethod
    def _column_constant(book: NDArray[DType.float64], column: Int) raises -> Optional[Int64]:
        var first = book.item(0, column)
        var constant = True
        for row in range(book.shape[0]):
            var bit = book.item(row, column)
            if bit != Float64(Self._negative) and bit != 1.0:
                raise Error("ModelSchemaError: invalid OutputCode bit")
            if bit != first:
                constant = False
        if constant:
            return Int64(first)
        return None

    @staticmethod
    def _check_component(component: Self.E) raises:
        if not component.__sklearn_is_fitted__():
            raise Error("ModelSchemaError: unfitted OutputCode component")
        comptime if conforms_to(Self.E, ClassifierClasses):
            var classes = rebind_var[NDArray[DType.int64]](component.get_classes())
            if classes.ndim != 1 or classes.size != 2 or classes.item(0) != Int64(Self._negative) or classes.item(1) != 1:
                raise Error("ModelSchemaError: invalid OutputCode component classes")

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        writer.string(String(Self.dtype))
        writer.string(Self._domain_tag())
        writer.scalar[DType.float64](model.code_size)
        _write_optional_int(writer, model.random_state)
        _write_optional_int(writer, model.n_jobs)
        _write_child(writer, archive, "template/", Self.Component.encode(rebind[Self.Component.Model](model.estimator)))
        var fitted = model.__sklearn_is_fitted__()
        writer.boolean(fitted)
        if fitted:
            var features = model.n_features_in_.or_else(0)
            if features <= 0:
                raise Error("ModelSchemaError: invalid OutputCode feature count")
            writer.integer(features)
            writer.boolean(Bool(model.feature_names_in_))
            if model.feature_names_in_:
                ref names = model.feature_names_in_.value()
                _check_names(names, features)
                for name in names:
                    writer.string(name)
            ref classes = model.classes_
            Self._write_classes(writer, classes)
            _ = Self._encoding(classes)
            if not Self.kind.same(classes, Self.kind.classes(model._encoding.value())):
                raise Error("ModelSchemaError: OutputCode classes disagree with label encoding")
            ref book = model.code_book_
            var rows = Self.kind.count(classes)
            var columns = len(model.estimators_)
            if columns == 0 or book.shape.tolist() != [rows, columns]:
                raise Error("ModelSchemaError: invalid OutputCode codebook shape")
            var bits = List[Float64](capacity=book.size)
            for i in range(rows):
                for j in range(columns):
                    bits.append(book.item(i, j))
            archive.add_array[DType.float64]("code_book_", book.shape.tolist(), bits)
            for j in range(columns):
                ref entry = model.estimators_[j]
                var constant = Self._column_constant(book, j)
                writer.boolean(Bool(constant))
                if constant:
                    if not entry.is_constant() or entry.constant() != constant.value() or entry._n_features.or_else(0) != features:
                        raise Error("ModelSchemaError: inconsistent OutputCode constant component")
                else:
                    ref child = entry.estimator()
                    Self._check_component(child)
                    _write_child(writer, archive, String(j) + "/", Self.Component.encode(rebind[Self.Component.Model](child)))
        elif (
            model.n_features_in_ or model.feature_names_in_ or len(model.estimators_) != 0
            or Self.kind.count(model.classes_) != 0 or model.code_book_.shape.tolist() != [0, 0]
        ):
            raise Error("ModelSchemaError: unfitted OutputCode model has learned state")
        archive.manifest = writer^.finish()
        archive.validate()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.expect(Self._type_id, 1)
        archive.validate()
        var reader = BinaryReader(Span(archive.manifest))
        if reader.string() != String(Self.dtype) or reader.string() != Self._domain_tag():
            raise Error("ModelSchemaError: OutputCode dtype or label domain mismatch")
        var code_size = reader.scalar[DType.float64]()
        var seed = _read_optional_int(reader)
        var jobs = _read_optional_int(reader)
        var array_index = 0
        var template = Self.Component.decode(_read_child(reader, archive, "template/", array_index))
        var model = Self.Model(rebind_var[Self.E](template^), code_size=code_size, random_state=seed, n_jobs=jobs)
        if reader.boolean():
            var features = reader.integer()
            if features <= 0:
                raise Error("ModelSchemaError: invalid OutputCode feature count")
            model.n_features_in_ = features
            if reader.boolean():
                if features > reader.remaining() // 8:
                    raise Error("ModelSchemaError: invalid OutputCode feature name count")
                var names = List[String](capacity=features)
                for _ in range(features):
                    names.append(reader.string(reader.remaining()))
                _check_names(names, features)
                model.feature_names_in_ = names^
            var classes = Self._read_classes(reader)
            model._encoding = Self._encoding(classes)
            var rows = Self.kind.count(classes)
            model.classes_ = classes^
            if array_index == len(archive.payloads):
                raise Error("ModelSchemaError: missing OutputCode codebook")
            ref payload = archive.payloads[array_index]
            if payload.name != "code_book_" or len(payload.shape) != 2 or payload.shape[0] != rows:
                raise Error("ModelSchemaError: invalid OutputCode codebook shape")
            var columns = payload.shape[1]
            if columns == 0 or columns > reader.remaining() // 8:
                raise Error("ModelSchemaError: invalid OutputCode codebook width")
            var bits = payload.values[DType.float64]()
            var book = zeros[DType.float64](Shape(rows, columns))
            for i in range(rows):
                for j in range(columns):
                    book[Item(i, j)] = bits[i * columns + j]
            array_index += 1
            for j in range(columns):
                var constant = Self._column_constant(book, j)
                if reader.boolean() != Bool(constant):
                    raise Error("ModelSchemaError: inconsistent OutputCode component kind")
                if constant:
                    model.estimators_.append(BinaryComponent[Self.E](constant=constant.value(), n_features=features))
                else:
                    var state = _read_child(reader, archive, String(j) + "/", array_index)
                    var child = rebind_var[Self.E](Self.Component.decode(state))
                    Self._check_component(child)
                    model.estimators_.append(BinaryComponent[Self.E](child^))
            model.code_book_ = book^
        reader.finish()
        if array_index != len(archive.payloads):
            raise Error("ModelSchemaError: unexpected OutputCode arrays")
        return model^
