# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in schemas for dense multioutput models."""

import numojo as nm
from numojo import NDArray, Shape
from std.builtin.sort import sort
from std.math import floor, isfinite

from .base import ClassifierClasses, Predictor, SupervisedEstimator
from moxie.multioutput._utils import ChainOrder
from .model_selection import IndexSplit, KFold, StratifiedKFold
from .model_selection._indices import IndexArray
from moxie.multioutput._multioutput import (
    ChainCV, ChainFolds, ChainMethod, ChainSplitter, ClassifierChain, MultiOutputClassifier,
    MultiOutputRegressor, RegressorChain, _supports_chain_method,
)
from .serialization import BinaryReader, BinaryWriter, ModelArchive, ModelSchema


def _write_child(
    mut writer: BinaryWriter, mut archive: ModelArchive, prefix: String,
    var component: ModelArchive,
) raises:
    component.validate()
    writer.string(component.type_id)
    writer.integer(component.schema_version)
    writer.bytes(Span(component.manifest))
    writer.uint(UInt64(len(component.payloads)))
    for payload in component.payloads:
        var array = payload.copy()
        array.name = prefix + array.name
        archive.payloads.append(array^)


def _read_child(
    mut reader: BinaryReader[_], archive: ModelArchive, prefix: String,
    mut array_index: Int,
) raises -> ModelArchive:
    var component = ModelArchive(reader.string(4096), reader.integer())
    component.manifest.extend(reader.bytes(reader.remaining()))
    var count = reader.count(len(archive.payloads) - array_index)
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


def _write_component(
    mut writer: BinaryWriter, mut archive: ModelArchive, index: Int,
    var component: ModelArchive,
) raises:
    _write_child(writer, archive, String(index) + "/", component^)


def _read_component(
    mut reader: BinaryReader[_], archive: ModelArchive, index: Int,
    mut array_index: Int,
) raises -> ModelArchive:
    return _read_child(reader, archive, String(index) + "/", array_index)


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


def _write_layout[dtype: DType, label: DType, string_labels: Bool = False](
    mut writer: BinaryWriter, jobs: Optional[Int], feature_count: Optional[Int],
    names: Optional[List[String]], outputs: Int,
) raises:
    var features = feature_count.or_else(0)
    if feature_count and features == 0:
        raise Error("ModelSchemaError: invalid multioutput feature count")
    _validate_layout(features, names, outputs)
    writer.string(String(dtype))
    # A distinct label tag lets readers reject the wrong mode before reading state.
    writer.string("string" if string_labels else String(label))
    writer.boolean(Bool(jobs))
    if jobs:
        writer.integer(jobs.value())
    writer.integer(features)
    writer.boolean(Bool(names))
    if names:
        for name in names.value():
            writer.string(name)
    writer.uint(UInt64(outputs))


def _read_layout[dtype: DType, label: DType, string_labels: Bool = False](
    mut reader: BinaryReader[_],
) raises -> _Layout:
    var label_kind = "string" if string_labels else String(label)
    if reader.string() != String(dtype) or reader.string() != label_kind:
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


def _validate_classes[label: DType, *, sorted_required: Bool = True](classes: NDArray[label]) raises:
    if classes.ndim != 1 or classes.shape[0] == 0:
        raise Error("ModelSchemaError: classes must be a nonempty vector")
    for i in range(classes.shape[0]):
        var value = classes.item(i)
        comptime if label.is_floating_point():
            var widened = Float64(value)
            if not isfinite(widened) or widened != floor(widened):
                raise Error("ModelSchemaError: classes must be finite and discrete")
        comptime if sorted_required:
            if i > 0 and not classes.item(i - 1) < value:
                raise Error("ModelSchemaError: classes must be sorted and unique")


def _write_classes[label: DType, *, sorted_required: Bool = True](
    mut writer: BinaryWriter, classes: NDArray[label],
) raises:
    _validate_classes[sorted_required=sorted_required](classes)
    writer.uint(UInt64(classes.shape[0]))
    for i in range(classes.shape[0]):
        var value = classes.item(i)
        comptime if label.is_floating_point():
            writer.scalar[DType.float64](Float64(value))
        elif label == DType.uint64:
            writer.uint(UInt64(value))
        else:
            writer.integer(Int(value))


def _read_classes[label: DType, *, sorted_required: Bool = True](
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
    _validate_classes[sorted_required=sorted_required](classes)
    return classes^


def _validate_classes[sorted_required: Bool = True](classes: List[String]) raises:
    if not classes:
        raise Error("ModelSchemaError: classes must be a nonempty vector")
    comptime if sorted_required:
        for i in range(1, len(classes)):
            if not classes[i - 1] < classes[i]:
                raise Error("ModelSchemaError: classes must be sorted and unique")


def _write_classes[sorted_required: Bool = True](mut writer: BinaryWriter, classes: List[String]) raises:
    _validate_classes[sorted_required=sorted_required](classes)
    writer.uint(UInt64(len(classes)))
    for value in classes:
        writer.string(value)


def _read_string_classes[sorted_required: Bool = True](mut reader: BinaryReader[_]) raises -> List[String]:
    var count = reader.count(reader.remaining() // 8)
    var classes = List[String](capacity=count)
    for _ in range(count):
        classes.append(reader.string(reader.remaining()))
    _validate_classes[sorted_required=sorted_required](classes)
    return classes^


def _write_optional_int(mut writer: BinaryWriter, value: Optional[Int]):
    writer.boolean(Bool(value))
    if value:
        writer.integer(value.value())


def _read_optional_int(mut reader: BinaryReader[_]) raises -> Optional[Int]:
    if reader.boolean():
        return reader.integer()
    return None


def _read_order(mut reader: BinaryReader[_]) raises -> List[Int]:
    var count = reader.count(reader.remaining() // 8)
    var order = List[Int](capacity=count)
    for _ in range(count):
        order.append(reader.integer())
    return order^


def _write_order(mut writer: BinaryWriter, order: List[Int]):
    writer.uint(UInt64(len(order)))
    for column in order:
        writer.integer(column)


def _write_indices(mut writer: BinaryWriter, indices: IndexArray) raises:
    if indices.ndim != 1:
        raise Error("ModelSchemaError: chain split indices must be vectors")
    writer.uint(UInt64(indices.size))
    for i in range(indices.size):
        var index = indices.item(i)
        if index < 0:
            raise Error("ModelSchemaError: chain split index is negative")
        writer.integer(Int(index))


def _read_indices(mut reader: BinaryReader[_]) raises -> IndexArray:
    var count = reader.count(reader.remaining() // 8)
    var indices = nm.zeros[DType.int64](Shape(count))
    for i in range(count):
        var index = reader.integer()
        if index < 0:
            raise Error("ModelSchemaError: chain split index is negative")
        indices.unsafe_set(i, Int64(index))
    return indices^


def _write_splitter(
    mut writer: BinaryWriter, n_splits: Int, shuffle: Bool, seed: Optional[Int],
) raises:
    # Validate mutable splitter fields using the same constructor as native CV.
    _ = KFold(n_splits, shuffle=shuffle, random_state=seed)
    writer.integer(n_splits)
    writer.boolean(shuffle)
    _write_optional_int(writer, seed)


def _write_cv(mut writer: BinaryWriter, cv: ChainCV) raises:
    if cv.isa[Int]():
        _ = KFold(cv[Int])
        writer.uint(1)
        writer.integer(cv[Int])
    elif cv.isa[KFold]():
        writer.uint(2)
        ref splitter = cv[KFold]
        _write_splitter(writer, splitter.n_splits, splitter.shuffle, splitter.random_state)
    elif cv.isa[StratifiedKFold]():
        writer.uint(3)
        ref splitter = cv[StratifiedKFold]
        _write_splitter(writer, splitter.n_splits, splitter.shuffle, splitter.random_state)
    elif cv.isa[ChainFolds]():
        writer.uint(4)
        ref splits = cv[ChainFolds]._splits
        writer.uint(UInt64(len(splits)))
        for i in range(len(splits)):
            _write_indices(writer, splits[i].train)
            _write_indices(writer, splits[i].test)
    else:
        writer.uint(0)


def _read_cv(mut reader: BinaryReader[_]) raises -> ChainCV:
    var kind = reader.uint()
    if kind == 0:
        return ChainCV(None)
    if kind == 1:
        var folds = reader.integer()
        _ = KFold(folds)
        return ChainCV(folds)
    if kind == 2 or kind == 3:
        var folds = reader.integer()
        var shuffle = reader.boolean()
        var seed = _read_optional_int(reader)
        if kind == 2:
            return ChainCV(KFold(folds, shuffle=shuffle, random_state=seed))
        return ChainCV(StratifiedKFold(folds, shuffle=shuffle, random_state=seed))
    if kind == 4:
        var count = reader.count(reader.remaining() // 16)
        var splits = List[IndexSplit](capacity=count)
        for _ in range(count):
            var train = _read_indices(reader)
            var test = _read_indices(reader)
            splits.append(IndexSplit(train^, test^))
        return ChainCV(ChainFolds(splits))
    raise Error("ModelSchemaError: unknown chain CV kind")


struct _BuiltInChainCVSchema(ModelSchema):
    comptime Model = ChainCV
    comptime _type_id = "moxie.multioutput.ChainCV"

    @staticmethod
    def encode(model: ChainCV) raises -> ModelArchive:
        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        _write_cv(writer, model)
        archive.manifest = writer^.finish()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> ChainCV:
        archive.validate()
        archive.expect(Self._type_id, 1)
        var reader = BinaryReader(Span(archive.manifest))
        var cv = _read_cv(reader)
        _finish_components(reader, archive, 0)
        return cv^


def _write_chain_cv[Schema: ModelSchema](
    mut writer: BinaryWriter, mut archive: ModelArchive, cv: Schema.Model,
) raises:
    # Keep the existing inline CV representation for built-in files.
    comptime if Schema == _BuiltInChainCVSchema:
        _write_cv(writer, rebind[ChainCV](cv))
    else:
        writer.uint(5)
        _write_child(writer, archive, "cv/", Schema.encode(cv))


def _read_chain_cv[Schema: ModelSchema](
    mut reader: BinaryReader[_], archive: ModelArchive, mut array_index: Int,
) raises -> Schema.Model:
    comptime if Schema == _BuiltInChainCVSchema:
        return rebind_var[Schema.Model](_read_cv(reader))
    else:
        if reader.uint() != 5:
            raise Error("ModelSchemaError: expected custom chain splitter")
        return Schema.decode(_read_child(reader, archive, "cv/", array_index))


def _validate_learned_order(order: List[Int], outputs: Int) raises:
    if outputs > 0:
        _ = ChainOrder(order, outputs)
    elif len(order) != 0:
        raise Error("ModelSchemaError: unfitted chain has a learned order")


def _write_chain_method(mut writer: BinaryWriter, method: ChainMethod):
    var is_list = method.isa[List[String]]()
    writer.boolean(is_list)
    if is_list:
        ref methods = method[List[String]]
        writer.uint(UInt64(len(methods)))
        for name in methods:
            writer.string(name)
    else:
        writer.string(method[String])


def _read_chain_method(mut reader: BinaryReader[_]) raises -> ChainMethod:
    if not reader.boolean():
        return ChainMethod(reader.string(reader.remaining()))
    var count = reader.count(reader.remaining() // 8)
    var methods = List[String](capacity=count)
    for _ in range(count):
        methods.append(reader.string(reader.remaining()))
    return ChainMethod(methods^)


def _validate_learned_method[E: Predictor](method: String, outputs: Int) raises:
    if not _supports_chain_method[E](method) or (outputs == 0 and method != "predict"):
        raise Error("ModelSchemaError: invalid learned classifier chain method")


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
    string_labels: Bool = False,
](ModelSchema) where Component.Model == E:
    """Persist a dense classifier and the fitted components and classes in output order."""

    comptime Model = MultiOutputClassifier[
        Self.E, Self.dtype, Self.label, string_labels=Self.string_labels,
    ]
    comptime _type_id = "moxie.multioutput.MultiOutputClassifier"

    comptime _SortedClasses = not conforms_to(Self.E, ClassifierClasses)

    @staticmethod
    def _check_class_order(component: Self.E, classes: Self.Model.ClassVector) raises:
        comptime if conforms_to(Self.E, ClassifierClasses):
            var fitted = Self.Model._fitted_classes(component)
            var matches: Bool
            comptime if Self.string_labels:
                matches = rebind[List[String]](classes) == rebind[List[String]](fitted)
            else:
                matches = rebind[NDArray[Self.label]](classes).tolist() == (
                    rebind[NDArray[Self.label]](fitted).tolist()
                )
            if not matches:
                raise Error("ModelSchemaError: classes must match the component's fitted class order")

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        var outputs = len(model.estimators_)
        if len(model.classes_) != outputs:
            raise Error("ModelSchemaError: expected one class vector per output")
        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        _write_layout[Self.dtype, Self.label, Self.string_labels](
            writer, model.n_jobs, model.n_features_in_, model.feature_names_in_, outputs,
        )
        _write_component(
            writer, archive, 0, Self.Component.encode(rebind[Self.Component.Model](model.estimator)),
        )
        for i in range(outputs):
            ref component = model.estimators_[i]
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted multioutput component")
            comptime if Self.string_labels:
                _write_classes[sorted_required=Self._SortedClasses](writer, rebind[List[String]](model.classes_[i]))
            else:
                _write_classes[sorted_required=Self._SortedClasses](writer, rebind[NDArray[Self.label]](model.classes_[i]))
            Self._check_class_order(component, model.classes_[i])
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
        var layout = _read_layout[Self.dtype, Self.label, Self.string_labels](reader)
        var array_index = 0
        var estimator = Self.Component.decode(_read_component(reader, archive, 0, array_index))
        var model = Self.Model(rebind_var[Self.E](estimator^), n_jobs=layout.jobs)
        for i in range(layout.outputs):
            var classes: Self.Model.ClassVector
            comptime if Self.string_labels:
                classes = rebind_var[Self.Model.ClassVector](_read_string_classes[Self._SortedClasses](reader))
            else:
                classes = rebind_var[Self.Model.ClassVector](_read_classes[Self.label, sorted_required=Self._SortedClasses](reader))
            var state = _read_component(reader, archive, i + 1, array_index)
            var component = rebind_var[Self.E](Self.Component.decode(state))
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted multioutput component")
            Self._check_class_order(component, classes)
            model.classes_.append(classes^)
            model.estimators_.append(component^)
        _finish_components(reader, archive, array_index)
        if layout.features > 0:
            model.n_features_in_ = layout.features
        if layout.names:
            model.feature_names_in_ = layout.names.take()
        return model^


struct RegressorChainSchema[
    E: SupervisedEstimator & Predictor & Deinitable,
    Component: ModelSchema,
    dtype: DType = DType.float64,
    label: DType = dtype,
    feature_dtype: DType = dtype,
    Splitter: Copyable & Deinitable = ChainCV,
    cv_schema: ModelSchema = _BuiltInChainCVSchema,
](ModelSchema) where Component.Model == E and cv_schema.Model == Splitter and (
    Splitter == ChainCV or conforms_to(Splitter, ChainSplitter)
):
    """Persist a regressor chain with CV configuration and links in learned order."""

    comptime Model = RegressorChain[Self.E, Self.dtype, Self.label, Self.Splitter, Self.feature_dtype]
    comptime _type_id = "moxie.multioutput.RegressorChain"

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        var outputs = len(model.estimators_)
        _validate_learned_order(model.order_, outputs)
        if model.chain_method_ != "predict" or len(model.classes_) != 0:
            raise Error("ModelSchemaError: invalid learned regressor chain state")

        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        _write_layout[Self.dtype, Self.label](
            writer, model.n_jobs, model.n_features_in_, model.feature_names_in_, outputs,
        )
        writer.string(String(Self.feature_dtype))
        writer.boolean(Bool(model.order))
        if model.order:
            _write_order(writer, model.order.value())
        _write_optional_int(writer, model.random_state)
        writer.boolean(model.random_order)
        writer.boolean(model.verbose)
        writer.string(model.chain_method)
        _write_chain_cv[Self.cv_schema](writer, archive, rebind[Self.cv_schema.Model](model.cv))
        _write_order(writer, model.order_)
        _write_component(
            writer, archive, 0, Self.Component.encode(rebind[Self.Component.Model](model.estimator)),
        )
        for i in range(outputs):
            ref component = model.estimators_[i]
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted regressor chain link")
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
        if reader.string() != String(Self.feature_dtype):
            raise Error("ModelSchemaError: regressor chain augmentation dtype mismatch")
        var order = Optional[List[Int]]()
        if reader.boolean():
            order = _read_order(reader)
        var seed = _read_optional_int(reader)
        var random_order = reader.boolean()
        var verbose = reader.boolean()
        var method = reader.string(reader.remaining())
        var array_index = 0
        var cv = rebind_var[Self.Splitter](_read_chain_cv[Self.cv_schema](reader, archive, array_index))
        var learned_order = _read_order(reader)
        _validate_learned_order(learned_order, layout.outputs)
        if layout.outputs >= reader.remaining() // 32:
            raise Error("ModelSchemaError: missing regressor chain component headers")

        var estimator = Self.Component.decode(_read_component(reader, archive, 0, array_index))
        var model = Self.Model(
            rebind_var[Self.E](estimator^), cv, order, seed, random_order, verbose, method,
        )
        model.n_jobs = layout.jobs
        for i in range(layout.outputs):
            var state = _read_component(reader, archive, i + 1, array_index)
            var component = rebind_var[Self.E](Self.Component.decode(state))
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted regressor chain link")
            model.estimators_.append(component^)
        _finish_components(reader, archive, array_index)
        model.order_ = learned_order^
        if layout.features > 0:
            model.n_features_in_ = layout.features
        if layout.names:
            model.feature_names_in_ = layout.names.take()
        return model^


struct ClassifierChainSchema[
    E: SupervisedEstimator & Predictor & Deinitable,
    Component: ModelSchema,
    dtype: DType = DType.float64,
    label: DType = DType.int64,
    feature_dtype: DType = dtype,
    Splitter: Copyable & Deinitable = ChainCV,
    cv_schema: ModelSchema = _BuiltInChainCVSchema,
    string_labels: Bool = False,
](ModelSchema) where Component.Model == E and cv_schema.Model == Splitter and (
    Splitter == ChainCV or conforms_to(Splitter, ChainSplitter)
):
    """Persist a classifier chain with CV configuration and classes in learned link order."""

    comptime Model = ClassifierChain[
        Self.E, Self.dtype, Self.label, Self.Splitter, Self.feature_dtype,
        string_labels=Self.string_labels,
    ]
    comptime _type_id = "moxie.multioutput.ClassifierChain"

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        var outputs = len(model.estimators_)
        _validate_learned_order(model.order_, outputs)
        _validate_learned_method[Self.E](model.chain_method_, outputs)
        if len(model.classes_) != outputs:
            raise Error("ModelSchemaError: expected one class vector per classifier chain link")

        var archive = ModelArchive(Self._type_id, 1)
        var writer = BinaryWriter()
        _write_layout[Self.dtype, Self.label, Self.string_labels](
            writer, model.n_jobs, model.n_features_in_, model.feature_names_in_, outputs,
        )
        writer.string(String(Self.feature_dtype))
        writer.boolean(Bool(model.order))
        if model.order:
            _write_order(writer, model.order.value())
        _write_optional_int(writer, model.random_state)
        writer.boolean(model.random_order)
        writer.boolean(model.verbose)
        _write_chain_method(writer, model.chain_method)
        _write_chain_cv[Self.cv_schema](writer, archive, rebind[Self.cv_schema.Model](model.cv))
        _write_order(writer, model.order_)
        writer.string(model.chain_method_)
        _write_component(
            writer, archive, 0, Self.Component.encode(rebind[Self.Component.Model](model.estimator)),
        )
        for i in range(outputs):
            ref component = model.estimators_[i]
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted classifier chain link")
            # The version 1 archive stores the sorted domain. Fitted order
            # is recovered from the component, including in older archives.
            comptime if Self.string_labels:
                var domain = rebind[List[String]](model.classes_[i]).copy()
                comptime if conforms_to(Self.E, ClassifierClasses):
                    sort(Span(domain))
                    var ordered = Self.Model._ordered_classes(
                        component, rebind_var[Self.Model.ClassVector](domain.copy()),
                    )
                    if rebind[List[String]](ordered) != rebind[List[String]](model.classes_[i]):
                        raise Error("ModelSchemaError: classes must match the component's fitted class order")
                _write_classes(writer, domain)
            else:
                ref classes = rebind[NDArray[Self.label]](model.classes_[i])
                comptime if conforms_to(Self.E, ClassifierClasses):
                    var values = classes.tolist()
                    sort(Span(values))
                    var domain = nm.array[Self.label](values, [len(values)])
                    var ordered = Self.Model._ordered_classes(
                        component, rebind_var[Self.Model.ClassVector](domain.view()),
                    )
                    if classes.ndim != 1 or rebind[NDArray[Self.label]](ordered).tolist() != classes.tolist():
                        raise Error("ModelSchemaError: classes must match the component's fitted class order")
                    _write_classes(writer, domain)
                else:
                    _write_classes(writer, classes)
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
        var layout = _read_layout[Self.dtype, Self.label, Self.string_labels](reader)
        if reader.string() != String(Self.feature_dtype):
            raise Error("ModelSchemaError: classifier chain augmentation dtype mismatch")
        var order = Optional[List[Int]]()
        if reader.boolean():
            order = _read_order(reader)
        var seed = _read_optional_int(reader)
        var random_order = reader.boolean()
        var verbose = reader.boolean()
        var method = _read_chain_method(reader)
        var array_index = 0
        var cv = rebind_var[Self.Splitter](_read_chain_cv[Self.cv_schema](reader, archive, array_index))
        var learned_order = _read_order(reader)
        _validate_learned_order(learned_order, layout.outputs)
        var learned_method = reader.string(reader.remaining())
        _validate_learned_method[Self.E](learned_method, layout.outputs)
        # The configured component needs four words, and each link adds at
        # least a class count and one label before its component header.
        if reader.remaining() < 32 or layout.outputs > (reader.remaining() - 32) // 48:
            raise Error("ModelSchemaError: missing classifier chain component headers")

        var estimator = Self.Component.decode(_read_component(reader, archive, 0, array_index))
        var model = Self.Model(
            rebind_var[Self.E](estimator^), cv, order, seed, random_order, verbose, method^,
        )
        model.n_jobs = layout.jobs
        for i in range(layout.outputs):
            var classes: Self.Model.ClassVector
            comptime if Self.string_labels:
                classes = rebind_var[Self.Model.ClassVector](_read_string_classes(reader))
            else:
                classes = rebind_var[Self.Model.ClassVector](_read_classes[Self.label](reader))
            var state = _read_component(reader, archive, i + 1, array_index)
            var component = rebind_var[Self.E](Self.Component.decode(state))
            if not component.__sklearn_is_fitted__():
                raise Error("ModelSchemaError: unfitted classifier chain link")
            model.classes_.append(Self.Model._ordered_classes(component, classes^))
            model.estimators_.append(component^)
        _finish_components(reader, archive, array_index)
        model.order_ = learned_order^
        model.chain_method_ = learned_method^
        if layout.features > 0:
            model.n_features_in_ = layout.features
        if layout.names:
            model.feature_names_in_ = layout.names.take()
        return model^
