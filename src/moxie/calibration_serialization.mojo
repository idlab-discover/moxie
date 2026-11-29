# SPDX-License-Identifier: BSD-3-Clause
"""Experimental native persistence for calibration with built-in dense classifier adapters."""

from numojo import Item, NDArray, Shape
from std.math import isfinite
from std.memory import ArcPointer
from std.utils import Variant
from ._calibration_adapter import adapt_classifier
from ._calibration_algorithms import Array, _IsotonicCalibration, _SigmoidCalibration
from ._calibration_cv import (
    CalibratedClassifierCV,
    CalibratedNumericClassifierCV,
    CalibratedStringClassifierCV,
    _CalibratedClassifier,
)
from ._calibration_estimator import (
    CalibrationEstimator,
    ClassifierCalibrationAdapter,
    _check_svc_response,
    validate_integral_labels,
)
from ._calibration_splits import CalibrationCV, CalibrationSplit, is_grouped_cv
from ._classifier_targets import NumericListTarget
from ._discriminant_analysis._labels import ClassLabel
from ._labels import StringTarget, encode_column
from ._naive_bayes_dense import ClassDomain
from .base import ClassifierClasses
from .discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from .discriminant_analysis_serialization import (
    LinearDiscriminantAnalysisSchema,
    QuadraticDiscriminantAnalysisSchema,
)
from .frozen import FrozenEstimator
from .isotonic_serialization import IsotonicRegressionSchema
from .metadata_routing import SampleWeightRequest
from .model_selection import GroupKFold, KFold, LeaveOneOut, StratifiedGroupKFold, StratifiedKFold
from .naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    IntListDomain,
    MultinomialNB,
    NumericDomain,
    StringDomain,
)
from .naive_bayes_serialization import (
    BernoulliNBSchema,
    CategoricalNBSchema,
    ComplementNBSchema,
    GaussianNBSchema,
    MultinomialNBSchema,
)
from .serialization import BinaryReader, BinaryWriter, ModelArchive, ModelSchema
from .svm import LinearSVC, NuSVC, SVC
from .svm.kernel_serialization import NuSVCSchema, SVCSchema
from .svm.linear_serialization import LinearSVCSchema


def _write_optional_int(mut writer: BinaryWriter, value: Optional[Int]):
    writer.boolean(Bool(value))
    if value:
        writer.integer(value.or_else(0))


def _read_optional_int(mut reader: BinaryReader[_]) raises -> Optional[Int]:
    if reader.boolean():
        return reader.integer()
    return None


def _write_weight_request(mut writer: BinaryWriter, request: SampleWeightRequest):
    var value = request.value()
    if value.isa[Bool]():
        writer.boolean(False)
        writer.boolean(value[Bool])
    else:
        writer.boolean(True)
        writer.string(value[String])


def _read_weight_request(mut reader: BinaryReader[_]) raises -> SampleWeightRequest:
    var request = SampleWeightRequest()
    if reader.boolean():
        var alias_name = reader.string(reader.remaining())
        try:
            request.set(alias_name)
        except:
            raise Error("ModelSchemaError: invalid calibration sample-weight alias")
        if not request.value().isa[String]():
            raise Error("ModelSchemaError: invalid calibration sample-weight alias")
    else:
        request.set(reader.boolean())
    return request^


def _write_indices(mut writer: BinaryWriter, indices: List[Int]):
    writer.uint(UInt64(len(indices)))
    for index in indices:
        writer.integer(index)


def _read_indices(mut reader: BinaryReader[_]) raises -> List[Int]:
    var count = reader.count(max(0, reader.remaining() - 8) // 8)
    var indices = List[Int](capacity=count)
    for _ in range(count):
        indices.append(reader.integer())
    return indices^


def _write_cv(mut writer: BinaryWriter, cv: CalibrationCV):
    if cv.isa[type_of(None)]():
        writer.uint(0)
    elif cv.isa[Int]():
        writer.uint(1)
        writer.integer(cv[Int])
    elif cv.isa[List[CalibrationSplit]]():
        writer.uint(2)
        ref splits = cv[List[CalibrationSplit]]
        writer.uint(UInt64(len(splits)))
        for split in splits:
            _write_indices(writer, split.train)
            _write_indices(writer, split.test)
    elif cv.isa[KFold]():
        writer.uint(3)
        ref splitter = cv[KFold]
        writer.integer(splitter.n_splits)
        writer.boolean(splitter.shuffle)
        _write_optional_int(writer, splitter.random_state)
    elif cv.isa[StratifiedKFold]():
        writer.uint(4)
        ref splitter = cv[StratifiedKFold]
        writer.integer(splitter.n_splits)
        writer.boolean(splitter.shuffle)
        _write_optional_int(writer, splitter.random_state)
    elif cv.isa[GroupKFold]():
        writer.uint(6)
        ref splitter = cv[GroupKFold]
        writer.integer(splitter.n_splits)
        writer.boolean(splitter.shuffle)
        _write_optional_int(writer, splitter.random_state)
    elif cv.isa[StratifiedGroupKFold]():
        writer.uint(7)
        ref splitter = cv[StratifiedGroupKFold]
        writer.integer(splitter.n_splits)
        writer.boolean(splitter.shuffle)
        _write_optional_int(writer, splitter.random_state)
    else:
        writer.uint(5)


def _read_cv(mut reader: BinaryReader[_], grouped: Bool) raises -> CalibrationCV:
    var kind = reader.count(7 if grouped else 5)
    if grouped and kind < 6:
        raise Error("ModelSchemaError: expected grouped calibration CV")
    if kind == 0:
        return None
    if kind == 1:
        return reader.integer()
    if kind == 2:
        var count = reader.count(max(0, reader.remaining() - 8) // 16)
        var splits = List[CalibrationSplit](capacity=count)
        for _ in range(count):
            splits.append(
                CalibrationSplit(_read_indices(reader), _read_indices(reader))
            )
        return splits^
    if kind == 5:
        return LeaveOneOut()
    var folds = reader.integer()
    var shuffle = reader.boolean()
    var seed = _read_optional_int(reader)
    if kind == 3:
        return KFold(folds, shuffle=shuffle, random_state=seed)
    if kind == 4:
        return StratifiedKFold(folds, shuffle=shuffle, random_state=seed)
    if kind == 6:
        return GroupKFold(folds, shuffle=shuffle, random_state=seed)
    return StratifiedGroupKFold(folds, shuffle=shuffle, random_state=seed)


def _write_child(
    mut writer: BinaryWriter,
    mut archive: ModelArchive,
    prefix: String,
    var child: ModelArchive,
) raises:
    child.validate()
    writer.string(child.type_id)
    writer.integer(child.schema_version)
    writer.bytes(Span(child.manifest))
    writer.uint(UInt64(len(child.payloads)))
    while len(child.payloads) > 0:
        var payload = child.payloads.pop(0)
        payload.name = prefix + payload.name
        archive.payloads.append(payload^)


def _read_child(
    mut reader: BinaryReader[_],
    archive: ModelArchive,
    prefix: String,
    mut array_index: Int,
) raises -> ModelArchive:
    var child = ModelArchive(reader.string(4096), reader.integer())
    child.manifest.extend(reader.bytes(reader.remaining()))
    var count = reader.count(len(archive.payloads) - array_index)
    for _ in range(count):
        var payload = archive.payloads[array_index].copy()
        if not payload.name.startswith(prefix):
            raise Error("ModelSchemaError: unexpected calibration child array")
        var local_name = String(payload.name.removeprefix(prefix))
        payload.name = local_name^
        child.payloads.append(payload^)
        array_index += 1
    return child^


def _write_classes(mut archive: ModelArchive, name: String, classes: Array) raises:
    var values = List[Float64](capacity=classes.size)
    for i in range(classes.size):
        values.append(classes.item(i))
    var shape: List[Int] = [len(values)]
    archive.add_array[DType.float64](name, shape, values)


def _read_classes(
    archive: ModelArchive, name: String, mut array_index: Int
) raises -> Array:
    if array_index == len(archive.payloads):
        raise Error("ModelSchemaError: missing calibration class array")
    ref payload = archive.payloads[array_index]
    if payload.name != name or len(payload.shape) != 1:
        raise Error("ModelSchemaError: invalid calibration class array")
    var values = payload.values[DType.float64]()
    var classes = Array(Shape(len(values)))
    for i in range(len(values)):
        classes[Item(i)] = values[i]
    array_index += 1
    return classes^


def _validate_classes(classes: Array) raises:
    if classes.ndim != 1:
        raise Error("ModelSchemaError: calibration classes must be a vector")
    for i in range(classes.size):
        if not isfinite(classes.item(i)):
            raise Error("ModelSchemaError: calibration classes must be finite")
        if i > 0 and classes.item(i) <= classes.item(i - 1):
            raise Error(
                "ModelSchemaError: calibration classes must be sorted and unique"
            )
    validate_integral_labels(classes)


trait _AdapterCodec:
    comptime Adapter: CalibrationEstimator
    comptime TypeId: StaticString

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive: ...

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter: ...

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int: ...

    @staticmethod
    def validate_fitted(adapter: Self.Adapter) raises:
        pass


struct _LinearSVCCodec[
    Label: Copyable & Comparable & Deinitable, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[LinearSVC[Self.Label]]
    comptime TypeId: StaticString = "moxie.calibration.CalibratedClassifierCV.LinearSVC"

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in LinearSVC adapter"
            )
        return LinearSVCSchema[Self.Label].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = LinearSVCSchema[Self.Label].decode(archive)
        comptime if Self.Label == String:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenLinearSVCCodec[
    Label: Copyable & Comparable & Deinitable, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[FrozenEstimator[LinearSVC[Self.Label]]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenLinearSVC"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in frozen LinearSVC adapter"
            )
        return LinearSVCSchema[Self.Label].encode(adapter.estimator().estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = FrozenEstimator(LinearSVCSchema[Self.Label].decode(archive))
        comptime if Self.Label == String:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier[Self.Label](estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


struct _SVCCodec[
    Label: Copyable & Comparable & Deinitable = Float64, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[SVC[Self.Label]]
    comptime TypeId: StaticString = "moxie.calibration.CalibratedClassifierCV.SVC"

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in SVC adapter"
            )
        return SVCSchema[Self.Label].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = SVCSchema[Self.Label].decode(archive)
        comptime if Self.native_labels:
            return Self.Adapter(estimator^, "SVC", _read_classes=None)
        else:
            comptime assert Self.Label == Float64
            return rebind_var[Self.Adapter](adapt_classifier(rebind_var[SVC[]](estimator^)))

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenSVCCodec[
    Label: Copyable & Comparable & Deinitable = Float64, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[FrozenEstimator[SVC[Self.Label]]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenSVC"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in frozen SVC adapter"
            )
        return SVCSchema[Self.Label].encode(adapter.estimator().estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var frozen = FrozenEstimator(SVCSchema[Self.Label].decode(archive))
        comptime if Self.native_labels:
            return Self.Adapter(frozen^, "FrozenEstimator", _read_classes=None)
        else:
            comptime assert Self.Label == Float64
            return rebind_var[Self.Adapter](
                adapt_classifier(rebind_var[FrozenEstimator[SVC[]]](frozen^))
            )

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


def _check_nb_adapter[D: ClassDomain, E: ClassifierClasses & Deinitable](
    adapter: ClassifierCalibrationAdapter[E], name: String,
) raises:
    comptime if D == StringDomain:
        if not adapter._read_classes:
            return
    else:
        if adapter._builtin_reader:
            return
        comptime if (
            D == IntListDomain or E.Target == ClassifierCalibrationAdapter[E]._array_target
        ):
            if not adapter._read_classes:
                return
    raise Error("ModelSchemaError: calibration requires the built-in " + name + " adapter")


def _restore_native_adapter[E: ClassifierClasses & Deinitable](
    var estimator: E,
) -> ClassifierCalibrationAdapter[E]:
    return ClassifierCalibrationAdapter(
        estimator^, String(reflect[E].base_name()), _read_classes=None,
    )


struct _NuSVCCodec[Label: Copyable & Comparable & Deinitable](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[NuSVC[Self.Label]]
    comptime TypeId: StaticString = "moxie.calibration.CalibratedClassifierCV.NuSVC"

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        if adapter._read_classes:
            raise Error("ModelSchemaError: calibration requires the native NuSVC adapter")
        return NuSVCSchema[Self.Label].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        return _restore_native_adapter(NuSVCSchema[Self.Label].decode(archive))

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_

    @staticmethod
    def validate_fitted(adapter: Self.Adapter) raises:
        _check_svc_response[Label=Self.Label](adapter.estimator())


struct _FrozenNuSVCCodec[Label: Copyable & Comparable & Deinitable](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[FrozenEstimator[NuSVC[Self.Label]]]
    comptime TypeId: StaticString = "moxie.calibration.CalibratedClassifierCV.FrozenNuSVC"

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        if adapter._read_classes:
            raise Error("ModelSchemaError: calibration requires the native frozen NuSVC adapter")
        return NuSVCSchema[Self.Label].encode(adapter.estimator().estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        return _restore_native_adapter(FrozenEstimator(NuSVCSchema[Self.Label].decode(archive)))

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_

    @staticmethod
    def validate_fitted(adapter: Self.Adapter) raises:
        _check_svc_response[Label=Self.Label](adapter.estimator().estimator())


struct _GaussianNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[GaussianNB[Self.D, Self.dtype]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.GaussianNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.GaussianNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "GaussianNB")
        return GaussianNBSchema[Self.D, Self.dtype].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = GaussianNBSchema[Self.D, Self.dtype].decode(archive)
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenGaussianNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[
        FrozenEstimator[GaussianNB[Self.D, Self.dtype]]
    ]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenGaussianNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.FrozenGaussianNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "frozen GaussianNB")
        return GaussianNBSchema[Self.D, Self.dtype].encode(
            adapter.estimator().estimator()
        )

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = FrozenEstimator(GaussianNBSchema[Self.D, Self.dtype].decode(archive))
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


struct _MultinomialNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[MultinomialNB[Self.D, Self.dtype]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.MultinomialNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.MultinomialNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "MultinomialNB")
        return MultinomialNBSchema[Self.D, Self.dtype].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = MultinomialNBSchema[Self.D, Self.dtype].decode(archive)
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenMultinomialNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[
        FrozenEstimator[MultinomialNB[Self.D, Self.dtype]]
    ]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenMultinomialNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.FrozenMultinomialNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "frozen MultinomialNB")
        return MultinomialNBSchema[Self.D, Self.dtype].encode(
            adapter.estimator().estimator()
        )

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = FrozenEstimator(MultinomialNBSchema[Self.D, Self.dtype].decode(archive))
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


struct _ComplementNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[ComplementNB[Self.D, Self.dtype]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.ComplementNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.ComplementNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "ComplementNB")
        return ComplementNBSchema[Self.D, Self.dtype].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = ComplementNBSchema[Self.D, Self.dtype].decode(archive)
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenComplementNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[
        FrozenEstimator[ComplementNB[Self.D, Self.dtype]]
    ]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenComplementNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.FrozenComplementNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "frozen ComplementNB")
        return ComplementNBSchema[Self.D, Self.dtype].encode(
            adapter.estimator().estimator()
        )

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = FrozenEstimator(ComplementNBSchema[Self.D, Self.dtype].decode(archive))
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


struct _BernoulliNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[BernoulliNB[Self.D, Self.dtype]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.BernoulliNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.BernoulliNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "BernoulliNB")
        return BernoulliNBSchema[Self.D, Self.dtype].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = BernoulliNBSchema[Self.D, Self.dtype].decode(archive)
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenBernoulliNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[
        FrozenEstimator[BernoulliNB[Self.D, Self.dtype]]
    ]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenBernoulliNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.FrozenBernoulliNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "frozen BernoulliNB")
        return BernoulliNBSchema[Self.D, Self.dtype].encode(
            adapter.estimator().estimator()
        )

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = FrozenEstimator(BernoulliNBSchema[Self.D, Self.dtype].decode(archive))
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


struct _CategoricalNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[CategoricalNB[Self.D, Self.dtype]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.CategoricalNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.CategoricalNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "CategoricalNB")
        return CategoricalNBSchema[Self.D, Self.dtype].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = CategoricalNBSchema[Self.D, Self.dtype].decode(archive)
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenCategoricalNBCodec[D: ClassDomain, dtype: DType](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[
        FrozenEstimator[CategoricalNB[Self.D, Self.dtype]]
    ]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenCategoricalNBFloat32"
        if Self.dtype == DType.float32
        else "moxie.calibration.CalibratedClassifierCV.FrozenCategoricalNB"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        _check_nb_adapter[Self.D, _](adapter, "frozen CategoricalNB")
        return CategoricalNBSchema[Self.D, Self.dtype].encode(
            adapter.estimator().estimator()
        )

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = FrozenEstimator(CategoricalNBSchema[Self.D, Self.dtype].decode(archive))
        comptime if Self.D == StringDomain:
            return _restore_native_adapter(estimator^)
        else:
            return adapt_classifier(estimator^)

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


struct _LDACodec[
    dtype: DType = DType.float64, L: ClassLabel = Int, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[LinearDiscriminantAnalysis[Self.dtype, Self.L]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.LinearDiscriminantAnalysis"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes
            if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in LDA adapter"
            )
        if adapter.estimator().covariance_estimator:
            raise Error("ModelSchemaError: calibrated LDA requires covariance_estimator=None")
        return LinearDiscriminantAnalysisSchema[Self.dtype, Self.L].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = LinearDiscriminantAnalysisSchema[Self.dtype, Self.L].decode(archive)
        comptime if Self.native_labels:
            return _restore_native_adapter(estimator^)
        else:
            comptime assert Self.L == Int
            return rebind_var[Self.Adapter](
                adapt_classifier[Self.dtype](rebind_var[LinearDiscriminantAnalysis[Self.dtype]](estimator^))
            )

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenLDACodec[
    dtype: DType = DType.float64, L: ClassLabel = Int, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[FrozenEstimator[LinearDiscriminantAnalysis[Self.dtype, Self.L]]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenLinearDiscriminantAnalysis"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes
            if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in frozen LDA adapter"
            )
        ref estimator = adapter.estimator().estimator()
        if estimator.covariance_estimator:
            raise Error("ModelSchemaError: calibrated LDA requires covariance_estimator=None")
        return LinearDiscriminantAnalysisSchema[Self.dtype, Self.L].encode(estimator)

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = LinearDiscriminantAnalysisSchema[Self.dtype, Self.L].decode(archive)
        var frozen = FrozenEstimator(estimator^)
        comptime if Self.native_labels:
            return _restore_native_adapter(frozen^)
        else:
            comptime assert Self.L == Int
            return rebind_var[Self.Adapter](
                adapt_classifier[Self.dtype](rebind_var[FrozenEstimator[LinearDiscriminantAnalysis[Self.dtype]]](frozen^))
            )

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


struct _QDACodec[
    dtype: DType = DType.float64, L: ClassLabel = Int, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[QuadraticDiscriminantAnalysis[Self.dtype, Self.L]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.QuadraticDiscriminantAnalysis"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes
            if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in QDA adapter"
            )
        if adapter.estimator().covariance_estimator:
            raise Error("ModelSchemaError: calibrated QDA requires covariance_estimator=None")
        return QuadraticDiscriminantAnalysisSchema[Self.dtype, Self.L].encode(adapter.estimator())

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = QuadraticDiscriminantAnalysisSchema[Self.dtype, Self.L].decode(archive)
        comptime if Self.native_labels:
            return _restore_native_adapter(estimator^)
        else:
            comptime assert Self.L == Int
            return rebind_var[Self.Adapter](
                adapt_classifier[Self.dtype](rebind_var[QuadraticDiscriminantAnalysis[Self.dtype]](estimator^))
            )

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().n_features_in_


struct _FrozenQDACodec[
    dtype: DType = DType.float64, L: ClassLabel = Int, native_labels: Bool = False,
](_AdapterCodec):
    comptime Adapter = ClassifierCalibrationAdapter[FrozenEstimator[QuadraticDiscriminantAnalysis[Self.dtype, Self.L]]]
    comptime TypeId: StaticString = (
        "moxie.calibration.CalibratedClassifierCV.FrozenQuadraticDiscriminantAnalysis"
    )

    @staticmethod
    def encode(adapter: Self.Adapter) raises -> ModelArchive:
        var valid_reader = (
            not adapter._read_classes
            if Self.native_labels else adapter._builtin_reader
        )
        if not valid_reader:
            raise Error(
                "ModelSchemaError: calibration requires the built-in frozen QDA adapter"
            )
        ref estimator = adapter.estimator().estimator()
        if estimator.covariance_estimator:
            raise Error("ModelSchemaError: calibrated QDA requires covariance_estimator=None")
        return QuadraticDiscriminantAnalysisSchema[Self.dtype, Self.L].encode(estimator)

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Adapter:
        var estimator = QuadraticDiscriminantAnalysisSchema[Self.dtype, Self.L].decode(archive)
        var frozen = FrozenEstimator(estimator^)
        comptime if Self.native_labels:
            return _restore_native_adapter(frozen^)
        else:
            comptime assert Self.L == Int
            return rebind_var[Self.Adapter](
                adapt_classifier[Self.dtype](rebind_var[FrozenEstimator[QuadraticDiscriminantAnalysis[Self.dtype]]](frozen^))
            )

    @staticmethod
    def feature_count(adapter: Self.Adapter) -> Int:
        return adapter.estimator().estimator().n_features_in_


def _check_pair[Codec: _AdapterCodec](
    pair: _CalibratedClassifier[Codec.Adapter], classes: Array, features: Int
) raises:
    Codec.validate_fitted(pair.estimator)
    if Codec.feature_count(pair.estimator) != features:
        raise Error("ModelSchemaError: calibration child feature count mismatch")
    var child_classes = pair.estimator.class_labels()
    _validate_classes(child_classes)
    var positions = List[Int](capacity=child_classes.size)
    var index = 0
    for i in range(child_classes.size):
        var label = child_classes.item(i)
        while index < classes.size and classes.item(index) < label:
            index += 1
        if index == classes.size or classes.item(index) != label:
            raise Error("ModelSchemaError: unknown calibration child class")
        positions.append(index)
    if pair.classes.ndim != 1 or pair.classes.size != classes.size:
        raise Error("ModelSchemaError: calibration child classes mismatch")
    for i in range(classes.size):
        if pair.classes.item(i) != classes.item(i):
            raise Error("ModelSchemaError: calibration child classes mismatch")
    if pair.method == "temperature":
        if (
            child_classes.size != classes.size
            or pair.temperature.n_classes_ != classes.size
            or not isfinite(pair.temperature.beta_)
            or pair.temperature.beta_ <= 0
            or len(pair.class_indices) != 0
            or len(pair.sigmoid) != 0
            or len(pair.isotonic) != 0
        ):
            raise Error("ModelSchemaError: invalid temperature calibration state")
        return

    var count = 1 if child_classes.size == 2 else child_classes.size
    if len(pair.class_indices) != count:
        raise Error("ModelSchemaError: incorrect number of calibration columns")
    for i in range(count):
        var expected = 1 if classes.size == 2 else positions[i]
        if pair.class_indices[i] != expected:
            raise Error("ModelSchemaError: calibration column order mismatch")
    if pair.method == "sigmoid":
        if len(pair.sigmoid) != count or len(pair.isotonic) != 0:
            raise Error("ModelSchemaError: incorrect number of sigmoid calibrators")
        for sigmoid in pair.sigmoid:
            if (
                not sigmoid.fitted
                or not isfinite(sigmoid.a_)
                or not isfinite(sigmoid.b_)
            ):
                raise Error("ModelSchemaError: invalid sigmoid coefficients")
    elif pair.method == "isotonic":
        if len(pair.isotonic) != count or len(pair.sigmoid) != 0:
            raise Error("ModelSchemaError: incorrect number of isotonic calibrators")
        for isotonic in pair.isotonic:
            ref model = isotonic._model
            if (
                not model.__sklearn_is_fitted__()
                or not model.increasing_
                or model.out_of_bounds != "clip"
                or model._bounds_error
                or isotonic.X_thresholds_.ndim != 1
                or isotonic.y_thresholds_.ndim != 1
                or len(model.X_thresholds_) != isotonic.X_thresholds_.size
                or len(model.y_thresholds_) != isotonic.y_thresholds_.size
            ):
                raise Error("ModelSchemaError: invalid isotonic calibration state")
            for i in range(len(model.X_thresholds_)):
                var probability = model.y_thresholds_[i]
                if (
                    probability < 0
                    or probability > 1
                    or model.X_thresholds_[i] != isotonic.X_thresholds_.item(i)
                    or probability != isotonic.y_thresholds_.item(i)
                ):
                    raise Error(
                        "ModelSchemaError: invalid isotonic calibration thresholds"
                    )
    else:
        raise Error("ModelSchemaError: unknown fitted calibration method")


def _write_pair[Codec: _AdapterCodec](
    mut writer: BinaryWriter,
    mut archive: ModelArchive,
    pair: _CalibratedClassifier[Codec.Adapter],
    prefix: String,
) raises:
    writer.string(pair.method)
    _write_classes(archive, prefix + "classes_", pair.classes)
    _write_child(
        writer, archive, prefix + "estimator/", Codec.encode(pair.estimator)
    )
    if pair.method == "temperature":
        writer.scalar[DType.float64](pair.temperature.beta_)
        writer.integer(pair.temperature.n_classes_)
        return
    _write_indices(writer, pair.class_indices)
    if pair.method == "sigmoid":
        for sigmoid in pair.sigmoid:
            writer.scalar[DType.float64](sigmoid.a_)
            writer.scalar[DType.float64](sigmoid.b_)
    else:
        for i in range(len(pair.isotonic)):
            _write_child(
                writer,
                archive,
                prefix + "isotonic/" + String(i) + "/",
                IsotonicRegressionSchema[].encode(pair.isotonic[i]._model),
            )


def _read_pair[Codec: _AdapterCodec](
    mut reader: BinaryReader[_],
    archive: ModelArchive,
    prefix: String,
    mut array_index: Int,
) raises -> _CalibratedClassifier[Codec.Adapter]:
    var method = reader.string(reader.remaining())
    if method != "sigmoid" and method != "isotonic" and method != "temperature":
        raise Error("ModelSchemaError: unknown fitted calibration method")
    var classes = _read_classes(archive, prefix + "classes_", array_index)
    var estimator = Codec.decode(
        _read_child(reader, archive, prefix + "estimator/", array_index)
    )
    var pair = _CalibratedClassifier(estimator^, classes^, method.copy())
    if method == "temperature":
        pair.temperature.beta_ = reader.scalar[DType.float64]()
        pair.temperature.n_classes_ = reader.integer()
        return pair^
    pair.class_indices = _read_indices(reader)
    if method == "sigmoid":
        for _ in range(len(pair.class_indices)):
            var sigmoid = _SigmoidCalibration()
            sigmoid.a_ = reader.scalar[DType.float64]()
            sigmoid.b_ = reader.scalar[DType.float64]()
            sigmoid.fitted = True
            pair.sigmoid.append(sigmoid^)
    elif method == "isotonic":
        for i in range(len(pair.class_indices)):
            var isotonic = _IsotonicCalibration()
            isotonic._model = IsotonicRegressionSchema[].decode(
                _read_child(
                    reader, archive, prefix + "isotonic/" + String(i) + "/", array_index
                )
            )
            ref model = isotonic._model
            isotonic.X_thresholds_ = Array(Shape(len(model.X_thresholds_)))
            isotonic.y_thresholds_ = Array(Shape(len(model.y_thresholds_)))
            for j in range(len(model.X_thresholds_)):
                isotonic.X_thresholds_[Item(j)] = model.X_thresholds_[j]
                isotonic.y_thresholds_[Item(j)] = model.y_thresholds_[j]
            pair.isotonic.append(isotonic^)
    return pair^


struct _CalibrationSchema[Codec: _AdapterCodec](ModelSchema):
    comptime Model = CalibratedClassifierCV[Self.Codec.Adapter]
    comptime TypeId = Self.Codec.TypeId
    comptime StateVersion = 1
    comptime _NamedStateVersion = 2
    comptime _ScoreRequestStateVersion = 3
    comptime _FitRequestStateVersion = 4
    comptime _GroupedStateVersion = 5

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        _validate_classes(model.classes_)
        var count = len(model.calibrated_classifiers_)
        Self._check_state(model.n_features_in_, model.classes_.size, count)

        var archive = ModelArchive(Self.TypeId, Self.StateVersion)
        var writer = BinaryWriter()
        writer.string(model.method)
        _write_cv(writer, model.cv)
        _write_optional_int(writer, model.n_jobs)
        writer.boolean(model.ensemble.isa[Bool]())
        if model.ensemble.isa[Bool]():
            writer.boolean(model.ensemble[Bool])
        else:
            writer.string(model.ensemble[String])
        writer.integer(model.n_features_in_)
        writer.uint(UInt64(count))

        _write_classes(archive, "classes_", model.classes_)
        _write_child(writer, archive, "estimator/", Self.Codec.encode(model.estimator))
        for i in range(count):
            ref pair = model.calibrated_classifiers_[i]
            _check_pair[Self.Codec](pair, model.classes_, model.n_features_in_)
            _write_pair[Self.Codec](writer, archive, pair, "fold/" + String(i) + "/")
        var grouped = is_grouped_cv(model.cv)
        var has_fit_request = not model._fit_request.value().isa[NoneType]()
        var has_score_request = not model._score_request.value().isa[NoneType]()
        if grouped:
            archive.schema_version = Self._GroupedStateVersion
            writer.boolean(has_fit_request)
        elif has_fit_request:
            archive.schema_version = Self._FitRequestStateVersion
        elif has_score_request:
            archive.schema_version = Self._ScoreRequestStateVersion
        elif model.feature_names_in_:
            archive.schema_version = Self._NamedStateVersion
        if has_fit_request:
            _write_weight_request(writer, model._fit_request)
        if grouped or has_fit_request:
            writer.boolean(has_score_request)
        if has_score_request:
            _write_weight_request(writer, model._score_request)
        if grouped or has_fit_request or has_score_request:
            writer.boolean(Bool(model.feature_names_in_))
        if model.feature_names_in_:
            ref names = model.feature_names_in_.value()
            Self._check_feature_names(names, model.n_features_in_)
            for name in names:
                writer.string(name)
        archive.manifest = writer^.finish()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        def restore_fold(mut adapter: Self.Codec.Adapter):
            pass

        return Self._decode(archive, restore_fold)

    @staticmethod
    def _decode[RestoreFold: def(mut Self.Codec.Adapter) -> None](
        archive: ModelArchive,
        restore_fold: RestoreFold,
    ) raises -> Self.Model:
        var named = archive.schema_version == Self._NamedStateVersion
        var has_score_request = archive.schema_version == Self._ScoreRequestStateVersion
        var version = Self._NamedStateVersion if named else Self.StateVersion
        var has_fit_request = archive.schema_version == Self._FitRequestStateVersion
        var grouped = archive.schema_version == Self._GroupedStateVersion
        if grouped:
            version = Self._GroupedStateVersion
        elif has_fit_request:
            version = Self._FitRequestStateVersion
        elif has_score_request:
            version = Self._ScoreRequestStateVersion
        archive.expect(Self.TypeId, version)
        archive.validate()
        var array_index = 0
        var classes = _read_classes(archive, "classes_", array_index)
        _validate_classes(classes)
        var reader = BinaryReader(Span(archive.manifest))
        var method = reader.string(reader.remaining())
        var cv = _read_cv(reader, grouped)
        var n_jobs = _read_optional_int(reader)
        var ensemble: Variant[Bool, String]
        if reader.boolean():
            ensemble = reader.boolean()
        else:
            ensemble = reader.string(reader.remaining())
        var features = reader.integer()
        var count = reader.count((len(archive.payloads) - array_index) // 3)
        Self._check_state(features, classes.size, count)

        var child = _read_child(reader, archive, "estimator/", array_index)
        var estimator = Self.Codec.decode(child)
        var model = Self.Model(
            estimator^, method=method^, cv=cv^, n_jobs=n_jobs, ensemble=ensemble^
        )
        for i in range(count):
            var pair = _read_pair[Self.Codec](
                reader, archive, "fold/" + String(i) + "/", array_index
            )
            restore_fold(pair.estimator)
            _check_pair[Self.Codec](pair, classes, features)
            model.calibrated_classifiers_.append(pair^)
        if grouped:
            has_fit_request = reader.boolean()
        if has_fit_request:
            model._fit_request = _read_weight_request(reader)
        if grouped or has_fit_request:
            has_score_request = reader.boolean()
        if has_score_request:
            model._score_request = _read_weight_request(reader)
        if grouped or has_fit_request or has_score_request:
            named = reader.boolean()
        if named:
            # Each name needs at least its length word.
            if features < 1 or features > reader.remaining() // 8:
                raise Error("ModelSchemaError: invalid calibration feature names count")
            var names = List[String](capacity=features)
            for _ in range(features):
                names.append(reader.string(reader.remaining()))
            Self._check_feature_names(names, features)
            model.feature_names_in_ = names^
        reader.finish()
        if array_index != len(archive.payloads):
            raise Error("ModelSchemaError: unexpected calibration arrays")
        model.classes_ = classes^
        model.n_features_in_ = features
        return model^

    @staticmethod
    def _check_state(features: Int, classes: Int, count: Int) raises:
        if (count == 0 and (features != 0 or classes != 0)) or (
            count > 0 and (features < 1 or classes < 2)
        ):
            raise Error("ModelSchemaError: invalid calibration fitted state")

    @staticmethod
    def _check_feature_names(names: List[String], features: Int) raises:
        if features < 1 or len(names) != features:
            raise Error("ModelSchemaError: invalid calibration feature names count")
        var seen = Dict[String, Bool]()
        for name in names:
            if name in seen:
                raise Error("ModelSchemaError: duplicate calibration feature name")
            seen[name] = True


# Each classifier kind has a distinct archive identifier.
comptime CalibratedLinearSVCSchema[Label: Copyable & Comparable & Deinitable = Float64] = (
    _CalibrationSchema[_LinearSVCCodec[Label]]
)
comptime CalibratedFrozenLinearSVCSchema[Label: Copyable & Comparable & Deinitable = Float64] = (
    _CalibrationSchema[_FrozenLinearSVCCodec[Label]]
)
comptime CalibratedClassifierCVSchema = CalibratedLinearSVCSchema[]
comptime CalibratedFrozenLinearSVCClassifierCVSchema = CalibratedFrozenLinearSVCSchema[]
comptime CalibratedSVCClassifierCVSchema = _CalibrationSchema[_SVCCodec[]]
comptime CalibratedFrozenSVCClassifierCVSchema = _CalibrationSchema[_FrozenSVCCodec[]]

# Naive Bayes child schemas validate the feature dtype and label domain.

comptime CalibratedGaussianNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_GaussianNBCodec[D, dtype]]

comptime CalibratedFrozenGaussianNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_FrozenGaussianNBCodec[D, dtype]]

comptime CalibratedMultinomialNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_MultinomialNBCodec[D, dtype]]

comptime CalibratedFrozenMultinomialNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_FrozenMultinomialNBCodec[D, dtype]]

comptime CalibratedComplementNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_ComplementNBCodec[D, dtype]]

comptime CalibratedFrozenComplementNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_FrozenComplementNBCodec[D, dtype]]

comptime CalibratedBernoulliNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_BernoulliNBCodec[D, dtype]]

comptime CalibratedFrozenBernoulliNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_FrozenBernoulliNBCodec[D, dtype]]

comptime CalibratedCategoricalNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_CategoricalNBCodec[D, dtype]]

comptime CalibratedFrozenCategoricalNBSchema[
    D: ClassDomain = IntListDomain, dtype: DType = DType.float64
] = _CalibrationSchema[_FrozenCategoricalNBCodec[D, dtype]]

comptime CalibratedGaussianNBClassifierCVSchema = CalibratedGaussianNBSchema[]
comptime CalibratedGaussianNBFloat32ClassifierCVSchema = CalibratedGaussianNBSchema[
    dtype=DType.float32
]
comptime CalibratedFrozenGaussianNBClassifierCVSchema = CalibratedFrozenGaussianNBSchema[]
comptime CalibratedFrozenGaussianNBFloat32ClassifierCVSchema = CalibratedFrozenGaussianNBSchema[
    dtype=DType.float32
]
comptime CalibratedMultinomialNBClassifierCVSchema = CalibratedMultinomialNBSchema[]
comptime CalibratedMultinomialNBFloat32ClassifierCVSchema = CalibratedMultinomialNBSchema[
    dtype=DType.float32
]
comptime CalibratedFrozenMultinomialNBClassifierCVSchema = CalibratedFrozenMultinomialNBSchema[]
comptime CalibratedFrozenMultinomialNBFloat32ClassifierCVSchema = CalibratedFrozenMultinomialNBSchema[
    dtype=DType.float32
]
comptime CalibratedComplementNBClassifierCVSchema = CalibratedComplementNBSchema[]
comptime CalibratedComplementNBFloat32ClassifierCVSchema = CalibratedComplementNBSchema[
    dtype=DType.float32
]
comptime CalibratedFrozenComplementNBClassifierCVSchema = CalibratedFrozenComplementNBSchema[]
comptime CalibratedFrozenComplementNBFloat32ClassifierCVSchema = CalibratedFrozenComplementNBSchema[
    dtype=DType.float32
]
comptime CalibratedBernoulliNBClassifierCVSchema = CalibratedBernoulliNBSchema[]
comptime CalibratedBernoulliNBFloat32ClassifierCVSchema = CalibratedBernoulliNBSchema[
    dtype=DType.float32
]
comptime CalibratedFrozenBernoulliNBClassifierCVSchema = CalibratedFrozenBernoulliNBSchema[]
comptime CalibratedFrozenBernoulliNBFloat32ClassifierCVSchema = CalibratedFrozenBernoulliNBSchema[
    dtype=DType.float32
]
comptime CalibratedCategoricalNBClassifierCVSchema = CalibratedCategoricalNBSchema[]
comptime CalibratedCategoricalNBFloat32ClassifierCVSchema = CalibratedCategoricalNBSchema[
    dtype=DType.float32
]
comptime CalibratedFrozenCategoricalNBClassifierCVSchema = CalibratedFrozenCategoricalNBSchema[]
comptime CalibratedFrozenCategoricalNBFloat32ClassifierCVSchema = CalibratedFrozenCategoricalNBSchema[
    dtype=DType.float32
]
comptime CalibratedLDAClassifierCVSchema = _CalibrationSchema[_LDACodec[]]
comptime CalibratedLDASchema[dtype: DType = DType.float64] = (
    _CalibrationSchema[_LDACodec[dtype]]
)
comptime CalibratedQDAClassifierCVSchema = _CalibrationSchema[_QDACodec[]]
comptime CalibratedQDASchema[dtype: DType = DType.float64] = (
    _CalibrationSchema[_QDACodec[dtype]]
)
comptime CalibratedFrozenLDAClassifierCVSchema = _CalibrationSchema[_FrozenLDACodec[]]
comptime CalibratedFrozenLDASchema[dtype: DType = DType.float64] = (
    _CalibrationSchema[_FrozenLDACodec[dtype]]
)
comptime CalibratedFrozenQDAClassifierCVSchema = _CalibrationSchema[_FrozenQDACodec[]]
comptime CalibratedFrozenQDASchema[dtype: DType = DType.float64] = (
    _CalibrationSchema[_FrozenQDACodec[dtype]]
)


struct _StringCalibrationSchema[
    E: ClassifierClasses & Deinitable, Codec: _AdapterCodec,
](ModelSchema):
    comptime Model = CalibratedStringClassifierCV[Self.E]
    comptime _EngineSchema = _CalibrationSchema[Self.Codec]
    comptime TypeId = "moxie.calibration.CalibratedStringClassifierCV"
    comptime StateVersion = 1

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        if model.classes_.rank() != 1:
            raise Error("ModelSchemaError: string calibration classes must be a vector")
        var classes = model.classes_.values()
        Self._check_classes(classes, model._model.classes_)
        if model.n_features_in_ != model._model.n_features_in_:
            raise Error("ModelSchemaError: string calibration feature count mismatch")
        for pair in model._model.calibrated_classifiers_:
            var encoding = pair.estimator._require_string_encoding()
            if encoding[].classes != classes:
                raise Error("ModelSchemaError: string calibration fold class order mismatch")
        var writer = BinaryWriter()
        writer.uint(UInt64(len(classes)))
        for label in classes:
            writer.string(label)
        var archive = ModelArchive(Self.TypeId, Self.StateVersion)
        _write_child(
            writer, archive, "calibration/",
            Self._EngineSchema.encode(rebind[Self._EngineSchema.Model](model._model)),
        )
        archive.manifest = writer^.finish()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.expect(Self.TypeId, Self.StateVersion)
        archive.validate()
        var reader = BinaryReader(Span(archive.manifest))
        var count = reader.count(reader.remaining() // 8)
        var labels = List[String](capacity=count)
        for _ in range(count):
            labels.append(reader.string(reader.remaining()))
        var classes = StringTarget(labels)
        var encoding = ArcPointer(encode_column(classes, classification=False))
        var array_index = 0
        var child = _read_child(reader, archive, "calibration/", array_index)
        reader.finish()
        if array_index != len(archive.payloads):
            raise Error("ModelSchemaError: unexpected string calibration arrays")
        comptime Engine = CalibratedClassifierCV[Self.Model._Adapter]
        # Fold class validation uses the same label mapping as prediction.
        def bind_labels(mut adapter: Self.Codec.Adapter) {imm encoding}:
            rebind[Self.Model._Adapter](adapter)._string_encoding = encoding.copy()

        var engine = rebind_var[Engine](Self._EngineSchema._decode(child, bind_labels))
        Self._check_classes(labels, engine.classes_)
        return Self.Model(_engine=engine^, _classes=classes^)

    @staticmethod
    def _check_classes(labels: List[String], codes: Array) raises:
        if codes.ndim != 1 or len(labels) != codes.size:
            raise Error("ModelSchemaError: string calibration class shape mismatch")
        for i in range(len(labels)):
            if codes.item(i) != Float64(i) or (i > 0 and labels[i] <= labels[i - 1]):
                raise Error("ModelSchemaError: invalid string calibration class order")


comptime CalibratedStringGaussianNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[GaussianNB[StringDomain, dtype], _GaussianNBCodec[StringDomain, dtype]]
)
comptime CalibratedFrozenStringGaussianNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[
        FrozenEstimator[GaussianNB[StringDomain, dtype]], _FrozenGaussianNBCodec[StringDomain, dtype]
    ]
)


comptime CalibratedStringMultinomialNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[MultinomialNB[StringDomain, dtype], _MultinomialNBCodec[StringDomain, dtype]]
)
comptime CalibratedFrozenStringMultinomialNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[
        FrozenEstimator[MultinomialNB[StringDomain, dtype]], _FrozenMultinomialNBCodec[StringDomain, dtype]
    ]
)


comptime CalibratedStringComplementNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[ComplementNB[StringDomain, dtype], _ComplementNBCodec[StringDomain, dtype]]
)
comptime CalibratedFrozenStringComplementNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[
        FrozenEstimator[ComplementNB[StringDomain, dtype]], _FrozenComplementNBCodec[StringDomain, dtype]
    ]
)


comptime CalibratedStringBernoulliNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[BernoulliNB[StringDomain, dtype], _BernoulliNBCodec[StringDomain, dtype]]
)
comptime CalibratedFrozenStringBernoulliNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[
        FrozenEstimator[BernoulliNB[StringDomain, dtype]], _FrozenBernoulliNBCodec[StringDomain, dtype]
    ]
)


comptime CalibratedStringCategoricalNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[CategoricalNB[StringDomain, dtype], _CategoricalNBCodec[StringDomain, dtype]]
)
comptime CalibratedFrozenStringCategoricalNBSchema[dtype: DType = DType.float64] = (
    _StringCalibrationSchema[
        FrozenEstimator[CategoricalNB[StringDomain, dtype]], _FrozenCategoricalNBCodec[StringDomain, dtype]
    ]
)

comptime CalibratedStringLinearSVCSchema = _StringCalibrationSchema[
    LinearSVC[String], _LinearSVCCodec[String, native_labels=True],
]
comptime CalibratedFrozenStringLinearSVCSchema = _StringCalibrationSchema[
    FrozenEstimator[LinearSVC[String]], _FrozenLinearSVCCodec[String, native_labels=True],
]
comptime CalibratedStringSVCSchema = _StringCalibrationSchema[
    SVC[String], _SVCCodec[String, native_labels=True],
]
comptime CalibratedFrozenStringSVCSchema = _StringCalibrationSchema[
    FrozenEstimator[SVC[String]], _FrozenSVCCodec[String, native_labels=True],
]

comptime CalibratedStringLDASchema[dtype: DType = DType.float64] = _StringCalibrationSchema[
    LinearDiscriminantAnalysis[dtype, String], _LDACodec[dtype, String, native_labels=True],
]
comptime CalibratedFrozenStringLDASchema[dtype: DType = DType.float64] = _StringCalibrationSchema[
    FrozenEstimator[LinearDiscriminantAnalysis[dtype, String]], _FrozenLDACodec[dtype, String, native_labels=True],
]

comptime CalibratedStringQDASchema[dtype: DType = DType.float64] = _StringCalibrationSchema[
    QuadraticDiscriminantAnalysis[dtype, String], _QDACodec[dtype, String, native_labels=True],
]
comptime CalibratedFrozenStringQDASchema[dtype: DType = DType.float64] = _StringCalibrationSchema[
    FrozenEstimator[QuadraticDiscriminantAnalysis[dtype, String]], _FrozenQDACodec[dtype, String, native_labels=True],
]


struct _NumericCalibrationSchema[
    E: ClassifierClasses & Deinitable, label_dtype: DType, Codec: _AdapterCodec
](ModelSchema):
    """Store native labels alongside the engine's consecutive class IDs."""

    comptime Model = CalibratedNumericClassifierCV[Self.E, Self.label_dtype]
    comptime _EngineSchema = _CalibrationSchema[Self.Codec]
    comptime _ListDomain = Self.Model._Adapter._domain
    # The archive container has no Boolean or narrow integer array payload.
    comptime _WireDType = (
        DType.int64 if Self.label_dtype == DType.bool else
        DType.int32 if Self.label_dtype in (DType.int8, DType.int16) else
        DType.uint32 if Self.label_dtype in (DType.uint8, DType.uint16) else
        Self.label_dtype
    )
    comptime TypeId: StaticString = (
        ("moxie.calibration.CalibratedNumericClassifierCV.List/"
         if Self._ListDomain.supported
         else "moxie.calibration.CalibratedNumericClassifierCV.Boolean/"
         if Self.label_dtype == DType.bool
         else "moxie.calibration.CalibratedNumericClassifierCV/")
        + Self.Codec.TypeId
    )
    comptime StateVersion = 1

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        var values: List[Scalar[Self.label_dtype]]
        comptime if Self._ListDomain.supported:
            ref classes = rebind[List[Self._ListDomain.Label]](model.classes_)
            values = List[Scalar[Self.label_dtype]](capacity=len(classes))
            for i in range(len(classes)):
                comptime if Self.Model.Target == List[Int]:
                    values.append(Int64(rebind[Int](classes[i])).cast[Self.label_dtype]())
                else:
                    values.append(rebind[Scalar[Self.label_dtype]](classes[i]))
        else:
            ref classes = rebind[NDArray[Self.label_dtype]](model.classes_)
            if classes.ndim != 1:
                raise Error("ModelSchemaError: numeric calibration classes must be a vector")
            values = List[Scalar[Self.label_dtype]](capacity=classes.size)
            for i in range(classes.size):
                values.append(classes[Item(i)])
        Self._check_codes(len(values), model._model.classes_)
        Self._check_label_order(values)
        if model.n_features_in_ != model._model.n_features_in_:
            raise Error("ModelSchemaError: numeric calibration feature count mismatch")
        for pair in model._model.calibrated_classifiers_:
            if not pair.estimator._numeric_domain:
                raise Error("ModelSchemaError: missing numeric calibration fold class mapping")
            ref labels = pair.estimator._numeric_domain.value()[].encoding.classes
            if labels.ndim != 1 or labels.size != len(values):
                raise Error("ModelSchemaError: numeric calibration fold class shape mismatch")
            for i in range(len(values)):
                if rebind[NDArray[Self.label_dtype]](labels)[Item(i)] != values[i]:
                    raise Error("ModelSchemaError: numeric calibration fold class order mismatch")

        var archive = ModelArchive(Self.TypeId, Self.StateVersion)
        var shape: List[Int] = [len(values)]
        comptime if Self._WireDType != Self.label_dtype:
            var wire_values = List[Scalar[Self._WireDType]](capacity=len(values))
            for label in values:
                wire_values.append(label.cast[Self._WireDType]())
            archive.add_array[Self._WireDType]("classes_", shape, wire_values)
        else:
            archive.add_array[Self.label_dtype]("classes_", shape, values)
        var writer = BinaryWriter()
        _write_child(
            writer, archive, "calibration/",
            Self._EngineSchema.encode(rebind[Self._EngineSchema.Model](model._model)),
        )
        archive.manifest = writer^.finish()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.expect(Self.TypeId, Self.StateVersion)
        archive.validate()
        if len(archive.payloads) == 0:
            raise Error("ModelSchemaError: missing numeric calibration classes")
        ref payload = archive.payloads[0]
        if payload.name != "classes_" or len(payload.shape) != 1:
            raise Error("ModelSchemaError: numeric calibration classes must be a vector")
        var wire_values = payload.values[Self._WireDType]()
        Self._check_label_order(wire_values)
        var classes = NDArray[Self.label_dtype](Shape(len(wire_values)))
        for i in range(len(wire_values)):
            var value = wire_values[i]
            comptime if Self.label_dtype == DType.bool:
                if value != 0 and value != 1:
                    raise Error("ModelSchemaError: Boolean calibration classes must be 0 or 1")
            var label = value.cast[Self.label_dtype]()
            comptime if Self._WireDType != Self.label_dtype:
                if label.cast[Self._WireDType]() != value:
                    raise Error("ModelSchemaError: numeric calibration class label out of range")
            classes[Item(i)] = label

        var reader = BinaryReader(Span(archive.manifest))
        var array_index = 1
        var child = _read_child(reader, archive, "calibration/", array_index)
        reader.finish()
        if array_index != len(archive.payloads):
            raise Error("ModelSchemaError: unexpected numeric calibration arrays")

        var domain = ArcPointer(NumericDomain[Self.Model._Adapter._array_label_dtype].from_classes(
            rebind[Self.Model._Adapter._array_target](classes)
        ))

        # Prefer the restored native domain over the child's legacy Float64 reader.
        def bind_labels(mut adapter: Self.Codec.Adapter) {imm domain}:
            ref typed = rebind[Self.Model._Adapter](adapter)
            typed._read_classes = None
            typed._builtin_reader = False
            typed._numeric_domain = domain.copy()

        comptime Engine = CalibratedClassifierCV[Self.Model._Adapter]
        var engine = rebind_var[Engine](Self._EngineSchema._decode(child, bind_labels))
        Self._check_codes(classes.size, engine.classes_)
        engine.estimator._read_classes = None
        engine.estimator._builtin_reader = False
        return Self.Model(_engine=engine^, _classes=Self.Model._restore_labels(classes^))

    @staticmethod
    def _check_codes(count: Int, codes: Array) raises:
        if codes.ndim != 1 or codes.size != count:
            raise Error("ModelSchemaError: numeric calibration class shape mismatch")
        for i in range(count):
            if codes.item(i) != Float64(i):
                raise Error("ModelSchemaError: invalid numeric calibration class code")

    @staticmethod
    def _check_label_order[dtype: DType](values: List[Scalar[dtype]]) raises:
        for i in range(1, len(values)):
            if not (values[i - 1] < values[i]):
                raise Error("ModelSchemaError: invalid numeric calibration class order")


comptime CalibratedNumericGaussianNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    GaussianNB[NumericDomain[label_dtype], dtype],
    label_dtype,
    _GaussianNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedFrozenNumericGaussianNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    FrozenEstimator[GaussianNB[NumericDomain[label_dtype], dtype]],
    label_dtype,
    _FrozenGaussianNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedNumericMultinomialNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    MultinomialNB[NumericDomain[label_dtype], dtype],
    label_dtype,
    _MultinomialNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedFrozenNumericMultinomialNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    FrozenEstimator[MultinomialNB[NumericDomain[label_dtype], dtype]],
    label_dtype,
    _FrozenMultinomialNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedNumericComplementNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    ComplementNB[NumericDomain[label_dtype], dtype],
    label_dtype,
    _ComplementNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedFrozenNumericComplementNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    FrozenEstimator[ComplementNB[NumericDomain[label_dtype], dtype]],
    label_dtype,
    _FrozenComplementNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedNumericBernoulliNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    BernoulliNB[NumericDomain[label_dtype], dtype],
    label_dtype,
    _BernoulliNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedFrozenNumericBernoulliNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    FrozenEstimator[BernoulliNB[NumericDomain[label_dtype], dtype]],
    label_dtype,
    _FrozenBernoulliNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedNumericCategoricalNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    CategoricalNB[NumericDomain[label_dtype], dtype],
    label_dtype,
    _CategoricalNBCodec[NumericDomain[label_dtype], dtype],
]

comptime CalibratedFrozenNumericCategoricalNBSchema[
    label_dtype: DType = DType.int64, dtype: DType = DType.float64,
] = _NumericCalibrationSchema[
    FrozenEstimator[CategoricalNB[NumericDomain[label_dtype], dtype]],
    label_dtype,
    _FrozenCategoricalNBCodec[NumericDomain[label_dtype], dtype],
]


comptime CalibratedNumericLinearSVCSchema[
    Label: Copyable & Comparable & Deinitable = Int,
] = _NumericCalibrationSchema[
    LinearSVC[Label],
    NumericListTarget[List[Label]].dtype,
    _LinearSVCCodec[Label, native_labels=True],
]

comptime CalibratedFrozenNumericLinearSVCSchema[
    Label: Copyable & Comparable & Deinitable = Int,
] = _NumericCalibrationSchema[
    FrozenEstimator[LinearSVC[Label]],
    NumericListTarget[List[Label]].dtype,
    _FrozenLinearSVCCodec[Label, native_labels=True],
]

comptime CalibratedNumericSVCSchema[
    Label: Copyable & Comparable & Deinitable = Float64,
] = _NumericCalibrationSchema[
    SVC[Label],
    NumericListTarget[List[Label]].dtype,
    _SVCCodec[Label, native_labels=True],
]

comptime CalibratedFrozenNumericSVCSchema[
    Label: Copyable & Comparable & Deinitable = Float64,
] = _NumericCalibrationSchema[
    FrozenEstimator[SVC[Label]],
    NumericListTarget[List[Label]].dtype,
    _FrozenSVCCodec[Label, native_labels=True],
]

comptime CalibratedNumericNuSVCSchema[
    Label: Copyable & Comparable & Deinitable = Float64,
] = _NumericCalibrationSchema[
    NuSVC[Label],
    NumericListTarget[List[Label]].dtype,
    _NuSVCCodec[Label],
]

comptime CalibratedFrozenNumericNuSVCSchema[
    Label: Copyable & Comparable & Deinitable = Float64,
] = _NumericCalibrationSchema[
    FrozenEstimator[NuSVC[Label]],
    NumericListTarget[List[Label]].dtype,
    _FrozenNuSVCCodec[Label],
]

comptime CalibratedListLDASchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        LinearDiscriminantAnalysis[dtype], DType.int64, _LDACodec[dtype, native_labels=True],
    ]
)

comptime CalibratedFrozenListLDASchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        FrozenEstimator[LinearDiscriminantAnalysis[dtype]],
        DType.int64, _FrozenLDACodec[dtype, native_labels=True],
    ]
)

comptime CalibratedListQDASchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        QuadraticDiscriminantAnalysis[dtype], DType.int64, _QDACodec[dtype, native_labels=True],
    ]
)

comptime CalibratedFrozenListQDASchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        FrozenEstimator[QuadraticDiscriminantAnalysis[dtype]],
        DType.int64, _FrozenQDACodec[dtype, native_labels=True],
    ]
)

comptime CalibratedListGaussianNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        GaussianNB[IntListDomain, dtype], DType.int64, _GaussianNBCodec[IntListDomain, dtype],
    ]
)
comptime CalibratedFrozenListGaussianNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        FrozenEstimator[GaussianNB[IntListDomain, dtype]],
        DType.int64, _FrozenGaussianNBCodec[IntListDomain, dtype],
    ]
)

comptime CalibratedListMultinomialNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        MultinomialNB[IntListDomain, dtype], DType.int64, _MultinomialNBCodec[IntListDomain, dtype],
    ]
)
comptime CalibratedFrozenListMultinomialNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        FrozenEstimator[MultinomialNB[IntListDomain, dtype]],
        DType.int64, _FrozenMultinomialNBCodec[IntListDomain, dtype],
    ]
)

comptime CalibratedListComplementNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        ComplementNB[IntListDomain, dtype], DType.int64, _ComplementNBCodec[IntListDomain, dtype],
    ]
)
comptime CalibratedFrozenListComplementNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        FrozenEstimator[ComplementNB[IntListDomain, dtype]],
        DType.int64, _FrozenComplementNBCodec[IntListDomain, dtype],
    ]
)

comptime CalibratedListBernoulliNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        BernoulliNB[IntListDomain, dtype], DType.int64, _BernoulliNBCodec[IntListDomain, dtype],
    ]
)
comptime CalibratedFrozenListBernoulliNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        FrozenEstimator[BernoulliNB[IntListDomain, dtype]],
        DType.int64, _FrozenBernoulliNBCodec[IntListDomain, dtype],
    ]
)

comptime CalibratedListCategoricalNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        CategoricalNB[IntListDomain, dtype], DType.int64, _CategoricalNBCodec[IntListDomain, dtype],
    ]
)
comptime CalibratedFrozenListCategoricalNBSchema[dtype: DType = DType.float64] = (
    _NumericCalibrationSchema[
        FrozenEstimator[CategoricalNB[IntListDomain, dtype]],
        DType.int64, _FrozenCategoricalNBCodec[IntListDomain, dtype],
    ]
)
