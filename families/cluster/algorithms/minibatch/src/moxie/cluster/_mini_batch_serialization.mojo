"""Versioned native archives for dense MiniBatchKMeans."""

import numojo as nm

from moxie.utils._random import RandomState
from moxie.serialization import (
    BinaryReader, BinaryWriter, ModelArchive, ModelSchema, dtype_code,
)
from ._centroid_engine import _finite, _weight
from ._kmeans import KMeansInit, KMeansNInit
from ._kmeans_serialization import _read_array, _write_array
from ._mini_batch_kmeans import MiniBatchKMeans, MiniBatchKMeansParams


def _write_optional_int(mut writer: BinaryWriter, value: Optional[Int]):
    writer.boolean(Bool(value))
    if value:
        writer.integer(value.value())


def _read_optional_int(mut reader: BinaryReader[_]) raises -> Optional[Int]:
    if reader.boolean():
        return reader.integer()
    return None


def _write_optional_loss(mut writer: BinaryWriter, value: Optional[Float64]):
    writer.boolean(Bool(value))
    if value:
        writer.scalar[DType.float64](value.value())


def _read_optional_loss(mut reader: BinaryReader[_]) raises -> Optional[Float64]:
    if reader.boolean():
        return reader.scalar[DType.float64]()
    return None


def _write_rng(mut writer: BinaryWriter, rng: RandomState) raises:
    writer.integer(rng.state_position())
    for i in range(624):
        writer.scalar[DType.uint32](rng.state_word(i))
    writer.boolean(rng.has_gauss())
    writer.scalar[DType.float64](rng.cached_gauss())


def _read_rng(mut reader: BinaryReader[_]) raises -> RandomState:
    var position = reader.integer()
    var words = List[UInt32](capacity=624)
    for _ in range(624):
        words.append(reader.scalar[DType.uint32]())
    var has_gauss = reader.boolean()
    var gauss = reader.scalar[DType.float64]()
    return RandomState(
        state_words=words^, position=position, has_gauss=has_gauss,
        cached_gauss=gauss,
    )


def _validate_fit[dtype: DType](model: MiniBatchKMeans[dtype]) raises:
    ref centers = model.cluster_centers_
    ref labels = model.labels_
    ref counts = model._counts
    if not model.__sklearn_is_fitted__():
        if (
            centers.shape != nm.Shape(0, 0) or labels.shape != nm.Shape(0)
            or counts.shape != nm.Shape(0) or model.n_features_in_ != 0
            or model.n_steps_ != 0 or model.n_iter_ or model.inertia_
            or model._random_state or model._label_cluster_count != 0
        ):
            raise Error("ModelSchemaError: unfitted MiniBatchKMeans has learned state")
        return

    if (
        model.n_features_in_ <= 0
        or model._state.n_features_in_.or_else(0) != model.n_features_in_
        or centers.ndim != 2 or centers.shape[1] != model.n_features_in_
        or centers.shape[0] < 1 or labels.ndim != 1
    ):
        raise Error("ModelSchemaError: invalid MiniBatchKMeans fitted dimensions")
    var k = centers.shape[0]
    if counts.shape != nm.Shape(k):
        raise Error("ModelSchemaError: invalid MiniBatchKMeans count shape")
    _finite(centers)
    _finite(counts)
    for i in range(k):
        if _weight(counts, i) < 0:
            raise Error("ModelSchemaError: negative MiniBatchKMeans cumulative count")
    if (
        (labels.size == 0 and model._label_cluster_count != 0)
        or (labels.size > 0 and model._label_cluster_count <= 0)
    ):
        raise Error("ModelSchemaError: missing MiniBatchKMeans label provenance")
    for i in range(labels.size):
        var label = _weight(labels, i)
        if label < 0 or label >= Int64(model._label_cluster_count):
            raise Error("ModelSchemaError: MiniBatchKMeans label outside fitted range")

    if (
        model.n_steps_ < 1 or model._batch_size < 1 or model._init_size < k
        or model._n_init < 1 or model._tol < 0 or model._n_since_last_reassign < 0
        or model._no_improvement < 0 or model._no_improvement >= model.n_steps_
        or (model.n_iter_ and (
            model.n_iter_.value() < 1 or model.n_iter_.value() > model.n_steps_
        ))
    ):
        raise Error("ModelSchemaError: invalid MiniBatchKMeans update state")
    if (
        (labels.size > 0 and not model.inertia_)
        or (model._ewa_inertia_min and not model._ewa_inertia)
        or (model._no_improvement > 0 and not model._ewa_inertia_min)
    ):
        raise Error("ModelSchemaError: inconsistent MiniBatchKMeans optional state")


struct MiniBatchKMeansSchema[dtype: DType = DType.float64](ModelSchema):
    """Persist dense MiniBatchKMeans, including its incremental update state."""

    comptime Model = MiniBatchKMeans[Self.dtype]
    comptime type_id = "moxie.MiniBatchKMeans"
    comptime version = 1

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        _validate_fit(model)
        var archive = ModelArchive(Self.type_id, Self.version)
        var writer = BinaryWriter()
        ref params = model.params
        writer.integer(dtype_code[Self.dtype]())
        writer.integer(params.n_clusters)
        writer.string(params.init.method)
        writer.boolean(Bool(params.init.centers))
        if params.init.centers:
            _write_array(archive, "init", params.init.centers.value())
        writer.integer(params.max_iter)
        writer.integer(params.batch_size)
        writer.integer(params.verbose)
        writer.boolean(params.compute_labels)
        _write_optional_int(writer, params.random_state)
        writer.scalar[DType.float64](params.tol)
        _write_optional_int(writer, params.max_no_improvement)
        _write_optional_int(writer, params.init_size)
        writer.boolean(params.n_init.automatic)
        writer.integer(params.n_init.count)
        writer.string(params.n_init.name)
        writer.scalar[DType.float64](params.reassignment_ratio)

        var fitted = model.__sklearn_is_fitted__()
        writer.boolean(fitted)
        if fitted:
            writer.integer(model.n_features_in_)
            writer.integer(model.n_steps_)
            writer.integer(model._label_cluster_count)
            _write_optional_int(writer, model.n_iter_)
            _write_optional_loss(writer, model.inertia_)
            writer.integer(model._batch_size)
            writer.integer(model._init_size)
            writer.integer(model._n_init)
            writer.scalar[DType.float64](model._tol)
            writer.integer(model._n_since_last_reassign)
            _write_optional_loss(writer, model._ewa_inertia)
            _write_optional_loss(writer, model._ewa_inertia_min)
            writer.integer(model._no_improvement)
            writer.boolean(model._uses_global_rng)
            writer.boolean(Bool(model._random_state))
            if model._random_state:
                _write_rng(writer, model._random_state.value())
            _write_array(archive, "cluster_centers_", model.cluster_centers_)
            _write_array(archive, "labels_", model.labels_)
            _write_array(archive, "counts", model._counts)
        archive.manifest = writer^.finish()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.expect(Self.type_id, Self.version)
        var reader = BinaryReader(Span(archive.manifest))
        if reader.integer() != dtype_code[Self.dtype]():
            raise Error("ModelSchemaError: MiniBatchKMeans archive dtype mismatch")
        var n_clusters = reader.integer()
        var init = KMeansInit[Self.dtype](reader.string(reader.remaining()))
        var has_initial_centers = reader.boolean()
        var max_iter = reader.integer()
        var batch_size = reader.integer()
        var verbose = reader.integer()
        var compute_labels = reader.boolean()
        var seed = _read_optional_int(reader)
        var tol = reader.scalar[DType.float64]()
        var max_no_improvement = _read_optional_int(reader)
        var init_size = _read_optional_int(reader)
        var n_init = KMeansNInit()
        n_init.automatic = reader.boolean()
        n_init.count = reader.integer()
        n_init.name = reader.string(reader.remaining())
        var reassignment_ratio = reader.scalar[DType.float64]()
        var fitted = reader.boolean()

        var model = Self.Model()
        if fitted:
            model.n_features_in_ = reader.integer()
            model.n_steps_ = reader.integer()
            model._label_cluster_count = reader.integer()
            model.n_iter_ = _read_optional_int(reader)
            model.inertia_ = _read_optional_loss(reader)
            model._batch_size = reader.integer()
            model._init_size = reader.integer()
            model._n_init = reader.integer()
            model._tol = reader.scalar[DType.float64]()
            model._n_since_last_reassign = reader.integer()
            model._ewa_inertia = _read_optional_loss(reader)
            model._ewa_inertia_min = _read_optional_loss(reader)
            model._no_improvement = reader.integer()
            model._uses_global_rng = reader.boolean()
            if reader.boolean():
                model._random_state = _read_rng(reader)
        reader.finish()

        if len(archive.payloads) != Int(has_initial_centers) + 3 * Int(fitted):
            raise Error("ModelSchemaError: unexpected MiniBatchKMeans arrays")
        if has_initial_centers:
            init.centers = _read_array[Self.dtype](archive, "init")
        model.params = MiniBatchKMeansParams[Self.dtype](
            n_clusters, init^, max_iter, batch_size, verbose, compute_labels,
            seed, tol, max_no_improvement, init_size, n_init^, reassignment_ratio,
        )
        if fitted:
            model.cluster_centers_ = _read_array[Self.dtype](archive, "cluster_centers_")
            model.labels_ = _read_array[DType.int64](archive, "labels_")
            model._counts = _read_array[Self.dtype](archive, "counts")
            # FittedState records only the feature count. The sample count
            # need not agree with labels from a prior compute_labels=True call.
            model._state.record_fit(1, model.n_features_in_)
        _validate_fit(model)
        return model^
