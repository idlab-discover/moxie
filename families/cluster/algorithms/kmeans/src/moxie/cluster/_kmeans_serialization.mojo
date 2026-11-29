"""Versioned native archives for dense KMeans."""

import numojo as nm

from moxie.serialization import (
    BinaryReader,
    BinaryWriter,
    ModelArchive,
    ModelSchema,
    dtype_code,
)
from ._centroid_engine import _finite, _weight
from ._kmeans import KMeans, KMeansInit, KMeansNInit, KMeansParams


def _write_array[dtype: DType](
    mut archive: ModelArchive, name: String, array: nm.NDArray[dtype]
) raises:
    var shape = List[Int](capacity=array.ndim)
    for axis in range(array.ndim):
        shape.append(array.shape[axis])
    var values = List[Scalar[dtype]](capacity=array.size)
    if array.is_c_contiguous():
        for i in range(array.size):
            values.append(array.unsafe_get(i))
    elif array.ndim == 1:
        # NuMojo's linear item accessor assumes unit stride for rank one.
        for i in range(array.size):
            values.append(_weight(array, i))
    else:
        for i in range(array.size):
            values.append(array.item(i))
    archive.add_array[dtype](name, shape, values)


def _read_array[dtype: DType](
    archive: ModelArchive, name: String
) raises -> nm.NDArray[dtype]:
    for payload in archive.payloads:
        if payload.name == name:
            var values = payload.values[dtype]()
            if not len(payload.shape):
                # NuMojo constructs rank-zero scalars by indexing a vector.
                return nm.full[dtype](nm.Shape(1), values[0])[0]
            # Even empty shapes must have representable strides.
            var extent = 1
            for dim in payload.shape:
                if dim and extent > Int.MAX // dim:
                    raise Error("ModelSchemaError: unrepresentable KMeans array strides")
                if dim:
                    extent *= dim
            var array = nm.empty[dtype](payload.shape)
            for i in range(len(values)):
                array.unsafe_set(i, values[i])
            return array^
    raise Error("ModelSchemaError: missing array " + name)


def _validate_fit[dtype: DType](model: KMeans[dtype]) raises:
    ref centers = model.cluster_centers_
    ref labels = model.labels_
    if not model.__sklearn_is_fitted__():
        if (
            centers.shape != nm.Shape(0, 0) or labels.shape != nm.Shape(0)
            or model.n_features_in_ != 0 or model.n_iter_ != 0
            or model.n_distinct_clusters_ != 0 or model.inertia_ != 0
        ):
            raise Error("ModelSchemaError: unfitted KMeans has learned state")
        return

    if (
        model.n_features_in_ <= 0
        or model._state.n_features_in_.or_else(0) != model.n_features_in_
        or centers.ndim != 2 or centers.shape[1] != model.n_features_in_
        or labels.ndim != 1 or model.n_iter_ <= 0
    ):
        raise Error("ModelSchemaError: invalid fitted KMeans dimensions or iteration count")
    var k = centers.shape[0]
    if k < 1 or k > labels.size:
        raise Error("ModelSchemaError: invalid fitted KMeans cluster count")
    _finite(centers)
    var seen = List[Bool](length=k, fill=False)
    var distinct = 0
    for i in range(labels.size):
        var label = Int(_weight(labels, i))
        if label < 0 or label >= k:
            raise Error("ModelSchemaError: KMeans label outside the fitted cluster range")
        if not seen[label]:
            seen[label] = True
            distinct += 1
    if distinct != model.n_distinct_clusters_:
        raise Error("ModelSchemaError: incorrect KMeans distinct cluster count")


struct KMeansSchema[dtype: DType = DType.float64](ModelSchema):
    """Persist dense KMeans configuration and learned state without refitting."""

    comptime Model = KMeans[Self.dtype]
    comptime type_id = "moxie.KMeans"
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
        writer.boolean(params.n_init.automatic)
        writer.integer(params.n_init.count)
        writer.string(params.n_init.name)
        writer.integer(params.max_iter)
        writer.scalar[DType.float64](params.tol)
        writer.integer(params.verbose)
        writer.boolean(Bool(params.random_state))
        if params.random_state:
            writer.integer(params.random_state.value())
        writer.boolean(params.copy_x)
        writer.string(params.algorithm)

        var fitted = model.__sklearn_is_fitted__()
        writer.boolean(fitted)
        if fitted:
            writer.integer(model.n_features_in_)
            writer.integer(model.n_iter_)
            writer.integer(model.n_distinct_clusters_)
            writer.scalar[DType.float64](model.inertia_)
            _write_array(archive, "cluster_centers_", model.cluster_centers_)
            _write_array(archive, "labels_", model.labels_)
        archive.manifest = writer^.finish()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.expect(Self.type_id, Self.version)
        var reader = BinaryReader(Span(archive.manifest))
        if reader.integer() != dtype_code[Self.dtype]():
            raise Error("ModelSchemaError: KMeans archive dtype mismatch")
        var n_clusters = reader.integer()
        var init = KMeansInit[Self.dtype](reader.string(reader.remaining()))
        var has_initial_centers = reader.boolean()
        var n_init = KMeansNInit()
        n_init.automatic = reader.boolean()
        n_init.count = reader.integer()
        n_init.name = reader.string(reader.remaining())
        var max_iter = reader.integer()
        var tol = reader.scalar[DType.float64]()
        var verbose = reader.integer()
        var seed = Optional[Int]()
        if reader.boolean():
            seed = reader.integer()
        var copy_x = reader.boolean()
        var algorithm = reader.string(reader.remaining())
        var fitted = reader.boolean()
        var model = Self.Model()
        if fitted:
            model.n_features_in_ = reader.integer()
            model.n_iter_ = reader.integer()
            model.n_distinct_clusters_ = reader.integer()
            model.inertia_ = reader.scalar[DType.float64]()
        reader.finish()
        if len(archive.payloads) != Int(has_initial_centers) + 2 * Int(fitted):
            raise Error("ModelSchemaError: unexpected KMeans arrays")
        if has_initial_centers:
            init.centers = _read_array[Self.dtype](archive, "init")
        model.params = KMeansParams[Self.dtype](
            n_clusters, init^, n_init^, max_iter, tol, verbose, seed, copy_x, algorithm^
        )
        if fitted:
            model.cluster_centers_ = _read_array[Self.dtype](archive, "cluster_centers_")
            model.labels_ = _read_array[DType.int64](archive, "labels_")
            model._state.record_fit(model.labels_.size, model.n_features_in_)
        _validate_fit(model)
        return model^
