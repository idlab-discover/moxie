"""Experimental native persistence for dense BernoulliRBM."""

from std.math import isfinite
from numojo import NDArray, Shape, zeros

from moxie.utils._random import RandomState
from moxie.neural_network._rbm import BernoulliRBM
from moxie.serialization import BinaryReader, BinaryWriter, ModelArchive, ModelSchema, dtype_code


def _check_layout[dtype: DType](model: BernoulliRBM[dtype]) raises:
    var fitted = model.__sklearn_is_fitted__()
    if model.components_.ndim != 2 or model.h_samples_.ndim != 2:
        raise Error("ModelSchemaError: invalid RBM matrix rank")
    if model.intercept_hidden_.ndim != 1 or model.intercept_visible_.ndim != 1:
        raise Error("ModelSchemaError: invalid RBM intercept rank")

    var hidden = model.components_.shape[0]
    var visible = model.n_features_in_
    var particles = model.h_samples_.shape[0]
    if (
        model.components_.shape[1] != visible
        or model.intercept_hidden_.shape[0] != hidden
        or model.intercept_visible_.shape[0] != visible
        or model.h_samples_.shape[1] != hidden
    ):
        raise Error("ModelSchemaError: inconsistent RBM learned shapes")

    if fitted:
        if hidden <= 0 or visible <= 0 or particles <= 0:
            raise Error("ModelSchemaError: fitted RBM dimensions must be positive")
    elif hidden != 0 or visible != 0 or particles != 0 or model._has_rng:
        raise Error("ModelSchemaError: unfitted RBM has learned state")


def _check_value[dtype: DType](value: Scalar[dtype], name: String, binary: Bool) raises:
    if not isfinite(value):
        raise Error("ModelSchemaError: nonfinite RBM array " + name)
    if binary and value != 0 and value != 1:
        raise Error("ModelSchemaError: RBM fantasy particles must be binary")


def _write_array[dtype: DType](
    mut archive: ModelArchive, name: String, array: NDArray[dtype]
) raises:
    var shape: List[Int] = [array.shape[0]]
    if array.ndim == 2:
        shape.append(array.shape[1])
    var values = array.tolist()
    var binary = name == "h_samples_"
    for value in values:
        _check_value(value, name, binary)
    archive.add_array[dtype](name, shape, values)


def _read_array[dtype: DType](
    archive: ModelArchive, name: String, rank: Int
) raises -> NDArray[dtype]:
    var payload = archive.array(name)
    if len(payload.shape) != rank:
        raise Error("ModelSchemaError: invalid RBM rank for " + name)
    var values = payload.values[dtype]()
    var array = zeros[dtype](Shape(payload.shape))
    var binary = name == "h_samples_"
    for i in range(len(values)):
        _check_value(values[i], name, binary)
        array.unsafe_set(i, values[i])
    return array^


struct BernoulliRBMSchema[dtype: DType = DType.float64](ModelSchema):
    """Version 1 state for fitted and unfitted Float32 and Float64 RBMs."""

    comptime Model = BernoulliRBM[Self.dtype]
    comptime TypeId = "moxie.neural_network.BernoulliRBM"
    comptime StateVersion = 1

    @staticmethod
    def encode(model: Self.Model) raises -> ModelArchive:
        model._validate_params()
        _check_layout(model)
        var writer = BinaryWriter()
        writer.uint(UInt64(dtype_code[Self.dtype]()))
        writer.integer(model.n_components)
        writer.scalar[DType.float64](model.learning_rate)
        writer.integer(model.batch_size)
        writer.integer(model.n_iter)
        writer.integer(model.verbose)
        writer.boolean(Bool(model.random_state))
        if model.random_state:
            writer.integer(model.random_state.or_else(0))
        writer.boolean(model.__sklearn_is_fitted__())
        writer.integer(model.n_features_in_)
        writer.boolean(model._has_rng)

        var archive = ModelArchive(Self.TypeId, Self.StateVersion)
        if model.__sklearn_is_fitted__():
            _write_array(archive, "components_", model.components_)
            _write_array(archive, "intercept_hidden_", model.intercept_hidden_)
            _write_array(archive, "intercept_visible_", model.intercept_visible_)
            _write_array(archive, "h_samples_", model.h_samples_)
        if model._has_rng:
            writer.integer(model._rng.state_position())
            writer.boolean(model._rng.has_gauss())
            writer.scalar[DType.float64](model._rng.cached_gauss())
            var words = List[UInt32](capacity=624)
            for i in range(624):
                words.append(model._rng.state_word(i))
            var key_shape: List[Int] = [624]
            archive.add_array[DType.uint32]("rng_words", key_shape, words)
        archive.manifest = writer^.finish()
        return archive^

    @staticmethod
    def decode(archive: ModelArchive) raises -> Self.Model:
        archive.expect(Self.TypeId, Self.StateVersion)
        archive.validate()

        var reader = BinaryReader(Span(archive.manifest))
        if reader.uint() != UInt64(dtype_code[Self.dtype]()):
            raise Error("ModelSchemaError: RBM dtype mismatch")
        var n_components = reader.integer()
        var learning_rate = reader.scalar[DType.float64]()
        var batch_size = reader.integer()
        var n_iter = reader.integer()
        var verbose = reader.integer()
        var seed: Optional[Int] = None
        if reader.boolean():
            seed = reader.integer()

        var model = Self.Model(
            n_components, learning_rate=learning_rate, batch_size=batch_size,
            n_iter=n_iter, verbose=verbose, random_state=seed,
        )
        model._validate_params()
        model._fitted = reader.boolean()
        model.n_features_in_ = reader.integer()
        model._has_rng = reader.boolean()
        var array_count = (4 if model._fitted else 0) + Int(model._has_rng)
        if len(archive.payloads) != array_count or (model._has_rng and not model._fitted):
            raise Error("ModelSchemaError: unexpected RBM payload count or RNG state")

        if model._has_rng:
            var position = reader.integer()
            var has_gauss = reader.boolean()
            var cached_gauss = reader.scalar[DType.float64]()
            var rng_words = archive.array("rng_words")
            if rng_words.shape != [624]:
                raise Error("ModelSchemaError: invalid RBM RNG array shape")
            model._rng = RandomState(
                state_words=rng_words.values[DType.uint32](), position=position,
                has_gauss=has_gauss, cached_gauss=cached_gauss,
            )
        reader.finish()

        if model._fitted:
            model.components_ = _read_array[Self.dtype](archive, "components_", 2)
            model.intercept_hidden_ = _read_array[Self.dtype](archive, "intercept_hidden_", 1)
            model.intercept_visible_ = _read_array[Self.dtype](archive, "intercept_visible_", 1)
            model.h_samples_ = _read_array[Self.dtype](archive, "h_samples_", 2)
        _check_layout(model)
        return model^
