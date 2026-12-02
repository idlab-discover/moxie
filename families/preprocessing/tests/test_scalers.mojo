"""Lifecycle contracts for StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler."""
from numojo import NDArray, Shape, zeros
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.metadata_routing import (
    FitMetadataRequestProvider,
    PartialFitMetadataRequestProvider,
)
from moxie.preprocessing import (
    InvertiblePreprocessor, OnlinePreprocessor,
    StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler,
    scale, minmax_scale, maxabs_scale, robust_scale,
)


def generic_inverse[P: InvertiblePreprocessor](model: P, Z: P.Transformed) raises -> P.Input:
    # Compile-time trait conformance plus generic dispatch.
    return model.inverse_transform(Z)


def online[P: OnlinePreprocessor]():
    # Conformance only: generic code cannot drop the trait's Optional[Target]
    # default, whose element type is not required to be destructible.
    pass


def matrix(rows: Int, cols: Int, start: Float64 = 0) raises -> NDArray[DType.float64]:
    var x = zeros[DType.float64](Shape(rows, cols))
    for k in range(rows * cols):
        x.unsafe_set(k, start + Float64(k * k) - 2.5)
    return x^


def assert_close(a: Float64, b: Float64) raises:
    assert_true(abs(a - b) <= 1e-12 * max(1.0, abs(b)), String(a) + " != " + String(b))


def test_standard_scaler() raises:
    var model = StandardScaler(with_mean=False)
    assert_false(model.get_params().with_mean)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(matrix(2, 2))
    var X = matrix(4, 2)
    _ = model.fit(X)
    assert_false(Bool(model.mean_.value().size == 0))
    var back = generic_inverse(model, model.transform(X))
    for k in range(8):
        assert_close(back.unsafe_get(k), X.unsafe_get(k))
    # A normal fit replaces learned state; partial_fit accumulates.
    _ = model.set_params(with_mean=True)
    _ = model.fit(matrix(3, 2))
    assert_equal(model.n_samples_seen_.value(), 3)
    _ = model.partial_fit(X)
    assert_equal(model.n_samples_seen_.value(), 7)
    assert_true(model.n_samples_seen_.is_scalar)
    assert_false(model.n_samples_seen_.is_integer)
    # A NaN makes counts differ by feature: sklearn's vector n_samples_seen_.
    var holes = matrix(3, 2)
    holes.unsafe_set(0, Float64("nan"))
    _ = model.fit(holes)
    assert_false(model.n_samples_seen_.is_scalar)
    assert_equal(model.n_samples_seen_.values.unsafe_get(0), 2)
    with assert_raises(contains="per-feature"):
        _ = model.n_samples_seen_.value()
    # Neither statistic: sklearn's integer count and no moments.
    var counter = StandardScaler(with_mean=False, with_std=False)
    _ = counter.fit(X)
    assert_true(counter.n_samples_seen_.is_integer)
    assert_false(Bool(counter.mean_))
    with assert_raises(contains="partial_fit"):
        _ = counter.set_params(with_std=True)
        _ = counter.partial_fit(X)
    # Scalar weights scale counts without expanding a vector.
    var weighted = StandardScaler()
    _ = weighted.fit(X, sample_weight=2.5)
    assert_equal(weighted.n_samples_seen_.value(), 10)
    with assert_raises(contains="features"):
        _ = weighted.transform(matrix(2, 3))
    var copy = clone(weighted)
    assert_false(copy.__sklearn_is_fitted__())
    assert_true(copy.with_mean)
    var inplace = X.copy()
    weighted.transform_inplace(inplace)
    var expected = weighted.transform(X)
    for k in range(8):
        assert_equal(inplace.unsafe_get(k), expected.unsafe_get(k))
    weighted.inverse_transform_inplace(inplace)
    for k in range(8):
        assert_close(inplace.unsafe_get(k), X.unsafe_get(k))
    # The borrowed input is unchanged by copying transforms.
    assert_equal(X.item(0, 0), -2.5)
    var names: List[String] = ["a", "b"]
    _ = weighted.fit_named(X, names)
    assert_equal(weighted.get_feature_names_out()[1], "b")
    _ = weighted.fit(X)
    assert_equal(weighted.get_feature_names_out()[0], "x0")


def reject_begin[dtype: DType](
    model: StandardScaler[dtype], completed: Bool, X: NDArray[dtype],
    y: Optional[NDArray[dtype]], sample_weight: Optional[NDArray[dtype]],
    scalar_weight: Optional[Float64],
) raises:
    if not completed:
        raise Error("begin hook rejected fit")


def reject_end[dtype: DType](
    model: StandardScaler[dtype], completed: Bool, X: NDArray[dtype],
    y: Optional[NDArray[dtype]], sample_weight: Optional[NDArray[dtype]],
    scalar_weight: Optional[Float64],
) raises:
    if completed:
        raise Error("end hook rejected fit")


def check_named_end[dtype: DType](
    model: StandardScaler[dtype], completed: Bool, X: NDArray[dtype],
    y: Optional[NDArray[dtype]], sample_weight: Optional[NDArray[dtype]],
    scalar_weight: Optional[Float64],
) raises:
    if completed:
        assert_equal(model.get_feature_names_out(), [String("left"), String("right")])
        raise Error("named fit committed")


def test_standard_scaler_callback_errors[dtype: DType]() raises:
    var X = zeros[dtype](Shape(3, 2))
    var model = StandardScaler[dtype]()
    _ = model.set_callbacks(reject_begin[dtype])
    var cloned = clone(model)
    _ = model.set_callbacks()
    _ = model.fit(X)
    assert_false(cloned.__sklearn_is_fitted__())
    with assert_raises(contains="begin hook rejected fit"):
        _ = cloned.fit(X)
    assert_false(cloned.__sklearn_is_fitted__())

    _ = model.set_callbacks(reject_begin[dtype])
    with assert_raises(contains="begin hook rejected fit"):
        _ = model.partial_fit(X, sample_weight=2.0)
    assert_equal(model.n_samples_seen_.value(), 3.0)
    with assert_raises(contains="begin hook rejected fit"):
        _ = model.fit(zeros[dtype](Shape(2, 1)))
    assert_equal(model.n_features_in_, 2)
    with assert_raises(contains="ValueError"):
        _ = model.fit(zeros[dtype](Shape(0, 2)))

    _ = model.set_callbacks(reject_end[dtype])
    with assert_raises(contains="end hook rejected fit"):
        _ = model.partial_fit(X, sample_weight=2.0)
    assert_equal(model.n_samples_seen_.value(), 9.0)
    _ = model.set_callbacks(check_named_end[dtype])
    var table = ColumnTable[dtype](X, ["left", "right"])
    with assert_raises(contains="named fit committed"):
        _ = model.fit_transform_table(table)


def lifecycle_error[dtype: DType, fail_at: String, cleanup: String](
    model: StandardScaler[dtype], context: StandardScaler[dtype].FitContext,
    X: NDArray[dtype], y: Optional[NDArray[dtype]],
    sample_weight: Optional[NDArray[dtype]], scalar_weight: Optional[Float64],
) raises:
    if context.phase == fail_at:
        raise Error("failed " + fail_at)
    if context.phase == "teardown":
        raise Error(cleanup)


def test_standard_scaler_lifecycle_errors[dtype: DType]() raises:
    var X = zeros[dtype](Shape(3, 2))
    var model = StandardScaler[dtype]()
    _ = model.fit(X)
    _ = model.set_lifecycle_callbacks(
        lifecycle_error[dtype, "", "first cleanup"],
        lifecycle_error[dtype, "setup", "failed setup cleanup"],
        lifecycle_error[dtype, "setup", "unreachable cleanup"],
    )
    with assert_raises(
        contains="failed setup\nCallback teardown: first cleanup\nCallback teardown: failed setup cleanup",
    ):
        _ = model.fit(zeros[dtype](Shape(3, 1)))
    assert_equal(model.n_features_in_, 2)

    _ = model.set_lifecycle_callbacks(lifecycle_error[dtype, "begin", "begin cleanup"])
    with assert_raises(contains="failed begin\nCallback teardown: begin cleanup"):
        _ = model.partial_fit(X)
    assert_equal(model.n_samples_seen_.value(), 3.0)

    _ = model.set_lifecycle_callbacks(lifecycle_error[dtype, "", "invalid weight cleanup"])
    with assert_raises(contains="ValueError"):
        _ = model.fit(zeros[dtype](Shape(0, 2)))
    var invalid_weights = zeros[dtype](Shape(2))
    with assert_raises(contains="\nCallback teardown: invalid weight cleanup"):
        _ = model.fit(X, sample_weight=invalid_weights)
    assert_equal(model.n_samples_seen_.value(), 3.0)

    _ = model.set_lifecycle_callbacks(lifecycle_error[dtype, "end", "end cleanup"])
    with assert_raises(contains="failed end\nCallback teardown: end cleanup"):
        _ = model.partial_fit(X)
    assert_equal(model.n_samples_seen_.value(), 6.0)

    _ = model.set_lifecycle_callbacks(lifecycle_error[dtype, "", "only cleanup"])
    with assert_raises(contains="only cleanup"):
        _ = model.partial_fit(X)
    assert_equal(model.n_samples_seen_.value(), 9.0)
    _ = model.set_callbacks()
    _ = model.fit(X)
    assert_equal(model.n_samples_seen_.value(), 3.0)


def test_standard_scaler_weighted_table[dtype: DType]() raises:
    var X = zeros[dtype](Shape(3, 2))
    X.unsafe_set(4, 8)
    var weights = zeros[dtype](Shape(3))
    weights.unsafe_set(0, 1)
    weights.unsafe_set(1, 1)
    weights.unsafe_set(2, 2)
    var table = ColumnTable(X, ["left", "right"])
    var model = StandardScaler[dtype]()
    _ = model.fit(table, sample_weight=weights)
    assert_equal(model.mean_.value().unsafe_get(0), 4.0)
    assert_equal(model.n_samples_seen_.value(), 4.0)
    assert_equal(model.get_feature_names_out(), ["left", "right"])

    var replacement = ColumnTable(X, ["mass", "height"])
    var invalid = zeros[dtype](Shape(2))
    with assert_raises(contains="sample_weight.shape"):
        _ = model.fit_transform_table(replacement, sample_weight=invalid)
    assert_equal(model.get_feature_names_out(), ["left", "right"])
    assert_equal(model.mean_.value().unsafe_get(0), 4.0)

    var dense = model.fit_transform(replacement, sample_weight=weights)
    assert_equal(dense.item(2, 0), Scalar[dtype](1))
    assert_equal(model.get_feature_names_out(), ["mass", "height"])
    var labeled = model.fit_transform_table(replacement, sample_weight=weights)
    assert_equal(labeled.values().item(2, 0), Scalar[dtype](1))
    assert_equal(labeled.schema().names, ["mass", "height"])
    _ = model.set_output(transform="default")
    var selected = model.fit_transform_output(table, sample_weight=weights)
    assert_true(selected.isa[NDArray[dtype]]())
    assert_equal(selected[NDArray[dtype]].item(2, 0), Scalar[dtype](1))
    assert_equal(model.get_feature_names_out(), ["left", "right"])

    _ = model.set_callbacks(check_named_end[dtype])
    with assert_raises(contains="named fit committed"):
        _ = model.fit_transform_output(table, sample_weight=weights)
    assert_equal(model.n_samples_seen_.value(), 4.0)


def test_standard_scaler_scalar_weight_table[dtype: DType]() raises:
    var X = zeros[dtype](Shape(2, 2))
    X.unsafe_set(2, 8)
    var table = ColumnTable(X, ["left", "right"])
    var replacement = ColumnTable(X, ["mass", "height"])
    var model = StandardScaler[dtype]()
    _ = model.fit(table, sample_weight=3.0)
    assert_equal(model.n_samples_seen_.value(), 6.0)
    assert_equal(model.get_feature_names_out(), ["left", "right"])

    with assert_raises(contains="scalar weight must be nonzero"):
        _ = model.fit(replacement, sample_weight=0.0)
    assert_equal(model.n_samples_seen_.value(), 6.0)
    assert_equal(model.get_feature_names_out(), ["left", "right"])

    var dense = model.fit_transform(replacement, sample_weight=2.0)
    assert_equal(dense.item(1, 0), Scalar[dtype](1))
    assert_equal(model.n_samples_seen_.value(), 4.0)
    var labeled = model.fit_transform_table(table, sample_weight=2.0)
    assert_equal(labeled.values().item(1, 0), Scalar[dtype](1))
    assert_equal(labeled.schema().names, ["left", "right"])
    var selected = model.fit_transform_output(replacement, sample_weight=2.0)
    assert_true(selected.isa[NDArray[dtype]]())
    assert_equal(selected[NDArray[dtype]].item(1, 0), Scalar[dtype](1))
    assert_equal(model.get_feature_names_out(), ["mass", "height"])

    var count_only = StandardScaler[dtype](with_mean=False, with_std=False)
    with assert_raises(contains="scalar weight must be nonzero"):
        _ = count_only.fit(table, sample_weight=0.0)
    assert_false(count_only.__sklearn_is_fitted__())
    _ = count_only.fit(table, sample_weight=2.0)
    assert_equal(count_only.n_samples_seen_.value(), 2.0)


def test_standard_scaler_partial_fit_table[dtype: DType]() raises:
    var X = zeros[dtype](Shape(2, 2))
    X.unsafe_set(2, 8)
    var weights = zeros[dtype](Shape(2))
    weights.unsafe_set(0, 1)
    weights.unsafe_set(1, 3)
    var table = ColumnTable(X, ["left", "right"])
    var model = StandardScaler[dtype]()
    _ = model.partial_fit(table)
    _ = model.partial_fit(table, sample_weight=weights)
    assert_equal(model.get_feature_names_out(), ["left", "right"])
    assert_equal(model.n_samples_seen_.value(), 6.0)

    var reordered = ColumnTable(X, ["right", "left"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.partial_fit(reordered, sample_weight=2.0)
    var invalid = zeros[dtype](Shape(1))
    with assert_raises(contains="sample_weight.shape"):
        _ = model.partial_fit(table, sample_weight=invalid)
    assert_equal(model.n_samples_seen_.value(), 6.0)
    assert_equal(model.get_feature_names_out(), ["left", "right"])

    _ = model.partial_fit(table, sample_weight=2.0)
    assert_equal(model.n_samples_seen_.value(), 10.0)
    _ = model.partial_fit(X)
    assert_equal(model.get_feature_names_out(), ["left", "right"])
    _ = model.fit(reordered)
    assert_equal(model.get_feature_names_out(), ["right", "left"])
    assert_equal(model.n_samples_seen_.value(), 2.0)

    var positional = StandardScaler[dtype]()
    _ = positional.partial_fit(X)
    _ = positional.partial_fit(table, sample_weight=weights)
    assert_equal(positional.get_feature_names_out(), ["x0", "x1"])

    var unfitted = StandardScaler[dtype]()
    with assert_raises(contains="sample_weight.shape"):
        _ = unfitted.partial_fit(table, sample_weight=invalid)
    assert_false(unfitted.__sklearn_is_fitted__())
    assert_false(Bool(unfitted.feature_names_in_))
    _ = unfitted.partial_fit(reordered, sample_weight=weights)
    assert_equal(unfitted.get_feature_names_out(), ["right", "left"])


def test_standard_scaler_requests[dtype: DType]() raises:
    def resolve_fit[P: FitMetadataRequestProvider](
        model: P, metadata: Dict[String, Float64]
    ) raises -> Optional[Float64]:
        return model.get_metadata_routing().route(metadata)

    def resolve_partial_fit[P: PartialFitMetadataRequestProvider](
        model: P, metadata: Dict[String, Float64]
    ) raises -> Optional[Float64]:
        return model.get_partial_fit_request().route(metadata)

    var model = StandardScaler[dtype]()
    var metadata: Dict[String, Float64] = {"sample_weight": 2.0, "batch_weight": 3.0}
    assert_false(model.get_metadata_routing().requested_name())
    assert_false(model.get_partial_fit_request().requested_name())
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = resolve_fit(model, metadata)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = resolve_partial_fit(model, metadata)

    _ = model.set_fit_request(sample_weight=True).set_partial_fit_request(
        sample_weight="batch_weight"
    )
    _ = model.set_fit_request()
    _ = model.set_partial_fit_request()
    with assert_raises(contains="metadata alias"):
        _ = model.set_partial_fit_request(sample_weight="bad alias")
    var snapshot = model.get_partial_fit_request()
    snapshot.set(False)
    assert_equal(resolve_fit(model, metadata).value(), 2.0)
    assert_equal(resolve_partial_fit(model, metadata).value(), 3.0)

    var X = zeros[dtype](Shape(3, 2))
    _ = model.fit(X, sample_weight=resolve_fit(model, metadata).value())
    assert_equal(model.n_samples_seen_.value(), 6.0)
    _ = model.partial_fit(X, sample_weight=resolve_partial_fit(model, metadata).value())
    assert_equal(model.n_samples_seen_.value(), 15.0)
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    assert_equal(resolve_fit(cloned, metadata).value(), 2.0)
    assert_equal(resolve_partial_fit(cloned, metadata).value(), 3.0)

    _ = cloned.set_fit_request(sample_weight=False)
    _ = cloned.set_partial_fit_request(sample_weight=None)
    assert_false(resolve_fit(cloned, metadata))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = resolve_partial_fit(cloned, metadata)
    _ = cloned.fit(X, sample_weight=2.0)
    assert_equal(cloned.n_samples_seen_.value(), 6.0)
    assert_equal(resolve_fit(model, metadata).value(), 2.0)
    assert_equal(resolve_partial_fit(model, metadata).value(), 3.0)


def test_standard_scaler_copy_requests[dtype: DType]() raises:
    var model = StandardScaler[dtype]()
    var metadata: Dict[String, Bool] = {"copy": False, "inverse_copy": True}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.get_transform_request().route(metadata)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.get_inverse_transform_request().route(metadata)

    _ = model.set_transform_request(copy=True).set_inverse_transform_request(
        copy="inverse_copy"
    )
    _ = model.set_transform_request()
    _ = model.set_inverse_transform_request()
    with assert_raises(contains="metadata alias"):
        _ = model.set_inverse_transform_request(copy="bad alias")
    var snapshot = model.get_transform_request()
    snapshot.set(False)
    var X = zeros[dtype](Shape(2, 1))
    X.unsafe_set(1, Scalar[dtype](4))
    _ = model.fit(X)
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    _ = cloned.fit(X)
    var forward = cloned.get_transform_request().route(metadata)
    var inverse = cloned.get_inverse_transform_request().route(metadata)
    assert_false(forward.value())
    assert_true(inverse.value())
    var Z = cloned.transform(X, copy=forward)
    var restored = cloned.inverse_transform(Z, copy=inverse)
    assert_equal(X.item(1, 0), Scalar[dtype](4))
    assert_equal(Z.item(1, 0), Scalar[dtype](1))
    assert_equal(restored.item(1, 0), Scalar[dtype](4))
    Z.unsafe_set(1, Scalar[dtype](2))
    assert_equal(X.item(1, 0), Scalar[dtype](4))
    assert_equal(restored.item(1, 0), Scalar[dtype](4))

    _ = cloned.set_transform_request(copy=False)
    _ = cloned.set_inverse_transform_request(copy=None)
    assert_false(cloned.get_transform_request().route(metadata))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = cloned.get_inverse_transform_request().route(metadata)
    assert_false(model.get_transform_request().route(metadata).value())
    assert_true(model.get_inverse_transform_request().route(metadata).value())


def fit_table[P: LabeledTransformer](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.LabeledOutput:
    return model.fit_transform_table(X, y)


def transform_table[P: LabeledTransformer](model: P, X: P.Input) raises -> P.LabeledOutput:
    return model.transform_table(X)


def fit_selected[P: ConfigurableTransformOutput](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.TransformOutput:
    return model.fit_transform_output(X, y)


def test_standard_scaler_selected_output[dtype: DType]() raises:
    comptime Array = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var model = StandardScaler[dtype](copy=False)
    var X = zeros[dtype](Shape(3, 2))
    X.unsafe_set(4, Scalar[dtype](6.0))
    var named = Table(X, ["mass", "height"])
    var reordered = Table(X, ["height", "mass"])
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(named)

    var default_output = fit_selected(model, X, None)
    assert_true(default_output.isa[Array]())
    var selected = model.set_output(transform="table").set_output(transform=None).transform_output(X)
    assert_equal(selected[Table].schema().names, [String("x0"), String("x1")])
    assert_equal(selected[Table].values().item(2, 0), default_output[Array].item(2, 0))
    assert_equal(model.transform(X).item(2, 0), default_output[Array].item(2, 0))
    assert_equal(X.item(2, 0), Scalar[dtype](6.0))

    with assert_raises(contains="ValueError"):
        _ = model.set_output(transform="pandas")
    var trained = model.fit_transform_output(named)
    assert_equal(trained[Table].schema().names, named.schema().names)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var cloned_output = fresh.fit_transform_output(named)
    assert_true(cloned_output.isa[Table]())

    _ = model.set_output(transform="default")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform_output(reordered)
    var inference = model.transform_output(named)
    assert_equal(inference[Array].item(2, 0), cloned_output[Table].values().item(2, 0))
    assert_true(fresh.transform_output(named).isa[Table]())
    assert_equal(model.transform_table(named).schema().names, named.schema().names)


def test_standard_scaler_labeled_output[dtype: DType]() raises:
    var model = StandardScaler[dtype]()
    var X = zeros[dtype](Shape(3, 2))
    X.unsafe_set(4, Scalar[dtype](6.0))
    X.unsafe_set(3, Scalar[dtype](3.0))
    var named = ColumnTable(X, ["mass", "height"])
    with assert_raises(contains="NotFittedError"):
        _ = transform_table(model, X)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(named)

    var labeled = fit_table(model, X, None)
    assert_equal(labeled.schema().names[0], "x0")
    assert_equal(labeled.schema().names[1], "x1")
    assert_equal(labeled.schema().dtypes[0], String(dtype))
    assert_equal(labeled.values().item(2, 0), model.transform(X).item(2, 0))
    assert_equal(model.transform_table(named).schema().names[0], "x0")

    var trained = model.fit_transform_table(named)
    var inferred = model.transform_table(named)
    assert_equal(model.feature_names_in_.value()[0], "mass")
    assert_equal(trained.schema().names[1], "height")
    assert_equal(inferred.schema().names[0], "mass")
    assert_equal(inferred.values().item(2, 0), trained.values().item(2, 0))
    X.unsafe_set(4, Scalar[dtype](9.0))
    assert_equal(named.values().item(2, 0), Scalar[dtype](6.0))
    assert_equal(inferred.values().item(2, 0), model.transform(named.values()).item(2, 0))

    var reordered = ColumnTable(X, ["height", "mass"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = model.transform_table(reordered)
    var mixed = ColumnTable(X, ["mass", "height"])
    mixed.add_strings("label", ["a", "b", "c"])
    with assert_raises(contains="mixed ColumnTable"):
        _ = model.fit_transform_table(mixed)
    assert_equal(model.get_feature_names_out()[0], "mass")

    var cloned = clone(model)
    assert_false(cloned.feature_names_in_)
    with assert_raises(contains="NotFittedError"):
        _ = transform_table(cloned, X)
    assert_equal(fit_table(model, X, None).schema().names[0], "x0")


def test_other_scaler_labeled_output[dtype: DType]() raises:
    var X = zeros[dtype](Shape(3, 2))
    X.unsafe_set(5, Scalar[dtype](6))
    var minmax = MinMaxScaler[dtype]((-1.0, 1.0), clip=True)
    var maxabs = MaxAbsScaler[dtype](clip=True)
    var robust = RobustScaler[dtype](with_scaling=False)
    assert_equal(fit_table(minmax, X, None).schema().names, ["x0", "x1"])
    assert_equal(fit_table(maxabs, X, None).schema().names, ["x0", "x1"])
    assert_equal(fit_table(robust, X, None).schema().names, ["x0", "x1"])

    var named = ColumnTable(X, ["mass", "height"])
    _ = minmax.fit(named)
    _ = maxabs.fit(named)
    _ = robust.fit(named)
    assert_equal(transform_table(minmax, X).schema().names, ["mass", "height"])
    assert_equal(transform_table(maxabs, X).schema().names, ["mass", "height"])
    assert_equal(transform_table(robust, X).schema().names, ["mass", "height"])

    X.unsafe_set(5, Scalar[dtype](12))
    var minmax_out = transform_table(minmax, X)
    var maxabs_out = transform_table(maxabs, X)
    var robust_out = transform_table(robust, X)
    X.unsafe_set(5, Scalar[dtype](24))
    assert_equal(minmax_out.values().item(2, 1), Scalar[dtype](1))
    assert_equal(maxabs_out.values().item(2, 1), Scalar[dtype](1))
    assert_equal(robust_out.values().item(2, 1), Scalar[dtype](12))

    with assert_raises(contains="NotFittedError"):
        _ = clone(minmax).transform_table(named)
    with assert_raises(contains="NotFittedError"):
        _ = clone(maxabs).transform_table(named)
    with assert_raises(contains="NotFittedError"):
        _ = clone(robust).transform_table(named)

    assert_equal(fit_table(minmax, X, None).schema().names, ["x0", "x1"])
    assert_equal(fit_table(maxabs, X, None).schema().names, ["x0", "x1"])
    assert_equal(fit_table(robust, X, None).schema().names, ["x0", "x1"])


def test_minmax_and_maxabs() raises:
    var X = matrix(4, 3)
    var mm = MinMaxScaler((-1.0, 1.0), clip=True)
    var out = mm.fit_transform(X)
    assert_equal(out.item(0, 0), -1)
    assert_equal(out.item(3, 0), 1)
    assert_equal(mm.n_samples_seen_, 4)
    _ = mm.partial_fit(matrix(2, 3, 100))
    assert_equal(mm.n_samples_seen_, 6)
    # clip bounds transforms of out-of-range data.
    var far = mm.transform(matrix(1, 3, 1e6))
    assert_equal(far.item(0, 0), 1)
    _ = mm.set_params(feature_range=(2.0, 1.0))
    with assert_raises(contains="feature range"):
        _ = mm.fit(X)
    var cloned = clone(mm)
    assert_equal(cloned.feature_range[0], 2)
    assert_false(cloned.__sklearn_is_fitted__())
    var ma = MaxAbsScaler[DType.float32]()
    var X32 = zeros[DType.float32](Shape(2, 2))
    X32.unsafe_set(0, -4)
    X32.unsafe_set(3, 2)
    _ = ma.fit(X32)
    assert_equal(ma.max_abs_.unsafe_get(0), 4)
    assert_equal(ma.scale_.unsafe_get(1), 2)
    var t = ma.transform(X32)
    assert_equal(t.item(0, 0), -1)
    var row = zeros[DType.float32](Shape(1, 2))
    _ = ma.fit(row)
    assert_equal(ma.n_samples_seen_, 1)
    # All-zero features are scaled by 1, never divided by zero.
    assert_equal(ma.scale_.unsafe_get(0), 1)


def test_robust_scaler() raises:
    var X = matrix(5, 2)
    var model = RobustScaler(with_scaling=False)
    _ = model.fit(X)
    assert_false(Bool(model.scale_))
    assert_equal(model.center_.value().unsafe_get(0), X.item(2, 0))
    var back = generic_inverse(model, model.transform(X))
    assert_close(back.item(4, 1), X.item(4, 1))
    _ = model.set_params(quantile_range=(80.0, 20.0))
    with assert_raises(contains="quantile range"):
        _ = model.fit(X)
    # The failed fit kept earlier learned state.
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(clone(model).quantile_range[0], 80)


def test_functions() raises:
    var X = matrix(3, 2)
    var vector = zeros[DType.float64](Shape(3))
    with assert_raises(contains="axis 1"):
        _ = scale(vector, axis=1)
    with assert_raises(contains="'axis' parameter"):
        _ = maxabs_scale(X, axis=2)
    assert_equal(minmax_scale(vector, axis=1).ndim, 1)
    var rows = robust_scale(X, axis=1)
    assert_equal(rows.shape[0], 3)
    assert_equal(rows.shape[1], 2)
    var columns = scale(X)
    var total = Float64(0)
    for i in range(3):
        total += columns.item(i, 0)
    assert_true(abs(total) < 1e-12)


def main() raises:
    online[StandardScaler[DType.float64]]()
    online[MinMaxScaler[DType.float32]]()
    online[MaxAbsScaler[DType.float64]]()
    test_standard_scaler()
    test_standard_scaler_callback_errors[DType.float32]()
    test_standard_scaler_callback_errors[DType.float64]()
    test_standard_scaler_lifecycle_errors[DType.float32]()
    test_standard_scaler_lifecycle_errors[DType.float64]()
    test_standard_scaler_weighted_table[DType.float32]()
    test_standard_scaler_weighted_table[DType.float64]()
    test_standard_scaler_scalar_weight_table[DType.float32]()
    test_standard_scaler_scalar_weight_table[DType.float64]()
    test_standard_scaler_partial_fit_table[DType.float32]()
    test_standard_scaler_partial_fit_table[DType.float64]()
    test_standard_scaler_requests[DType.float32]()
    test_standard_scaler_requests[DType.float64]()
    test_standard_scaler_copy_requests[DType.float32]()
    test_standard_scaler_copy_requests[DType.float64]()
    test_standard_scaler_labeled_output[DType.float32]()
    test_standard_scaler_labeled_output[DType.float64]()
    test_standard_scaler_selected_output[DType.float32]()
    test_standard_scaler_selected_output[DType.float64]()
    test_other_scaler_labeled_output[DType.float32]()
    test_other_scaler_labeled_output[DType.float64]()
    test_minmax_and_maxabs()
    test_robust_scaler()
    test_functions()
    print("PASS scaler lifecycle contracts")
