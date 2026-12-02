"""Lifecycle contracts for Normalizer, Binarizer and KernelCenterer."""
from numojo import NDArray, Shape, full, zeros
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.metadata_routing import TransformOutputCopyRequestProvider
from moxie.preprocessing import (
    Preprocessor, Normalizer, Binarizer, KernelCenterer, binarize, normalize,
)
from moxie.preprocessing._simple import (
    normalize_inplace, normalize_with_norms, binarize_inplace,
)


def generic_transform[P: Preprocessor](model: P, X: P.Input) raises -> P.Transformed:
    # Compile-time trait conformance plus generic dispatch.
    return model.transform(X)


def generic_fit_transform_table[P: LabeledTransformer](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.LabeledOutput:
    return model.fit_transform_table(X, y)


def matrix(rows: Int, cols: Int, start: Float64 = 0) raises -> NDArray[DType.float64]:
    var x = zeros[DType.float64](Shape(rows, cols))
    for k in range(rows * cols):
        x.unsafe_set(k, start + Float64(k) - 2.5)
    return x^


def test_normalizer() raises:
    var model = Normalizer("l1", copy=False)
    var params = model.get_params()
    assert_equal(params.norm, "l1")
    assert_false(params.copy_input)
    var X = matrix(3, 2)
    # Stateless: transform works before fit and is "fitted" for check_is_fitted.
    assert_true(model.__sklearn_is_fitted__())
    var unfitted = model.transform(X)
    _ = model.fit(X)
    var out = generic_transform(model, X)
    assert_equal(out.item(0, 0), unfitted.item(0, 0))
    assert_equal(model.n_features_in_, 2)
    with assert_raises(contains="features"):
        _ = model.transform(matrix(2, 3))
    var copy = clone(model)
    assert_equal(copy.norm, "l1")
    assert_equal(copy.n_features_in_, 0)
    _ = model.set_params(norm="l3")
    with assert_raises(contains="'norm' parameter"):
        _ = model.fit(X)
    _ = model.set_params(NormalizerParamsLike())
    assert_equal(model.norm, "max")
    with assert_raises(contains="output must be 'default' or 'table'"):
        _ = model.set_output(transform="pandas")
    _ = model.set_output(transform="default")
    var names: List[String] = ["a", "b"]
    _ = model.fit_named(X, names)
    assert_equal(model.get_feature_names_out()[1], "b")
    with assert_raises(contains="not equal"):
        var other: List[String] = ["a", "c"]
        _ = model.get_feature_names_out(other^)
    _ = model.fit(X)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.get_feature_names_out()[0], "x0")
    var inplace = X.copy()
    model.transform_inplace(inplace)
    var expected = model.transform(X)
    for k in range(6):
        assert_equal(inplace.unsafe_get(k), expected.unsafe_get(k))
    # The borrowed input is unchanged by copying transforms.
    assert_equal(X.item(0, 0), -2.5)


def NormalizerParamsLike() -> Normalizer[DType.float64].Params:
    return Normalizer[DType.float64].Params("max", True)


def test_binarizer() raises:
    var model = Binarizer[DType.float32](threshold=0.5)
    var X = full[DType.float32](Shape(2, 2), 0.5)
    X.unsafe_set(3, 0.75)
    var out = model.fit_transform(X)
    assert_equal(out.item(0, 0), 0)
    assert_equal(out.item(1, 1), 1)
    var nan = X.copy()
    nan.unsafe_set(0, Float32(Float64("nan")))
    with assert_raises(contains="NaN"):
        _ = model.transform(nan)
    binarize_inplace(X, threshold=0.6)
    assert_equal(X.item(1, 1), 1)
    assert_equal(X.item(0, 0), 0)
    var cloned = clone(model)
    assert_equal(cloned.threshold, 0.5)
    _ = model.set_params(copy=False)
    assert_false(model.get_params().copy_input)


def test_kernel_centerer() raises:
    var K = matrix(3, 3)
    var model = KernelCenterer()
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(K)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_feature_names_out()
    _ = model.fit(K)
    var centered = generic_transform(model, K)
    assert_equal(model.n_features_in_, 3)
    var total = Float64(0)
    for k in range(9):
        total += centered.unsafe_get(k)
    assert_true(abs(total) < 1e-12)
    assert_equal(model.get_feature_names_out()[2], "kernelcenterer2")
    with assert_raises(contains="features"):
        _ = model.transform(matrix(3, 2))
    with assert_raises(contains="square"):
        _ = model.fit(matrix(2, 3))
    # A failed fit leaves earlier learned state intact.
    assert_equal(model.n_features_in_, 3)
    var refit = clone(model)
    assert_false(refit.__sklearn_is_fitted__())


def test_functions() raises:
    var X = matrix(2, 3)
    var vector = zeros[DType.float64](Shape(3))
    with assert_raises(contains="2D"):
        _ = normalize(vector)
    var runtime_flag = X.shape[0] == 2
    with assert_raises(contains="normalize[return_norm=True]"):
        _ = normalize(X, return_norm=runtime_flag)
    with assert_raises(contains="2D"):
        _ = normalize[return_norm=True](vector)
    with assert_raises(contains="'axis' parameter"):
        _ = normalize[return_norm=True](X, axis=2)
    var copy = X.copy()
    normalize_inplace(copy, "max", axis=0)
    var expected = normalize(X, "max", axis=0)
    var explicit_array = normalize[DType.float64, return_norm=False](X, "max", axis=0)
    var legacy_array = normalize[DType.float64](X, "max", axis=0, return_norm=False)
    var result = normalize[return_norm=True](X, "max", axis=0, copy=False)
    var helper = normalize_with_norms(X, "max", axis=0)
    for k in range(6):
        assert_equal(copy.unsafe_get(k), expected.unsafe_get(k))
        assert_equal(explicit_array.unsafe_get(k), expected.unsafe_get(k))
        assert_equal(legacy_array.unsafe_get(k), expected.unsafe_get(k))
        assert_equal(result[0].unsafe_get(k), expected.unsafe_get(k))
        assert_equal(X.unsafe_get(k), Float64(k) - 2.5)
    for col in range(3):
        assert_equal(result[1].unsafe_get(col), helper[1].unsafe_get(col))
    var empty = zeros[DType.float64](Shape(0, 2))
    assert_equal(binarize(empty).shape[0], 0)


def test_labeled_output() raises:
    var X = matrix(2, 2)
    var table = ColumnTable(X, ["left", "right"])
    var reordered = ColumnTable(X, ["right", "left"])
    var normalizer = Normalizer(copy=False)
    var binarizer = Binarizer(copy=False)
    var centerer = KernelCenterer()
    with assert_raises(contains="NotFittedError"):
        _ = normalizer.transform_table(X)
    with assert_raises(contains="NotFittedError"):
        _ = binarizer.transform_table(table)
    with assert_raises(contains="NotFittedError"):
        _ = centerer.transform_table(table)

    var normalized = normalizer.fit_transform_table(table)
    assert_equal(normalized.schema().names, ["left", "right"])
    assert_equal(normalized.values().item(0, 0), normalizer.transform(X).item(0, 0))
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = normalizer.transform_table(reordered)
    var cloned = clone(normalizer)
    with assert_raises(contains="NotFittedError"):
        _ = cloned.transform_table(table)
    var generated = generic_fit_transform_table(normalizer, X, None)
    assert_equal(generated.schema().names, ["x0", "x1"])
    assert_equal(normalizer.transform_table(reordered).schema().names, ["x0", "x1"])

    var binary = binarizer.fit_transform_table(table)
    assert_equal(binary.schema().names, ["left", "right"])
    assert_equal(binary.values().item(1, 1), Float64(1))
    assert_equal(table.values().item(1, 1), Float64(0.5))
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = binarizer.transform_table(reordered)

    var centered = centerer.fit_transform_table(table)
    assert_equal(centered.schema().names, ["kernelcenterer0", "kernelcenterer1"])
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = centerer.transform_table(reordered)
    var nonsquare = ColumnTable(matrix(3, 2), ["a", "b"])
    with assert_raises(contains="square"):
        _ = centerer.fit_transform_table(nonsquare)
    assert_equal(centerer.transform_table(table).schema().names, centered.schema().names)

    var mixed = table.copy()
    mixed.add_strings("text", ["one", "two"])
    with assert_raises(contains="mixed ColumnTable"):
        _ = normalizer.fit(mixed)


def fit_selected[P: ConfigurableTransformOutput](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.TransformOutput:
    _ = model.set_output(transform="table")
    return model.fit_transform_output(X, y)


def test_runtime_output_selection() raises:
    comptime Array = NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    var X = matrix(2, 2)
    var named = Table(X, ["left", "right"])
    var reordered = Table(X, ["right", "left"])
    var normalizer = Normalizer(copy=False)
    var binarizer = Binarizer(copy=False)
    var centerer = KernelCenterer()
    assert_true(normalizer.transform_output(X).isa[Array]())
    assert_true(binarizer.transform_output(named).isa[Array]())
    with assert_raises(contains="NotFittedError"):
        _ = centerer.transform_output(X)
    with assert_raises(contains="NotFittedError"):
        _ = normalizer.set_output(transform="table").transform_output(X)
    assert_equal(fit_selected(normalizer, X, None)[Table].schema().names, ["x0", "x1"])
    var fitted = normalizer.fit_transform_output(named)
    assert_equal(fitted[Table].schema().names, ["left", "right"])
    with assert_raises(contains="output must be"):
        _ = normalizer.set_output(transform="pandas")
    assert_true(normalizer.set_output().transform_output(named).isa[Table]())
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = normalizer.transform_output(reordered)
    _ = normalizer.set_output(transform="default")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = normalizer.transform_output(reordered)
    assert_true(normalizer.transform_output(named).isa[Array]())
    assert_equal(fitted[Table].schema().names, ["left", "right"])
    assert_equal(named.values().item(0, 0), -2.5)

    _ = binarizer.set_output(transform="table").fit_transform_output(named)
    var fresh_binarizer = clone(binarizer)
    assert_equal(fresh_binarizer.n_features_in_, 0)
    assert_true(fresh_binarizer.fit_transform_output(named).isa[Table]())
    assert_equal(binarizer.fit_transform(X).item(0, 0), 0)
    assert_true(binarizer.transform_output(X).isa[Table]())

    _ = centerer.set_output(transform="table").fit_transform_output(named)
    var fresh_centerer = clone(centerer)
    assert_false(fresh_centerer.__sklearn_is_fitted__())
    assert_true(fresh_centerer.fit_transform_output(named).isa[Table]())
    var mixed = named.copy()
    mixed.add_strings("text", ["one", "two"])
    with assert_raises(contains="mixed ColumnTable"):
        _ = centerer.fit_transform_output(mixed)
    assert_true(centerer.transform_output(named).isa[Table]())


def check_copy_request[P: TransformOutputCopyRequestProvider](model: P) raises:
    var supplied: Dict[String, Bool] = {"copy": False}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.get_transform_request().route(supplied)


def test_copy_requests() raises:
    var X = matrix(2, 2)
    var normalizer = Normalizer()
    var binarizer = Binarizer()
    var centerer = KernelCenterer()
    check_copy_request(normalizer)
    check_copy_request(binarizer)
    check_copy_request(centerer)

    _ = normalizer.set_transform_request(copy="normalize_copy").set_output(transform="table")
    _ = normalizer.set_transform_request().fit(X)
    var snapshot = normalizer.get_transform_request()
    var cloned = clone(normalizer)
    assert_equal(cloned.n_features_in_, 0)
    assert_equal(cloned.get_transform_request().requested_name().value(), "normalize_copy")
    _ = cloned.set_transform_request(copy=False)
    assert_false(Bool(cloned.get_transform_request().requested_name()))
    var resolved = snapshot.route({"normalize_copy": False})
    assert_true(Bool(resolved))
    assert_false(resolved.value())
    var table = normalizer.transform_table(X, copy=resolved)
    assert_equal(table.schema().names, ["x0", "x1"])
    assert_equal(table.values().item(0, 0), normalizer.transform(X).item(0, 0))
    var selected = normalizer.transform_output(X, copy=resolved)
    assert_true(selected.isa[ColumnTable[DType.float64]]())
    assert_equal(X.item(0, 0), -2.5)

    with assert_raises(contains="ASCII identifier"):
        _ = normalizer.set_transform_request(copy="invalid alias")
    assert_equal(normalizer.get_transform_request().requested_name().value(), "normalize_copy")
    _ = normalizer.set_transform_request(copy=None)
    assert_equal(snapshot.requested_name().value(), "normalize_copy")
    check_copy_request(normalizer)

    _ = binarizer.set_transform_request(copy=True)
    var binary_copy = binarizer.get_transform_request().route({"copy": False})
    var binary = binarizer.transform_output(X, copy=binary_copy)
    var owned = binary[NDArray[DType.float64]].view()
    owned.unsafe_set(0, 99)
    assert_equal(X.item(0, 0), -2.5)

    _ = centerer.set_transform_request(copy="kernel_copy").fit(X)
    var fresh_centerer = clone(centerer)
    assert_false(fresh_centerer.__sklearn_is_fitted__())
    assert_equal(fresh_centerer.get_transform_request().requested_name().value(), "kernel_copy")
    var kernel_copy = centerer.get_transform_request().route({"kernel_copy": False})
    var centered = centerer.transform(X, copy=kernel_copy)
    assert_equal(centered.item(0, 0), centerer.transform(X, copy=False).item(0, 0))


def main() raises:
    test_normalizer()
    test_binarizer()
    test_kernel_centerer()
    test_functions()
    test_labeled_output()
    test_runtime_output_selection()
    test_copy_requests()
    print("PASS simple estimator lifecycle contracts")
