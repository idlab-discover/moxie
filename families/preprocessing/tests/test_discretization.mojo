"""Lifecycle contracts for KBinsDiscretizer."""
from numojo import NDArray, Shape, zeros
from std.math import isnan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose._table import ColumnTable
from moxie.utils._random import RandomState
from moxie.preprocessing import Preprocessor, KBinsDiscretizer
from moxie.preprocessing._discretization import KBinsDiscretizerParams


def generic_transform[P: Preprocessor](model: P, X: P.Input) raises -> P.Transformed:
    # Compile-time trait conformance plus generic dispatch.
    return model.transform(X)


def generic_fit_transform_table[P: LabeledTransformer](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.LabeledOutput:
    return model.fit_transform_table(X, y)


def data(rows: Int, cols: Int) raises -> NDArray[DType.float64]:
    var x = zeros[DType.float64](Shape(rows, cols))
    for i in range(rows):
        for j in range(cols):
            x.unsafe_set(i * cols + j, Float64((i * 7 + j * 3) % 11) - 2.5 * Float64(j))
    return x^


def test_params_and_clone() raises:
    var model = KBinsDiscretizer(3, encode="ordinal", strategy="uniform", subsample=None, random_state=4)
    var params = model.get_params()
    assert_equal(params.n_bins, 3)
    assert_equal(params.encode, "ordinal")
    assert_false(Bool(params.subsample))
    assert_equal(params.random_state.value(), 4)
    _ = model.set_params(n_bins=6, quantile_method=String("linear"), subsample=Optional[Optional[Int]](Optional[Int](50)))
    assert_equal(model.n_bins, 6)
    assert_equal(model.subsample.value(), 50)
    _ = model.set_params(subsample=Optional[Optional[Int]](Optional[Int](None)))
    assert_false(Bool(model.subsample))
    var per_feature: List[Int] = [2, 4]
    _ = model.set_params(per_feature)
    assert_equal(model.get_params().n_bins_per_feature.value()[1], 4)
    _ = model.fit(data(12, 2))
    assert_true(model.__sklearn_is_fitted__())
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.n_bins_per_feature.value()[0], 2)
    assert_equal(fresh.strategy, "uniform")
    assert_equal(fresh.n_bins_.size, 0)
    _ = fresh.set_params(KBinsDiscretizerParams(5, None, "onehot-dense", "kmeans", "inverted_cdf", Optional[Int](10), None))
    assert_equal(fresh.encode, "onehot-dense")
    assert_false(Bool(fresh.n_bins_per_feature))
    with assert_raises(contains="output must be"):
        _ = model.set_output(transform=String("pandas"))


def test_fit_request() raises:
    var model = KBinsDiscretizer(3, encode="ordinal", strategy="uniform")
    assert_false(model.get_metadata_routing().requested_name())
    _ = model.set_fit_request(sample_weight="bin_weight").set_fit_request()
    var snapshot = model.get_metadata_routing()
    _ = model.fit(data(8, 2)).fit(data(12, 2))
    assert_equal(model.get_metadata_routing().requested_name().value(), "bin_weight")
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="ASCII identifier"):
        _ = model.set_fit_request(sample_weight="bad alias")
    assert_equal(model.get_metadata_routing().requested_name().value(), "bin_weight")
    _ = model.set_fit_request(sample_weight=True)
    assert_equal(model.get_metadata_routing().requested_name().value(), "sample_weight")
    _ = model.set_fit_request(sample_weight=False)
    assert_false(model.get_metadata_routing().requested_name())
    _ = model.set_fit_request(sample_weight=None)
    assert_true(model.get_metadata_routing().value().isa[NoneType]())
    assert_equal(snapshot.requested_name().value(), "bin_weight")
    assert_equal(fresh.get_metadata_routing().requested_name().value(), "bin_weight")


def test_defaults_and_sparse() raises:
    var model = KBinsDiscretizer()
    assert_equal(model.n_bins, 5)
    assert_equal(model.encode, "onehot")
    assert_equal(model.strategy, "quantile")
    assert_equal(model.quantile_method, "averaged_inverted_cdf")
    assert_equal(model.subsample.value(), 200000)
    # sklearn's default encode='onehot' returns a sparse matrix: deferred.
    with assert_raises(contains="sparse"):
        _ = model.fit(data(10, 2))
    assert_false(model.__sklearn_is_fitted__())


def test_unfitted_and_validation() raises:
    var model = KBinsDiscretizer(3, encode="ordinal")
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(data(4, 2))
    with assert_raises(contains="NotFittedError"):
        _ = model.inverse_transform(data(4, 2))
    with assert_raises(contains="NotFittedError"):
        _ = model.get_feature_names_out()
    _ = model.set_params(strategy=String("median"))
    with assert_raises(contains="'strategy' parameter"):
        _ = model.fit(data(6, 2))
    _ = model.set_params(strategy=String("quantile"), n_bins=1)
    with assert_raises(contains="'n_bins' parameter"):
        _ = model.fit(data(6, 2))
    var bad: List[Int] = [3, 1]
    _ = model.set_params(bad)
    with assert_raises(contains="indices 1."):
        _ = model.fit(data(6, 2))
    _ = model.set_params(n_bins=3, random_state=Optional[Optional[Int]](Optional[Int](-2)))
    with assert_raises(contains="'random_state' parameter"):
        _ = model.fit(data(6, 2))


def test_refit_and_failed_fit_keep_state() raises:
    var model = KBinsDiscretizer(3, encode="onehot-dense", strategy="uniform")
    var names: List[String] = ["a", "b", "c"]
    _ = model.fit_named(data(9, 3), names)
    assert_equal(model.get_feature_names_out()[0], "a_0.0")
    assert_equal(len(model.get_feature_names_out()), 9)
    # A failing fit (kmeans with too few samples) leaves the fitted state intact.
    _ = model.set_params(strategy=String("kmeans"), n_bins=5)
    with assert_raises(contains="n_samples=3 should be >= n_clusters=5"):
        _ = model.fit(data(3, 2))
    assert_equal(model.n_features_in_, 3)
    assert_equal(model.feature_names_in_.value()[2], "c")
    # A successful refit replaces everything, including the names.
    _ = model.set_params(strategy=String("uniform"), n_bins=4)
    _ = model.fit(data(8, 2))
    assert_equal(model.n_features_in_, 2)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(len(model.bin_edges_), 2)
    assert_equal(model.get_feature_names_out()[4], "x1_0.0")
    with assert_raises(contains="X has 3 features, but KBinsDiscretizer is expecting 2 features as input."):
        _ = model.transform(data(4, 3))
    var Z = generic_transform(model, data(8, 2))
    assert_equal(Z.shape[1], 8)


def test_dtypes_and_constant_feature() raises:
    var X = zeros[DType.float32](Shape(6, 2))
    for i in range(6):
        X.unsafe_set(i * 2, 1.5)
        X.unsafe_set(i * 2 + 1, Float32(i))
    var model = KBinsDiscretizer[DType.float32, DType.float64](3, encode="ordinal", strategy="quantile")
    var Z = model.fit_transform(X)
    assert_equal(Z.shape[1], 2)
    # Constant feature: one bin with edges [-inf, inf]; its inverse is NaN.
    assert_equal(Int(model.n_bins_.unsafe_get(0)), 1)
    assert_true(model.bin_edges_[0].unsafe_get(0) < -1e308)
    var back = model.inverse_transform(Z)
    assert_true(isnan(back.unsafe_get(0)))
    var back32 = model.inverse_transform(zeros[DType.float32](Shape(2, 2)))  # any float dtype
    assert_true(isnan(back32.unsafe_get(0)))
    with assert_raises(contains="IndexError"):
        var codes = zeros[DType.float64](Shape(1, 2))
        codes.unsafe_set(1, 7)
        _ = model.inverse_transform(codes)


def test_random_state() raises:
    var X = data(40, 2)
    # Integer seeds reseed every fit; a borrowed RandomState advances.
    var seeded = KBinsDiscretizer(4, encode="ordinal", subsample=15, random_state=3)
    _ = seeded.fit(X)
    var rng = RandomState(3)
    var borrowed = KBinsDiscretizer(4, encode="ordinal", subsample=15, random_state=99)
    _ = borrowed.fit(X, rng)
    for j in range(2):
        for k in range(seeded.bin_edges_[j].size):
            assert_equal(seeded.bin_edges_[j].unsafe_get(k), borrowed.bin_edges_[j].unsafe_get(k))
    # random_state=None draws from the process default stream.
    var unseeded = KBinsDiscretizer(4, encode="ordinal", subsample=15)
    _ = unseeded.fit(X)
    assert_equal(unseeded.n_bins_.size, 2)


def test_fit_warning_lifecycle() raises:
    var model = KBinsDiscretizer(5, encode="ordinal")
    assert_equal(len(model.fit_warnings), 0)

    var X = zeros[DType.float64](Shape(6, 2))
    X.unsafe_set(10, 1)
    _ = model.fit_transform(X)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].category, "UserWarning")
    assert_equal(
        model.fit_warnings[0].message,
        "Bins whose width are too small (i.e., <= 1e-8) in feature 0 are removed. Consider decreasing the number of bins.",
    )
    assert_equal(model.fit_warnings[1].category, "UserWarning")
    assert_equal(
        model.fit_warnings[1].message, "Feature 1 is constant and will be replaced with 0."
    )
    var fitted_copy = model.copy()
    var fresh = clone(model)
    assert_equal(len(fresh.fit_warnings), 0)

    # The first column is constant, but a later feature fails before commit.
    var too_few = zeros[DType.float64](Shape(2, 2))
    too_few.unsafe_set(3, 1)
    _ = model.set_params(strategy=String("kmeans"))
    with assert_raises(contains="n_samples=2 should be >= n_clusters=5"):
        _ = model.fit(too_few)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].message, fitted_copy.fit_warnings[0].message)
    assert_equal(model.fit_warnings[1].message, fitted_copy.fit_warnings[1].message)

    _ = model.set_params(strategy=String("uniform"))
    _ = model.fit(data(8, 2))
    assert_equal(len(model.fit_warnings), 0)
    assert_equal(len(fitted_copy.fit_warnings), 2)


def test_sample_weight() raises:
    var X = data(10, 2)
    var w = zeros[DType.float64](Shape(10))
    var model = KBinsDiscretizer(3, encode="ordinal", strategy="quantile")
    with assert_raises(contains="at least one non-zero"):
        _ = model.fit(X, sample_weight=w)
    with assert_raises(contains="sample_weight.shape == (4,), expected (10,)!"):
        _ = model.fit(X, sample_weight=zeros[DType.float64](Shape(4)))
    for i in range(10):
        w.unsafe_set(i, Float64(i % 3))
    _ = model.fit(X, sample_weight=w)
    assert_equal(model.n_bins_.size, 2)
    _ = model.fit(X, sample_weight=2.0)
    _ = model.set_params(quantile_method=String("hazen"))
    with assert_raises(contains="quantile_method should either be set to"):
        _ = model.fit(X, sample_weight=w)


def test_labeled_output() raises:
    var X = data(10, 2)
    var table = ColumnTable(X, ["a", "b"])
    var wrong_order = ColumnTable(X, ["b", "a"])
    var w = zeros[DType.float64](Shape(10))
    for i in range(10):
        w.unsafe_set(i, Float64(i + 1))
    var model = KBinsDiscretizer[DType.float64, DType.float32](
        3, encode="ordinal", strategy="uniform",
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(table)
    var generated = generic_fit_transform_table(model, X, None)
    assert_equal(generated.schema().names, List[String](["x0", "x1"]))
    assert_equal(
        model.transform_table(table).schema().names, generated.schema().names,
    )

    var fitted = model.fit_transform_table(table, sample_weight=w)
    assert_equal(fitted.schema().names, List[String](["a", "b"]))
    var fresh = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_table(X)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform_table(wrong_order)
    with assert_raises(contains="sample_weight.shape"):
        _ = model.fit(wrong_order, sample_weight=zeros[DType.float64](Shape(1)))
    assert_equal(model.transform_table(X).schema().names, fitted.schema().names)

    var mixed = table.copy()
    mixed.add_numeric("id", zeros[DType.int64](Shape(10)))
    with assert_raises(contains="mixed ColumnTable"):
        _ = model.fit(mixed)

    var fitted_copy = model.copy()
    var weighted_array = model.fit_transform_table(X, sample_weight=w)
    assert_equal(weighted_array.schema().names, generated.schema().names)
    assert_equal(fitted_copy.transform_table(table).schema().names, fitted.schema().names)
    var values = fitted.values().copy()
    _ = model.fit(data(12, 2))
    for i in range(values.size):
        assert_equal(fitted.values().unsafe_get(i), values.unsafe_get(i))

    var sparse = KBinsDiscretizer()
    with assert_raises(contains="sparse"):
        _ = sparse.fit_transform_table(table)


def fit_selected[P: ConfigurableTransformOutput](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.TransformOutput:
    return model.fit_transform_output(X, y)


def test_selected_output() raises:
    comptime Array = NDArray[DType.float32]
    comptime Table = ColumnTable[DType.float32]
    var model = KBinsDiscretizer[DType.float64, DType.float32](
        3, encode="ordinal", strategy="uniform",
    )
    var X = data(8, 2)
    var named = ColumnTable(X, ["mass", "height"])
    var reordered = ColumnTable(X, ["height", "mass"])
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_output(named)
    var default_output = fit_selected(model, X, None)
    assert_true(default_output.isa[Array]())
    var selected = model.set_output(transform="table").set_output().transform_output(X)
    assert_equal(selected[Table].schema().names, ["x0", "x1"])
    assert_equal(selected[Table].values().item(1, 0), default_output[Array].item(1, 0))

    var trained = model.fit_transform_output(named)
    assert_equal(trained[Table].schema().names, ["mass", "height"])
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.fit_transform_output(named).isa[Table]())
    _ = model.set_output(transform="default")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform_output(reordered)
    var inferred = model.transform_output(named)
    assert_equal(inferred[Array].item(1, 0), trained[Table].values().item(1, 0))
    assert_true(fresh.transform_output(named).isa[Table]())
    assert_equal(model.transform_table(named).schema().names, ["mass", "height"])


def main() raises:
    test_selected_output()
    test_params_and_clone()
    test_fit_request()
    test_defaults_and_sparse()
    test_unfitted_and_validation()
    test_refit_and_failed_fit_keep_state()
    test_dtypes_and_constant_feature()
    test_random_state()
    test_fit_warning_lifecycle()
    test_sample_weight()
    test_labeled_output()
    print("PASS discretization contracts: params, clone, sparse default, validation, refit, dtypes, random_state, fit warnings, sample_weight")
