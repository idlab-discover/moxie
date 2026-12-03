"""Lifecycle contracts for QuantileTransformer, PowerTransformer and their functions."""
from numojo import NDArray, Shape, zeros
from std.math import isnan, abs
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose import ColumnTable
from moxie.utils._random import RandomState, seed_global_random_state
from moxie.preprocessing import (
    InvertiblePreprocessor, QuantileTransformer, PowerTransformer, quantile_transform, power_transform,
)


def generic_transform[P: InvertiblePreprocessor](model: P, X: P.Input) raises -> P.Transformed:
    # Compile-time trait conformance plus generic dispatch.
    return model.transform(X)


def generic_labeled_fit[P: LabeledTransformer](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.LabeledOutput:
    return model.fit_transform_table(X, y)


def test_labeled_output() raises:
    var X = data(4, 2)
    var names: List[String] = ["mass", "height"]
    var named = ColumnTable(X, names)
    var reordered = ColumnTable(X, ["height", "mass"])
    var mixed = named.copy()
    mixed.add_strings("group", ["a", "b", "c", "d"])
    var quantile = QuantileTransformer(n_quantiles=5)
    var power = PowerTransformer()
    with assert_raises(contains="NotFittedError"):
        _ = quantile.transform_table(named)
    with assert_raises(contains="NotFittedError"):
        _ = power.transform_table(named)
    assert_equal(generic_labeled_fit(quantile, X, None).schema().names, ["x0", "x1"])
    assert_equal(generic_labeled_fit(power, X, None).schema().names, ["x0", "x1"])
    assert_equal(quantile.fit_transform_table(named).schema().names, names)
    assert_equal(power.fit_transform_table(named).schema().names, names)
    assert_equal(len(quantile.fit_warnings), 1)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = quantile.transform_table(reordered)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = power.transform_table(reordered)
    with assert_raises(contains="mixed ColumnTable"):
        _ = quantile.fit_transform_table(mixed)
    with assert_raises(contains="mixed ColumnTable"):
        _ = power.fit_transform_table(mixed)
    assert_equal(quantile.transform_table(named).schema().names, names)
    assert_equal(power.transform_table(named).schema().names, names)
    assert_equal(len(quantile.fit_warnings), 1)
    var fresh_quantile = clone(quantile)
    var fresh_power = clone(power)
    assert_equal(fresh_quantile.fit(named).get_feature_names_out(), names)
    assert_equal(fresh_power.fit(named).get_feature_names_out(), names)
    var labeled_quantile = quantile.transform_table(named)
    var labeled_power = power.transform_table(named)
    var expected_quantile = fresh_quantile.transform(named.values())
    var expected_power = fresh_power.transform(named.values())
    X.unsafe_set(0, 500)
    assert_equal(quantile.fit_transform_table(X).schema().names, ["x0", "x1"])
    assert_equal(power.fit_transform_table(X).schema().names, ["x0", "x1"])
    assert_same(labeled_quantile.values(), expected_quantile)
    assert_same(labeled_power.values(), expected_power)


def data(rows: Int, cols: Int, shift: Float64 = 0) raises -> NDArray[DType.float64]:
    var x = zeros[DType.float64](Shape(rows, cols))
    for i in range(rows):
        for j in range(cols):
            var k = Float64((i * 7 + j * 13) % rows)
            x.unsafe_set(i * cols + j, shift + 0.5 + k * k / Float64(rows) + Float64(j))
    return x^


def assert_same(a: NDArray[DType.float64], b: NDArray[DType.float64]) raises:
    assert_equal(a.size, b.size)
    for k in range(a.size):
        var x = a.unsafe_get(k)
        var y = b.unsafe_get(k)
        assert_true((isnan(x) and isnan(y)) or x == y)


def test_quantile_lifecycle() raises:
    var model = QuantileTransformer(n_quantiles=10, output_distribution="normal", random_state=3)
    var params = model.get_params()
    assert_equal(params.n_quantiles, 10)
    assert_equal(params.output_distribution, "normal")
    assert_equal(params.subsample.value(), 10000)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(data(4, 2))
    with assert_raises(contains="NotFittedError"):
        _ = model.get_feature_names_out()
    var X = data(30, 2)
    _ = model.fit(X)
    assert_equal(model.n_quantiles_, 10)
    assert_equal(model.quantiles_.shape[0], 10)
    assert_equal(model.references_.item(9), 1.0)
    var back = model.inverse_transform(generic_transform(model, X))
    for k in range(X.size):
        assert_true(abs(back.unsafe_get(k) - X.unsafe_get(k)) < 1e-9)
    # copy=False path: in place, identical to the copying transform.
    var inplace = X.copy()
    model.transform_inplace(inplace)
    assert_same(inplace, model.transform(X))
    model.inverse_transform_inplace(inplace)
    assert_same(inplace, model.inverse_transform(model.transform(X)))
    with assert_raises(contains="X has 3 features, but QuantileTransformer is expecting 2"):
        _ = model.transform(data(4, 3))
    # Repeat fit replaces learned state (feature count and quantile count).
    _ = model.set_params(n_quantiles=1000)
    _ = model.fit(data(7, 3))
    assert_equal(model.n_features_in_, 3)
    assert_equal(model.n_quantiles_, 7)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.n_quantiles, 1000)
    assert_equal(fresh.random_state.value(), 3)
    # Inner None clears an optional parameter; outer None leaves it.
    _ = model.set_params(subsample=Optional[Optional[Int]](Optional[Int](None)))
    assert_false(Bool(model.subsample))
    _ = model.set_params(n_quantiles=5)
    assert_false(Bool(model.subsample))
    var names: List[String] = ["a", "b", "c"]
    _ = model.fit_named(data(7, 3), names)
    assert_equal(model.get_feature_names_out()[2], "c")
    _ = model.fit(data(7, 3))
    assert_equal(model.get_feature_names_out()[0], "x0")
    with assert_raises(contains="output must be"):
        _ = model.set_output(transform=String("pandas"))


def test_quantile_fit_warnings() raises:
    var X = data(4, 2)
    var model = QuantileTransformer(n_quantiles=5, ignore_implicit_zeros=True)
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit_transform(X)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.n_quantiles_, 4)

    var copied = model.copy()
    var fresh = clone(model)
    assert_equal(len(fresh.fit_warnings), 0)
    assert_equal(len(copied.fit_warnings), 2)

    _ = model.set_params(n_quantiles=0, ignore_implicit_zeros=False)
    with assert_raises(contains="'n_quantiles' parameter"):
        _ = model.fit(X)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].message, copied.fit_warnings[0].message)
    assert_equal(model.fit_warnings[1].message, copied.fit_warnings[1].message)

    var rng = RandomState(7)
    _ = model.set_params(n_quantiles=5)
    _ = model.fit(X, rng)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.fit_warnings[0].message, copied.fit_warnings[0].message)
    _ = model.set_params(n_quantiles=4)
    _ = model.fit_named(X, ["a", "b"])
    assert_equal(len(model.fit_warnings), 0)
    assert_equal(len(copied.fit_warnings), 2)

    var missing = X.copy()
    for i in range(missing.size):
        missing.unsafe_set(i, Float64("nan"))
    _ = model.fit(ColumnTable(missing, ["a", "b"]))
    assert_equal(len(model.fit_warnings), 2)
    for warning in model.fit_warnings:
        assert_equal(warning.category, "RuntimeWarning")
        assert_equal(warning.message, "All-NaN slice encountered")
    _ = model.transform(X)
    assert_equal(len(model.fit_warnings), 2)
    _ = model.fit(X)
    assert_equal(len(model.fit_warnings), 0)


def test_quantile_params_and_errors() raises:
    var X = data(12, 2)
    var bad = QuantileTransformer(n_quantiles=0)
    with assert_raises(contains="'n_quantiles' parameter"):
        _ = bad.fit(X)
    bad = QuantileTransformer(output_distribution="gamma")
    with assert_raises(contains="'output_distribution' parameter"):
        _ = bad.fit(X)
    bad = QuantileTransformer(subsample=10)
    with assert_raises(contains="cannot be greater than the number of samples used"):
        _ = bad.fit(X)
    bad = QuantileTransformer(random_state=-1)
    with assert_raises(contains="'random_state' parameter"):
        _ = bad.fit(X)
    # ignore_implicit_zeros has no effect on dense input (sklearn only warns).
    var a = QuantileTransformer(n_quantiles=5, ignore_implicit_zeros=True)
    var b = QuantileTransformer(n_quantiles=5)
    assert_same(a.fit_transform(X), b.fit_transform(X))
    with assert_raises(contains="'axis' parameter"):
        _ = quantile_transform(X, axis=2)
    # A failed fit leaves the previous state intact.
    var kept = QuantileTransformer(n_quantiles=4)
    _ = kept.fit(X)
    _ = kept.set_params(n_quantiles=0)
    with assert_raises(contains="n_quantiles"):
        _ = kept.fit(data(5, 3))
    assert_equal(kept.n_features_in_, 2)


def test_quantile_random_state() raises:
    var X = data(200, 2)
    # Integer seeds reseed on every fit.
    var seeded = QuantileTransformer(n_quantiles=20, subsample=50, random_state=11)
    _ = seeded.fit(X)
    var first = seeded.quantiles_.copy()
    _ = seeded.fit(X)
    assert_same(first, seeded.quantiles_)
    # A borrowed RandomState draws the same rows as the equal integer seed, then advances.
    var rng = RandomState(11)
    var borrowed = QuantileTransformer(n_quantiles=20, subsample=50)
    _ = borrowed.fit(X, rng)
    assert_same(first, borrowed.quantiles_)
    _ = borrowed.fit(X, rng)
    var differs = False
    for k in range(first.size):
        if first.unsafe_get(k) != borrowed.quantiles_.unsafe_get(k):
            differs = True
    assert_true(differs)
    # None draws from the process default stream.
    seed_global_random_state(11)
    var default = QuantileTransformer(n_quantiles=20, subsample=50)
    _ = default.fit(X)
    assert_same(first, default.quantiles_)


def test_quantile_dtypes_and_edges() raises:
    var X32 = zeros[DType.float32](Shape(6, 1))
    for i in range(6):
        X32.unsafe_set(i, Float32(i * i))
    X32.unsafe_set(2, Float32(Float64("nan")))
    var model = QuantileTransformer[DType.float32](n_quantiles=4)
    var out = model.fit_transform(X32)
    assert_true(isnan(out.item(2, 0)))
    assert_equal(out.item(0, 0), 0)
    assert_equal(out.item(5, 0), 1)
    var single = QuantileTransformer(n_quantiles=3)
    _ = single.fit(data(1, 2))
    assert_equal(single.n_quantiles_, 1)
    var t = quantile_transform(data(5, 4), axis=1, n_quantiles=4)
    assert_equal(t.shape[0], 5)
    assert_equal(t.shape[1], 4)


def test_power_lifecycle() raises:
    var model = PowerTransformer()
    assert_equal(model.get_params().method, "yeo-johnson")
    assert_true(model.get_params().standardize)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(data(4, 2))
    var X = data(25, 2, -3.0)
    var direct = model.fit_transform(X)
    assert_equal(model.lambdas_.shape[0], 2)
    var fitted = PowerTransformer()
    _ = fitted.fit(X)
    for j in range(2):
        assert_equal(fitted.lambdas_.item(j), model.lambdas_.item(j))
    var t = fitted.transform(X)
    for k in range(t.size):
        assert_true(abs(t.unsafe_get(k) - direct.unsafe_get(k)) < 1e-12)
    var back = fitted.inverse_transform(generic_transform(fitted, X))
    for k in range(X.size):
        assert_true(abs(back.unsafe_get(k) - X.unsafe_get(k)) < 1e-9)
    var inplace = X.copy()
    fitted.transform_inplace(inplace)
    assert_same(inplace, fitted.transform(X))
    fitted.inverse_transform_inplace(inplace)
    assert_same(inplace, fitted.inverse_transform(fitted.transform(X)))
    with assert_raises(contains="X has 3 features, but PowerTransformer is expecting 2"):
        _ = fitted.transform(data(4, 3))
    _ = fitted.set_params(method="box-cox", standardize=False)
    _ = fitted.fit(data(9, 3))
    assert_equal(fitted.n_features_in_, 3)
    with assert_raises(contains="strictly positive"):
        _ = fitted.transform(data(4, 3, -10.0))
    var copy = clone(fitted)
    assert_equal(copy.method, "box-cox")
    assert_false(copy.__sklearn_is_fitted__())
    _ = fitted.set_params(method="log")
    with assert_raises(contains="'method' parameter"):
        _ = fitted.fit(data(4, 3))


def test_power_edges() raises:
    # A constant Yeo-Johnson feature gets lambda 1 and is left as is by fit_transform.
    var X = zeros[DType.float64](Shape(4, 2))
    for i in range(4):
        X.unsafe_set(i * 2, -2.0)
        X.unsafe_set(i * 2 + 1, Float64(i) + 0.5)
    var model = PowerTransformer(standardize=False)
    var out = model.fit_transform(X)
    assert_equal(model.lambdas_.item(0), 1.0)
    assert_equal(out.item(3, 0), -2.0)
    var nan_col = X.copy()
    for i in range(4):
        nan_col.unsafe_set(i * 2, Float64("nan"))
    with assert_raises(contains="not enough values to unpack"):
        _ = model.fit(nan_col)
    var box = PowerTransformer("box-cox")
    with assert_raises(contains="Column must not be all nan."):
        _ = box.fit(nan_col)
    var X32 = zeros[DType.float32](Shape(5, 1))
    for i in range(5):
        X32.unsafe_set(i, Float32(i + 1) * Float32(i + 1))
    var f = power_transform(X32, "box-cox")
    assert_equal(f.shape[0], 5)
    var p32 = PowerTransformer[DType.float32]("box-cox")
    _ = p32.fit(X32)
    var back = p32.inverse_transform(p32.transform(X32))
    for i in range(5):
        assert_true(abs(Float64(back.item(i, 0)) - Float64(X32.item(i, 0))) < 1e-3)


def fit_selected[P: ConfigurableTransformOutput](
    mut model: P, X: P.Input, y: Optional[P.Target],
) raises -> P.TransformOutput:
    return model.fit_transform_output(X, y)


def test_selected_output() raises:
    comptime Array = NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    var quantile = QuantileTransformer(n_quantiles=4)
    var power = PowerTransformer()
    var X = data(4, 2)
    var named = Table(X, ["mass", "height"])
    var reordered = Table(X, ["height", "mass"])
    with assert_raises(contains="NotFittedError"):
        _ = quantile.transform_output(named)
    with assert_raises(contains="NotFittedError"):
        _ = power.transform_output(named)
    var default_quantile = fit_selected(quantile, X, None)
    var default_power = fit_selected(power, X, None)
    var selected_quantile = quantile.set_output(transform="table").set_output().transform_output(X)
    var selected_power = power.set_output(transform="table").set_output().transform_output(X)
    assert_equal(selected_quantile[Table].schema().names, ["x0", "x1"])
    assert_equal(selected_power[Table].schema().names, ["x0", "x1"])
    assert_same(selected_quantile[Table].values(), default_quantile[Array])
    assert_same(selected_power[Table].values(), default_power[Array])

    with assert_raises(contains="output must be"):
        _ = power.set_output(transform="pandas")
    var trained_quantile = quantile.fit_transform_output(named)
    var trained_power = power.fit_transform_output(named)
    assert_equal(trained_quantile[Table].schema().names, ["mass", "height"])
    assert_equal(trained_power[Table].schema().names, ["mass", "height"])

    var fresh_quantile = clone(quantile)
    var fresh_power = clone(power)
    assert_false(fresh_quantile.__sklearn_is_fitted__())
    assert_false(fresh_power.__sklearn_is_fitted__())
    assert_true(fresh_quantile.fit_transform_output(named).isa[Table]())
    assert_true(fresh_power.fit_transform_output(named).isa[Table]())
    _ = quantile.set_output(transform="default")
    _ = power.set_output(transform="default")
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = quantile.transform_output(reordered)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = power.transform_output(reordered)
    var named_quantile = quantile.fit_transform_output(named)
    var named_power = power.fit_transform_output(named)
    assert_same(named_quantile[Array], trained_quantile[Table].values())
    assert_same(named_power[Array], trained_power[Table].values())
    assert_equal(power.get_feature_names_out(), ["mass", "height"])
    assert_true(fresh_quantile.transform_output(named).isa[Table]())
    assert_true(fresh_power.transform_output(named).isa[Table]())


def main() raises:
    test_selected_output()
    test_labeled_output()
    test_quantile_lifecycle()
    test_quantile_fit_warnings()
    test_quantile_params_and_errors()
    test_quantile_random_state()
    test_quantile_dtypes_and_edges()
    test_power_lifecycle()
    test_power_edges()
    print("PASS quantile and power transformer lifecycle contracts")
