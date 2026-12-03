"""FastICA lifecycle, ownership, invalid settings and dtype contracts."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.math import abs, sin
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.decomposition import FastICA, fastica
from moxie.decomposition._fastica import WhitenOption


def mixed[dtype: DType](n: Int) raises -> NDArray[dtype]:
    """Two sources (sine, sawtooth) mixed into three observed channels."""
    var x = zeros[dtype](Shape(n, 3))
    for i in range(n):
        var s1 = sin(Float64(i) * 0.3)
        var s2 = Float64(i % 7) / 3.5 - 1
        x.unsafe_set(i * 3, Scalar[dtype](s1 + 0.5 * s2))
        x.unsafe_set(i * 3 + 1, Scalar[dtype](0.3 * s1 - s2))
        x.unsafe_set(i * 3 + 2, Scalar[dtype](0.8 * s1 + 0.2 * s2 + 0.01 * Float64(i % 3)))
    return x^


def rejects[dtype: DType](var model: FastICA[dtype], x: NDArray[dtype]) raises:
    with assert_raises(): model.fit(x)


def check_warnings[dtype: DType]() raises:
    var x = mixed[dtype](60)
    var model = FastICA[dtype](4, max_iter=1, tol=0, random_state=0)
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit(x)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].category, "UserWarning")
    assert_equal(model.fit_warnings[0].message, "n_components is too large: it will be set to 3")
    assert_equal(model.fit_warnings[1].category, "ConvergenceWarning")
    assert_equal(len(clone(model).fit_warnings), 0)

    var bad_weights = zeros[DType.float64](Shape(1, 1))
    model.w_init = bad_weights^
    with assert_raises(contains="w_init has invalid shape"):
        _ = model.fit_transform(x)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[1].category, "ConvergenceWarning")

    model.w_init = None
    model.n_components = 3
    model.tol = 2
    _ = model.fit_transform(x)
    assert_equal(model.n_iter_, 1)
    assert_equal(len(model.fit_warnings), 0)


def check[dtype: DType]() raises:
    var x = mixed[dtype](60)
    var model = FastICA[dtype](2, random_state=0)
    with assert_raises(): _ = model.transform(x)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_inplace(x)
    var s = model.fit_transform(x)
    assert_equal(s.shape[0], 60)
    assert_equal(s.shape[1], 2)
    assert_equal(model.components_.value().shape[1], 3)
    assert_equal(model.mixing_.value().shape[0], 3)
    assert_equal(model.whitening_.value().shape[0], 2)
    assert_true(model.n_iter_ >= 1)
    assert_equal(model.get_feature_names_out()[0], "fastica0")
    # unit-variance sources have unit standard deviation.
    for j in range(2):
        var total: Float64 = 0
        var squares: Float64 = 0
        for i in range(60):
            total += Float64(s.unsafe_get(i * 2 + j))
        for i in range(60):
            squares += (Float64(s.unsafe_get(i * 2 + j)) - total / 60) ** 2
        assert_true(abs(squares / 60 - 1) < 1e-3)
    # Seeded refits are identical; state does not alias the input.
    var first = model.components_.value().unsafe_get(0)
    model.fit(x)
    assert_equal(model.components_.value().unsafe_get(0), first)
    x.unsafe_set(0, 99)
    assert_equal(model.components_.value().unsafe_get(0), first)
    x = mixed[dtype](60)
    var restored = model.inverse_transform(model.transform(x))
    assert_equal(restored.shape[1], 3)
    # Two retained directions discard the deliberately small third-channel noise.
    for i in range(x.size):
        assert_true(abs(Float64(restored.unsafe_get(i) - x.unsafe_get(i))) < 1e-2)
    var fitted_copy = model.copy()
    assert_equal(fitted_copy.get_feature_names_out(), model.get_feature_names_out())
    var projection = model.transform(x)
    var copied_projection = fitted_copy.transform(x)
    for i in range(projection.size):
        assert_equal(copied_projection.unsafe_get(i), projection.unsafe_get(i))
    ref copied_components = fitted_copy.components_.value()
    copied_components.unsafe_set(0, first + 1)
    assert_equal(model.components_.value().unsafe_get(0), first)
    var full = FastICA[dtype](3, random_state=0)
    full.fit(x)
    var round_trip = full.inverse_transform(full.transform(x))
    for i in range(x.size):
        assert_true(abs(Float64(round_trip.unsafe_get(i) - x.unsafe_get(i))) < 1e-4)
    # Native copy=False borrows the input in both directions.
    var held_out = x.view_with_layout(Shape(1, 3), NDArrayStrides(3, -1), 5)
    var before = held_out.flatten()
    var held_sources = model.transform(held_out, copy=False)
    var held_reconstruction = model.inverse_transform(held_sources, copy=False)
    assert_equal(held_sources.shape, Shape(1, 2))
    assert_equal(held_reconstruction.shape, Shape(1, 3))
    var after = held_out.flatten()
    for i in range(before.size):
        assert_equal(after.unsafe_get(i), before.unsafe_get(i))
    var expected_sources = model.transform(held_out)
    for i in range(held_sources.size):
        assert_equal(held_sources.unsafe_get(i), expected_sources.unsafe_get(i))
    var original = x.copy()
    var inplace_sources = model.transform_inplace(held_out)
    assert_equal(inplace_sources.shape, Shape(1, 2))
    for i in range(inplace_sources.size):
        assert_equal(inplace_sources.unsafe_get(i), expected_sources.unsafe_get(i))
    var centered = held_out.flatten()
    var mean = model.mean_.value().copy()
    for j in range(before.size):
        assert_equal(centered.unsafe_get(j), before.unsafe_get(j) - mean.unsafe_get(j))
        assert_equal(x.unsafe_get(5 - j), centered.unsafe_get(j))
    for i in range(x.size):
        if i < 3 or i > 5:
            assert_equal(x.unsafe_get(i), original.unsafe_get(i))
    x = original^
    var copy = clone(model)
    assert_false(copy.__sklearn_is_fitted__())
    copy.set_params(algorithm="deflation", fun="cube", whiten_solver="eigh")
    copy.fit(x.view_with_layout(Shape(60, 3), NDArrayStrides(-3, 1), 177))
    assert_true(copy.__sklearn_is_fitted__())
    var raw = FastICA[dtype](whiten=WhitenOption(False), random_state=1, max_iter=500)
    raw.fit(x)
    assert_false(Bool(raw.mean_))
    assert_equal(raw.components_.value().shape[0], 3)
    var raw_input = x.copy()
    var raw_sources = raw.transform_inplace(raw_input)
    var raw_expected = raw.transform(x)
    assert_equal(raw_sources.shape, raw_expected.shape)
    for i in range(x.size):
        assert_equal(raw_input.unsafe_get(i), x.unsafe_get(i))
        assert_equal(raw_sources.unsafe_get(i), raw_expected.unsafe_get(i))
    rejects(FastICA[dtype](0), x)
    rejects(FastICA[dtype](2, algorithm="symmetric"), x)
    rejects(FastICA[dtype](2, whiten=WhitenOption(True)), x)
    rejects(FastICA[dtype](2, whiten=WhitenOption(String("pca"))), x)
    rejects(FastICA[dtype](2, fun="tanh"), x)
    rejects(FastICA[dtype](2, max_iter=0), x)
    rejects(FastICA[dtype](2, tol=-1.0), x)
    rejects(FastICA[dtype](2, whiten_solver="qr"), x)
    var alpha = Dict[String, Float64]()
    alpha["alpha"] = 3.0
    rejects(FastICA[dtype](2, fun_args=alpha^), x)
    var bad_w = zeros[DType.float64](Shape(3, 3))
    rejects(FastICA[dtype](2, w_init=bad_w^), x)
    rejects(FastICA[dtype](2), zeros[dtype](Shape(1, 3)))
    with assert_raises(): _ = model.transform(zeros[dtype](Shape(2, 4)))
    var wrong_width = x.view_with_layout(Shape(1, 2), NDArrayStrides(3, 1), 0)
    var wrong_before = wrong_width.flatten()
    with assert_raises(contains="FastICA is expecting 3 features"):
        _ = model.transform_inplace(wrong_width)
    var wrong_after = wrong_width.flatten()
    for i in range(wrong_before.size):
        assert_equal(wrong_after.unsafe_get(i), wrong_before.unsafe_get(i))
    with assert_raises(): _ = model.inverse_transform(zeros[dtype](Shape(2, 3)))
    var result = fastica(x, 2, random_state=0)
    assert_equal(result.W.shape[0], 2)
    assert_equal(result.K.value().shape[1], 3)
    # sklearn still returns S for unit-variance whitening (it needs it for the scaling).
    var unit_sources = fastica(x, 2, random_state=0, compute_sources=False)
    assert_true(Bool(unit_sources.S))
    assert_equal(unit_sources.S.value().shape[1], 2)
    var no_sources = fastica(x, 2, random_state=0, compute_sources=False, whiten=WhitenOption(String("arbitrary-variance")))
    assert_false(Bool(no_sources.S))
    var extra = Dict[String, Float64]()
    extra["alpha"] = 1.5
    extra["beta"] = 2.0
    var ignored = FastICA[dtype](2, fun_args=extra^, random_state=0)
    _ = ignored.fit(x)


def check_named[dtype: DType]() raises:
    var x = mixed[dtype](60)
    var names: List[String] = ["first", "second", "third"]
    var other_names: List[String] = ["second", "first", "third"]
    var table = ColumnTable(x, names)
    var reordered = ColumnTable(x, other_names)
    var model = FastICA[dtype](2, random_state=0)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(table)

    var projected: NDArray[dtype] = model.fit_transform(table)
    assert_equal(projected.shape, Shape(60, 2))
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.get_feature_names_out(names.copy()), ["fastica0", "fastica1"])
    with assert_raises(contains="input_features is not equal to feature_names_in_"):
        _ = model.get_feature_names_out(other_names.copy())
    assert_false(Bool(clone(model).feature_names_in_))
    var snapshot = model.copy()
    snapshot.feature_names_in_.value()[0] = "changed"
    assert_equal(model.feature_names_in_.value(), names)
    var named = model.transform(table, copy=False)
    var positional = model.transform(x)
    for i in range(x.size):
        assert_equal(table.values().unsafe_get(i), x.unsafe_get(i))
    for i in range(named.size):
        assert_equal(named.unsafe_get(i), positional.unsafe_get(i))

    with assert_raises(contains="feature names should match"):
        _ = model.transform(reordered)
    with assert_raises(contains="feature names should match"):
        _ = model.transform(ColumnTable(x, ["first", "second", "different"]))
    var invalid = table.copy()
    invalid.add_strings("text", List[String](length=60, fill="a"))
    with assert_raises(contains="numeric"):
        _ = model.fit(invalid)
    with assert_raises(contains="ValueError: Found array with 1 sample(s) (shape=(1, 3)) while a minimum of 2 is required by FastICA."):
        _ = model.fit(ColumnTable(zeros[dtype](Shape(1, 3)), other_names))
    assert_equal(model.feature_names_in_.value(), names)
    var after_failure = model.transform(table)
    for i in range(named.size):
        assert_equal(after_failure.unsafe_get(i), named.unsafe_get(i))

    _ = model.fit(reordered)
    assert_equal(model.feature_names_in_.value(), other_names)
    _ = model.fit(x)
    assert_false(Bool(model.feature_names_in_))
    var after_array_fit = model.transform(reordered)
    for i in range(named.size):
        assert_equal(after_array_fit.unsafe_get(i), named.unsafe_get(i))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_warnings[DType.float32]()
    check_warnings[DType.float64]()
    check_named[DType.float32]()
    check_named[DType.float64]()
    print("PASS: FastICA contracts in Float32 and Float64")
