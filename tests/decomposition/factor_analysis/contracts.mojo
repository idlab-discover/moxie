"""FactorAnalysis lifecycle, ownership, invalid settings and dtype contracts."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.math import abs, isnan, nan
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.decomposition import FactorAnalysis
from moxie.decomposition_serialization import FactorAnalysisSchema
from moxie.serialization import dumps, loads


def matrix[dtype: DType](n: Int, p: Int) raises -> NDArray[dtype]:
    var x = zeros[dtype](Shape(n, p))
    for i in range(n):
        for j in range(p): x.unsafe_set(i * p + j, Scalar[dtype](Float64((i * 7 + j * 3) % 11) - 4 + Float64(i * j) / 7))
    return x^


def rejects[dtype: DType](var model: FactorAnalysis[dtype], x: NDArray[dtype], message: String) raises:
    with assert_raises(contains=message):
        model.fit(x)


def check[dtype: DType]() raises:
    var x = matrix[dtype](12, 4)
    var model = FactorAnalysis[dtype](2)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(x)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_covariance()
    var z = model.fit_transform(x)
    assert_equal(z.shape[0], 12)
    assert_equal(z.shape[1], 2)
    assert_equal(model.components_.value().shape[1], 4)
    assert_true(model.n_iter_ >= 1 and model.n_iter_ == len(model.loglike_))
    assert_equal(model.get_feature_names_out()[0], "factoranalysis0")
    # Default random_state=0 makes repeated fits identical.
    var first = model.noise_variance_.value().unsafe_get(0)
    model.fit(x)
    assert_equal(model.noise_variance_.value().unsafe_get(0), first)
    var original = x.unsafe_get(0)
    x.unsafe_set(0, 500)
    assert_equal(model.noise_variance_.value().unsafe_get(0), first)
    x.unsafe_set(0, original)
    var copy = clone(model)
    assert_false(copy.__sklearn_is_fitted__())
    copy.set_params(svd_method="lapack", rotation=Optional[String]("varimax"))
    copy.fit(x.view_with_layout(Shape(12, 4), NDArrayStrides(-4, 1), 44))
    var scores = copy.score_samples(x)
    var total: Float64 = 0
    for i in range(scores.size):
        total += scores.unsafe_get(i)
    assert_true(abs(copy.score(x) - total / Float64(scores.size)) < 1e-12)
    var precision = copy.get_precision()
    var covariance = copy.get_covariance()
    var product = covariance @ precision
    for i in range(4):
        for j in range(4):
            var expected: Float64 = 1.0 if i == j else 0.0
            assert_true(abs(Float64(product.unsafe_get(i * 4 + j)) - expected) < 1e-8)
    var none = FactorAnalysis[dtype](0)
    none.fit(x)
    assert_equal(none.transform(x).shape[1], 0)
    var full = FactorAnalysis[dtype]()
    full.fit(x)
    assert_equal(full.components_.value().shape[0], 4)
    # Invalid settings raise and leave the previous fit intact.
    rejects(FactorAnalysis[dtype](-1), x, "n_components must be >= 0")
    rejects(FactorAnalysis[dtype](2, svd_method="arpack"), x, "svd_method must be")
    rejects(FactorAnalysis[dtype](2, rotation=Optional[String]("oblimin")), x, "rotation must be")
    rejects(FactorAnalysis[dtype](2, max_iter=0), x, "max_iter must be >= 1")
    rejects(FactorAnalysis[dtype](2, tol=-1.0), x, "tol must be")
    rejects(FactorAnalysis[dtype](2, iterated_power=-1), x, "iterated_power must be >= 0")
    var bad_init: List[Float64] = [1.0, 1.0]
    rejects(FactorAnalysis[dtype](2, noise_variance_init=bad_init^), x, "noise_variance_init dimension")
    rejects(FactorAnalysis[dtype](2, copy=False), x, "copy=False requires fit_inplace")
    with assert_raises(contains="FactorAnalysis is expecting 4"):
        _ = model.transform(zeros[dtype](Shape(3, 5)))
    with assert_raises(contains="ValueError: Found array with 0 sample(s) (shape=(0, 4)) while a minimum of 1 is required by FactorAnalysis."):
        model.fit(zeros[dtype](Shape(0, 4)))
    assert_equal(model.noise_variance_.value().unsafe_get(0), first)


def inplace() raises:
    var x = matrix[DType.float64](10, 3)
    var model = FactorAnalysis(1, copy=False)
    assert_false(model.copy_input)
    assert_false(model.get_params().copy_input)
    var snapshot = model.copy()
    assert_false(snapshot.copy_input)
    assert_false(snapshot.__sklearn_is_fitted__())
    _ = snapshot.set_params(copy=True)
    assert_true(snapshot.copy_input)
    assert_false(model.copy_input)
    model.fit_inplace(x)
    for j in range(3):
        var total: Float64 = 0
        for i in range(10): total += x.unsafe_get(i * 3 + j)
        assert_true(abs(total) < 1e-10)


def fit_transform_inplace[dtype: DType]() raises:
    var backing = matrix[dtype](12, 4)
    var before = backing.copy()
    var x = backing.view_with_layout(Shape(6, 4), NDArrayStrides(-8, 1), 44)
    var model = FactorAnalysis[dtype](2, copy=False)
    with assert_raises(contains="copy=False requires fit_transform_inplace"):
        _ = model.fit_transform(x)
    assert_false(model.__sklearn_is_fitted__())

    var projected: NDArray[DType.float64] = model.fit_transform_inplace(x)
    assert_equal(projected.shape, Shape(6, 2))
    var expected = model.transform(x)
    for i in range(projected.size):
        assert_equal(projected.unsafe_get(i), expected.unsafe_get(i))
    for i in range(12):
        for j in range(4):
            var index = i * 4 + j
            var original = Float64(before.unsafe_get(index))
            var expected_input = original
            comptime if dtype == DType.float64:
                if i % 2 == 1:
                    expected_input -= model.mean_.value().unsafe_get(j)
            assert_equal(Float64(backing.unsafe_get(index)), expected_input)

    var rank_one = zeros[dtype](Shape(4))
    with assert_raises(contains="expected a dense rank-2 matrix"):
        _ = model.fit_transform_inplace(rank_one)
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(model.transform(x).unsafe_get(0), projected.unsafe_get(0))


def warnings[dtype: DType]() raises:
    comptime Schema = FactorAnalysisSchema[dtype]
    var x = matrix[dtype](12, 4)
    var initial_noise: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var model = FactorAnalysis[dtype](
        2, max_iter=1, noise_variance_init=initial_noise^
    )
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit_transform(x)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.fit_warnings[0].category, "ConvergenceWarning")
    assert_equal(model.fit_warnings[0].message,
        "FactorAnalysis did not converge. You might want to increase the number of iterations.")
    var snapshot = model.copy()
    assert_true(snapshot.__sklearn_is_fitted__())
    assert_equal(snapshot.score(x), model.score(x))
    var missing = nan[DType.float64]()
    snapshot.components_.value().unsafe_set(0, missing)
    snapshot.noise_variance_.value().unsafe_set(0, missing)
    snapshot.mean_.value().unsafe_set(0, missing)
    snapshot.noise_variance_init.value()[0] = missing
    snapshot.loglike_.clear()
    snapshot.fit_warnings.clear()
    assert_false(isnan(model.components_.value().unsafe_get(0)))
    assert_false(isnan(model.noise_variance_.value().unsafe_get(0)))
    assert_false(isnan(model.mean_.value().unsafe_get(0)))
    assert_equal(model.noise_variance_init.value()[0], 1.0)
    assert_equal(len(model.loglike_), 1)
    assert_equal(len(model.fit_warnings), 1)
    var unfitted = clone(model)
    assert_equal(len(unfitted.fit_warnings), 0)
    var archive = Schema.encode(model)
    var restored = Schema.decode(loads(dumps(archive)))
    assert_equal(len(restored.fit_warnings), 1)
    assert_equal(restored.fit_warnings[0].message, model.fit_warnings[0].message)
    archive.schema_version = 1
    # Version 1 ends before the eight-byte warning flag.
    for _ in range(8):
        _ = archive.manifest.pop()
    var legacy = Schema.decode(archive)
    assert_equal(len(legacy.fit_warnings), 0)
    assert_equal(legacy.score(x), model.score(x))

    _ = model.set_params(max_iter=2, tol=1e6)
    with assert_raises(contains="ValueError: Found array with 0 sample(s) (shape=(0, 4)) while a minimum of 1 is required by FactorAnalysis."):
        _ = model.fit(zeros[dtype](Shape(0, 4)))
    assert_equal(len(model.fit_warnings), 1)
    _ = model.fit(x)
    assert_equal(model.n_iter_, 2)
    assert_equal(len(model.fit_warnings), 0)
    assert_equal(len(restored.fit_warnings), 1)


def named_inputs[dtype: DType]() raises:
    var x = matrix[dtype](12, 4)
    var names: List[String] = ["first", "second", "third", "fourth"]
    var other_names: List[String] = ["second", "first", "third", "fourth"]
    var table = ColumnTable(x, names)
    var reordered = ColumnTable(x, other_names)
    var model = FactorAnalysis[dtype](2)
    with assert_raises(contains="NotFittedError"):
        _ = model.score(table)

    var projected: NDArray[DType.float64] = model.fit_transform(table)
    assert_equal(projected.shape, Shape(12, 2))
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.get_feature_names_out(names.copy()), ["factoranalysis0", "factoranalysis1"])
    with assert_raises(contains="input_features is not equal to feature_names_in_"):
        _ = model.get_feature_names_out(other_names.copy())
    assert_false(Bool(clone(model).feature_names_in_))
    var snapshot = model.copy()
    snapshot.feature_names_in_.value()[0] = "changed"
    assert_equal(model.feature_names_in_.value(), names)

    var positional = model.transform(x)
    var named_scores: NDArray[DType.float64] = model.score_samples(table)
    var positional_scores = model.score_samples(x)
    for i in range(projected.size):
        assert_equal(projected.unsafe_get(i), positional.unsafe_get(i))
    for i in range(named_scores.size):
        assert_equal(named_scores.unsafe_get(i), positional_scores.unsafe_get(i))
    assert_equal(model.score(table), model.score(x))
    with assert_raises(contains="feature names should match"):
        _ = model.transform(reordered)
    with assert_raises(contains="feature names should match"):
        _ = model.score_samples(reordered)
    with assert_raises(contains="feature names should match"):
        _ = model.score(reordered)

    var invalid = table.copy()
    invalid.add_strings("text", List[String](length=12, fill="a"))
    with assert_raises(contains="numeric"):
        _ = model.fit(invalid)
    with assert_raises(contains="ValueError: Found array with 0 sample(s) (shape=(0, 4)) while a minimum of 1 is required by FactorAnalysis."):
        _ = model.fit(ColumnTable(zeros[dtype](Shape(0, 4)), other_names))
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.score(table), model.score(x))
    _ = model.set_params(copy=False)
    with assert_raises(contains="copy=False requires fit_inplace"):
        _ = model.fit(table)
    with assert_raises(contains="copy=False requires fit_transform_inplace"):
        _ = model.fit_transform(table)
    var mutable_input = x.copy()
    model.fit_inplace(mutable_input)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.score(reordered), model.score(x))
    _ = model.set_params(copy=True)
    _ = model.fit(reordered)
    assert_equal(model.feature_names_in_.value(), other_names)
    _ = model.fit(x)
    assert_false(Bool(model.feature_names_in_))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    inplace()
    fit_transform_inplace[DType.float32]()
    fit_transform_inplace[DType.float64]()
    warnings[DType.float32]()
    warnings[DType.float64]()
    named_inputs[DType.float32]()
    named_inputs[DType.float64]()
    print("PASS: FactorAnalysis contracts in Float32 and Float64")
