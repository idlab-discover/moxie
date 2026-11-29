"""PCA lifecycle, ownership, shapes, invalid settings and unavailable modes."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.memory import bitcast
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.compose._table import ColumnTable
from moxie.decomposition import PCA
from moxie.decomposition._pca import ComponentCount
from moxie.decomposition._pca_backend import PCABackend, RuntimePCABackend
from moxie.decomposition_serialization import PCASchema


def check[dtype: DType, Backend: PCABackend = RuntimePCABackend]() raises:
    var X = zeros[dtype](Shape(6, 3))
    for i in range(6):
        X.unsafe_set(i * 3, SIMD[dtype, 1](i))
        X.unsafe_set(i * 3 + 1, SIMD[dtype, 1](i * i))
        X.unsafe_set(i * 3 + 2, SIMD[dtype, 1](i % 2))
    var rank_input = X.copy()  # Preserve the fixture for the rank assertions.
    var model = PCA[dtype, Backend](n_components=2)
    var all_components = PCA[dtype, Backend]()
    all_components.fit(X)
    assert_equal(all_components.n_components_, 3)
    with assert_raises(): _ = model.transform(X)
    var projected = model.fit_transform(X)
    assert_equal(projected.shape[1], 2)
    assert_equal(model.n_features_in_, 3)
    assert_equal(model.n_samples_, 6)
    assert_equal(X.unsafe_get(3), SIMD[dtype, 1](1))
    var names = model.get_feature_names_out()
    assert_equal(names[0], "pca0")
    assert_equal(names[1], "pca1")
    var params = model.get_params()
    params.whiten = True
    model.set_params(params)
    assert_true(model.whiten)
    model.set_params(whiten=False)
    var other = clone(model)
    assert_false(other.__sklearn_is_fitted__())
    assert_equal(other.svd_solver, "auto")
    var original_mean = model.mean_.value().unsafe_get(0)
    X.unsafe_set(0, 99)
    assert_equal(model.mean_.value().unsafe_get(0), original_mean)
    var reverse = X.view_with_layout(Shape(6, 3), NDArrayStrides(-3, 1), 15)
    model.fit(reverse)
    assert_true(model.__sklearn_is_fitted__())
    var wrong = zeros[dtype](Shape(2, 4))
    with assert_raises(): _ = model.transform(wrong)
    with assert_raises(): _ = model.inverse_transform(wrong)
    model.set_params(svd_solver="arpack")
    model.fit(X)
    assert_equal(model.n_components_, 2)
    var arpack_default = PCA[dtype, Backend](svd_solver="arpack")
    arpack_default.fit(X)
    assert_equal(arpack_default.n_components_, 2)
    var arpack_full = PCA[dtype, Backend](3, svd_solver="arpack")
    with assert_raises(): arpack_full.fit(X)
    var arpack_fraction = PCA[dtype, Backend](Float64(0.5), svd_solver="arpack")
    with assert_raises(): arpack_fraction.fit(X)
    model.set_params(svd_solver="bad")
    with assert_raises(): model.fit(X)
    model.set_params(svd_solver="full", n_oversamples=0)
    with assert_raises(): model.fit(X)
    var inplace = PCA[dtype, Backend](1, copy=False)
    assert_false(inplace.copy_input)
    with assert_raises(): inplace.fit(X)
    inplace.fit_inplace(X)
    _ = inplace.set_params(copy=True)
    assert_true(inplace.copy_input)
    var empty = zeros[dtype](Shape(0, 3))
    with assert_raises(): other.fit(empty)
    var nonfinite = X.copy()
    nonfinite.unsafe_set(0, SIMD[dtype, 1](bitcast[DType.float64](UInt64(0x7ff8000000000000))))
    with assert_raises(): other.fit(nonfinite)
    var zero = PCA[dtype, Backend](0)
    zero.fit(X)
    assert_equal(zero.transform(X).shape[1], 0)
    with assert_raises(): zero.set_output(transform="pandas")
    zero.set_output(transform="default")
    var fraction = PCA[dtype, Backend](Float64(0.9))
    _ = fraction.fit(rank_input)
    assert_equal(fraction.n_components_, 1)
    var mle = PCA[dtype, Backend](String("mle"))
    _ = mle.fit(rank_input)
    assert_equal(mle.n_components_, 1)
    var bad_count = PCA[dtype, Backend](10)
    with assert_raises(): bad_count.fit(X)


def check_named[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 3))
    for i in range(6):
        X.unsafe_set(i * 3, Scalar[dtype](i))
        X.unsafe_set(i * 3 + 1, Scalar[dtype](i * i))
        X.unsafe_set(i * 3 + 2, Scalar[dtype](i % 2))
    var names: List[String] = ["age", "income", "height"]
    var table = ColumnTable(X, names)
    var reordered = ColumnTable(X, ["height", "income", "age"])
    var renamed = ColumnTable(X, ["age", "income", "weight"])
    var model = PCA[dtype](1, svd_solver="covariance_eigh")
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(reordered)
    var expected_names: List[String] = ["pca0"]
    assert_equal(model.fit(table).get_feature_names_out(names.copy()), expected_names)
    assert_equal(model.feature_names_in_.value(), names)
    var projected = model.fit_transform(table)
    assert_equal(model.feature_names_in_.value(), names)
    var positional = model.transform(X)
    assert_equal(projected.shape[1], 1)
    var named = model.transform(table)
    for row in range(6):
        assert_equal(named.unsafe_get(row), positional.unsafe_get(row))
        assert_equal(projected.unsafe_get(row), positional.unsafe_get(row))
    var samples = model.score_samples(table)
    var expected_samples = model.score_samples(X)
    for row in range(6):
        assert_equal(samples.unsafe_get(row), expected_samples.unsafe_get(row))
    assert_equal(model.score(table), model.score(X))
    with assert_raises(contains="The feature names should match"):
        _ = model.transform(reordered)
    with assert_raises(contains="The feature names should match"):
        _ = model.score_samples(renamed)
    with assert_raises(contains="The feature names should match"):
        _ = model.score(reordered)
    with assert_raises(contains="input_features is not equal to feature_names_in_"):
        _ = model.get_feature_names_out(reordered.schema().names.copy())

    var restored = PCASchema[dtype].decode(PCASchema[dtype].encode(model))
    assert_equal(restored.feature_names_in_.value(), names)
    assert_equal(restored.score(table), model.score(table))
    assert_false(Bool(clone(model).feature_names_in_))
    with assert_raises(contains="n_components out of range"):
        _ = model.set_params(n_components=ComponentCount(10)).fit(renamed)
    assert_equal(model.feature_names_in_.value(), names)
    _ = model.set_params(n_components=ComponentCount(1)).fit(renamed)
    assert_equal(model.feature_names_in_.value(), renamed.schema().names)
    _ = model.fit(X)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.get_feature_names_out(), expected_names)
    assert_equal(model.score(reordered), model.score(X))
    var inplace = PCA[dtype](1, copy=False)
    with assert_raises(contains="copy=False requires"):
        _ = inplace.fit_transform(table)
    assert_equal(table.values().unsafe_get(3), Scalar[dtype](1))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_named[DType.float32]()
    check_named[DType.float64]()
    print("PASS: dense PCA contracts in Float32 and Float64")
