"""TruncatedSVD lifecycle, ownership, invalid settings and dtype contracts."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.math import abs
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.decomposition import TruncatedSVD
from moxie.decomposition_serialization import TruncatedSVDSchema
from moxie.serialization import dumps, loads


def matrix[dtype: DType](n: Int, p: Int) raises -> NDArray[dtype]:
    var x = zeros[dtype](Shape(n, p))
    for i in range(n):
        for j in range(p): x.unsafe_set(i * p + j, Scalar[dtype](Float64((i * 7 + j * 3) % 11) - 4 + Float64(i) / 5))
    return x^


def check[dtype: DType]() raises:
    var x = matrix[dtype](8, 4)
    var model = TruncatedSVD[dtype](2, random_state=0)
    assert_false(model.__sklearn_is_fitted__())
    assert_false(model.copy().__sklearn_is_fitted__())
    with assert_raises(): _ = model.transform(x)
    with assert_raises(): _ = model.get_feature_names_out()
    var scores = model.fit_transform(x)
    assert_equal(scores.shape[0], 8)
    assert_equal(scores.shape[1], 2)
    assert_equal(model.components_.value().shape[1], 4)
    assert_equal(model.n_features_in_, 4)
    var names = model.get_feature_names_out()
    assert_equal(names[1], "truncatedsvd1")
    # Seeded fits repeat exactly; fitted state does not alias the input.
    var first = model.singular_values_.value().unsafe_get(0)
    var before = model.components_.value().unsafe_get(0)
    x.unsafe_set(0, 1000)
    assert_equal(model.components_.value().unsafe_get(0), before)
    x.unsafe_set(0, matrix[dtype](8, 4).unsafe_get(0))
    model.fit(x)
    assert_equal(model.singular_values_.value().unsafe_get(0), first)
    var snapshot = model.copy()
    assert_true(snapshot.__sklearn_is_fitted__())
    assert_equal(snapshot.get_feature_names_out(), names)
    assert_equal(
        snapshot.transform(x).unsafe_get(0), model.transform(x).unsafe_get(0),
    )
    snapshot.components_.value().unsafe_set(0, 1000)
    assert_equal(snapshot.components_.value().unsafe_get(0), 1000)
    assert_equal(model.components_.value().unsafe_get(0), before)
    var copy = clone(model)
    assert_false(copy.__sklearn_is_fitted__())
    assert_equal(copy.random_state.value(), 0)
    var params = model.get_params()
    params.algorithm = "arpack"
    copy.set_params(params)
    copy.fit(x)
    # Pinned sklearn ARPACK on matrix(8, 4), rounded to eight decimals.
    assert_true(abs(Float64(copy.singular_values_.value().unsafe_get(0)) - 13.00113763) < 1e-5)
    assert_true(abs(Float64(copy.singular_values_.value().unsafe_get(1)) - 11.14591941) < 1e-5)
    # Negative-stride view of the same rows reversed.
    var reversed = x.view_with_layout(Shape(8, 4), NDArrayStrides(-4, 1), 28)
    copy.fit(reversed)
    assert_true(copy.__sklearn_is_fitted__())
    with assert_raises(): _ = copy.transform(zeros[dtype](Shape(2, 3)))
    with assert_raises(): _ = copy.inverse_transform(zeros[dtype](Shape(2, 3)))
    var restored = copy.inverse_transform(copy.transform(x))
    assert_equal(restored.shape[1], 4)
    copy.set_params(n_components=4)
    with assert_raises(): copy.fit(x)  # arpack requires k < min(n, p)
    copy.set_params(algorithm="randomized", n_components=5)
    with assert_raises(): copy.fit(x)  # randomized requires k <= n_features
    copy.set_params(n_components=0)
    with assert_raises(): copy.fit(x)
    copy.set_params(n_components=2, algorithm="lobpcg")
    with assert_raises(): copy.fit(x)
    copy.set_params(algorithm="randomized", power_iteration_normalizer="qr")
    with assert_raises(): copy.fit(x)
    copy.set_params(power_iteration_normalizer="QR", tol=-1.0)
    with assert_raises(): copy.fit(x)
    copy.set_params(tol=0.0, random_state=Optional[Int](-1))
    with assert_raises(): copy.fit(x)
    with assert_raises(): model.fit(matrix[dtype](8, 1))  # at least two features
    with assert_raises(): model.fit(zeros[dtype](Shape(0, 4)))
    with assert_raises(): model.set_output(transform="pandas")
    model.set_output(transform="default")
    # Rank-deficient and zero data are handled (zero variance ratio is NaN like sklearn).
    var zero = TruncatedSVD[dtype](1, algorithm="arpack")
    zero.fit(zeros[dtype](Shape(5, 3)))
    assert_equal(zero.singular_values_.value().unsafe_get(0), 0)


def named_inputs[dtype: DType]() raises:
    comptime Schema = TruncatedSVDSchema[dtype]
    var x = matrix[dtype](8, 4)
    var names: List[String] = ["first", "second", "third", "fourth"]
    var other_names: List[String] = ["second", "first", "third", "fourth"]
    var table = ColumnTable(x, names)
    var reordered = ColumnTable(x, other_names)
    var model = TruncatedSVD[dtype](random_state=0)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(table)

    _ = model.fit(table)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.get_feature_names_out(names.copy()), model.get_feature_names_out())
    with assert_raises(contains="input_features is not equal to feature_names_in_"):
        _ = model.get_feature_names_out(other_names.copy())
    assert_true(not clone(model).feature_names_in_)
    assert_equal(model.copy().feature_names_in_.value(), names)

    var archive = Schema.encode(model)
    assert_equal(archive.schema_version, 2)
    var restored = Schema.decode(loads(dumps(archive)))
    assert_equal(restored.feature_names_in_.value(), names)
    var projected = restored.transform(table)
    var positional = restored.transform(x)
    for i in range(projected.size):
        assert_equal(projected.unsafe_get(i), positional.unsafe_get(i))
    with assert_raises(contains="feature names should match"):
        _ = restored.transform(reordered)

    _ = archive.manifest.pop()
    with assert_raises(contains="truncated"):
        _ = Schema.decode(archive)
    var duplicates: List[String] = ["first", "first", "third", "fourth"]
    restored.feature_names_in_ = duplicates^
    with assert_raises(contains="feature names must be unique"):
        _ = Schema.encode(restored)
    var short_names: List[String] = ["first"]
    restored.feature_names_in_ = short_names^
    with assert_raises(contains="invalid TruncatedSVD feature name count"):
        _ = Schema.encode(restored)

    var invalid = table.copy()
    invalid.add_strings("text", ["a", "a", "a", "a", "a", "a", "a", "a"])
    with assert_raises(contains="numeric"):
        _ = model.fit(invalid)
    assert_equal(model.feature_names_in_.value(), names)
    _ = model.fit_transform(reordered)
    assert_equal(model.feature_names_in_.value(), other_names)

    _ = model.fit(x)
    assert_true(not model.feature_names_in_)
    archive = Schema.encode(model)
    assert_equal(archive.schema_version, 1)
    restored = Schema.decode(loads(dumps(archive)))
    assert_true(not restored.feature_names_in_)
    _ = restored.transform(table)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    named_inputs[DType.float32]()
    named_inputs[DType.float64]()
    print("PASS: TruncatedSVD contracts in Float32 and Float64")
