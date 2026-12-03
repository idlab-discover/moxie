from numojo import Shape, zeros
from numojo import NDArrayStrides
from std.testing import assert_equal, assert_raises, assert_true
from std.math import abs
from moxie.compose import ColumnTable
from moxie.decomposition import IncrementalPCA
from moxie.decomposition_serialization import IncrementalPCASchema
from moxie.serialization import dumps, loads


def check[dtype: DType]() raises:
    var model = IncrementalPCA[dtype](2, batch_size=4)
    var x = zeros[dtype](Shape(9, 3))
    for i in range(9):
        for j in range(3): x.unsafe_set(i * 3 + j, Scalar[dtype](i * i + (i + 2) % (j + 2)))
    with assert_raises(): _ = model.transform(x)
    var z = model.fit_transform(x)
    assert_equal(model.n_samples_seen_, 9)
    assert_equal(model.n_components_, 2)
    assert_equal(z.shape[0], 9)
    var restored = model.inverse_transform(z)
    assert_equal(restored.shape, x.shape)
    var projected_again = model.transform(restored)
    for i in range(z.size):
        assert_true(abs(Float64(projected_again.unsafe_get(i) - z.unsafe_get(i))) < 1e-4)
    var covariance = model.get_covariance()
    var precision = model.get_precision()
    assert_equal(covariance.shape, Shape(3, 3))
    assert_equal(precision.shape, Shape(3, 3))
    var identity = covariance @ precision
    for i in range(3):
        for j in range(3):
            var expected = 1.0 if i == j else 0.0
            assert_true(abs(Float64(identity.unsafe_get(i * 3 + j)) - expected) < 1e-3)
    var cloned = model.__sklearn_clone__()
    assert_true(not cloned.__sklearn_is_fitted__())
    var fresh_copy = cloned.copy()
    assert_true(not fresh_copy.__sklearn_is_fitted__())
    var snapshot = model.copy()
    assert_equal(snapshot.copy_input, model.copy_input)
    assert_equal(snapshot.n_samples_seen_, model.n_samples_seen_)
    assert_equal(snapshot.batch_size_, 4)
    var copied_projection = snapshot.transform(x)
    for i in range(z.size):
        assert_equal(copied_projection.unsafe_get(i), z.unsafe_get(i))
    var component = model.components_.value().unsafe_get(0)
    var average = model.mean_.value().unsafe_get(0)
    snapshot.components_.value().unsafe_set(0, component + 1)
    snapshot.mean_.value().unsafe_set(0, average + 1)
    assert_equal(model.components_.value().unsafe_get(0), component)
    assert_equal(model.mean_.value().unsafe_get(0), average)
    var single = zeros[dtype](Shape(1, 3))
    model.partial_fit(single, check_input=False)
    assert_equal(model.n_samples_seen_, 10)
    model.fit(x)
    assert_equal(model.n_samples_seen_, 9)
    with assert_raises(): model.partial_fit(zeros[dtype](Shape(2, 4)))
    assert_equal(model.n_samples_seen_, 9)
    var params = model.get_params()
    params.n_components = 1
    model.set_params(params)
    with assert_raises(): model.partial_fit(single)
    params.n_components = 2
    model.set_params(params)
    model.partial_fit(single)
    assert_equal(model.n_samples_seen_, 10)
    var inplace = model.__sklearn_clone__()
    params.copy_input = False
    inplace.set_params(params)
    assert_true(not inplace.copy_input)
    with assert_raises(): inplace.fit(x)
    inplace.fit_inplace(x)
    assert_equal(inplace.n_samples_seen_, 9)
    var names = model.get_feature_names_out()
    assert_equal(names[0], "incrementalpca0")
    model.set_output(transform="default")


def edges() raises:
    var model = IncrementalPCA[DType.float64](2, batch_size=4)
    var x = zeros[DType.float64](Shape(8, 3))
    for i in range(8):
        for j in range(3): x.unsafe_set(i * 3 + j, Float64(i * i + (i + j) % 3))
    var original = x.copy()
    model.fit(x)
    for i in range(x.size): assert_equal(x.unsafe_get(i), original.unsafe_get(i))
    var total = model.n_samples_seen_
    with assert_raises(): model.partial_fit(zeros[DType.float64](Shape(0, 3)))
    with assert_raises(): _ = model.inverse_transform(zeros[DType.float64](Shape(3, 1)))
    assert_equal(model.n_samples_seen_, total)
    var invalid = IncrementalPCA(n_components=0)
    with assert_raises(): invalid.fit(x)
    var invalid_batch = IncrementalPCA(batch_size=0)
    with assert_raises(): invalid_batch.fit(x)
    var first = model.__sklearn_clone__()
    with assert_raises(): first.partial_fit(zeros[DType.float64](Shape(1, 3)))
    var strided = x.view_with_layout(Shape(8, 3), NDArrayStrides(-3, 1), 21)
    var streaming = model.__sklearn_clone__()
    streaming.partial_fit(strided)
    for j in range(3):
        assert_true(abs(streaming.mean_.value().unsafe_get(j) - model.mean_.value().unsafe_get(j)) < 1e-12)
        assert_true(abs(streaming.var_.value().unsafe_get(j) - model.var_.value().unsafe_get(j)) < 1e-10)
    var before = streaming.mean_.value().unsafe_get(0)
    x.unsafe_set(0, 999)
    assert_equal(streaming.mean_.value().unsafe_get(0), before)
    var inplace = model.__sklearn_clone__()
    inplace.set_params(copy=False)
    var centered = original.copy()
    inplace.partial_fit_inplace(centered)
    for j in range(3):
        var sum: Float64 = 0
        for i in range(8): sum += centered.unsafe_get(i * 3 + j)
        assert_true(abs(sum) < 1e-10)
    var default_rank = IncrementalPCA()
    default_rank.partial_fit(original)
    assert_equal(default_rank.n_components_, 3)
    assert_equal(default_rank.n_samples_seen_, 8)
    default_rank.partial_fit(zeros[DType.float64](Shape(1, 3)))
    assert_equal(default_rank.n_samples_seen_, 9)


def named_inputs[dtype: DType]() raises:
    comptime Schema = IncrementalPCASchema[dtype]
    var x = zeros[dtype](Shape(6, 3))
    for i in range(6):
        for j in range(3):
            x.unsafe_set(i * 3 + j, Scalar[dtype](i * i + (i + 2) % (j + 2)))
    var names: List[String] = ["a", "b", "c"]
    var reversed_names: List[String] = ["c", "b", "a"]
    var table = ColumnTable(x, names)
    var reordered = ColumnTable(x, reversed_names)
    var model = IncrementalPCA[dtype](2, batch_size=3)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(table)
    with assert_raises(contains="first batch rows"):
        _ = model.partial_fit(ColumnTable(zeros[dtype](Shape(1, 3)), names))
    assert_true(not model.feature_names_in_)
    _ = model.partial_fit(table)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.get_feature_names_out(names.copy()), ["incrementalpca0", "incrementalpca1"])
    with assert_raises(contains="input_features is not equal to feature_names_in_"):
        _ = model.get_feature_names_out(reversed_names.copy())
    with assert_raises(contains="feature names should match"):
        _ = model.partial_fit(reordered, check_input=False)
    assert_equal(model.n_samples_seen_, 6)
    model = Schema.decode(loads(dumps(Schema.encode(model))))
    assert_equal(model.feature_names_in_.value(), names)
    with assert_raises(contains="feature names should match"):
        _ = model.transform(reordered)
    with assert_raises(contains="feature names should match"):
        _ = model.partial_fit(reordered)
    _ = model.partial_fit(x)
    _ = model.partial_fit(table, check_input=False)
    assert_equal(model.n_samples_seen_, 18)
    assert_equal(model.feature_names_in_.value(), names)
    var positional = model.transform(x)
    var named = model.transform(table)
    for i in range(positional.size):
        assert_equal(named.unsafe_get(i), positional.unsafe_get(i))
    var clone = model.__sklearn_clone__()
    assert_true(not clone.feature_names_in_)
    _ = model.fit(reordered)
    assert_equal(model.feature_names_in_.value(), reversed_names)
    var invalid = table.copy()
    invalid.add_strings("label", ["a", "a", "a", "a", "a", "a"])
    with assert_raises(contains="numeric"):
        _ = model.fit(invalid)
    assert_equal(model.feature_names_in_.value(), reversed_names)
    assert_equal(model.n_samples_seen_, 6)
    _ = model.fit(x)
    assert_true(not model.feature_names_in_)
    _ = model.partial_fit(table)
    assert_true(not model.feature_names_in_)
    _ = model.transform(reordered)

    _ = model.set_params(copy=False)
    with assert_raises(contains="copy=False requires fit_inplace"):
        _ = model.fit(table)
    with assert_raises(contains="copy=False requires partial_fit_inplace"):
        _ = model.partial_fit(table)
    with assert_raises(contains="copy=False requires fit_transform_inplace"):
        _ = model.fit_transform(table)


def main() raises:
    edges()
    check[DType.float32]()
    check[DType.float64]()
    named_inputs[DType.float32]()
    named_inputs[DType.float64]()
    print("PASS: IncrementalPCA lifecycle contracts")
