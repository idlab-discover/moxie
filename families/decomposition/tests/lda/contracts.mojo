"""LatentDirichletAllocation lifecycle, ownership, invalid settings and dtype contracts."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.math import abs
from std.utils.numerics import inf
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.decomposition import LatentDirichletAllocation


def counts[dtype: DType](n: Int, p: Int) raises -> NDArray[dtype]:
    var x = zeros[dtype](Shape(n, p))
    for i in range(n):
        for j in range(p): x.unsafe_set(i * p + j, Scalar[dtype](Float64((i * 3 + j * j) % 5) if (i + j) % 3 != 0 else 0.0))
    return x^


def rejects[dtype: DType](var model: LatentDirichletAllocation[dtype], x: NDArray[dtype], message: String) raises:
    with assert_raises(contains=message):
        model.fit(x)


def check[dtype: DType]() raises:
    var x = counts[dtype](10, 8)
    var model = LatentDirichletAllocation[dtype](3, random_state=0, max_iter=5)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(x)
    with assert_raises(contains="NotFittedError"):
        _ = model.score(x)
    with assert_raises(contains="NotFittedError"):
        _ = model.perplexity(x)
    var z = model.fit_transform(x)
    assert_equal(z.shape[0], 10)
    assert_equal(z.shape[1], 3)
    for i in range(10):
        var total: Float64 = 0
        for t in range(3): total += Float64(z.unsafe_get(i * 3 + t))
        assert_true(abs(total - 1) < 1e-4)
    assert_equal(model.n_iter_, 5)
    assert_equal(model.n_batch_iter_, 6)
    assert_true(abs(model.doc_topic_prior_ - 1.0 / 3.0) < 1e-12)
    assert_equal(model.get_feature_names_out()[2], "latentdirichletallocation2")
    assert_true(model.perplexity(x) > 0)
    var first = model.components_.value().unsafe_get(0)
    model.fit(x)
    assert_equal(model.components_.value().unsafe_get(0), first)
    x.unsafe_set(1, 40)
    assert_equal(model.components_.value().unsafe_get(0), first)
    x = counts[dtype](10, 8)
    var copy = clone(model)
    assert_false(copy.__sklearn_is_fitted__())
    copy.set_params(learning_method="online", batch_size=4)
    copy.fit(x.view_with_layout(Shape(10, 8), NDArrayStrides(-8, 1), 72))
    var online = LatentDirichletAllocation[dtype](2, random_state=1)
    online.partial_fit(x)
    online.partial_fit(x)
    assert_equal(online.n_batch_iter_, 3)
    var snapshot = online.copy()
    var before_update = online.transform(x)
    _ = snapshot.partial_fit(x)
    assert_equal(snapshot.n_batch_iter_, 4)
    assert_equal(online.n_batch_iter_, 3)
    var unchanged = online.transform(x)
    for index in range(before_update.shape[0] * before_update.shape[1]):
        assert_equal(unchanged.unsafe_get(index), before_update.unsafe_get(index))
    _ = online.partial_fit(x)
    ref expected = online.components_.value()
    ref resumed = snapshot.components_.value()
    for index in range(expected.shape[0] * expected.shape[1]):
        assert_equal(resumed.unsafe_get(index), expected.unsafe_get(index))
    with assert_raises(contains="ValueError: X has 5 features, but LatentDirichletAllocation is expecting 8 features as input."):
        online.partial_fit(zeros[dtype](Shape(2, 5)))
    with assert_raises(contains="LatentDirichletAllocation is expecting 8"):
        _ = online.transform(zeros[dtype](Shape(2, 5)))
    var negative = x.copy()
    negative.unsafe_set(0, -1)
    rejects(LatentDirichletAllocation[dtype](2), negative, "Negative values")
    var nonfinite = x.copy()
    nonfinite.unsafe_set(0, inf[dtype]())
    rejects(LatentDirichletAllocation[dtype](2), nonfinite, "input must be finite")
    rejects(LatentDirichletAllocation[dtype](2), zeros[dtype](Shape(0, 8)),
        "ValueError: Found array with 0 sample(s) (shape=(0, 8)) while a minimum of 1 is required by LatentDirichletAllocation.")
    rejects(LatentDirichletAllocation[dtype](2, n_jobs=2), x, "supports n_jobs=None or 1 only")
    rejects(LatentDirichletAllocation[dtype](2, n_jobs=0), x, "supports n_jobs=None or 1 only")
    var sequential = LatentDirichletAllocation[dtype](2, n_jobs=1, random_state=0)
    sequential.fit(x)
    var params = sequential.get_params()
    params.n_components = 4
    sequential.set_params(params)
    # Output names follow the fitted components_, not a later n_components change.
    assert_equal(len(sequential.get_feature_names_out()), 2)
    sequential.fit(counts[dtype](5, 3))
    assert_equal(sequential.components_.value().shape[0], 4)
    assert_equal(len(sequential.get_feature_names_out()), 4)
    assert_equal(sequential.n_features_in_, 3)
    rejects(LatentDirichletAllocation[dtype](0), x, "n_components must be > 0")
    rejects(LatentDirichletAllocation[dtype](2, learning_method="gibbs"), x, "learning_method must be")
    rejects(LatentDirichletAllocation[dtype](2, doc_topic_prior=Optional[Float64](2.0)), x, "priors must be")
    rejects(LatentDirichletAllocation[dtype](2, learning_offset=0.5), x, "learning_offset must be >= 1")
    rejects(LatentDirichletAllocation[dtype](2, batch_size=0), x, "batch_size must be > 0")
    rejects(LatentDirichletAllocation[dtype](2, max_iter=-1), x, "max_iter and max_doc_update_iter")
    rejects(LatentDirichletAllocation[dtype](2, total_samples=0.0), x, "total_samples must be > 0")


def check_named[dtype: DType]() raises:
    var x = counts[dtype](5, 3)
    var names: List[String] = ["apple", "pear", "plum"]
    var table = ColumnTable(x, names)
    var reordered_names: List[String] = ["pear", "apple", "plum"]
    var reordered = ColumnTable(x, reordered_names)
    var renamed = ColumnTable(x, ["apple", "pear", "peach"])
    var mixed = table.copy()
    mixed.add_strings("label", ["a", "b", "c", "d", "e"])
    var model = LatentDirichletAllocation[dtype](2, random_state=1, max_iter=3)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(mixed)
    var z = model.fit_transform(table, normalize=False)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.get_feature_names_out(names.copy()),
        ["latentdirichletallocation0", "latentdirichletallocation1"])
    var projected = model.transform(x, normalize=False)
    for i in range(z.size):
        assert_equal(z.unsafe_get(i), projected.unsafe_get(i))
    assert_equal(model.score(table), model.score(x))
    assert_equal(model.perplexity(table, sub_sampling=True), model.perplexity(x, sub_sampling=True))
    with assert_raises(contains="feature names should match"):
        _ = model.transform(reordered)
    with assert_raises(contains="feature names should match"):
        _ = model.score(renamed)
    with assert_raises(contains="feature names should match"):
        _ = model.perplexity(reordered)
    with assert_raises(contains="input_features is not equal"):
        _ = model.get_feature_names_out(reordered_names^)
    with assert_raises(contains="TypeError"):
        _ = model.fit(mixed)
    assert_equal(model.feature_names_in_.value(), names)
    var cloned = clone(model)
    assert_false(Bool(cloned.feature_names_in_))
    var copied = model.copy()
    _ = model.fit(x)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(copied.feature_names_in_.value(), names)
    _ = model.transform(reordered)

    _ = cloned.partial_fit(table)
    assert_equal(cloned.feature_names_in_.value(), names)
    var before = cloned.copy()
    with assert_raises(contains="feature names should match"):
        _ = cloned.partial_fit(reordered)
    assert_equal(cloned.n_batch_iter_, before.n_batch_iter_)
    _ = cloned.partial_fit(x)
    _ = before.partial_fit(table)
    assert_equal(cloned.feature_names_in_.value(), names)
    ref updated = cloned.components_.value()
    ref expected = before.components_.value()
    for i in range(updated.size):
        assert_equal(updated.unsafe_get(i), expected.unsafe_get(i))
    var positional = clone(model)
    _ = positional.partial_fit(x).partial_fit(table)
    assert_false(Bool(positional.feature_names_in_))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_named[DType.float32]()
    check_named[DType.float64]()
    print("PASS: LatentDirichletAllocation contracts in Float32 and Float64")
