from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from numojo import Item, NDArray, NDArrayStrides, Shape, zeros
from moxie.base import WeightedFitTransformer, clone
from moxie.compose import ColumnTable
from moxie.ensemble import RandomTreesEmbedding
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def data() raises -> NDArray[DType.float64]:
    var X = NDArray[DType.float64](Shape(12, 2))
    for row in range(12):
        X[Item(row, 0)] = Float64(row)
        X[Item(row, 1)] = Float64(row % 4)
    return X^


def test_defaults_and_fit_errors() raises:
    var X = data()
    var model = RandomTreesEmbedding()
    assert_equal(model.get_params().n_estimators, 100)
    assert_equal(model.get_params().max_depth.value(), 5)
    assert_true(model.get_params().sparse_output)
    with assert_raises(contains="NotFittedError: This RandomTreesEmbedding instance is not fitted yet."):
        _ = model.transform(X)
    with assert_raises(contains="NotFittedError: This RandomTreesEmbedding instance is not fitted yet."):
        _ = model.get_feature_names_out()
    with assert_raises(contains="NotFittedError: This RandomTreesEmbedding instance is not fitted yet."):
        _ = model.get_feature_importances()
    with assert_raises(contains="sparse_output=False"):
        _ = model.fit(X)
    _ = model.set_params(sparse_output=False, n_jobs=Optional[Int](0))
    with assert_raises(contains="n_jobs"):
        _ = model.fit(X)
    _ = model.set_params(n_jobs=Optional[Int](), n_estimators=0)
    with assert_raises(contains="n_estimators"):
        _ = model.fit(X)
    _ = model.set_params(n_estimators=2, random_state=Optional[Int](31)).fit(X)
    var vector = X.view_with_layout(Shape(X.shape[0]), NDArrayStrides(X.strides[0]), X.offset)
    with assert_raises(contains="ValueError: Expected 2D array, got 1D array instead."):
        _ = model.apply(vector)
    _ = model.set_params(n_jobs=Optional[Int](0))
    with assert_raises(contains="n_jobs"):
        _ = model.transform(X)


def test_named_inputs_outputs_and_clone() raises:
    var X = data()
    var model = RandomTreesEmbedding(3, sparse_output=False, random_state=31)
    var raw_names: List[String] = ["first", "second"]
    var table = ColumnTable(X, raw_names)
    var output = model.fit_transform(table)
    assert_equal(model.feature_names_in_.value(), raw_names)
    var names = model.get_feature_names_out(raw_names)
    assert_equal(len(names), output.shape[1])
    assert_equal(names, model.transform_table(X).schema().names)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.transform(ColumnTable(X, ["second", "first"]))
    with assert_raises(contains="ValueError: input_features is not equal to feature_names_in_"):
        _ = model.get_feature_names_out(["second", "first"])
    with assert_raises(contains="ValueError: input_features is not equal to feature_names_in_"):
        _ = model.get_feature_names_out([])
    with assert_raises(contains="IndexError"):
        _ = model[3].get_n_leaves()
    assert_equal(model[-1].get_n_leaves(), model[2].get_n_leaves())

    _ = model.set_output(transform="table")
    assert_true(model.transform_output(X).isa[ColumnTable[DType.float64]]())
    var other = clone(model)
    assert_false(other.__sklearn_is_fitted__())
    assert_equal(other.get_params().random_state.value(), 31)
    assert_true(other.fit_transform_output(X).isa[ColumnTable[DType.float64]]())
    assert_false(Bool(other.feature_names_in_))
    _ = model.set_output(transform="default")
    assert_true(model.transform_output(X).isa[NDArray[DType.float64]]())


def weighted_transform[
    E: WeightedFitTransformer
](
    mut model: E,
    X: E.Input,
    weights: E.FitTransformWeight,
) raises -> E.Transformed:
    return model.fit_transform(X, sample_weight=weights)


def test_weights_ignored_target_and_tree_indicators() raises:
    var X = data()
    var model = RandomTreesEmbedding(3, sparse_output=False, random_state=31)
    var weights = zeros[DType.float64](Shape(12))
    weights[Item(4)] = 1
    var output = weighted_transform(model, X, weights)
    assert_equal(output.shape[1], 3)
    for cell in range(output.size):
        assert_equal(output.unsafe_get(cell), 1.0)
    var y = zeros[DType.float64](Shape(1))
    y[Item(0)] = Float64("nan")
    var ignored = model.fit_transform(X, y^, weights^)
    for cell in range(output.size):
        assert_equal(ignored.unsafe_get(cell), output.unsafe_get(cell))
    with assert_raises(contains="sample_weight"):
        _ = model.fit(X, sample_weight=zeros[DType.float64](Shape(4)))
    var rows = model.estimators_samples_()
    for tree_rows in rows:
        for row in range(12):
            assert_equal(tree_rows[Item(row)], Int64(row))


def test_warm_failure_and_ordinary_refit() raises:
    var X = data()
    var model = RandomTreesEmbedding(
        3,
        sparse_output=False,
        random_state=31,
        warm_start=True,
    )
    _ = model.fit(X)
    var saved = model.copy()
    var before = model.get_feature_names_out()
    _ = model.set_params(n_estimators=2)
    with assert_raises(contains="n_estimators"):
        _ = model.fit(X)
    assert_equal(len(model), 3)
    assert_equal(model.get_feature_names_out(), before)
    _ = model.set_params(n_estimators=5)
    with assert_raises(contains="ValueError: X has 3 features, but RandomTreesEmbedding is expecting 2 features as input."):
        _ = model.fit(zeros[DType.float64](Shape(12, 3)))
    assert_equal(len(model), 3)

    _ = model.set_params(
        n_estimators=2, warm_start=False, max_depth=Optional[Int](1)
    )
    _ = model.fit(X)
    assert_equal(len(model), 2)
    assert_equal(len(model.get_feature_names_out()), 4)
    assert_equal(saved.get_feature_names_out(), before)
    assert_equal(len(saved), 3)


def test_pipeline_matches_manual_fit() raises:
    var X = data()
    var scaler = StandardScaler()
    var embedding = RandomTreesEmbedding(3, sparse_output=False, random_state=31)
    var pipeline = make_pipeline(clone(scaler), clone(embedding))
    _ = pipeline.fit(X)
    var actual = pipeline.transform(X)
    var expected = embedding.fit_transform(scaler.fit_transform(X))
    assert_equal(actual.shape[0], expected.shape[0])
    assert_equal(actual.shape[1], expected.shape[1])
    for cell in range(expected.size):
        assert_equal(actual.unsafe_get(cell), expected.unsafe_get(cell))


def test_warm_refit_rebuilds_vocabulary() raises:
    var X = data()
    var model = RandomTreesEmbedding(
        3, sparse_output=False, random_state=31, warm_start=True,
    )
    _ = model.fit(X)
    var one = zeros[DType.float64](Shape(1, 2))
    var encoded = model.fit_transform(one)
    assert_equal(encoded.shape[1], len(model))
    with assert_raises(contains="unknown categories"):
        _ = model.transform(X)
    var infinite = X.copy()
    infinite[Item(0, 0)] = Float64("inf")
    with assert_raises(contains="infinite features"):
        _ = model.fit(infinite)
    assert_equal(model.transform(one).size, len(model))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
