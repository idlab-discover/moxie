"""Pipeline fit metadata and runtime isotonic transform output."""
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from numojo import NDArray, Shape, array
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.isotonic import IsotonicRegression
from moxie.pipeline import Passthrough, make_pipeline
from moxie.preprocessing import StandardScaler
from parity_io import ResultLine


def check[dtype: DType]() raises:
    var X = NDArray[dtype](Shape(4, 1))
    var y = NDArray[dtype](Shape(4))
    var scale_weights = NDArray[dtype](Shape(4))
    var model_weights = NDArray[dtype](Shape(4))
    var targets: List[Int] = [0, 4, 2, 8]
    for i in range(4):
        X.itemset(i, Scalar[dtype](i))
        y.itemset(i, Scalar[dtype](targets[i]))
        scale_weights.itemset(i, Scalar[dtype](5 if i == 3 else 1))
        model_weights.itemset(i, Scalar[dtype](3 if i == 2 else 1))

    var pipe = make_pipeline(StandardScaler[dtype](), IsotonicRegression[dtype]())
    _ = pipe.transformer.set_fit_request(sample_weight=True)
    var shared = {"sample_weight": model_weights.copy()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit(X, y, metadata=shared)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform(X, y.copy(), metadata=shared)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform_table(X, y.copy(), metadata=shared)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform_output(X, y.copy(), metadata=shared)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.__sklearn_is_fitted__())

    _ = pipe.transformer.set_fit_request(sample_weight=String("scale_weights"))
    _ = pipe.estimator.set_fit_request(sample_weight=String("model_weights"))
    var separate = {"scale_weights": scale_weights.copy(), "model_weights": model_weights.copy()}
    var invalid = separate.copy()
    invalid["typo"] = scale_weights.copy()
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit(X, y, metadata=invalid)
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = pipe.fit_transform(X, y.copy(), metadata=invalid)
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(X, y.copy(), metadata=invalid)
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(X, y.copy(), metadata=invalid)
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform(X, metadata=separate)
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform_table(X, metadata=separate)
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform_output(X, metadata=separate)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    assert_false(pipe.__sklearn_is_fitted__())

    var result = ResultLine(String(dtype))
    var training = pipe.fit_transform(X, y.copy(), metadata=separate)
    assert_equal(training.shape.tolist(), [4])
    result.add("separate_training", training)
    result.add("separate_training_mean", pipe.transformer.mean_.value())
    var table = pipe.fit_transform_table(X, y.copy(), metadata=separate)
    assert_equal(table.schema().names, ["isotonicregression0"])
    assert_equal(table.schema().dtypes, [String(dtype)])
    assert_equal(table.values().shape.tolist(), [4, 1])
    result.add("separate_labeled_training", table.values())
    var selected = pipe.fit_transform_output(X, y.copy(), metadata=separate)
    assert_true(selected.isa[NDArray[dtype]]())
    assert_equal(selected[NDArray[dtype]].shape.tolist(), [4])
    result.add("separate_selected_training", selected[NDArray[dtype]])
    var empty = pipe.fit_transform_output(X, y.copy(), metadata={})
    assert_true(empty.isa[NDArray[dtype]]())
    result.add("empty_selected_training", empty[NDArray[dtype]])
    var fitted = pipe.fit(X, y, metadata=separate).predict(X)
    assert_equal(fitted.ndim, 1)
    assert_equal(fitted.shape[0], 4)
    assert_equal(fitted.item(1), Scalar[dtype](2.5))
    result.add("separate", fitted)
    result.add("separate_mean", pipe.transformer.mean_.value())
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.fit(X, y, metadata=separate).predict(X).item(1), fitted.item(1))

    _ = pipe.transformer.set_fit_request(sample_weight=True)
    _ = pipe.estimator.set_fit_request(sample_weight=True)
    result.add("shared", pipe.fit(X, y, metadata=shared).predict(X))
    result.add("shared_mean", pipe.transformer.mean_.value())
    result.add("shared_training", pipe.fit_transform(X, y.copy(), metadata=shared))

    _ = pipe.estimator.set_fit_request(sample_weight=False)
    result.add("prefix_only", pipe.fit(X, y, metadata=shared).predict(X))
    result.add("prefix_only_training", pipe.fit_transform(X, y.copy(), metadata=shared))
    _ = pipe.estimator.set_fit_request(sample_weight=True)
    _ = pipe.transformer.set_fit_request(sample_weight=False)
    result.add("declined", pipe.fit(X, y, metadata=shared).predict(X))
    result.add("declined_mean", pipe.transformer.mean_.value())
    result.add("empty", pipe.fit(X, y, metadata={}).predict(X))
    result.add("empty_training", pipe.fit_transform(X, y.copy(), metadata={}))

    var terminal_only = make_pipeline(Passthrough[NDArray[dtype]](), IsotonicRegression[dtype]())
    _ = terminal_only.estimator.set_fit_request(sample_weight=True)
    result.add("terminal_only", terminal_only.fit(X, y, metadata=shared).predict(X))
    result.add("terminal_only_training", terminal_only.fit_transform(X, y.copy(), metadata=shared))
    assert_equal(scale_weights.item(3), Scalar[dtype](5))
    assert_equal(model_weights.item(2), Scalar[dtype](3))
    check_nested(X, y, scale_weights, model_weights, result)
    check_selected_output(X, y, result)
    check_isotonic_prefix(X, y, model_weights, scale_weights, result)
    result.emit()


def check_isotonic_prefix[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], prefix_weights: NDArray[dtype],
    final_weights: NDArray[dtype], mut result: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    var pipe = make_pipeline(IsotonicRegression[dtype](), IsotonicRegression[dtype]())
    _ = pipe.estimator.set_fit_request(sample_weight=True)
    var final_only = {"sample_weight": final_weights.copy()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit(X, y, metadata=final_only)
    assert_false(pipe.transformer.__sklearn_is_fitted__())

    var metadata = {
        "prefix_weights": prefix_weights.copy(), "sample_weight": final_weights.copy(),
    }

    _ = pipe.transformer.set_fit_request(sample_weight="prefix_weights")
    _ = pipe.transformer.set_score_request(sample_weight="unused_score_weights")
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform(X, metadata=metadata)
    var invalid = metadata.copy()
    invalid["unused_score_weights"] = prefix_weights.copy()
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit(X, y, metadata=invalid)
    assert_false(pipe.transformer.__sklearn_is_fitted__())

    result.add("isotonic_prefix_predict", pipe.fit(X, y, metadata=metadata).predict(X))
    var training = pipe.transformer.transform(X)
    assert_equal(training.shape.tolist(), [4])
    assert_equal(training.item(1), Scalar[dtype](2.5))
    result.add("isotonic_prefix_training", training)
    result.add("isotonic_prefix_fit_transform", pipe.fit_transform(X, y.copy(), metadata=metadata))
    var table = pipe.fit_transform_table(X, y.copy(), metadata=metadata)
    assert_equal(table.schema().names, ["isotonicregression0"])
    result.add("isotonic_prefix_fit_transform_table", table.values())
    var selected = pipe.fit_transform_output(X, y.copy(), metadata=metadata)
    assert_true(selected.isa[Dense]())
    result.add("isotonic_prefix_fit_transform_output", selected[Dense])

    _ = pipe.transformer.set_fit_request(sample_weight=False)
    _ = pipe.fit(X, y, metadata=final_only)
    var unweighted = pipe.transformer.transform(X)
    assert_equal(unweighted.item(1), Scalar[dtype](3))
    result.add("isotonic_prefix_declined", unweighted)


def check_selected_output[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], mut result: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var query = array([Scalar[dtype](2.5), Scalar[dtype](0.5), Scalar[dtype](1.5)], [3, 1])
    var flat = make_pipeline(StandardScaler[dtype](), IsotonicRegression[dtype]())
    with assert_raises(contains="NotFittedError"):
        _ = flat.transform_output(query)
    with assert_raises(contains="requires y"):
        _ = flat.fit_transform_output(X)
    assert_false(flat.transformer.__sklearn_is_fitted__())

    var default_training = flat.fit_transform_output(X, y.copy())
    assert_true(default_training.isa[Dense]())
    result.add("output_default_training", default_training[Dense])
    var selected = flat.set_output(transform="table").transform_output(query)
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].schema().names, ["isotonicregression0"])
    assert_equal(selected[Table].schema().dtypes, [String(dtype)])
    result.add("output_flat_table", selected[Table].values())

    var nested = make_pipeline(
        StandardScaler[dtype](), StandardScaler[dtype](), IsotonicRegression[dtype](),
    )
    _ = nested.set_output(transform="table")
    var fresh = clone(nested)
    assert_false(fresh.__sklearn_is_fitted__())
    var training = fresh.fit_transform_output(X, y.copy())
    assert_true(training.isa[Table]())
    assert_true(fresh.transformer.transform_output(X).isa[Table]())
    assert_equal(training[Table].schema().names, ["isotonicregression0"])
    assert_equal(training[Table].schema().dtypes, [String(dtype)])
    result.add("output_nested_table_training", training[Table].values())
    var retained = fresh.set_output(transform=None).transform_output(query)
    assert_true(retained.isa[Table]())
    result.add("output_nested_table", retained[Table].values())
    var reset = fresh.set_output(transform="default").transform_output(query)
    assert_true(reset.isa[Dense]())
    result.add("output_nested_reset", reset[Dense])


def check_nested[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], scale_weights: NDArray[dtype],
    model_weights: NDArray[dtype], mut result: ResultLine,
) raises:
    var nested = make_pipeline(
        StandardScaler[dtype](), StandardScaler[dtype](), IsotonicRegression[dtype](),
    )
    _ = nested.transformer.set_fit_request(sample_weight=True)
    _ = nested.estimator.transformer.set_fit_request(sample_weight=True)
    var shared = {"sample_weight": model_weights.copy()}
    var invalid = shared.copy()
    invalid["typo"] = scale_weights.copy()
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.fit(X, y, metadata=invalid)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = nested.fit(X, y, metadata=shared)
    with assert_raises(contains="Pipeline.fit_transform got unexpected metadata keys"):
        _ = nested.fit_transform(X, y.copy(), metadata=invalid)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = nested.fit_transform_table(X, y.copy(), metadata=shared)
    assert_false(nested.transformer.__sklearn_is_fitted__())
    assert_false(nested.estimator.transformer.__sklearn_is_fitted__())
    assert_false(nested.__sklearn_is_fitted__())

    _ = nested.estimator.estimator.set_fit_request(sample_weight=True)
    result.add("nested_shared_training", nested.fit_transform(X, y.copy(), metadata=shared))
    result.add("nested_shared", nested.fit(X, y, metadata=shared).predict(X))
    result.add("nested_shared_outer_mean", nested.transformer.mean_.value())
    result.add("nested_shared_inner_mean", nested.estimator.transformer.mean_.value())

    _ = nested.transformer.set_fit_request(sample_weight=String("outer_weights"))
    _ = nested.estimator.transformer.set_fit_request(sample_weight=String("inner_weights"))
    var inner_weights = model_weights.copy()
    inner_weights.itemset(0, Scalar[dtype](4))
    var separate = {
        "outer_weights": scale_weights.copy(),
        "inner_weights": inner_weights^,
        "sample_weight": model_weights.copy(),
    }
    var fresh = clone(nested)
    assert_false(fresh.__sklearn_is_fitted__())
    var table = fresh.fit_transform_table(X, y.copy(), metadata=separate)
    assert_equal(table.schema().names, ["isotonicregression0"])
    assert_equal(table.schema().dtypes, [String(dtype)])
    assert_equal(table.values().shape.tolist(), [4, 1])
    result.add("nested_separate_labeled_training", table.values())
    var selected = fresh.set_output(transform="table").fit_transform_output(
        X, y.copy(), metadata=separate,
    )
    assert_true(selected.isa[ColumnTable[dtype]]())
    ref selected_table = selected[ColumnTable[dtype]]
    assert_equal(selected_table.schema().names, ["isotonicregression0"])
    assert_equal(selected_table.schema().dtypes, [String(dtype)])
    assert_equal(selected_table.values().shape.tolist(), [4, 1])
    result.add("nested_separate_selected_training", selected_table.values())
    result.add("nested_selected_outer_mean", fresh.transformer.mean_.value())
    result.add("nested_selected_inner_mean", fresh.estimator.transformer.mean_.value())
    result.add("nested_separate_training", fresh.fit_transform(X, y.copy(), metadata=separate))
    result.add("nested_separate", fresh.fit(X, y, metadata=separate).predict(X))
    result.add("nested_separate_outer_mean", fresh.transformer.mean_.value())
    result.add("nested_separate_inner_mean", fresh.estimator.transformer.mean_.value())
    result.add("nested_empty_training", fresh.fit_transform(X, y.copy(), metadata={}))
    result.add("nested_empty", fresh.fit(X, y, metadata={}).predict(X))

    var inner_only = make_pipeline(
        Passthrough[NDArray[dtype]](),
        StandardScaler[dtype](),
        IsotonicRegression[dtype](),
    )
    _ = inner_only.estimator.transformer.set_fit_request(sample_weight=True)
    _ = inner_only.estimator.estimator.set_fit_request(sample_weight=False)
    result.add("nested_inner_only_training", inner_only.fit_transform(X, y.copy(), metadata=shared))
    result.add("nested_inner_only", inner_only.fit(X, y, metadata=shared).predict(X))
    result.add("nested_inner_only_mean", inner_only.estimator.transformer.mean_.value())


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
