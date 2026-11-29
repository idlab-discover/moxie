"""Fit-request dispatch across preprocessing and isotonic regression."""
from std.testing import assert_equal, assert_false, assert_raises
from numojo import NDArray, Shape
from moxie.base import clone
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
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform(X, metadata=separate)
    with assert_raises(contains="requires y"):
        _ = pipe.fit_transform_table(X, metadata=separate)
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
    result.emit()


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
