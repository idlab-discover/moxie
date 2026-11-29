"""Pair-aligned fit weights for a production OvO component pipeline."""

from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.multiclass import BinaryAdapter, OneVsOneClassifier
from moxie.naive_bayes import GaussianNB
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler

comptime Dense = NDArray[DType.float64]
comptime Component = Pipeline[StandardScaler[], BinaryAdapter[GaussianNB[]]]


def print_result(model: OneVsOneClassifier[Component], X: Dense) raises:
    var scores = model.decision_function(X)
    print(model.classes_.tolist())
    print(model.predict(X).tolist())
    print(scores.reshape(Shape(scores.size)).tolist())
    var binary_classes: List[Int64] = [0, 1]
    for child in model.estimators_:
        assert_equal(child.get_classes().tolist(), binary_classes)
        print(child.transformer.mean_.value().tolist())
        print(child.estimator.estimator.class_count_.tolist())


def main() raises:
    var X = Dense(Shape(9, 2))
    var y = NDArray[DType.int64](Shape(9))
    var scale = Dense(Shape(9))
    var train = Dense(Shape(17))
    var outer = Dense(Shape(9))
    for i in range(9):
        X[Item(i, 0)] = Float64((i % 3) * 2 + i // 3)
        X[Item(i, 1)] = Float64((i * 5) % 7)
        y[Item(i)] = Int64(-7 + 5 * (i % 3))
        scale[Item(i)] = Float64(1 + i % 4)
        train[Item(16 - 2 * i)] = Float64(i + 1)
        outer[Item(i)] = Float64(9 - i)

    var gaussian = GaussianNB()
    _ = gaussian.set_fit_request(sample_weight="train")
    var component = make_pipeline(StandardScaler(), BinaryAdapter(gaussian^))
    _ = component.transformer.set_fit_request(sample_weight="scale")
    var model = OneVsOneClassifier(component^, n_jobs=2)
    var fresh = clone(model)
    var requests = fresh.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "scale")
    assert_equal(requests[1].requested_name().value(), "train")
    with assert_raises(contains="unexpected metadata keys"):
        _ = fresh.fit(X, y, metadata={"scale": scale.copy(), "typo": scale.copy()})
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.estimator.estimator.estimator.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh.fit(X, y, metadata={"scale": scale.copy(), "sample_weight": scale.copy()})
    assert_false(fresh.__sklearn_is_fitted__())

    var metadata = {
        "scale": scale.copy(),
        "train": train.view_with_layout(Shape(9), NDArrayStrides(-2), 16),
    }
    var table = ColumnTable(X, ["a", "b"])
    _ = model.fit(table, y, metadata=metadata)
    assert_equal(model.feature_names_in_.value(), List[String](["a", "b"]))
    assert_false(model.estimator.__sklearn_is_fitted__())
    var fitted = model.decision_function(table)
    print_result(model, X)

    with assert_raises(contains="sample_weight"):
        _ = model.fit(X, y, metadata={"scale": scale.copy(), "train": X.copy()})
    assert_equal(model.feature_names_in_.value(), List[String](["a", "b"]))
    assert_equal(model.decision_function(table).tolist(), fitted.tolist())

    var parent = make_pipeline(StandardScaler(), clone(model))
    _ = parent.transformer.set_fit_request(sample_weight="outer")
    metadata["outer"] = outer.copy()
    _ = parent.fit(X, y, metadata=metadata)
    print(parent.transformer.mean_.value().tolist())
    var transformed = parent.transformer.transform(X)
    print_result(parent.estimator, transformed)
    assert_equal(parent.predict(X).tolist(), parent.estimator.predict(transformed).tolist())

    # An already pair-sized vector passes through unchanged to each child.
    var pair_train = Dense(Shape(6))
    for i in range(6):
        pair_train[Item(i)] = Float64(2 + i)
    _ = model.fit(X, y, metadata={"scale": scale.copy(), "train": pair_train^})
    assert_false(Bool(model.feature_names_in_))
    print_result(model, X)

    _ = model.fit(X, y, metadata={})
    _ = fresh.fit(X, y)
    assert_equal(model.decision_function(X).tolist(), fresh.decision_function(X).tolist())
