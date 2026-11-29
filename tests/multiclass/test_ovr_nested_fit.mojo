"""Route distinct fit weights through a binary target adapter around a pipeline."""

from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.multiclass import BinaryAdapter, OneVsRestClassifier
from moxie.naive_bayes import GaussianNB
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

comptime Dense = NDArray[DType.float64]


def main() raises:
    var X = Dense(Shape(9, 2))
    var y = NDArray[DType.int64](Shape(9))
    var scale = Dense(Shape(9))
    var train = Dense(Shape(9))
    var outer = Dense(Shape(9))
    for i in range(9):
        X[Item(i, 0)] = Float64((i % 3) * 2 + i // 3)
        X[Item(i, 1)] = Float64((i * 5) % 7)
        y[Item(i)] = Int64(-7 + 5 * (i % 3))
        scale[Item(i)] = Float64(1 + i % 4)
        train[Item(i)] = Float64(i + 1)
        outer[Item(i)] = Float64(9 - i)

    var gaussian = GaussianNB()
    _ = gaussian.set_fit_request(sample_weight="train")
    var component = make_pipeline(StandardScaler(), gaussian^)
    _ = component.transformer.set_fit_request(sample_weight="scale")
    var model = OneVsRestClassifier(BinaryAdapter(component^), n_jobs=2)
    var fresh = clone(model)
    var requests = fresh.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "scale")
    assert_equal(requests[1].requested_name().value(), "train")
    with assert_raises(contains="unexpected metadata keys"):
        _ = fresh.fit(X, y, metadata={"scale": scale.copy(), "typo": train.copy()})
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.estimator.estimator.estimator.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh.fit(X, y, metadata={"scale": scale.copy(), "sample_weight": train.copy()})
    assert_false(fresh.__sklearn_is_fitted__())

    var metadata = {"scale": scale.copy(), "train": train.copy()}
    var table = ColumnTable(X, ["a", "b"])
    _ = model.fit(table, y, metadata=metadata)
    assert_equal(model.feature_names_in_.value(), List[String](["a", "b"]))
    var expected_classes: List[Int64] = [-7, -2, 3]
    var binary_classes: List[Int64] = [0, 1]
    assert_equal(model.classes_.tolist(), expected_classes)
    assert_false(model.estimator.__sklearn_is_fitted__())
    print(model.classes_.tolist())
    print(model.predict(table).tolist())
    var fitted = model.predict_proba(table)
    print(fitted.reshape(Shape(fitted.size)).tolist())
    for item in model.estimators_:
        ref child = item.estimator()
        assert_equal(child.get_classes().tolist(), binary_classes)
        print(child.estimator.transformer.mean_.value().tolist())
        print(child.estimator.estimator.class_count_.tolist())

    with assert_raises(contains="sample_weight"):
        _ = model.fit(X, y, metadata={"scale": scale.copy(), "train": X.copy()})
    assert_equal(model.feature_names_in_.value()[0], "a")
    assert_equal(model.predict_proba(table).tolist(), fitted.tolist())

    var parent = make_pipeline(StandardScaler(), clone(model))
    _ = parent.transformer.set_fit_request(sample_weight="outer")
    metadata["outer"] = outer.copy()
    _ = parent.fit(X, y, metadata=metadata)
    var nested = parent.predict_proba(X)
    print(parent.predict(X).tolist())
    print(nested.reshape(Shape(nested.size)).tolist())
    print(parent.transformer.mean_.value().tolist())
    for item in parent.estimator.estimators_:
        print(item.estimator().estimator.estimator.class_count_.tolist())

    _ = model.fit(X, y, metadata={})
    _ = fresh.fit(X, y)
    assert_equal(model.predict(X).tolist(), fresh.predict(X).tolist())
    assert_false(Bool(model.feature_names_in_))
