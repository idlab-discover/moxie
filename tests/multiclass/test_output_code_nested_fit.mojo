"""Route fit weights through a production OutputCode component and its parent."""

from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.utils._random import RandomState
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.multiclass import BinaryAdapter, OutputCodeClassifier
from moxie.naive_bayes import GaussianNB
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import StandardScaler

comptime Dense = NDArray[DType.float64]
comptime Component = Pipeline[StandardScaler[], BinaryAdapter[GaussianNB[]]]


def print_checkpoint(
    model: OutputCodeClassifier[Component], X: Dense,
) raises:
    print(model.classes_.tolist())
    print(model.code_book_.reshape(Shape(model.code_book_.size)).tolist())
    print(model.predict(X).tolist())
    for component in model.estimators_:
        if component.is_constant():
            print(List[Int64]([component.constant()]))
        else:
            ref child = component.estimator()
            print(child.get_classes().tolist())
            print(child.transformer.mean_.value().tolist())
            print(child.estimator.estimator.class_count_.tolist())
            var proba = child.predict_proba(X)
            print(proba.reshape(Shape(proba.size)).tolist())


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
    var component = make_pipeline(StandardScaler(), BinaryAdapter(gaussian^))
    _ = component.transformer.set_fit_request(sample_weight="scale")
    var model = OutputCodeClassifier(component^, random_state=42, n_jobs=2)
    var fresh = clone(model)
    var requests = fresh.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "scale")
    assert_equal(requests[1].requested_name().value(), "train")
    var rng = RandomState(42)
    with assert_raises(contains="unexpected metadata keys"):
        _ = model.fit(
            X, y, metadata={"scale": scale.copy(), "typo": train.copy()}, random_state=rng,
        )
    assert_false(model.__sklearn_is_fitted__())
    _ = fresh.estimator.estimator.estimator.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh.fit(X, y, metadata={"scale": scale.copy(), "sample_weight": train.copy()})
    assert_false(fresh.__sklearn_is_fitted__())

    var metadata = {"scale": scale.copy(), "train": train.copy()}
    var table = ColumnTable(X, ["a", "b"])
    _ = model.fit(table, y, metadata=metadata, random_state=rng)
    assert_equal(model.feature_names_in_.value(), List[String](["a", "b"]))
    assert_false(model.estimator.__sklearn_is_fitted__())
    print_checkpoint(model, X)
    var fitted = model.predict(table)
    var book = model.code_book_.copy()
    with assert_raises(contains="sample_weight"):
        _ = model.fit(
            X, y, metadata={"scale": scale.copy(), "train": X.copy()}, random_state=rng,
        )
    assert_equal(model.feature_names_in_.value()[0], "a")
    assert_equal(model.predict(table).tolist(), fitted.tolist())
    assert_equal(model.code_book_.tolist(), book.tolist())
    print(rng.uniform())

    var parent = make_pipeline(StandardScaler(), clone(model))
    _ = parent.transformer.set_fit_request(sample_weight="outer")
    metadata["outer"] = outer.copy()
    _ = parent.fit(X, y, metadata=metadata)
    print(parent.predict(X).tolist())
    print(parent.transformer.mean_.value().tolist())
    print_checkpoint(parent.estimator, parent.transformer.transform(X))

    _ = model.fit(X, y, metadata={})
    _ = fresh.fit(X, y)
    assert_equal(model.predict(X).tolist(), fresh.predict(X).tolist())
    assert_false(Bool(model.feature_names_in_))
