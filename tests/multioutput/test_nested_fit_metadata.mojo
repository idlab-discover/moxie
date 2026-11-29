"""Fit each output through a component with multiple fit-weight requests."""

from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.linear_model import Ridge
from moxie.multioutput import MultiOutputClassifier, MultiOutputRegressor
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

comptime Dense = NDArray[DType.float64]


def emit[dtype: DType](name: String, values: NDArray[dtype]) raises:
    for value in values.reshape(Shape(values.size)).tolist():
        print(name, value)


def check_regressor() raises:
    var X = Dense(Shape(8, 2))
    var Y = Dense(Shape(8, 2))
    var scale = Dense(Shape(8))
    var center = Dense(Shape(8))
    var outer = Dense(Shape(8))
    for i in range(8):
        X[Item(i, 0)] = Float64(i)
        X[Item(i, 1)] = Float64((i * 5) % 7)
        Y[Item(i, 0)] = Float64(i * i - 3 * i)
        Y[Item(i, 1)] = Float64((i * 11) % 13)
        scale[Item(i)] = Float64(1 + i % 3)
        center[Item(i)] = Float64(1 + i % 5)
        outer[Item(i)] = Float64(8 - i)

    var component = make_pipeline(
        StandardScaler(with_mean=False), StandardScaler(with_std=False),
        Ridge(0.5, fit_intercept=False),
    )
    _ = component.transformer.set_fit_request(sample_weight="scale")
    _ = component.estimator.transformer.set_fit_request(sample_weight="center")
    var model = MultiOutputRegressor(component^, n_jobs=2)
    var fresh = clone(model)
    var requests = fresh.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "scale")
    assert_equal(requests[1].requested_name().value(), "center")

    with assert_raises(contains="unexpected fit metadata"):
        _ = fresh.fit(X, Y, metadata={"scale": scale.copy(), "typo": center.copy()})
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.estimator.estimator.transformer.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh.fit(X, Y, metadata={"scale": scale.copy(), "sample_weight": center.copy()})
    assert_false(fresh.__sklearn_is_fitted__())

    var metadata = {"scale": scale.copy(), "center": center.copy()}
    var table = ColumnTable(X, List[String](["a", "b"]))
    _ = model.fit(table, Y, metadata=metadata)
    assert_equal(model.feature_names_in_.value()[0], "a")
    assert_equal(len(model.estimators_), 2)
    assert_false(model.estimator.__sklearn_is_fitted__())
    var fitted = model.predict(table)
    emit("DIRECT", fitted)
    emit("SCALE", model.estimators_[0].transformer.scale_.value())
    emit("CENTER", model.estimators_[1].estimator.transformer.mean_.value())

    with assert_raises(contains="sample_weight"):
        _ = model.fit(X, Y, metadata={"scale": X.copy(), "center": center.copy()})
    assert_equal(model.predict(table).tolist(), fitted.tolist())

    var parent = make_pipeline(StandardScaler(), clone(model))
    _ = parent.transformer.set_fit_request(sample_weight="outer")
    metadata["outer"] = outer.copy()
    _ = parent.fit(X, Y, metadata=metadata)
    emit("PARENT", parent.predict(X))
    emit("OUTER", parent.transformer.mean_.value())

    _ = model.fit(X, Y, metadata={})
    _ = fresh.fit(X, Y)
    assert_equal(model.predict(X).tolist(), fresh.predict(X).tolist())
    assert_false(Bool(model.feature_names_in_))


def check_classifier() raises:
    var X = Dense(Shape(12, 2))
    var Y = NDArray[DType.int64](Shape(12, 2))
    var scale = Dense(Shape(12))
    var train = Dense(Shape(12))
    var outer = Dense(Shape(12))
    for i in range(12):
        X[Item(i, 0)] = Float64(i % 4 + i % 2)
        X[Item(i, 1)] = Float64((i * 7) % 13)
        Y[Item(i, 0)] = -2 if i % 2 == 0 else 7
        Y[Item(i, 1)] = Int64(10 + i % 3)
        scale[Item(i)] = Float64(1 + i % 3)
        train[Item(i)] = Float64(1 + i % 5) / 2
        outer[Item(i)] = Float64(12 - i)

    var component = make_pipeline(StandardScaler(), GaussianNB[NumericDomain[DType.int64]]())
    _ = component.transformer.set_fit_request(sample_weight="scale")
    _ = component.estimator.set_fit_request(sample_weight="train")
    var model = MultiOutputClassifier(component^, n_jobs=2)
    var fresh = clone(model)
    var requests = fresh.get_fit_weight_requests()
    assert_equal(len(requests), 2)
    assert_equal(requests[0].requested_name().value(), "scale")
    assert_equal(requests[1].requested_name().value(), "train")

    with assert_raises(contains="unexpected fit metadata"):
        _ = fresh.fit(X, Y, metadata={"scale": scale.copy(), "typo": train.copy()})
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.estimator.estimator.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh.fit(X, Y, metadata={"scale": scale.copy(), "sample_weight": train.copy()})
    assert_false(fresh.__sklearn_is_fitted__())

    var metadata = {"scale": scale.copy(), "train": train.copy()}
    var table = ColumnTable(X, List[String](["a", "b"]))
    _ = model.fit(table, Y, metadata=metadata)
    assert_equal(model.feature_names_in_.value(), List[String](["a", "b"]))
    assert_false(model.estimator.__sklearn_is_fitted__())
    assert_equal(model.classes_[0].tolist(), [-2, 7])
    assert_equal(model.classes_[1].tolist(), [10, 11, 12])
    var fitted = model.predict(table)
    var probabilities = model.predict_proba(table)
    emit("CLASS_LABELS", fitted)
    emit("CLASS_PROBA_0", probabilities[0])
    emit("CLASS_PROBA_1", probabilities[1])
    emit("CLASS_SCALE", model.estimators_[0].transformer.mean_.value())
    emit("CLASS_TRAIN_0", model.estimators_[0].estimator.class_count_)
    emit("CLASS_TRAIN_1", model.estimators_[1].estimator.class_count_)

    with assert_raises(contains="one-dimensional"):
        _ = model.fit(X, Y, metadata={"scale": scale.copy(), "train": X.copy()})
    assert_equal(model.predict(table).tolist(), fitted.tolist())
    assert_equal(model.predict_proba(table)[1].tolist(), probabilities[1].tolist())
    assert_equal(model.classes_[1].tolist(), [10, 11, 12])
    assert_equal(model.feature_names_in_.value(), List[String](["a", "b"]))

    var parent = make_pipeline(StandardScaler(), clone(model))
    _ = parent.transformer.set_fit_request(sample_weight="outer")
    metadata["outer"] = outer.copy()
    _ = parent.fit(X, Y, metadata=metadata)
    emit("CLASS_PARENT_LABELS", parent.predict(X))
    emit("CLASS_PARENT_PROBA", parent.predict_proba(X)[1])
    emit("CLASS_OUTER", parent.transformer.mean_.value())

    _ = model.fit(X, Y, metadata={})
    _ = fresh.fit(X, Y)
    assert_equal(model.predict(X).tolist(), fresh.predict(X).tolist())
    assert_equal(model.predict_proba(X)[1].tolist(), fresh.predict_proba(X)[1].tolist())
    assert_false(Bool(model.feature_names_in_))


def main() raises:
    check_regressor()
    check_classifier()
