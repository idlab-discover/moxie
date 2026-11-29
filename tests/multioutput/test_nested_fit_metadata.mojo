"""Fit each output through a component with multiple fit-weight requests."""

from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.linear_model import Ridge, RidgeClassifier
from moxie.multioutput import (
    ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain, StringTarget,
)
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
    var model = MultiOutputRegressor(component.copy(), n_jobs=2)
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
    var parent_metadata = metadata.copy()
    parent_metadata["outer"] = outer.copy()
    _ = parent.fit(X, Y, metadata=parent_metadata)
    emit("PARENT", parent.predict(X))
    emit("OUTER", parent.transformer.mean_.value())

    _ = model.fit(X, Y, metadata={})
    _ = fresh.fit(X, Y)
    assert_equal(model.predict(X).tolist(), fresh.predict(X).tolist())
    assert_false(Bool(model.feature_names_in_))

    var chain = RegressorChain(component^, cv=2, order=List[Int]([1, 0]))
    var fresh_chain = clone(chain)
    assert_false(fresh_chain.__sklearn_is_fitted__())
    var chain_requests = fresh_chain.get_fit_weight_requests()
    assert_equal(len(chain_requests), 2)
    assert_equal(chain_requests[0].requested_name().value(), "scale")
    assert_equal(chain_requests[1].requested_name().value(), "center")
    with assert_raises(contains="unexpected fit metadata"):
        _ = fresh_chain.fit(X, Y, metadata={"scale": scale.copy(), "typo": center.copy()})
    _ = fresh_chain.estimator.estimator.transformer.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh_chain.fit(X, Y, metadata={"scale": scale.copy(), "sample_weight": center.copy()})
    assert_false(fresh_chain.__sklearn_is_fitted__())

    # The second link sees out-of-fold predictions from unweighted clones.
    _ = chain.fit(table, Y, metadata=metadata)
    assert_equal(chain.order_, [1, 0])
    assert_equal(chain.feature_names_in_.value(), ["a", "b"])
    assert_false(chain.estimator.__sklearn_is_fitted__())
    var chain_predictions = chain.predict(table)
    emit("CHAIN_CV", chain_predictions)
    emit("CHAIN_SCALE", chain.estimators_[0].transformer.scale_.value())
    emit("CHAIN_CV_CENTER", chain.estimators_[1].estimator.transformer.mean_.value())

    with assert_raises(contains="sample_weight"):
        _ = chain.fit(X, Y, metadata={"scale": scale.copy(), "center": X.copy()})
    assert_equal(chain.predict(table).tolist(), chain_predictions.tolist())
    assert_equal(chain.order_, [1, 0])
    assert_equal(chain.feature_names_in_.value(), ["a", "b"])

    var teacher_forced = RegressorChain(chain.estimator.copy(), order=List[Int]([1, 0]))
    _ = teacher_forced.fit(X, Y, metadata=metadata)
    emit("CHAIN_TEACHER", teacher_forced.predict(X))

    var chain_parent = make_pipeline(StandardScaler(), clone(chain))
    _ = chain_parent.transformer.set_fit_request(sample_weight="outer")
    _ = chain_parent.fit(X, Y, metadata=parent_metadata)
    emit("CHAIN_PARENT", chain_parent.predict(X))
    emit("CHAIN_OUTER", chain_parent.transformer.mean_.value())

    _ = chain.fit(X, Y, metadata={})
    _ = fresh_chain.fit(X, Y)
    assert_equal(chain.predict(X).tolist(), fresh_chain.predict(X).tolist())
    assert_false(Bool(chain.feature_names_in_))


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
    var parent_metadata = metadata.copy()
    parent_metadata["outer"] = outer.copy()
    _ = parent.fit(X, Y, metadata=parent_metadata)
    emit("CLASS_PARENT_LABELS", parent.predict(X))
    emit("CLASS_PARENT_PROBA", parent.predict_proba(X)[1])
    emit("CLASS_OUTER", parent.transformer.mean_.value())

    _ = model.fit(X, Y, metadata={})
    _ = fresh.fit(X, Y)
    assert_equal(model.predict(X).tolist(), fresh.predict(X).tolist())
    assert_equal(model.predict_proba(X)[1].tolist(), fresh.predict_proba(X)[1].tolist())
    assert_false(Bool(model.feature_names_in_))

    var strings = List[String](capacity=24)
    for i in range(12):
        Y[Item(i, 1)] = -3 if i % 3 == 0 else 5
        strings.append("noir" if i % 2 == 0 else "écru")
        strings.append("α" if i % 3 == 0 else "β")
    var chain = ClassifierChain(
        model.estimator.copy(), cv=3, order=List[Int]([1, 0]), chain_method=String("predict_proba"),
    )
    var fresh_chain = clone(chain)
    assert_false(fresh_chain.__sklearn_is_fitted__())
    var chain_requests = fresh_chain.get_fit_weight_requests()
    assert_equal(len(chain_requests), 2)
    assert_equal(chain_requests[0].requested_name().value(), "scale")
    assert_equal(chain_requests[1].requested_name().value(), "train")
    with assert_raises(contains="unexpected fit metadata"):
        _ = fresh_chain.fit(X, Y, metadata={"scale": scale.copy(), "typo": train.copy()})
    _ = fresh_chain.estimator.estimator.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = fresh_chain.fit(X, Y, metadata={"scale": scale.copy(), "sample_weight": train.copy()})
    assert_false(fresh_chain.__sklearn_is_fitted__())

    _ = chain.fit(table, Y, metadata=metadata)
    assert_false(chain.estimator.__sklearn_is_fitted__())
    assert_equal(chain.feature_names_in_.value(), ["a", "b"])
    assert_equal(chain.order_, [1, 0])
    assert_equal(chain.chain_method_, "predict_proba")
    assert_equal(chain.classes_[0].tolist(), [-3, 5])
    assert_equal(chain.classes_[1].tolist(), [-2, 7])
    var chain_labels = chain.predict(table)
    var chain_proba = chain.predict_proba(table)
    emit("CLASS_CHAIN_CV_LABELS", chain_labels)
    emit("CLASS_CHAIN_CV_PROBA", chain_proba)
    emit("CLASS_CHAIN_CV_MEAN", chain.estimators_[1].transformer.mean_.value())
    emit("CLASS_CHAIN_CV_COUNT", chain.estimators_[1].estimator.class_count_)

    with assert_raises(contains="one-dimensional"):
        _ = chain.fit(X, Y, metadata={"scale": scale.copy(), "train": X.copy()})
    assert_equal(chain.predict(table).tolist(), chain_labels.tolist())
    assert_equal(chain.predict_proba(table).tolist(), chain_proba.tolist())
    assert_equal(chain.feature_names_in_.value(), ["a", "b"])
    assert_equal(chain.order_, [1, 0])
    assert_equal(chain.chain_method_, "predict_proba")
    assert_equal(chain.classes_[0].tolist(), [-3, 5])
    assert_equal(chain.classes_[1].tolist(), [-2, 7])

    var teacher_forced = ClassifierChain(chain.estimator.copy(), order=List[Int]([1, 0]))
    _ = teacher_forced.fit(X, Y, metadata=metadata)
    emit("CLASS_CHAIN_TEACHER_LABELS", teacher_forced.predict(X))
    emit("CLASS_CHAIN_TEACHER_PROBA", teacher_forced.predict_proba(X))

    var chain_parent = make_pipeline(StandardScaler(), clone(chain))
    _ = chain_parent.transformer.set_fit_request(sample_weight="outer")
    _ = chain_parent.fit(X, Y, metadata=parent_metadata)
    emit("CLASS_CHAIN_PARENT_LABELS", chain_parent.predict(X))
    emit("CLASS_CHAIN_PARENT_PROBA", chain_parent.predict_proba(X))
    emit("CLASS_CHAIN_OUTER", chain_parent.transformer.mean_.value())

    comptime Component = type_of(chain.estimator)
    var string_chain = ClassifierChain[Component, string_labels=True](
        chain.estimator.copy(), cv=3, order=List[Int]([1, 0]), chain_method=String("predict_proba"),
    )
    _ = string_chain.fit(X, StringTarget(strings, 12, 2), metadata=metadata)
    assert_equal(string_chain.classes_[0], ["α", "β"])
    assert_equal(string_chain.classes_[1], ["noir", "écru"])
    assert_equal(string_chain.predict_proba(X).tolist(), chain_proba.tolist())
    var string_labels = string_chain.predict(X)
    for i in range(12):
        assert_equal(string_labels.get(i, 0), "noir" if chain_labels.item(i, 0) == -2 else "écru")
        assert_equal(string_labels.get(i, 1), "α" if chain_labels.item(i, 1) == -3 else "β")

    _ = chain.fit(X, Y, metadata={})
    _ = fresh_chain.fit(X, Y)
    assert_equal(chain.predict(X).tolist(), fresh_chain.predict(X).tolist())
    assert_equal(chain.predict_proba(X).tolist(), fresh_chain.predict_proba(X).tolist())
    assert_false(Bool(chain.feature_names_in_))


def check_float32_metadata() raises:
    comptime Single = NDArray[DType.float32]
    var X = Single(Shape(8, 2))
    var y = Single(Shape(8, 2))
    var labels = NDArray[DType.int64](Shape(8, 2))
    var scale = Single(Shape(8))
    var center = Single(Shape(8))
    var outer = Single(Shape(8))
    for i in range(8):
        var second = (i * 5) % 7
        X[Item(i, 0)] = Float32(i)
        X[Item(i, 1)] = Float32(second)
        y[Item(i, 0)] = Float32(i * i - 3 * i)
        y[Item(i, 1)] = Float32((i * 11) % 13)
        labels[Item(i, 0)] = -2 if i < 4 else 7
        labels[Item(i, 1)] = -3 if second < 3 else 5
        scale[Item(i)] = Float32(1 + i % 3)
        center[Item(i)] = Float32(1 + i % 5)
        outer[Item(i)] = Float32(8 - i)

    var scaling = StandardScaler[DType.float32](with_mean=False)
    var centering = StandardScaler[DType.float32](with_std=False)
    _ = scaling.set_fit_request(sample_weight="scale")
    _ = centering.set_fit_request(sample_weight="center")
    var regressor = make_pipeline(
        scaling.copy(), centering.copy(), Ridge[DType.float32](0.5, fit_intercept=False),
    )
    var metadata = {"scale": scale.copy(), "center": center.copy()}
    var table = ColumnTable(X, List[String](["a", "b"]))
    var independent = MultiOutputRegressor[type_of(regressor), DType.float32](regressor.copy())
    _ = independent.fit(X, y, metadata=metadata)
    emit("F32_REG", independent.predict(X))

    var chain = RegressorChain[type_of(regressor), DType.float32](
        regressor^, cv=2, order=List[Int]([1, 0]),
    )
    _ = chain.fit(table, y, metadata=metadata)
    var predictions = chain.predict(table)
    emit("F32_REG_CHAIN", predictions)
    emit("F32_REG_CHAIN_CENTER", chain.estimators_[1].estimator.transformer.mean_.value())
    with assert_raises(contains="unexpected fit metadata"):
        _ = chain.fit(table, y, metadata={"scale": scale.copy(), "typo": center.copy()})
    assert_equal(chain.predict(table).tolist(), predictions.tolist())
    assert_equal(chain.feature_names_in_.value(), ["a", "b"])

    var parent = make_pipeline(StandardScaler[DType.float32](), clone(chain))
    _ = parent.transformer.set_fit_request(sample_weight="outer")
    var parent_metadata = metadata.copy()
    parent_metadata["outer"] = outer^
    _ = parent.fit(X, y, metadata=parent_metadata)
    emit("F32_REG_PARENT", parent.predict(X))
    emit("F32_REG_OUTER", parent.transformer.mean_.value())

    var classifier = make_pipeline(scaling^, centering^, RidgeClassifier[DType.float32](0.5))
    var multi = MultiOutputClassifier[type_of(classifier), DType.float32](classifier.copy())
    _ = multi.fit(table, labels, metadata=metadata)
    assert_equal(multi.classes_[1].tolist(), [-3, 5])
    emit("F32_CLASS_LABELS", multi.predict(table))
    emit("F32_CLASS_CENTER", multi.estimators_[1].estimator.transformer.mean_.value())

    var class_chain = ClassifierChain[type_of(classifier), DType.float32](
        classifier^, cv=2, order=List[Int]([1, 0]),
    )
    _ = class_chain.fit(X, labels, metadata=metadata)
    emit("F32_CLASS_CHAIN_LABELS", class_chain.predict(X))
    emit("F32_CLASS_CHAIN_CENTER", class_chain.estimators_[1].estimator.transformer.mean_.value())
    var unweighted = clone(class_chain)
    _ = unweighted.fit(X, labels)
    _ = class_chain.fit(X, labels, metadata={})
    assert_equal(class_chain.predict(X).tolist(), unweighted.predict(X).tolist())


def main() raises:
    check_regressor()
    check_classifier()
    check_float32_metadata()
