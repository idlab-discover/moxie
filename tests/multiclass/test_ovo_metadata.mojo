"""Batch and incremental sample-weight routing with production OvO components."""

from moxie.base import Predictor, SupervisedEstimator, clone
from moxie.compose import ColumnTable
from moxie.isotonic import IsotonicRegression
from moxie.multiclass import BinaryAdapter, OneVsOneClassifier
from moxie.naive_bayes import MultinomialNB, NumericDomain
from moxie.svm import SVC
from numojo import NDArray, NDArrayStrides, Item, Shape, zeros
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises


def training_data[dtype: DType]() raises -> Tuple[NDArray[dtype], NDArray[DType.int64]]:
    var X = zeros[dtype](Shape(6, 3))
    var y = zeros[DType.int64](Shape(6))
    for row in range(6):
        var label = row % 3
        X[Item(row, label)] = Scalar[dtype](2 + row)
        X[Item(row, (label + 1) % 3)] = 1
        y[Item(row)] = Int64(7 - 5 * label)
    return (X^, y^)


def print_result[E: SupervisedEstimator & Predictor & Copyable & Deinitable, dtype: DType](
    model: OneVsOneClassifier[E, dtype], X: NDArray[dtype],
) raises:
    var predicted = model.predict(X)
    var decisions = model.decision_function(X)
    for i in range(model.n_classes_()):
        print(model.classes_.item(i), end=" ")
    print()
    for i in range(predicted.size):
        print(predicted.item(i), end=" ")
    print()
    for i in range(decisions.shape[0]):
        for j in range(decisions.shape[1]):
            print(decisions.item(i, j), end=" ")
    print()


def print_nb_result[dtype: DType](
    model: OneVsOneClassifier[MultinomialNB[NumericDomain[DType.int64], dtype], dtype],
    X: NDArray[dtype],
) raises:
    print_result(model, X)
    for component in model.estimators_:
        print(component.class_count_.item(0), component.class_count_.item(1), end=" ")
    print()


def check_list_weights[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsOneClassifier[Component, dtype]
    var data = training_data[dtype]()
    ref X = data[0]
    ref y = data[1]
    var model = Model(Component(alpha=0.5), n_jobs=2)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    var metadata = Dict[String, List[Float64]]()
    metadata["sample_weight"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, y, metadata=metadata)
    assert_false(model.__sklearn_is_fitted__())
    _ = model.estimator.set_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=metadata)
    _ = model.estimator.set_fit_request(sample_weight=True)
    var cloned = clone(model)
    assert_false(cloned.__sklearn_is_fitted__())
    _ = cloned.fit(X, y, metadata=metadata)
    print(dtype, "requested")
    print_nb_result(cloned, X)

    _ = model.estimator.set_fit_request(sample_weight=String("training"))
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=metadata)
    var aliased = Dict[String, List[Float64]]()
    aliased["training"] = metadata["sample_weight"].copy()
    var predicted = model.fit(X, y, metadata=aliased).predict(X)
    assert_equal(predicted.item(0), cloned.predict(X).item(0))
    print(dtype, "aliased")
    print_nb_result(model, X)

    aliased["unexpected"] = [1.0]
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=aliased)
    var invalid = Dict[String, List[Float64]]()
    invalid["training"] = [1.0]
    with assert_raises(contains="sample_weight"):
        _ = model.fit(X, y, metadata=invalid)
    assert_equal(model.estimators_[0].class_count_.item(0), 12.0)
    assert_equal(model.predict(X).item(0), predicted.item(0))

    # The reference forwards a vector that already has the pair's length.
    aliased = Dict[String, List[Float64]]()
    aliased["training"] = [1.0, 2.0, 4.0, 8.0]
    _ = model.fit(X, y, metadata=aliased)
    print(dtype, "pair-sized")
    print_nb_result(model, X)

    var empty = Dict[String, List[Float64]]()
    _ = model.fit(X, y, metadata=empty)
    print(dtype, "empty")
    print_nb_result(model, X)


def check_incremental_weights[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsOneClassifier[Component, dtype]
    var data = training_data[dtype]()
    ref X = data[0]
    ref y = data[1]
    var classes = NDArray[DType.int64](Shape(3))
    classes[Item(0)] = 7
    classes[Item(1)] = -3
    classes[Item(2)] = 2
    var first_rows: List[Int] = [0, 3]
    var first_X = X[first_rows]
    var first_y = zeros[DType.int64](Shape(2))
    first_y[Item(0)] = 7
    first_y[Item(1)] = 7

    var model = Model(Component(alpha=0.5), n_jobs=2)
    _ = model.estimator.set_fit_request(sample_weight=True)
    var metadata = Dict[String, List[Float64]]()
    metadata["sample_weight"] = [3.0, 5.0]
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.partial_fit(first_X, first_y, classes.copy(), metadata=metadata)
    _ = model.estimator.set_partial_fit_request(sample_weight=False)
    with assert_raises(contains="unexpected metadata"):
        _ = model.partial_fit(first_X, first_y, classes.copy(), metadata=metadata)
    assert_false(model.__sklearn_is_fitted__())

    _ = model.estimator.set_partial_fit_request(sample_weight=True)
    var online = clone(model)
    _ = online.partial_fit(first_X, first_y, classes.copy(), metadata=metadata)
    print(dtype, "incremental-first")
    for component in online.estimators_:
        if component.__sklearn_is_fitted__():
            print(1, component.class_count_.item(0), component.class_count_.item(1))
        else:
            print(0)

    _ = online.estimator.set_partial_fit_request(sample_weight=String("batch"))
    metadata["sample_weight"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    with assert_raises(contains="unexpected metadata"):
        _ = online.partial_fit(X, y, metadata=metadata)
    var aliased = Dict[String, List[Float64]]()
    aliased["batch"] = metadata["sample_weight"].copy()
    aliased["unexpected"] = [1.0]
    with assert_raises(contains="unexpected metadata"):
        _ = online.partial_fit(X, y, metadata=aliased)
    aliased = Dict[String, List[Float64]]()
    aliased["batch"] = metadata["sample_weight"].copy()
    _ = online.partial_fit(X, y, metadata=aliased)
    print(dtype, "incremental-alias")
    print_nb_result(online, X)

    # Two pairs accept these weights before the size mismatch in the last pair.
    var uneven_rows: List[Int] = [0, 1, 2, 3, 4]
    var uneven_X = X[uneven_rows]
    var uneven_y = y[uneven_rows]
    aliased["batch"] = [2.0, 3.0, 4.0]
    with assert_raises(contains="sample_weight"):
        _ = online.partial_fit(uneven_X, uneven_y, metadata=aliased)
    print(dtype, "incremental-rollback")
    print_nb_result(online, X)

    aliased["batch"] = [1.0, 2.0, 4.0, 8.0]
    _ = online.partial_fit(X, y, metadata=aliased)
    print(dtype, "incremental-pair-sized")
    print_nb_result(online, X)
    var empty = Dict[String, List[Float64]]()
    _ = online.partial_fit(X, y, metadata=empty)
    print(dtype, "incremental-empty")
    print_nb_result(online, X)


def check_array_weights() raises:
    var data = training_data[DType.float64]()
    ref X = data[0]
    ref y = data[1]
    var storage = zeros[DType.float64](Shape(12))
    var weights = storage.view_with_layout(Shape(6), NDArrayStrides(-2), 11)
    for row in range(6):
        weights[Item(row)] = Float64(row + 1)
    var metadata = Dict[String, NDArray[DType.float64]]()
    metadata["sample_weight"] = weights^
    var child = SVC(kernel="precomputed", C=0.02, tol=1e-9)
    _ = child.set_fit_request(sample_weight=True)
    var model = OneVsOneClassifier(BinaryAdapter(child^), n_jobs=2)
    var kernel = X @ X.T()
    _ = model.fit(kernel, y, metadata=metadata)
    print("float64 svc-precomputed")
    print_result(model, kernel)
    for indices in model.pairwise_indices_.value():
        for row in range(indices.size):
            print(indices.item(row), end=" ")
    print()


def check_float32_array_weights() raises:
    var X = NDArray[DType.float32](Shape(6, 1))
    var y = NDArray[DType.int64](Shape(6))
    var weights = NDArray[DType.float32](Shape(6))
    for row in range(6):
        X[Item(row, 0)] = Float32(row)
        y[Item(row)] = Int64(7 - 5 * (row % 3))
        weights[Item(row)] = Float32(row + 1)
    var metadata = Dict[String, NDArray[DType.float32]]()
    metadata["sample_weight"] = weights^
    comptime Component = IsotonicRegression[DType.float32]
    var child = Component(out_of_bounds="clip")
    _ = child.set_fit_request(sample_weight=True)
    var model = OneVsOneClassifier[Component, DType.float32](child^)
    _ = model.fit(X, y, metadata=metadata)
    print("float32 isotonic")
    print_result(model, X)


def check_feature_names[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsOneClassifier[Component, dtype]
    var data = training_data[dtype]()
    ref X = data[0]
    ref y = data[1]
    var names: List[String] = ["tokens", "counts", "flags"]
    var swapped: List[String] = ["counts", "tokens", "flags"]
    var table = ColumnTable(X, names)
    var reordered = ColumnTable(X, swapped)
    var renamed = ColumnTable(X, ["tokens", "counts", "other"])
    var model = Model(Component(alpha=0.5), n_jobs=2)
    assert_false(Bool(model.feature_names_in_))
    with assert_raises(contains="NotFittedError"):
        _ = model.decision_function(table)

    _ = model.estimator.set_fit_request(sample_weight=String("training"))
    var metadata = Dict[String, List[Float64]]()
    metadata["training"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    var decisions = model.fit(table, y, metadata=metadata).decision_function(table)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.n_features_in_.value(), 3)
    for component in model.estimators_:
        assert_false(Bool(component.feature_names_in_))
    var predicted = model.predict(table)
    var array_prediction = model.predict(X)
    var array_decisions = model.decision_function(X)
    for row in range(X.shape[0]):
        assert_equal(predicted.item(row), array_prediction.item(row))
        for column in range(3):
            assert_equal(decisions.item(row, column), array_decisions.item(row, column))
    var truth = y.copy()
    truth[Item(0)] = y.item(1)
    var weights = NDArray[DType.float64](Shape(X.shape[0]))
    for row in range(X.shape[0]):
        weights[Item(row)] = Float64(row + 1)
    var score = model.score(table, truth, weights.copy())
    assert_equal(score, model.score(X, truth, weights^))

    with assert_raises(contains="feature names"):
        _ = model.predict(reordered)
    with assert_raises(contains="feature names"):
        _ = model.decision_function(renamed)
    with assert_raises(contains="feature names"):
        _ = model.score(renamed, y)
    var invalid = X.copy()
    invalid[Item(0, 0)] = -1
    with assert_raises(contains="negative"):
        _ = model.fit(ColumnTable(invalid, swapped), y)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.decision_function(table).item(0, 0), decisions.item(0, 0))
    var fresh = clone(model)
    assert_false(Bool(fresh.feature_names_in_))
    for component in model.estimators_:
        assert_equal(component.classes_.item(0), 0)
        assert_equal(component.classes_.item(1), 1)

    print(dtype, "named-weighted")
    print(" ".join(model.feature_names_in_.value()))
    print_nb_result(model, X)
    print(score)

    _ = model.fit(reordered, y)
    assert_equal(model.feature_names_in_.value(), swapped)
    with assert_raises(contains="feature names"):
        _ = model.predict(table)
    print(dtype, "named-refit")
    print(" ".join(model.feature_names_in_.value()))
    print_nb_result(model, X)

    _ = model.partial_fit(X, y)
    assert_equal(model.feature_names_in_.value(), swapped)
    assert_equal(model.score(reordered, y), model.score(X, y))
    _ = model.fit(X, y, metadata=metadata)
    assert_false(Bool(model.feature_names_in_))
    assert_equal(model.score(renamed, y), model.score(X, y))


def check_incremental_feature_names[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OneVsOneClassifier[Component, dtype]
    var data = training_data[dtype]()
    ref X = data[0]
    ref y = data[1]
    var names: List[String] = ["tokens", "counts", "flags"]
    var table = ColumnTable(X, names)
    var reordered = ColumnTable(X, ["counts", "tokens", "flags"])
    var declared = NDArray[DType.int64](Shape(3))
    declared[Item(0)] = 7
    declared[Item(1)] = -3
    declared[Item(2)] = 2
    var model = Model(Component(alpha=0.5), n_jobs=2)
    _ = model.estimator.set_partial_fit_request(sample_weight=String("batch"))
    var metadata = Dict[String, List[Float64]]()
    metadata["batch"] = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]

    with assert_raises(contains="classes must be passed"):
        _ = model.partial_fit(table, y)
    var invalid = X.copy()
    invalid[Item(0, 0)] = -1
    with assert_raises(contains="negative"):
        _ = model.partial_fit(ColumnTable(invalid, names), y, declared.copy(), metadata=metadata)
    assert_false(model.__sklearn_is_fitted__())
    assert_false(Bool(model.feature_names_in_))

    var score = model.partial_fit(table, y, declared.copy()).score(table, y)
    assert_equal(score, model.score(X, y))
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.n_features_in_.value(), 3)
    print(dtype, "named-incremental-first")
    print(" ".join(model.feature_names_in_.value()))
    print_nb_result(model, X)

    with assert_raises(contains="feature names"):
        _ = model.partial_fit(reordered, y)
    with assert_raises(contains="feature names"):
        _ = model.partial_fit(reordered, y, metadata=metadata)
    with assert_raises(contains="negative"):
        _ = model.partial_fit(ColumnTable(invalid, names), y, metadata=metadata)
    _ = model.partial_fit(table, y, metadata=metadata)
    assert_equal(model.feature_names_in_.value(), names)
    for component in model.estimators_:
        assert_equal(component.classes_.item(0), 0)
        assert_equal(component.classes_.item(1), 1)
        assert_false(Bool(component.feature_names_in_))
    print(dtype, "named-incremental-weighted")
    print(" ".join(model.feature_names_in_.value()))
    print_nb_result(model, X)

    _ = model.partial_fit(X, y)
    assert_equal(model.feature_names_in_.value(), names)
    var fresh = clone(model)
    assert_false(Bool(fresh.feature_names_in_))
    _ = fresh.partial_fit(X, y, declared^)
    _ = fresh.partial_fit(table, y)
    assert_false(Bool(fresh.feature_names_in_))


def main() raises:
    var args = argv()
    if len(args) > 1 and String(args[1]) == "feature-names":
        check_feature_names[DType.float32]()
        check_feature_names[DType.float64]()
        return
    if len(args) > 1 and String(args[1]) == "incremental-feature-names":
        check_incremental_feature_names[DType.float32]()
        check_incremental_feature_names[DType.float64]()
        return
    check_list_weights[DType.float32]()
    check_list_weights[DType.float64]()
    check_incremental_weights[DType.float32]()
    check_incremental_weights[DType.float64]()
    check_array_weights()
    check_float32_array_weights()
