"""Batch and incremental sample-weight routing with production OvO components."""

from moxie.base import Predictor, SupervisedEstimator, clone
from moxie.isotonic import IsotonicRegression
from moxie.multiclass import BinaryAdapter, OneVsOneClassifier
from moxie.naive_bayes import MultinomialNB, NumericDomain
from moxie.svm import SVC
from numojo import NDArray, NDArrayStrides, Item, Shape, zeros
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


def main() raises:
    check_list_weights[DType.float32]()
    check_list_weights[DType.float64]()
    check_incremental_weights[DType.float32]()
    check_incremental_weights[DType.float64]()
    check_array_weights()
    check_float32_array_weights()
