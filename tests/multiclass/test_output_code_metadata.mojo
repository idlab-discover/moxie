"""Production sample-weight routing contracts for OutputCodeClassifier."""

from moxie._random import RandomState
from moxie.base import Predictor, SupervisedEstimator, clone
from moxie.multiclass import BinaryAdapter, OutputCodeClassifier
from moxie.naive_bayes import MultinomialNB, NumericDomain
from moxie.svm import SVC
from numojo import NDArray, NDArrayStrides, Item, Shape, zeros
from std.testing import assert_false, assert_raises


def training_data[dtype: DType]() raises -> Tuple[NDArray[dtype], NDArray[DType.int64]]:
    var X = zeros[dtype](Shape(6, 3))
    var y = zeros[DType.int64](Shape(6))
    for row in range(6):
        var label = row % 3
        X[Item(row, label)] = Scalar[dtype](2 + row)
        X[Item(row, (label + 1) % 3)] = 1
        y[Item(row)] = Int64(7 - 5 * label)
    return (X^, y^)


def print_checkpoint[E: SupervisedEstimator & Predictor & Copyable & Deinitable, dtype: DType](
    model: OutputCodeClassifier[E, dtype], X: NDArray[dtype],
) raises:
    for i in range(model.classes_.size):
        print(model.classes_.item(i), end=" ")
    print()
    for row in range(model.code_book_.shape[0]):
        for column in range(model.code_book_.shape[1]):
            print(model.code_book_.item(row, column), end=" ")
    print()
    var predictions = model.predict(X)
    for i in range(predictions.size):
        print(predictions.item(i), end=" ")
    print()


def print_nb_checkpoint[dtype: DType](
    model: OutputCodeClassifier[MultinomialNB[NumericDomain[DType.int64], dtype], dtype],
    X: NDArray[dtype],
) raises:
    print_checkpoint(model, X)
    for component in model.estimators_:
        if component.is_constant():
            print(1, component.constant())
        else:
            ref estimator = component.estimator()
            var probabilities = estimator.predict_proba(X)
            print(0, estimator.class_count_.item(0), estimator.class_count_.item(1), end=" ")
            for row in range(X.shape[0]):
                print(probabilities.item(row, 1), end=" ")
            print()


def check_list_weights[dtype: DType]() raises:
    comptime Component = MultinomialNB[NumericDomain[DType.int64], dtype]
    comptime Model = OutputCodeClassifier[Component, dtype]
    var data = training_data[dtype]()
    ref X = data[0]
    ref y = data[1]
    var model = Model(Component(alpha=0.5), random_state=42, n_jobs=2)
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
    assert_false(cloned.estimator.__sklearn_is_fitted__())
    print(dtype, "requested")
    print_nb_checkpoint(cloned, X)

    _ = model.estimator.set_fit_request(sample_weight=String("training"))
    var aliased = Dict[String, List[Float64]]()
    aliased["training"] = metadata["sample_weight"].copy()
    var invalid = Dict[String, List[Float64]]()
    invalid["training"] = [1.0]
    var rng = RandomState(42)
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=metadata, random_state=rng)
    _ = model.fit(X, y, metadata=aliased, random_state=rng)
    print(dtype, "aliased")
    print_nb_checkpoint(model, X)
    aliased["unexpected"] = [1.0]
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=aliased, random_state=rng)

    with assert_raises(contains="sample_weight"):
        _ = model.fit(X, y, metadata=invalid, random_state=rng)
    print(dtype, "rollback")
    print_nb_checkpoint(model, X)
    print(rng.uniform())

    var empty = Dict[String, List[Float64]]()
    _ = model.fit(X, y, metadata=empty, random_state=rng)
    print(dtype, "empty")
    print_nb_checkpoint(model, X)

    var single_class = zeros[DType.int64](Shape(6))
    # All columns are constant, so the component never validates this weight.
    _ = model.fit(X, single_class, metadata=invalid)
    print(dtype, "constant")
    print_nb_checkpoint(model, X)


def check_strided_weights() raises:
    var data = training_data[DType.float64]()
    var kernel = data[0] @ data[0].T()
    ref y = data[1]
    var storage = zeros[DType.float64](Shape(12))
    var weights = storage.view_with_layout(Shape(6), NDArrayStrides(-2), 11)
    for row in range(6):
        weights[Item(row)] = Float64(row + 1)
    var metadata = Dict[String, NDArray[DType.float64]]()
    metadata["sample_weight"] = weights^
    var child = SVC(kernel="precomputed", C=0.02, tol=1e-9)
    _ = child.set_fit_request(sample_weight=True)
    var model = OutputCodeClassifier(BinaryAdapter(child^), random_state=42, n_jobs=2)
    _ = model.fit(kernel, y, metadata=metadata)
    print("float64 svc-precomputed")
    print_checkpoint(model, kernel)
    for component in model.estimators_:
        if component.is_constant():
            print(1, component.constant())
        else:
            ref estimator = component.estimator()
            var margins = estimator.decision_function(kernel)
            print(0, end=" ")
            for row in range(kernel.shape[0]):
                print(margins.item(row), end=" ")
            print()


def main() raises:
    check_list_weights[DType.float32]()
    check_list_weights[DType.float64]()
    check_strided_weights()
