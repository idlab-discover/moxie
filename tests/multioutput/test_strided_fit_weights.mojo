"""Weighted fit honors logical sample order when narrowing to Float32."""
from numojo import NDArray, NDArrayStrides, Shape, array, zeros
from std.testing import assert_equal, assert_raises
from moxie.linear_model import Ridge, RidgeClassifier
from moxie.multioutput import (
    ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain,
)


def report[dtype: DType](
    name: String, actual: NDArray[dtype], expected: NDArray[dtype],
) raises:
    assert_equal(actual.shape, expected.shape)
    for i in range(actual.shape[0]):
        for j in range(actual.shape[1]):
            assert_equal(actual.item(i, j), expected.item(i, j))
            print(name, actual.item(i, j))


def main() raises:
    var X = array[DType.float32]([0, 1, 2, 3, 4, 5], [6, 1])
    var y = array[DType.float32]([0, 0, 2, 1, 1, 0, 3, 3, 4, 2, 3, 6], [6, 2])
    var labels = array[DType.int64]([0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1], [6, 2])
    var weights = array[DType.float64]([1, 4, 2, 8, 3, 6], [6])
    var storage = zeros[DType.float64](Shape(20))
    var reversed = storage.view_with_layout(Shape(6), NDArrayStrides(-2), 12)
    var stepped = storage.view_with_layout(Shape(6), NDArrayStrides(2), 3)
    for i in range(weights.size):
        reversed.unsafe_set(-2 * i, weights.item(i))
        stepped.unsafe_set(2 * i, weights.item(i))

    comptime R = Ridge[DType.float32]
    comptime C = RidgeClassifier[DType.float32]
    var regressor = MultiOutputRegressor[R, DType.float32](R(0.5), n_jobs=2)
    var regression_chain = RegressorChain[R, DType.float32](
        R(0.5), order=List[Int]([1, 0]),
    )
    var classifier = MultiOutputClassifier[C, DType.float32](C(0.5), n_jobs=2)
    var classification_chain = ClassifierChain[C, DType.float32](
        C(0.5), order=List[Int]([1, 0]), chain_method="decision_function",
    )
    var regressor_prediction = regressor.fit(X, y, sample_weight=weights).predict(X)
    var regression_chain_prediction = regression_chain.fit(X, y, sample_weight=weights).predict(X)
    var classifier_prediction = classifier.fit(X, labels, sample_weight=weights).predict(X)
    _ = classification_chain.fit(X, labels, sample_weight=weights)
    var decisions = classification_chain.decision_function(X)

    report("independent_regression", regressor.fit(X, y, sample_weight=stepped).predict(X), regressor_prediction)
    report("chain_regression", regression_chain.fit(X, y, sample_weight=reversed).predict(X), regression_chain_prediction)
    report("independent_labels", classifier.fit(X, labels, sample_weight=stepped).predict(X), classifier_prediction)
    _ = classification_chain.fit(X, labels, sample_weight=reversed)
    report("chain_decisions", classification_chain.decision_function(X), decisions)

    var malformed = weights.reshape(Shape(6, 1))
    with assert_raises(contains="sample weights must be a vector"):
        _ = regression_chain.fit(X, y, sample_weight=malformed)
    var overflow = weights.copy()
    overflow.unsafe_set(2, 1e100)
    with assert_raises(contains="sample weights must be finite in the component dtype"):
        _ = regression_chain.fit(X, y, sample_weight=overflow)
    var unchanged = regression_chain.predict(X)
    for i in range(unchanged.size):
        assert_equal(unchanged.unsafe_get(i), regression_chain_prediction.unsafe_get(i))
