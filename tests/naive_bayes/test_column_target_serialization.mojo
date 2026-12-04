"""Single-column Naive Bayes inputs serialize fitted class vectors."""
from std.testing import assert_equal, assert_raises
from numojo import NDArray, array

from moxie.utils.multiclass import StringTarget
from moxie.naive_bayes._dense import dense_from_lists
from moxie.naive_bayes import GaussianNB, MultinomialNB, NumericDomain, StringDomain
from moxie.naive_bayes_serialization import GaussianNBSchema, MultinomialNBSchema


def numeric_round_trip(X: NDArray[DType.float64]) raises:
    comptime Numeric = GaussianNBSchema[NumericDomain[DType.int64]]
    var numbers = array[DType.int64]([2, -1, 2, -1], [4, 1])
    var numeric = GaussianNB[NumericDomain[DType.int64]]()
    _ = numeric.fit(X, numbers)
    var restored_numeric = Numeric.decode(Numeric.encode(numeric))
    assert_equal(restored_numeric.classes_.shape.tolist(), [2])
    assert_equal(restored_numeric.predict(X).tolist(), numeric.predict(X).tolist())
    var invalid_classes = array[DType.int64]([-1, 2], [2, 1])
    swap(numeric.classes_, invalid_classes)
    with assert_raises(contains="fitted classes must be a vector"):
        _ = Numeric.encode(numeric)


def string_round_trip(X: NDArray[DType.float64]) raises:
    comptime Strings = MultinomialNBSchema[StringDomain, DType.float64]
    var labels = StringTarget(["z", "a", "z", "a"], 4, 1)
    var strings = MultinomialNB[StringDomain]()
    _ = strings.fit(X, labels)
    var restored_strings = Strings.decode(Strings.encode(strings))
    assert_equal(restored_strings.classes_.rank(), 1)
    assert_equal(restored_strings.predict(X).values(), strings.predict(X).values())
    var invalid_classes = StringTarget(["a", "z"], 2, 1)
    swap(strings.classes_, invalid_classes)
    with assert_raises(contains="fitted classes must be a vector"):
        _ = Strings.encode(strings)


def main() raises:
    var X = dense_from_lists([[1.0, 2.0], [10.0, 3.0], [2.0, 4.0], [7.0, 1.0]])
    string_round_trip(X)
    numeric_round_trip(X)
    print("PASS: single-column Naive Bayes target archives")
