"""NuSVC copy and dense multiclass composition contracts."""

from numojo import Item, NDArray, Shape, array
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from moxie.base import clone
from moxie.multiclass import (
    BinaryAdapter, OneVsOneClassifier, OneVsRestClassifier, pairwise_input,
)
from moxie.svm import NuSVC


comptime Dense = NDArray[DType.float64]
comptime Labels = NDArray[DType.int64]


def check_copy(X: Dense) raises:
    var original = NuSVC(kernel="linear", nu=0.25, random_state=0)
    var y: List[Float64] = [3, 7, 7, 3, 7, 7, 3, 7, 7, 3, 7, 7]
    var names: List[String] = ["position", "offset"]
    _ = original.fit(X, y, feature_names=names)
    var expected = original.predict(X)
    var copied = original.copy()
    var unfitted = clone(original)
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.predict(X)
    original.support_[Item(0)] = -1
    assert_true(copied.support_[Item(0)] >= 0)
    for i in range(0, len(y), 3):
        y[i] = 11
    _ = original.fit(X, y)
    assert_equal(copied.get_classes(), [Float64(3), Float64(7)])
    assert_equal(copied.feature_names_in_.value(), names)
    assert_equal(copied.predict(X), expected)


def emit_labels(y: Labels) raises:
    for i in range(y.size):
        print(y[Item(i)])


def check_boolean_component(X: Dense, y: Labels, query: Dense) raises:
    var estimator = NuSVC[Scalar[DType.bool]](
        kernel="linear", nu=0.25, random_state=0, tol=1e-8,
    )
    var binary = BinaryAdapter(estimator.copy())
    var codes = Labels(Shape(y.size))
    for i in range(y.size):
        codes[Item(i)] = 1 if y[Item(i)] == -3 else 0
    _ = binary.fit(X, codes)
    var native_classes: List[Scalar[DType.bool]] = binary.estimator.get_classes()
    assert_equal(native_classes, [False, True])
    var classes = binary.get_classes()
    assert_equal(classes[Item(0)], Int64(0))
    assert_equal(classes[Item(1)], Int64(1))
    var signed = array[DType.int64]([-1, 1], [2])
    with assert_raises(contains="Boolean component targets require binary codes 0/1"):
        _ = binary.fit(X, signed)
    emit_labels(binary.predict(query))

    var ovr = OneVsRestClassifier(BinaryAdapter(estimator.copy()))
    var ovo = OneVsOneClassifier(BinaryAdapter(estimator^))
    _ = ovr.fit(X, y)
    _ = ovo.fit(X, y)
    emit_labels(ovr.classes_)
    emit_labels(ovr.predict(query))
    emit_labels(ovo.classes_)
    emit_labels(ovo.predict(query))


def main() raises:
    var X = Dense(Shape(12, 2))
    var y = Labels(Shape(12))
    for i in range(12):
        var group = i % 3
        X[Item(i, 0)] = Float64(group * 4) + Float64(i // 3) / 4
        X[Item(i, 1)] = Float64(group % 2 * 4) - Float64(i // 3) / 2
        y[Item(i)] = Int64(7 * group - 3)
    var query = Dense(Shape(5, 2))
    for i in range(5):
        query[Item(i, 0)] = Float64(i * 2) + 0.125
        query[Item(i, 1)] = Float64(i % 2 * 3) - 0.25

    check_copy(X)
    var linear = NuSVC(kernel="linear", nu=0.25, random_state=0, tol=1e-8)
    var ovr = OneVsRestClassifier(BinaryAdapter(linear.copy()))
    var ovo = OneVsOneClassifier(BinaryAdapter(linear^))
    assert_false(pairwise_input(ovo))
    with assert_raises(contains="NotFittedError"):
        _ = ovo.predict(query)
    _ = ovr.fit(X, y)
    _ = ovo.fit(X, y)
    assert_false(Bool(ovo.pairwise_indices_))
    emit_labels(ovr.classes_)
    emit_labels(ovr.predict(query))
    emit_labels(ovo.classes_)
    emit_labels(ovo.predict(query))

    var precomputed = clone(ovo)
    var params = precomputed.get_params()
    params.estimator.kernel = "precomputed"
    _ = precomputed.set_params(params)
    assert_true(pairwise_input(precomputed))
    with assert_raises(contains="square kernel matrix"):
        _ = precomputed.fit(X, y)

    var gram = X @ X.T()
    var query_gram = query @ X.T()
    _ = precomputed.fit(gram, y)
    ref pairs = precomputed.pairwise_indices_.value()
    assert_equal(len(pairs), 3)
    for pair in pairs:
        assert_equal(pair.size, 8)
        emit_labels(pair)
    emit_labels(precomputed.classes_)
    emit_labels(precomputed.predict(query_gram))

    check_boolean_component(X, y, query)
