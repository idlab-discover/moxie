"""Direct numeric-array target contracts for the three default SVM classifiers."""

import numojo as nm
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.svm import LinearSVC, NuSVC, SVC
from std.math import inf
from std.testing import assert_equal, assert_false, assert_raises

comptime Dense = nm.NDArray[DType.float64]


def main() raises:
    var X = Dense(nm.Shape(8, 1))
    var storage = nm.NDArray[DType.int64](nm.Shape(16))
    var points: List[Float64] = [-4.0, -3.0, -2.0, -0.25, 0.25, 2.0, 3.0, 4.0]
    for i in range(len(points)):
        X[nm.Item(i, 0)] = points[i]
        storage[nm.Item(2 * i + 1)] = 7 if i < 4 else -3
    var y = storage.view_with_layout(nm.Shape(8), nm.NDArrayStrides(-2), 15)
    var X32 = X.astype[DType.float32]()

    var truth = nm.NDArray[DType.float32](nm.Shape(8))
    # Assign in logical order, with one wrong label and a held-out class.
    var expected: List[Float64] = [-3, -3, -3, 7, 7, 7, 7, 11]
    var weight_array = Dense(nm.Shape(8))
    for i in range(8):
        truth[nm.Item(i)] = Float32(expected[i])
        weight_array[nm.Item(i)] = Float64(i + 1)

    var weights = Optional(weight_array^)

    var svc = SVC(kernel="linear")
    var nu = NuSVC(kernel="linear")
    var linear = LinearSVC(dual=False, random_state=0)
    _ = svc.fit(X, y)
    _ = nu.fit(X32, y)
    _ = linear.fit(X32, y)
    var classes: List[Float64] = [-3, 7]
    assert_equal(svc.classes_, classes)
    assert_equal(nu.classes_, classes)
    assert_equal(linear.classes_, classes)
    assert_equal(svc.score(X32, truth, sample_weight=weights), svc.score(X, expected, weights))
    assert_equal(nu.score(X, truth, sample_weight=weights), nu.score(X, expected, weights))
    assert_equal(linear.score(X32, truth, sample_weight=weights), linear.score(X, expected, weights))
    print("svc", svc.score(X, truth), svc.score(X32, truth, weights))
    print("nu-svc", nu.score(X32, truth), nu.score(X, truth, weights))
    print("linear-svc", linear.score(X, truth), linear.score(X32, truth, weights))

    with assert_raises(contains="NotFittedError"):
        _ = clone(svc).score(X, y)
    with assert_raises(contains="rank-1"):
        _ = nu.score(X, Dense(nm.Shape(7)))
    with assert_raises(contains="rank-1"):
        _ = linear.score(X, Dense(nm.Shape(8, 2)))
    with assert_raises(contains="rank-2"):
        _ = svc.score(Dense(nm.Shape(8)), y)
    truth[nm.Item(2)] = inf[DType.float32]()
    with assert_raises(contains="finite"):
        _ = svc.score(X, truth)
    with assert_raises(contains="finite"):
        _ = svc.fit(X, truth)
    assert_equal(svc.score(X, y), 1.0)

    # Use the existing strided target with both named input forms and dtypes.
    truth[nm.Item(2)] = Float32(expected[2])
    var names: List[String] = ["position", "bias"]
    var named = nm.zeros[DType.float64](nm.Shape(8, 2))
    for i in range(8):
        named[nm.Item(i, 0)] = points[i]
    var named32 = named.astype[DType.float32]()
    var table = ColumnTable(X32, ["position"])
    table.add_numeric("bias", nm.zeros[DType.int64](nm.Shape(8)))
    var reordered = ColumnTable(named, ["bias", "position"])

    _ = svc.fit(named, y, feature_names=names, sample_weight=weights)
    _ = nu.fit(table, y, sample_weight=weights)
    _ = linear.fit(named32, y, feature_names=names, sample_weight=weights)
    assert_equal(svc.feature_names_in_.value(), names)
    assert_equal(nu.feature_names_in_.value(), names)
    assert_equal(linear.feature_names_in_.value(), names)
    print(
        "svc-named",
        svc.score(table, truth),
        svc.score(named, truth, feature_names=names, sample_weight=weights),
    )
    print(
        "nu-svc-named",
        nu.score(named, truth, feature_names=names),
        nu.score(table, truth, sample_weight=weights),
    )
    print(
        "linear-svc-named",
        linear.score(table, truth),
        linear.score(named32, truth, feature_names=names, sample_weight=weights),
    )
    assert_equal(linear.fit(table, y, sample_weight=weights).score(table, y), 1.0)
    assert_equal(linear.feature_names_in_.value(), names)

    with assert_raises(contains="NotFittedError"):
        _ = clone(svc).score(table, y)
    with assert_raises(contains="same order"):
        _ = svc.score(reordered, y)
    with assert_raises(contains="same order"):
        _ = nu.score(reordered, y)
    with assert_raises(contains="same order"):
        _ = linear.score(reordered, y)
    with assert_raises(contains="feature_names length"):
        _ = linear.score(named32, y, feature_names=["position"])
    with assert_raises(contains="rank-1"):
        _ = linear.fit(reordered, Dense(nm.Shape(8, 1)))
    assert_equal(linear.feature_names_in_.value(), names)
    assert_equal(linear.score(table, y), 1.0)
    _ = linear.fit[DType.int64](named, y, feature_names=names)
    _ = linear.fit(named32, y)
    assert_false(Bool(linear.feature_names_in_))
