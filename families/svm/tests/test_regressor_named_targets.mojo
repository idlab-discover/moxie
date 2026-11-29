"""Named regression accepts the same numeric target dtype for fit and score."""

import numojo as nm
from std.testing import assert_equal, assert_raises, assert_true
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.svm import LinearSVR, NuSVR, SVR


def main() raises:
    var features = nm.full[DType.float32](nm.Shape(6, 3), Float32(Float64("nan")))
    var target_storage = nm.full[DType.float32](nm.Shape(12), Float32(Float64("nan")))
    var counts = nm.zeros[DType.int64](nm.Shape(6))
    var weight_array = nm.zeros[DType.float64](nm.Shape(6))
    for row in range(6):
        var position = Float32(row) - 2.5
        var count = row % 2
        features[nm.Item(row, 0)] = position
        features[nm.Item(row, 1)] = Float32(count)
        target_storage[nm.Item(row * 2)] = 2.0 * position + Float32(count) * 0.25
        counts[nm.Item(row)] = Int64(count)
        weight_array[nm.Item(row)] = Float64(row + 1)
    var X = features.view_with_layout(nm.Shape(6, 2), features.strides, 0)
    var y = target_storage.view_with_layout(nm.Shape(6), nm.NDArrayStrides(2), 0)
    var weights = Optional(weight_array^)

    var names: List[String] = ["position", "count"]
    var position = features.view_with_layout(nm.Shape(6, 1), features.strides, 0)
    var table = ColumnTable(position, ["position"])
    table.add_numeric("count", counts)
    var reordered = ColumnTable(X, ["count", "position"])

    var svr = SVR(kernel="linear", tol=1e-10)
    var nu = NuSVR(kernel="linear", tol=1e-10)
    var linear = LinearSVR(
        dual=False, loss="squared_epsilon_insensitive", random_state=0, tol=1e-10,
    )
    with assert_raises(contains="NotFittedError"):
        _ = svr.score(table, y)
    var svr_prediction = svr.fit(X, y, feature_names=names, sample_weight=weights).predict(table)
    var nu_prediction = nu.fit(table, y, sample_weight=weights).predict(table)
    var linear_prediction = linear.fit(X, y, feature_names=names, sample_weight=weights).predict(table)
    assert_equal(svr.feature_names_in_.value(), names)
    assert_equal(nu.feature_names_in_.value(), names)
    assert_equal(linear.feature_names_in_.value(), names)
    assert_true(not clone(linear).feature_names_in_)

    with assert_raises(contains="same order"):
        _ = svr.score(reordered, y)
    with assert_raises(contains="same order"):
        _ = nu.score(reordered, y)
    with assert_raises(contains="same order"):
        _ = linear.score(reordered, y)
    var X64 = X.contiguous().astype[DType.float64]()
    var linear_weighted = linear.score(table, y, sample_weight=weights)
    with assert_raises(contains="expected matching rank-1 vector"):
        _ = linear.fit(table, y.view_with_layout(nm.Shape(2), y.strides, 0))
    assert_equal(linear.feature_names_in_.value(), names)
    assert_equal(linear.score(table, y, sample_weight=weights), linear_weighted)
    assert_equal(
        linear.score(X64, y, feature_names=names, sample_weight=weights), linear_weighted,
    )

    var unnamed = clone(linear)
    _ = unnamed.fit(X, y, weights)
    var unnamed_prediction = unnamed.predict(X)
    for row in range(linear_prediction.size):
        assert_equal(unnamed_prediction[nm.Item(row)], linear_prediction[nm.Item(row)])
    assert_equal(unnamed.score(X, y.contiguous().astype[DType.float64](), weights), linear_weighted)

    report(
        "SVR", svr_prediction, svr.score(X, y, feature_names=names),
        svr.score(table, y, sample_weight=weights),
        svr.score(table, counts, sample_weight=weights),
    )
    report(
        "NuSVR", nu_prediction, nu.score(X, y, feature_names=names),
        nu.score(table, y, sample_weight=weights),
        nu.score(table, counts, sample_weight=weights),
    )
    report(
        "LinearSVR", linear_prediction, linear.score(X, y, feature_names=names),
        linear_weighted, linear.score(table, counts, sample_weight=weights),
    )

    # Named fit accepts integral targets too, including LinearSVR.
    var integer_fit = clone(linear)
    _ = integer_fit.fit(table, counts, sample_weight=weights)
    var float_fit = clone(linear)
    _ = float_fit.fit(table, counts.astype[DType.float64](), sample_weight=weights)
    assert_equal(integer_fit.score(table, counts), float_fit.score(table, counts))


def report(
    name: String, prediction: nm.NDArray[DType.float64],
    ordinary: Float64, weighted: Float64, integer_target: Float64,
) raises:
    assert_equal(prediction.shape, nm.Shape(6))
    print(name, ordinary, weighted, integer_target)
    for row in range(prediction.size):
        print(prediction[nm.Item(row)])
