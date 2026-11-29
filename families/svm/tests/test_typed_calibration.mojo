"""Calibrate SVMs while preserving their native typed List labels."""
from numojo import Item, NDArray, Shape
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import NumericClassifierClasses, clone
from moxie.calibration import CalibratedNumericClassifierCV, adapt_classifier, make_numeric_calibrator
from moxie.frozen import FrozenEstimator
from moxie.svm import LinearSVC, NuSVC, SVC

comptime Dense = NDArray[DType.float64]
comptime Boolean = Scalar[DType.bool]


def check_calibration[E: NumericClassifierClasses & Deinitable, dtype: DType](
    var child: E, name: String, X: Dense, query: Dense,
    y: List[Scalar[dtype]], truth: List[Scalar[dtype]], weights: Dense,
) raises:
    comptime Labels = List[Scalar[dtype]]
    comptime Model = CalibratedNumericClassifierCV[E, E.ClassLabelDType]
    comptime assert Model.Target == Labels
    var model = make_numeric_calibrator(child^, cv=3, ensemble=True)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(query)
    _ = model.fit(X, rebind[Model.Target](y))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var classes = rebind_var[Labels](model.get_classes())
    assert_equal(len(classes), 2)
    assert_equal(classes[0], y[0])
    assert_equal(classes[1], y[1])
    var prediction = rebind_var[Labels](model.predict(query))
    var probabilities = model.predict_proba(query)
    assert_equal(probabilities.shape, Shape(query.shape[0], 2))
    for label in classes:
        print(name, "class", label)
    for label in prediction:
        print(name, "prediction", label)
    for i in range(probabilities.size):
        print(name, "probability", probabilities.item(i))
    print(name, "score", model.score(query, rebind[Model.Target](truth), sample_weight=weights.copy()))
    var empty = Labels()
    with assert_raises(contains="expected nonempty numeric labels"):
        _ = model.fit(X, rebind[Model.Target](empty))
    assert_equal(rebind_var[Labels](model.predict(query)), prediction)


def check_legacy_adapter(X: Dense, y: List[Boolean]) raises:
    var binary = Dense(Shape(len(y)))
    for i in range(len(y)):
        binary[Item(i)] = y[i].cast[DType.float64]()
    var adapter = adapt_classifier(LinearSVC[Boolean](dual=False, random_state=0))
    adapter.fit(X, binary)
    var invalid = binary.copy()
    invalid[Item(0)] = 2
    with assert_raises(contains="Boolean calibration labels"):
        adapter.fit(X, invalid)
    var base = LinearSVC[Boolean](dual=False, random_state=0)
    _ = base.fit(X, y)
    var frozen = adapt_classifier(FrozenEstimator(base^))
    assert_equal(frozen.class_labels().item(0), 0.0)
    assert_equal(frozen.class_labels().item(1), 1.0)
    var narrow = adapt_classifier(LinearSVC[Int32](dual=False, random_state=0))
    invalid[Item(0)] = 2147483648.0
    with assert_raises(contains="integer dtype range"):
        narrow.fit(X, invalid)


def main() raises:
    var X = Dense(Shape(18, 3))
    var booleans = List[Boolean](capacity=18)
    var ints = List[Int32](capacity=18)
    var low = Int32(-2_000_000_000)
    for i in range(18):
        var positive = i % 2 == 1
        var side = Float64(1 if positive else -1)
        X[Item(i, 0)] = 1.5 * side + Float64(i % 5 - 2) / 4
        X[Item(i, 1)] = 0.75 * side + Float64(i % 7 - 3) / 4
        X[Item(i, 2)] = Float64(i % 3 - 1) / 2
        booleans.append(Boolean(positive))
        ints.append(low + Int32(Int(positive)))

    var query = Dense(Shape(7, 3))
    var weights = Dense(Shape(7))
    var bool_truth = List[Boolean](capacity=7)
    var int_truth = List[Int32](capacity=7)
    for i in range(7):
        query[Item(i, 0)] = Float64(i - 3) / 2 + 0.125
        query[Item(i, 1)] = Float64(i % 3 - 1) / 4
        query[Item(i, 2)] = Float64(i % 2) / 2
        weights[Item(i)] = Float64(i + 1)
        bool_truth.append(Boolean(i >= 3))
        int_truth.append(low + Int32(Int(i >= 3)))

    check_calibration[dtype=DType.bool](
        SVC[Boolean](kernel="linear", tol=1e-9, random_state=0),
        "svc-bool", X, query, booleans, bool_truth, weights,
    )
    check_calibration[dtype=DType.int32](
        NuSVC[Int32](kernel="linear", tol=1e-9, random_state=0),
        "nu-svc-int32", X, query, ints, int_truth, weights,
    )
    check_calibration[dtype=DType.bool](
        LinearSVC[Boolean](C=0.7, dual=False, tol=1e-9, random_state=0),
        "linear-svc-bool", X, query, booleans, bool_truth, weights,
    )
    check_legacy_adapter(X, booleans)
