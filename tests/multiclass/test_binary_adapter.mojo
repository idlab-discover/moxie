"""Native target bridge lifecycle over production classifiers."""

import numojo as nm
from moxie.base import (
    DecisionFunction,
    IncrementalClassifier,
    LogProbabilityPredictor,
    NumericClassifierClasses,
    ProbabilityAvailability,
    ProbabilityPredictor,
    WeightedIncrementalClassifier,
    clone,
)
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from moxie.dummy import DummyClassifier
from moxie.linear_model import LogisticRegression
from moxie.metadata_routing import PartialFitMetadataRequestProvider
from moxie.multiclass import BinaryAdapter, OneVsRestClassifier, OutputCodeClassifier, StringTarget
from moxie._naive_bayes_dense import ClassDomain
from moxie.naive_bayes import GaussianNB, IntListDomain, NumericDomain, StringDomain
from moxie.svm import LinearSVC, SVC
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def check_class_codes[E: NumericClassifierClasses](
    model: E, first: Int64,
) raises:
    comptime assert E.ClassLabelDType == DType.int64
    comptime assert E.Target == nm.NDArray[DType.int64]
    var codes = rebind_var[nm.NDArray[DType.int64]](model.get_classes())
    assert_equal(codes.shape, nm.Shape(2))
    assert_equal(codes.item(0), first)
    assert_equal(codes.item(1), 1)
    codes[nm.Item(0)] = 7
    assert_equal(rebind_var[nm.NDArray[DType.int64]](model.get_classes()).item(0), first)


def check_labels[
    Label: Copyable & Comparable & Deinitable, label_dtype: DType = DType.float64,
]() raises:
    comptime Adapter = BinaryAdapter[LinearSVC[Label]]
    comptime zero_one = Label == Bool or label_dtype in (
        DType.bool, DType.uint8, DType.uint16, DType.uint32, DType.uint64,
    )
    comptime assert conforms_to(Adapter, DecisionFunction)
    comptime assert not conforms_to(Adapter, ProbabilityPredictor)
    comptime assert not conforms_to(Adapter, IncrementalClassifier)
    comptime assert not conforms_to(Adapter, WeightedIncrementalClassifier)
    comptime assert not conforms_to(Adapter, PartialFitMetadataRequestProvider)

    var X = nm.zeros[DType.float64](nm.Shape(4, 1))
    for i in range(4):
        X[nm.Item(i, 0)] = Float64(i) - 1.5

    var storage = nm.full[DType.int64](nm.Shape(9), 99)
    storage[nm.Item(8)] = 0
    storage[nm.Item(6)] = 0
    storage[nm.Item(4)] = 1
    storage[nm.Item(2)] = 1
    var y = storage.view_with_layout(nm.Shape(4), nm.NDArrayStrides(-2), 8)
    var model = BinaryAdapter(LinearSVC[Label](dual=False, random_state=42))
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_classes()

    var prediction = model.fit(X, y).predict(X)
    check_class_codes(model, 0)
    comptime if Label == String:
        var native_codes = rebind_var[List[String]](model.estimator.get_classes())
        assert_equal(native_codes[0], "0")
        assert_equal(native_codes[1], "1")
    elif Label == Bool:
        var native_codes = rebind_var[List[Bool]](model.estimator.get_classes())
        assert_equal(len(native_codes), 2)
        assert_false(native_codes[0])
        assert_true(native_codes[1])
    elif Label == Scalar[label_dtype]:
        var native_codes = model.estimator.get_classes()
        assert_equal(len(native_codes), 2)
        assert_equal(rebind[Scalar[label_dtype]](native_codes[0]), Scalar[label_dtype](0))
        assert_equal(rebind[Scalar[label_dtype]](native_codes[1]), Scalar[label_dtype](1))

    assert_equal(prediction.ndim, 1)
    assert_equal(prediction.size, y.size)
    for i in range(y.size):
        assert_equal(prediction[nm.Item(i)], y[nm.Item(i)])
    var weights = nm.ones[DType.float64](nm.Shape(4))
    weights[nm.Item(0)] = 3.0
    y[nm.Item(0)] = 1
    assert_equal(model.score(X, y, weights^), 0.5)
    y[nm.Item(0)] = 0

    var fitted_copy = model.copy()
    var coefficient = model.estimator.coef_[nm.Item(0, 0)]
    fitted_copy.estimator.coef_[nm.Item(0, 0)] = 777.0
    assert_equal(model.estimator.coef_[nm.Item(0, 0)], coefficient)
    fitted_copy.estimator.coef_[nm.Item(0, 0)] = coefficient

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    assert_equal(params.random_state, 42)
    params.C = 0.25
    _ = fresh.set_params(params).fit(X, y)
    assert_equal(fresh.estimator.C, 0.25)
    assert_equal(model.estimator.C, 1.0)
    assert_true(fresh.decision_function(X)[nm.Item(0)] != model.decision_function(X)[nm.Item(0)])

    y[nm.Item(0)] = -1
    y[nm.Item(1)] = -1
    var expected: Int64
    comptime if zero_one:
        var unit_weights = nm.ones[DType.float64](nm.Shape(4))
        with assert_raises(contains="require binary codes 0/1"):
            _ = model.fit(X, y, sample_weight=unit_weights)
        with assert_raises(contains="require binary codes 0/1"):
            _ = model.score(X, y)
        check_class_codes(model, 0)
        assert_equal(model.predict(X).item(0), 0)
        for i in range(y.size):
            y[nm.Item(i)] = 1 if i < 2 else 0
        _ = model.fit(X, y, sample_weight=unit_weights)
        expected = 1
        check_class_codes(model, 0)
        comptime if Label == Bool:
            # Seed 3 produces a mixed -1/+1 column for two classes.
            var output_code = OutputCodeClassifier(clone(model), code_size=1.0, random_state=3)
            with assert_raises(contains="Boolean component targets require binary codes 0/1"):
                _ = output_code.fit(X, y)
            assert_false(output_code.__sklearn_is_fitted__())
    else:
        _ = model.fit(X, y)
        expected = -1
        check_class_codes(model, -1)
        comptime if Label == String:
            var native_codes = rebind_var[List[String]](model.estimator.get_classes())
            assert_equal(native_codes[0], "-1")
            assert_equal(native_codes[1], "1")
        elif Label == Scalar[label_dtype]:
            var native_codes = model.estimator.get_classes()
            assert_equal(len(native_codes), 2)
            assert_equal(rebind[Scalar[label_dtype]](native_codes[0]), Scalar[label_dtype](-1))
            assert_equal(rebind[Scalar[label_dtype]](native_codes[1]), Scalar[label_dtype](1))

    assert_equal(model.predict(X).item(0), expected)
    check_class_codes(fitted_copy, 0)
    assert_equal(fitted_copy.predict(X)[nm.Item(0)], 0)

    var matrix_target = nm.zeros[DType.int64](nm.Shape(4, 1))
    with assert_raises(contains="rank-one"):
        _ = model.fit(X, matrix_target)
    var short_target = nm.zeros[DType.int64](nm.Shape(3))
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [4, 3]"):
        _ = model.fit(X, short_target)
    comptime if not zero_one:
        y[nm.Item(0)] = 0
        with assert_raises(contains="binary codes"):
            _ = model.fit(X, y)
    y[nm.Item(0)] = 2
    with assert_raises(contains="binary codes"):
        _ = model.fit(X, y)
    assert_equal(model.predict(X).item(0), expected)


def check_logistic_int32_array() raises:
    var X = nm.zeros[DType.float64](nm.Shape(4, 1))
    for i in range(4):
        X[nm.Item(i, 0)] = Float64(i) - 1.5
    var storage = nm.full[DType.int64](nm.Shape(8), 99)
    var y = storage.view_with_layout(nm.Shape(4), nm.NDArrayStrides(-2), 7)
    y[nm.Item(0)] = 0
    y[nm.Item(1)] = 0
    y[nm.Item(2)] = 1
    y[nm.Item(3)] = 1
    var model = BinaryAdapter(LogisticRegression[DType.float64, DType.int32]())
    with assert_raises(contains="NotFittedError"):
        _ = model.get_classes()
    var predictions = model.fit(X, y).predict(X)
    assert_equal(predictions.shape, y.shape)
    for i in range(y.size):
        assert_equal(predictions[nm.Item(i)], y[nm.Item(i)])
    check_class_codes(model, 0)
    assert_equal(model.score(X, y), 1.0)

    var fitted_copy = model.copy()
    assert_false(clone(model).__sklearn_is_fitted__())
    y[nm.Item(0)] = -1
    with assert_raises(contains="binary codes"):
        _ = model.fit(X, y)
    check_class_codes(model, 0)
    y[nm.Item(1)] = -1
    assert_equal(model.fit(X, y).predict(X).item(0), -1)
    var native_classes = model.estimator.get_classes()
    assert_equal(native_classes.item(0), Int32(-1))
    assert_equal(native_classes.item(1), Int32(1))
    check_class_codes(model, -1)
    check_class_codes(fitted_copy, 0)


def check_lda() raises:
    comptime LDA = LinearDiscriminantAnalysis[DType.float32]
    comptime Adapter = BinaryAdapter[LDA]
    comptime assert conforms_to(Adapter, DecisionFunction)
    comptime assert conforms_to(Adapter, LogProbabilityPredictor)

    var X = nm.zeros[DType.float32](nm.Shape(4, 1))
    for i in range(4):
        X[nm.Item(i, 0)] = Float32(i) - 1.5
    var y = nm.zeros[DType.int64](nm.Shape(4))
    y[nm.Item(2)] = 1
    y[nm.Item(3)] = 1
    var model = BinaryAdapter(LDA())
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(X)

    var predictions = model.fit(X, y).predict(X)
    assert_equal(predictions.ndim, 1)
    assert_equal(predictions.size, y.size)
    for i in range(y.size):
        assert_equal(predictions[nm.Item(i)], y[nm.Item(i)])
    var decision: nm.NDArray[DType.float32] = model.decision_function(X)
    assert_equal(decision.ndim, 1)
    var proba: nm.NDArray[DType.float32] = model.predict_proba(X)
    var log_proba = model.predict_log_proba(X)
    var native_log_proba = model.estimator.predict_log_proba(X)
    assert_equal(proba.ndim, 2)
    assert_equal(proba.shape[0], 4)
    assert_equal(proba.shape[1], 2)
    assert_true(proba[nm.Item(0, 0)] > proba[nm.Item(0, 1)])
    assert_true(proba[nm.Item(3, 1)] > proba[nm.Item(3, 0)])
    for i in range(y.size):
        for j in range(2):
            assert_equal(log_proba[nm.Item(i, j)], native_log_proba[nm.Item(i, j)])

    var fitted_copy = model.copy()
    var coefficient = model.estimator.coef_[nm.Item(0, 0)]
    fitted_copy.estimator.coef_[nm.Item(0, 0)] = 777.0
    assert_equal(model.estimator.coef_[nm.Item(0, 0)], coefficient)
    fitted_copy.estimator.coef_[nm.Item(0, 0)] = coefficient

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.store_covariance = True
    _ = fresh.set_params(params).fit(X, y)
    assert_true(Bool(fresh.estimator.covariance_))
    assert_false(Bool(model.estimator.covariance_))

    y[nm.Item(0)] = -1
    y[nm.Item(1)] = -1
    assert_equal(model.fit(X, y).predict(X)[nm.Item(0)], -1)
    assert_equal(fitted_copy.predict(X)[nm.Item(0)], 0)
    var weights = nm.ones[DType.float32](nm.Shape(4))
    weights[nm.Item(0)] = 3.0
    y[nm.Item(0)] = 1
    assert_equal(model.score(X, y, weights^), 0.5)
    y[nm.Item(0)] = 0
    with assert_raises(contains="binary codes"):
        _ = model.fit(X, y)
    assert_equal(model.predict(X)[nm.Item(0)], -1)


def check_qda[dtype: DType]() raises:
    comptime Adapter = BinaryAdapter[QuadraticDiscriminantAnalysis[dtype]]
    comptime assert conforms_to(Adapter, DecisionFunction)
    comptime assert conforms_to(Adapter, LogProbabilityPredictor)
    comptime assert not conforms_to(Adapter, IncrementalClassifier)

    var X = nm.zeros[dtype](nm.Shape(6, 1))
    var y = nm.zeros[DType.int64](nm.Shape(6))
    for i in range(3):
        X[nm.Item(i, 0)] = Scalar[dtype](i) - 4
        X[nm.Item(i + 3, 0)] = Scalar[dtype](2 * i) + 2
        y[nm.Item(i + 3)] = 1

    var model = Adapter(QuadraticDiscriminantAnalysis[dtype](reg_param=0.1))
    with assert_raises(contains="NotFittedError"):
        _ = model.decision_function(X)
    _ = model.fit(X, y)
    assert_equal(model.estimator.classes_[0], 0)
    assert_equal(model.estimator.classes_[1], 1)
    assert_equal(model.score(X, y), 1.0)
    var decision: nm.NDArray[dtype] = model.decision_function(X)
    var proba: nm.NDArray[dtype] = model.predict_proba(X)
    var log_proba: nm.NDArray[dtype] = model.predict_log_proba(X)
    assert_equal(decision.shape, nm.Shape(6))
    assert_equal(proba.shape, nm.Shape(6, 2))
    assert_equal(log_proba.shape, proba.shape)
    assert_true(decision.item(0) < 0)
    assert_true(decision.item(5) > 0)
    assert_true(proba.item(0, 0) > proba.item(0, 1))
    assert_true(proba.item(5, 1) > proba.item(5, 0))

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    assert_equal(params.reg_param, 0.1)
    params.store_covariance = True
    _ = fresh.set_params(params).fit(X, y)
    assert_true(Bool(fresh.estimator.covariance_))
    assert_false(Bool(model.estimator.covariance_))

    var fitted_copy = model.copy()
    y[nm.Item(0)] = -1
    with assert_raises(contains="binary codes"):
        _ = model.fit(X, y)
    assert_equal(model.predict(X).item(0), 0)
    for i in range(1, 3):
        y[nm.Item(i)] = -1
    assert_equal(model.fit(X, y).predict(X).item(0), -1)
    assert_equal(model.estimator.classes_[0], -1)
    assert_equal(model.estimator.classes_[1], 1)
    assert_equal(fitted_copy.predict(X).item(0), 0)


def check_gaussian_nb[Domain: ClassDomain, label_dtype: DType = DType.float64]() raises:
    comptime Adapter = BinaryAdapter[GaussianNB[Domain]]
    comptime assert conforms_to(Adapter, IncrementalClassifier)
    comptime assert conforms_to(Adapter, WeightedIncrementalClassifier)
    comptime assert conforms_to(Adapter, PartialFitMetadataRequestProvider)
    comptime assert conforms_to(Adapter, LogProbabilityPredictor)
    comptime assert not conforms_to(Adapter, DecisionFunction)

    var X = nm.zeros[DType.float64](nm.Shape(4, 1))
    for i in range(4):
        X[nm.Item(i, 0)] = Float64(i) - 1.5
    var target_storage = nm.full[DType.int64](nm.Shape(8), 99)
    var y = target_storage.view_with_layout(nm.Shape(4), nm.NDArrayStrides(2), 1)
    y[nm.Item(0)] = -1
    y[nm.Item(1)] = -1
    y[nm.Item(2)] = 1
    y[nm.Item(3)] = 1
    var storage = nm.full[DType.int64](nm.Shape(3), 99)
    storage[nm.Item(0)] = -1
    storage[nm.Item(2)] = 1
    var classes = storage.view_with_layout(nm.Shape(2), nm.NDArrayStrides(-2), 2)

    var model = BinaryAdapter(GaussianNB[Domain]())
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(X)
    with assert_raises(contains="classes"):
        _ = model.partial_fit(X, y)
    var invalid_classes = nm.zeros[DType.int64](nm.Shape(2, 1))
    with assert_raises(contains="rank-one"):
        _ = model.partial_fit(X, y, invalid_classes^)
    assert_false(model.__sklearn_is_fitted__())

    var positive_rows: List[Int] = [2, 3]
    var negative_rows: List[Int] = [0, 1]
    var positive_labels = target_storage.view_with_layout(nm.Shape(2), nm.NDArrayStrides(2), 5)
    var negative_labels = target_storage.view_with_layout(nm.Shape(2), nm.NDArrayStrides(2), 1)
    _ = model.partial_fit(X[positive_rows], positive_labels, classes^)
    check_class_codes(model, -1)
    comptime if Domain == StringDomain:
        var native_classes = rebind_var[StringTarget](model.estimator.get_classes())
        assert_equal(native_classes.values(), ["-1", "1"])
    elif Domain == IntListDomain:
        var native_classes = rebind_var[List[Int]](model.estimator.get_classes())
        assert_equal(native_classes, [-1, 1])
    else:
        var native_classes = model.estimator.get_classes()
        comptime assert Domain.Target == nm.NDArray[label_dtype]
        ref values = rebind[nm.NDArray[label_dtype]](native_classes)
        assert_equal(values.shape, nm.Shape(2))
        assert_equal(values[nm.Item(0)], Scalar[label_dtype](-1))
        assert_equal(values[nm.Item(1)], Scalar[label_dtype](1))
    var fitted_copy = model.copy()
    _ = model.partial_fit(X[negative_rows], negative_labels)
    assert_equal(fitted_copy.estimator.class_count_.item(0), 0.0)
    assert_equal(model.estimator.class_count_.item(0), 2.0)
    assert_false(clone(model).__sklearn_is_fitted__())
    assert_equal(model.score(X, y), 1.0)

    var proba = model.predict_proba(X)
    var native_proba = model.estimator.predict_proba(X)
    assert_equal(proba.shape, nm.Shape(4, 2))
    for i in range(proba.size):
        assert_equal(proba.item(i), native_proba.item(i))

    y[nm.Item(0)] = 0
    with assert_raises(contains="binary codes"):
        _ = model.fit(X, y)
    check_class_codes(model, -1)
    assert_equal(model.predict(X).item(0), -1)
    y[nm.Item(1)] = 0
    with assert_raises(contains="previously unseen label"):
        _ = model.partial_fit(X, y)
    check_class_codes(model, -1)
    assert_equal(model.estimator.class_count_.item(0), 2.0)
    assert_equal(model.fit(X, y).predict(X).item(0), 0)
    check_class_codes(model, 0)
    comptime if Domain == StringDomain:
        var native_classes = rebind_var[StringTarget](model.estimator.get_classes())
        assert_equal(native_classes.values(), ["0", "1"])
    assert_equal(model.estimator.class_count_.item(1), 2.0)

    _ = model.estimator.set_partial_fit_request(sample_weight=String("batch_weight"))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_partial_fit_request().requested_name().value(), "batch_weight")
    var binary_classes = nm.zeros[DType.int64](nm.Shape(2))
    binary_classes[nm.Item(1)] = 1
    var weights: List[Float64] = [1.0, 2.0, 4.0, 8.0]
    _ = fresh.partial_fit(X, y, binary_classes^, sample_weight=weights)
    assert_equal(fresh.estimator.class_count_.item(0), 3.0)
    assert_equal(fresh.estimator.class_count_.item(1), 12.0)
    var wrong_weights: List[Float64] = [1.0]
    with assert_raises(contains="sample_weight"):
        _ = fresh.partial_fit(X, y, sample_weight=wrong_weights)
    assert_equal(fresh.estimator.class_count_.item(0), 3.0)
    assert_equal(fresh.estimator.class_count_.item(1), 12.0)


def check_gaussian_nb_zero_one[label: DType]() raises:
    comptime Model = GaussianNB[NumericDomain[label]]
    comptime error_message = (
        "Boolean component targets require binary codes 0/1" if label == DType.bool
        else "unsigned component targets require binary codes 0/1"
    )
    var X = nm.zeros[DType.float64](nm.Shape(4, 1))
    for i in range(4):
        X[nm.Item(i, 0)] = Float64(i) - 1.5
    var storage = nm.full[DType.int64](nm.Shape(8), 99)
    var y = storage.view_with_layout(nm.Shape(4), nm.NDArrayStrides(-2), 7)
    for i in range(4):
        y[nm.Item(i)] = Int64(i >= 2)
    var model = BinaryAdapter(Model())
    assert_equal(model.fit(X, y).score(X, y), 1.0)
    check_class_codes(model, 0)
    var native_classes = model.estimator.get_classes()
    assert_equal(native_classes.shape, nm.Shape(2))
    assert_equal(native_classes[nm.Item(0)], Scalar[label](0))
    assert_equal(native_classes[nm.Item(1)], Scalar[label](1))
    var prediction = model.predict(X)
    for i in range(y.size):
        assert_equal(prediction[nm.Item(i)], y[nm.Item(i)])

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var class_storage = nm.full[DType.int64](nm.Shape(3), 99)
    class_storage[nm.Item(2)] = 1
    class_storage[nm.Item(0)] = 0
    var classes = class_storage.view_with_layout(nm.Shape(2), nm.NDArrayStrides(-2), 2)
    var weights: List[Float64] = [1.0, 2.0, 4.0, 8.0]
    _ = fresh.partial_fit(X, y, classes^, sample_weight=weights)
    check_class_codes(fresh, 0)
    assert_equal(fresh.estimator.class_count_.item(0), 3.0)
    assert_equal(fresh.estimator.class_count_.item(1), 12.0)

    class_storage[nm.Item(0)] = -1
    var signed_classes = class_storage.view_with_layout(nm.Shape(2), nm.NDArrayStrides(-2), 2)
    with assert_raises(contains=error_message):
        _ = fresh.partial_fit(X, y, signed_classes^, sample_weight=weights)
    y[nm.Item(0)] = -1
    y[nm.Item(1)] = -1
    with assert_raises(contains=error_message):
        _ = model.fit(X, y)
    with assert_raises(contains=error_message):
        _ = fresh.partial_fit(X, y, sample_weight=weights)
    assert_equal(model.predict(X).item(0), 0)
    assert_equal(fresh.estimator.class_count_.item(0), 3.0)
    assert_equal(fresh.estimator.class_count_.item(1), 12.0)

    for i in range(4):
        y[nm.Item(i)] = Int64(i < 2)
    assert_equal(model.fit(X, y).predict(X).item(0), 1)
    assert_equal(fresh.predict(X).item(0), 0)


def check_dummy() raises:
    var X = nm.zeros[DType.float64](nm.Shape(4, 1))
    var storage = nm.full[DType.int64](nm.Shape(8), 99)
    var y = storage.view_with_layout(nm.Shape(4), nm.NDArrayStrides(-2), 7)
    y[nm.Item(0)] = -1
    for i in range(1, 4):
        y[nm.Item(i)] = 1

    var model = BinaryAdapter(DummyClassifier())
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_classes()
    _ = model.fit(X, y)
    check_class_codes(model, -1)
    assert_equal(model.estimator.classes_[0].integer, -1)
    assert_equal(model.estimator.classes_[1].integer, 1)
    assert_equal(model.predict(X).item(0), 1)
    var proba = model.predict_proba(X)
    assert_equal(proba.shape, nm.Shape(4, 2))
    assert_equal(proba.item(0, 0), 0.25)
    assert_equal(proba.item(0, 1), 0.75)
    assert_equal(model.predict_log_proba(X).shape, proba.shape)
    assert_equal(model.score(X, y), 0.75)

    var fitted_copy = model.copy()
    fitted_copy.estimator.classes_[0].integer = -9
    fitted_copy.estimator.class_prior_[nm.Item(0)] = 0.5
    assert_equal(model.estimator.classes_[0].integer, -1)
    assert_equal(model.estimator.class_prior_.item(0), 0.25)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.get_classes()
    var params = fresh.get_params()
    params.strategy = "most_frequent"
    _ = fresh.set_params(params).fit(X, y)
    assert_equal(fresh.predict_proba(X).item(0, 1), 1.0)
    assert_equal(model.predict_proba(X).item(0, 1), 0.75)

    y[nm.Item(1)] = 0
    with assert_raises(contains="binary codes"):
        _ = model.fit(X, y)
    assert_equal(model.predict_proba(X).item(0, 1), 0.75)

    y[nm.Item(0)] = 0
    y[nm.Item(2)] = 0
    _ = model.fit(X, y)
    assert_equal(model.predict(X).item(0), 0)
    check_class_codes(model, 0)

    # The outer labels need not be members of the component's binary domain.
    y[nm.Item(0)] = -7
    y[nm.Item(1)] = -7
    y[nm.Item(2)] = -7
    y[nm.Item(3)] = 12
    var wrapper = OneVsRestClassifier(BinaryAdapter(DummyClassifier()))
    assert_equal(wrapper.fit(X, y).predict(X).item(0), -7)
    assert_false(clone(wrapper).__sklearn_is_fitted__())


def check_svc_probability_availability() raises:
    var X = nm.zeros[DType.float64](nm.Shape(6, 1))
    var y = nm.full[DType.int64](nm.Shape(6), -7)
    for i in range(3):
        X[nm.Item(i, 0)] = Float64(i - 3)
        X[nm.Item(i + 3, 0)] = Float64(i + 1)
        y[nm.Item(i + 3)] = 12

    var model = OneVsRestClassifier(BinaryAdapter(SVC[Int8](random_state=0)))
    comptime assert conforms_to(type_of(model), ProbabilityAvailability)
    comptime assert conforms_to(type_of(model.estimator), ProbabilityAvailability)
    assert_false(model.has_predict_proba())
    with assert_raises(contains="AttributeError: predict_proba is unavailable"):
        _ = model.predict_proba(X)
    _ = model.fit(X, y)
    check_class_codes(model.estimators_[0].estimator(), 0)
    assert_false(model.has_predict_proba())

    var enabled = BinaryAdapter(SVC[Int8](probability=True, random_state=0))
    assert_true(enabled.has_predict_proba())
    _ = model.set_params(estimator=enabled^)
    assert_false(model.has_predict_proba())
    var fresh = clone(model)
    assert_true(fresh.has_predict_proba())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict_proba(X)

    _ = model.fit(X, y)
    assert_true(model.has_predict_proba())
    var probabilities = model.predict_proba(X)
    assert_equal(probabilities.shape, nm.Shape(6, 2))
    _ = model.set_params(estimator=BinaryAdapter(SVC[Int8](random_state=0)))
    assert_true(model.has_predict_proba())
    assert_equal(model.predict_proba(X).item(0, 0), probabilities.item(0, 0))

    var one_class = nm.full[DType.int64](nm.Shape(6), -7)
    _ = model.fit(X, one_class)
    assert_true(model.estimators_[0].is_constant())
    assert_true(model.has_predict_proba())
    probabilities = model.predict_proba(X)
    for i in range(6):
        assert_equal(probabilities.item(i, 0), 1.0)
        assert_equal(probabilities.item(i, 1), 0.0)
    _ = model.fit(X, y)
    assert_false(model.has_predict_proba())


def main() raises:
    check_labels[Float64]()
    check_labels[Float32, DType.float32]()
    check_labels[Int8, DType.int8]()
    check_labels[Int16, DType.int16]()
    check_labels[Int32, DType.int32]()
    check_labels[Int64, DType.int64]()
    check_labels[String]()
    check_labels[Bool]()
    check_labels[Scalar[DType.bool], DType.bool]()
    check_labels[UInt8, DType.uint8]()
    check_labels[UInt16, DType.uint16]()
    check_labels[UInt32, DType.uint32]()
    check_labels[UInt64, DType.uint64]()
    check_logistic_int32_array()
    check_lda()
    check_qda[DType.float32]()
    check_qda[DType.float64]()
    check_gaussian_nb[IntListDomain]()
    check_gaussian_nb[StringDomain]()
    check_gaussian_nb[NumericDomain[DType.int8], DType.int8]()
    check_gaussian_nb[NumericDomain[DType.int16], DType.int16]()
    check_gaussian_nb[NumericDomain[DType.int64], DType.int64]()
    check_gaussian_nb[NumericDomain[DType.float32], DType.float32]()
    check_gaussian_nb[NumericDomain[DType.float64]]()
    check_gaussian_nb_zero_one[DType.bool]()
    check_gaussian_nb_zero_one[DType.uint8]()
    check_gaussian_nb_zero_one[DType.uint16]()
    check_gaussian_nb_zero_one[DType.uint32]()
    check_gaussian_nb_zero_one[DType.uint64]()
    check_dummy()
    check_svc_probability_availability()
