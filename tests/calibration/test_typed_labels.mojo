"""Contract checks for exact numeric calibration targets."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import NumericClassifierClasses, WeightedSupervisedEstimator, clone
from moxie.calibration import CalibratedNumericClassifierCV, make_numeric_calibrator
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.svm import LinearSVC

comptime Labels = nm.NDArray[DType.int64]
comptime Array = nm.NDArray[DType.float64]
comptime Wide = Int64(9007199254740992)
comptime Base = GaussianNB[NumericDomain[DType.int64]]


def fit_generic[E: WeightedSupervisedEstimator & NumericClassifierClasses](
    mut model: E, X: E.Input, y: E.Target, weights: E.SampleWeight,
) raises -> E.Target:
    return model.fit(X, y, sample_weight=weights).get_classes()


def check_list_labels(x: Array, w: Array) raises:
    var y = List[Int64]()
    for i in range(x.shape[0]):
        y.append(Wide + Int64(i % 2))
    var model = CalibratedNumericClassifierCV(
        LinearSVC[Int64](dual=False, random_state=0), cv=3, ensemble=False,
    )
    var classes = fit_generic(model, x, y, w)
    assert_equal(classes[0], Wide)
    assert_equal(classes[1], Wide + 1)
    assert_equal(model.predict(x), y)
    assert_equal(model.score(x, y, w.copy()), 1.0)
    classes[0] = 0
    assert_equal(model.classes_[0], Wide)
    assert_false(clone(model).__sklearn_is_fitted__())
    assert_equal(len(clone(model).classes_), 0)

    var empty = List[Int64]()
    with assert_raises(contains="nonempty numeric labels"):
        _ = model.fit(x, empty)
    with assert_raises(contains="one numeric label per sample"):
        _ = model.score(x, classes)
    assert_equal(model.predict(x), y)

    var base = LinearSVC[Int64](dual=False, random_state=0)
    _ = base.fit(x, y)
    var calibrated = CalibratedNumericClassifierCV(FrozenEstimator(base^), cv=3)
    _ = calibrated.fit(x, y)
    assert_equal(calibrated.predict(x), y)
    var subset = List[Int64](length=len(y), fill=Wide)
    with assert_raises(contains="previously unseen label"):
        _ = calibrated.fit(x, subset)
    assert_equal(calibrated.predict(x), y)

    var int_labels = List[Int]()
    var float32_labels = List[Float32]()
    var float64_labels = List[Float64]()
    for i in range(len(y)):
        int_labels.append(Int(y[i]))
        float32_labels.append(Float32(16777216 + 2 * (i % 2)))
        float64_labels.append(Float64(Wide + Int64(2 * (i % 2))))
    var int_model = CalibratedNumericClassifierCV(GaussianNB(), cv=3)
    _ = int_model.fit(x, int_labels)
    assert_equal(int_model.predict(x), int_labels)
    var float32_model = make_numeric_calibrator(
        LinearSVC[Float32](dual=False, random_state=0), cv=3,
    )
    comptime assert type_of(float32_model).ClassLabelDType == DType.float32
    _ = float32_model.fit(x.astype[DType.float32](), float32_labels, w.copy())
    assert_equal(float32_model.predict(x), float32_labels)
    float32_labels[0] = 0.5
    with assert_raises(contains="continuous"):
        _ = float32_model.fit(x, float32_labels)
    var float64_model = make_numeric_calibrator(
        LinearSVC[Float64](dual=False, random_state=0), cv=3,
    )
    comptime assert type_of(float64_model).ClassLabelDType == DType.float64
    _ = float64_model.fit(x, float64_labels)
    assert_equal(float64_model.predict(x), float64_labels)


def main() raises:
    var x = Array(nm.Shape(12, 1))
    var storage = Labels(nm.Shape(24))
    var y = storage.view_with_layout(nm.Shape(12), nm.NDArrayStrides(-2), 23)
    var weight_storage = Array(nm.Shape(24))
    var w = weight_storage.view_with_layout(y.shape, nm.NDArrayStrides(-2), 23)
    for i in range(y.size):
        y[nm.Item(i)] = Wide + Int64(i % 2)
        x[nm.Item(i, 0)] = Float64(i % 2) * 10 + Float64(i) / 10
        w[nm.Item(i)] = Float64(1 + i % 3)

    check_list_labels(x, w.contiguous())

    var model = CalibratedNumericClassifierCV(Base(), cv=3, n_jobs=2)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(x)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_classes()
    var classes = fit_generic(model, x, y, w)
    assert_equal(classes[nm.Item(0)], Wide)
    assert_equal(classes[nm.Item(1)], Wide + 1)
    assert_equal(model.n_features_in_, 1)
    assert_equal(model.score(x, y, w.copy()), 1.0)
    var x32 = x.astype[DType.float32]()
    assert_equal(model.score(x32, y, w.copy()), 1.0)

    var invalid = nm.zeros[DType.int64](nm.Shape(12, 2))
    with assert_raises(contains="single-column"):
        _ = model.fit(x, invalid)
    with assert_raises(contains="one numeric label per sample"):
        _ = model.score(x, invalid)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples"):
        _ = model.fit(x, classes)
    assert_equal(model.score(x, y, w.copy()), 1.0)
    classes[nm.Item(0)] = 0
    assert_equal(model.classes_[nm.Item(0)], Wide)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.classes_.size, 0)
    var params = model.get_params()
    params.method = "isotonic"
    for i in range(y.size):
        y[nm.Item(i)] = -Wide - Int64(i % 2)
    _ = model.set_params(params).fit(x32, y, sample_weight=w.copy())
    assert_equal(model.classes_[nm.Item(0)], -Wide - 1)
    assert_equal(model.classes_[nm.Item(1)], -Wide)
    assert_equal(model.score(x, y, w.copy()), 1.0)

    var base = Base()
    _ = base.fit(x, y)
    var frozen = FrozenEstimator(base^)
    var calibrated = CalibratedNumericClassifierCV(frozen.copy(), cv=3)
    _ = calibrated.fit(x, y)
    assert_equal(calibrated.score(x, y, w.copy()), 1.0)
    for i in range(3):
        y[nm.Item(2 * i)] = 0
    with assert_raises(contains="must match the frozen classifier"):
        _ = calibrated.fit(x, y)
    assert_equal(calibrated.classes_[nm.Item(0)], -Wide - 1)
    assert_equal(frozen.get_classes()[nm.Item(0)], -Wide - 1)

    var float_model = CalibratedNumericClassifierCV[label_dtype=DType.float32](
        GaussianNB[NumericDomain[DType.float32]](), cv=3,
    )
    var continuous = nm.full[DType.float32](y.shape, 0.5)
    with assert_raises(contains="continuous"):
        _ = float_model.fit(x, continuous)
    assert_false(float_model.__sklearn_is_fitted__())
