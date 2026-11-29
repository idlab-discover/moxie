"""Contract checks for exact numeric calibration targets."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import NumericClassifierClasses, WeightedSupervisedEstimator, clone
from moxie.calibration import CalibratedNumericClassifierCV
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import GaussianNB, NumericDomain

comptime Labels = nm.NDArray[DType.int64]
comptime Array = nm.NDArray[DType.float64]
comptime Wide = Int64(9007199254740992)
comptime Base = GaussianNB[NumericDomain[DType.int64]]


def fit_generic[E: WeightedSupervisedEstimator & NumericClassifierClasses](
    mut model: E, X: E.Input, y: E.Target, weights: E.SampleWeight,
) raises -> E.Target:
    return model.fit(X, y, sample_weight=weights).get_classes()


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

    var invalid = nm.zeros[DType.int64](nm.Shape(12, 1))
    with assert_raises(contains="one-dimensional numeric labels"):
        _ = model.fit(x, invalid)
    with assert_raises(contains="inconsistent sample count"):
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
