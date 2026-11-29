"""Native contract and differential fixture for dense Naive Bayes calibration."""
from std.testing import assert_equal, assert_false, assert_raises, assert_true

import numojo as nm

from moxie.base import ClassifierMixin, clone
from moxie.calibration import (
    CalibratedClassifierCV,
    ClassifierCalibrationAdapter,
    CalibrationEstimator,
    FrozenCalibrationEstimator,
    adapt_classifier,
)
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
    NumericDomain,
)
from parity_io import Fixture, ResultLine, fixture_lines


def compare[E: CalibrationEstimator, //, float32_features: Bool = False](
    var adapter: E, name: String, fixture: Fixture, frozen: Bool = False,
) raises:
    var X = fixture.array[DType.float64]("X")
    var y = fixture.array[DType.float64]("y")
    var storage = nm.zeros[DType.float64](nm.Shape(2 * y.size))
    var column = storage.view_with_layout(
        nm.Shape(y.size, 1), nm.NDArrayStrides(-2, 1), 2 * (y.size - 1),
    )
    for i in range(y.size):
        column[nm.Item(i, 0)] = y[nm.Item(i)]
    var weights = fixture.array[DType.float64]("weights")
    var query = fixture.array[DType.float64]("query")
    assert_true(adapter.uses_probabilities())
    assert_equal(adapter.is_frozen(), frozen)
    assert_equal(clone(adapter).__sklearn_is_fitted__(), frozen)
    if not frozen:
        with assert_raises():
            _ = adapter.class_labels()
        with assert_raises():
            _ = adapter.response(query)
        var invalid = y.copy()
        invalid.unsafe_set(0, 1.5)
        with assert_raises():
            adapter.fit(X, invalid)
        assert_false(adapter.__sklearn_is_fitted__())

    for method in ["sigmoid", "isotonic"]:
        var model = CalibratedClassifierCV(adapter.copy(), method=method, cv=2)
        var result = ResultLine(String(name, "/", method))
        comptime if float32_features:
            var features = X.astype[DType.float32]()
            var samples = query.astype[DType.float32]()
            _ = model.fit(features, column, sample_weight=weights.copy())
            result.scalar("score", model.score(features, column, weights.copy()))
            result.add("probabilities", model.predict_proba(samples))
            result.add("predictions", model.predict(samples))
        else:
            _ = model.fit(X, column, sample_weight=weights.copy())
            result.scalar("score", model.score(X, column, weights.copy()))
            result.add("probabilities", model.predict_proba(query))
            result.add("predictions", model.predict(query))
        assert_equal(len(model.calibrated_classifiers_), 1 if frozen else 2)
        assert_equal(model.estimator.__sklearn_is_fitted__(), frozen)
        result.add("classes", model.classes_)
        if frozen:
            var base = adapter.response(query)
            var fitted = model.calibrated_classifiers_[0].estimator.response(query)
            for i in range(base.shape[0]):
                for j in range(base.shape[1]):
                    assert_equal(base.item(i, j), fitted.item(i, j))
            result.add("base_probabilities", fitted)
        result.emit()


def compare_numeric[E: ClassifierMixin & Deinitable & Copyable](
    var adapter: ClassifierCalibrationAdapter[E], name: String, fixture: Fixture,
) raises -> E:
    compare(adapter.copy(), name + "/numeric", fixture)
    adapter.fit(fixture.array[DType.float64]("train"), fixture.array[DType.float64]("train_y"))
    return adapter.estimator().copy()


def check_label_range(fixture: Fixture) raises:
    var X = fixture.array[DType.float64]("X")
    var y = fixture.array[DType.float64]("y")
    var calibrated = CalibratedClassifierCV(adapt_classifier(GaussianNB()), cv=2)
    _ = calibrated.fit(X, y)
    var baseline = calibrated.predict_proba(X).tolist()
    var invalid = y.reshape(nm.Shape(y.size // 2, 2))
    with assert_raises(contains="one-dimensional array"):
        _ = calibrated.fit(X, invalid)
    with assert_raises(contains="one-dimensional array"):
        _ = calibrated.score(X, invalid)
    assert_equal(calibrated.predict_proba(X).tolist(), baseline)

    var float_labels = adapt_classifier(GaussianNB[NumericDomain[DType.float32]]())
    float_labels.fit(X, y)
    y[nm.Item(0)] = 16777217
    with assert_raises(contains="label cannot be represented exactly as Float32"):
        float_labels.fit(X, y)
    assert_equal(float_labels.class_labels().item(0), -3.0)
    assert_equal(float_labels.class_labels().item(1), 9.0)

    var int_labels = y.astype[DType.int64]()
    int_labels[nm.Item(0)] = 9007199254740993
    var model = GaussianNB[NumericDomain[DType.int64]]()
    _ = model.fit(X, int_labels)
    var frozen = adapt_classifier(FrozenEstimator(model^))
    with assert_raises(contains="classification requires integral numeric labels"):
        _ = frozen.class_labels()


def main() raises:
    var lines = fixture_lines()
    assert_equal(len(lines), 1)
    var fixture = Fixture(lines[0])
    compare(adapt_classifier(GaussianNB()), "GaussianNB", fixture)
    compare[float32_features=True](
        adapt_classifier[DType.float32](GaussianNB[dtype=DType.float32]()),
        "GaussianNB/float32", fixture,
    )
    compare(adapt_classifier(MultinomialNB()), "MultinomialNB", fixture)
    compare(adapt_classifier(ComplementNB()), "ComplementNB", fixture)
    compare(adapt_classifier(BernoulliNB()), "BernoulliNB", fixture)
    compare(adapt_classifier(CategoricalNB()), "CategoricalNB", fixture)

    var train = fixture.array[DType.float64]("train")
    var train_y = fixture.array[DType.float64]("train_y")
    var gaussian = adapt_classifier(GaussianNB())
    gaussian.fit(train, train_y)
    compare(
        adapt_classifier(FrozenEstimator(gaussian.estimator().copy())),
        "GaussianNB/frozen", fixture, frozen=True,
    )
    compare(
        FrozenCalibrationEstimator(FrozenEstimator(gaussian^)),
        "GaussianNB/frozen_adapter", fixture, frozen=True,
    )
    var multinomial = adapt_classifier(MultinomialNB())
    multinomial.fit(train, train_y)
    compare(
        adapt_classifier(FrozenEstimator(multinomial.estimator().copy())),
        "MultinomialNB/frozen", fixture, frozen=True,
    )
    var complement = adapt_classifier(ComplementNB())
    complement.fit(train, train_y)
    compare(
        adapt_classifier(FrozenEstimator(complement.estimator().copy())),
        "ComplementNB/frozen", fixture, frozen=True,
    )
    var bernoulli = adapt_classifier(BernoulliNB())
    bernoulli.fit(train, train_y)
    compare(
        adapt_classifier(FrozenEstimator(bernoulli.estimator().copy())),
        "BernoulliNB/frozen", fixture, frozen=True,
    )
    var categorical = adapt_classifier(CategoricalNB())
    categorical.fit(train, train_y)
    compare(
        adapt_classifier(FrozenEstimator(categorical.estimator().copy())),
        "CategoricalNB/frozen", fixture, frozen=True,
    )

    var multinomial32 = adapt_classifier(MultinomialNB[dtype=DType.float32]())
    compare[float32_features=True](multinomial32.copy(), "MultinomialNB/float32", fixture)
    multinomial32.fit(train, train_y)
    compare[float32_features=True](
        adapt_classifier(FrozenEstimator(multinomial32.estimator().copy())),
        "MultinomialNB/frozen_float32", fixture, frozen=True,
    )

    var complement32 = adapt_classifier(ComplementNB[dtype=DType.float32]())
    compare[float32_features=True](complement32.copy(), "ComplementNB/float32", fixture)
    complement32.fit(train, train_y)
    compare[float32_features=True](
        adapt_classifier(FrozenEstimator(complement32.estimator().copy())),
        "ComplementNB/frozen_float32", fixture, frozen=True,
    )

    var bernoulli32 = adapt_classifier(BernoulliNB[dtype=DType.float32]())
    compare[float32_features=True](bernoulli32.copy(), "BernoulliNB/float32", fixture)
    bernoulli32.fit(train, train_y)
    compare[float32_features=True](
        adapt_classifier(FrozenEstimator(bernoulli32.estimator().copy())),
        "BernoulliNB/frozen_float32", fixture, frozen=True,
    )

    var categorical32 = adapt_classifier(CategoricalNB[dtype=DType.float32]())
    compare[float32_features=True](categorical32.copy(), "CategoricalNB/float32", fixture)
    categorical32.fit(train, train_y)
    compare[float32_features=True](
        adapt_classifier(FrozenEstimator(categorical32.estimator().copy())),
        "CategoricalNB/frozen_float32", fixture, frozen=True,
    )

    var numeric_gaussian = compare_numeric(
        adapt_classifier(GaussianNB[NumericDomain[DType.float64]]()), "GaussianNB", fixture,
    )
    compare(
        adapt_classifier(FrozenEstimator(numeric_gaussian^)),
        "GaussianNB/frozen_numeric", fixture, frozen=True,
    )
    var numeric_multinomial = compare_numeric(
        adapt_classifier(MultinomialNB[NumericDomain[DType.int64]]()), "MultinomialNB", fixture,
    )
    compare(
        adapt_classifier(FrozenEstimator(numeric_multinomial^)),
        "MultinomialNB/frozen_numeric", fixture, frozen=True,
    )
    var numeric_complement = compare_numeric(
        adapt_classifier(ComplementNB[NumericDomain[DType.float32]]()), "ComplementNB", fixture,
    )
    compare(
        adapt_classifier(FrozenEstimator(numeric_complement^)),
        "ComplementNB/frozen_numeric", fixture, frozen=True,
    )
    var numeric_bernoulli = compare_numeric(
        adapt_classifier(BernoulliNB[NumericDomain[DType.float64]]()), "BernoulliNB", fixture,
    )
    compare(
        adapt_classifier(FrozenEstimator(numeric_bernoulli^)),
        "BernoulliNB/frozen_numeric", fixture, frozen=True,
    )
    var numeric_categorical = compare_numeric(
        adapt_classifier(CategoricalNB[NumericDomain[DType.int64]]()), "CategoricalNB", fixture,
    )
    compare(
        adapt_classifier(FrozenEstimator(numeric_categorical^)),
        "CategoricalNB/frozen_numeric", fixture, frozen=True,
    )
    check_label_range(fixture)
