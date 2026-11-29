# SPDX-License-Identifier: BSD-3-Clause
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import NumericClassifierClasses, clone
from moxie.calibration import (
    CalibratedClassifierCV, CalibrationEstimator,
    adapt_classifier, make_numeric_calibrator,
)
from moxie.frozen import FrozenEstimator
from moxie.naive_bayes import (
    BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB,
    NumericDomain, StringDomain,
)
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler, StandardScaler
from parity_io import encode

comptime Array = nm.NDArray[DType.float64]


def check_frozen_pipeline[E: CalibrationEstimator](
    var estimator: E, name: String, X: Array, y: Array, query: Array, weights: Array,
) raises:
    var model = CalibratedClassifierCV(estimator^)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(query)
    var fresh = clone(model)
    _ = fresh.fit(X, y, sample_weight=weights.copy())
    assert_false(model.__sklearn_is_fitted__())
    assert_equal(len(fresh.calibrated_classifiers_), 1)
    assert_equal(fresh.classes_.tolist(), [-3.0, 9.0])
    print(String(
        "result|", name, "|", encode("classes", fresh.classes_), "|",
        encode("probabilities", fresh.predict_proba(query)), "|",
        encode("predictions", fresh.predict(query)),
    ))


comptime label_dtype[E: NumericClassifierClasses] = E.ClassLabelDType


def check_native_numeric_pipeline(
    X: Array, y: Array, query: Array, weights: Array,
) raises:
    comptime Labels = nm.NDArray[DType.float32]
    var base = MultinomialNB[NumericDomain[DType.float32], DType.float32]()
    _ = base.set_fit_request(sample_weight="training")
    var model = make_numeric_calibrator(
        make_pipeline(MinMaxScaler[DType.float32](clip=True), base^), cv=3,
    )
    comptime assert label_dtype[type_of(model)] == DType.float32
    var features = X.astype[DType.float32]()
    var targets = y.astype[DType.float32]()
    var query32 = query.astype[DType.float32]()
    var metadata = {"training": weights.copy(), "sample_weight": weights + 1.0}
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(query32)
    _ = model.fit(features, targets, metadata=metadata)
    var classes: Labels = model.get_classes()
    var predictions: Labels = model.predict(query32)
    var probabilities = model.predict_proba(query32)
    assert_equal(classes.tolist(), [-3.0, 9.0])
    assert_equal(model.predict(query).tolist(), predictions.tolist())
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(features, targets, metadata=metadata)
    assert_equal(fresh.predict_proba(query32).tolist(), probabilities.tolist())
    with assert_raises(contains="continuous"):
        _ = model.fit(features, targets + Float32(0.5), metadata=metadata)
    assert_equal(model.predict(query32).tolist(), predictions.tolist())
    assert_equal(model.predict_proba(query32).tolist(), probabilities.tolist())
    print(String(
        "result|native_numeric|", encode("classes", classes.astype[DType.float64]()),
        "|", encode("probabilities", probabilities), "|",
        encode("predictions", predictions.astype[DType.float64]()),
    ))


def check_model[E: CalibrationEstimator](
    mut model: CalibratedClassifierCV[E], name: String,
    X: Array, y: Array, query: Array, sample_weight: Optional[Array] = None,
) raises:
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(query)
    _ = model.fit(X, y, sample_weight=sample_weight)
    assert_false(model.estimator.__sklearn_is_fitted__())
    var probabilities = model.predict_proba(query)
    var predictions = model.predict(query)
    var classes = model.classes_.copy()
    assert_equal(classes.tolist(), [-3.0, 9.0])
    assert_equal(probabilities.ndim, 2)
    assert_equal(probabilities.shape[0], query.shape[0])
    assert_equal(probabilities.shape[1], classes.size)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = model.fit(X, y + 2.0, sample_weight=sample_weight)
    assert_equal(model.classes_.tolist(), [-1.0, 11.0])
    assert_equal(model.predict(query).tolist(), (predictions + 2.0).tolist())
    print(String(
        "result|", name, "|", encode("classes", classes), "|",
        encode("probabilities", probabilities), "|", encode("predictions", predictions),
    ))


def main() raises:
    comptime assert label_dtype[GaussianNB[]] == DType.int64
    comptime assert (
        label_dtype[MultinomialNB[NumericDomain[DType.float32], DType.float64]] == DType.float32
    )
    comptime assert (
        label_dtype[ComplementNB[NumericDomain[DType.float64], DType.float64]] == DType.float64
    )
    comptime assert (
        label_dtype[BernoulliNB[NumericDomain[DType.int64], DType.float64]] == DType.int64
    )
    comptime assert (
        label_dtype[CategoricalNB[NumericDomain[DType.float32], DType.float64]] == DType.float32
    )
    comptime assert not conforms_to(GaussianNB[StringDomain, DType.float64], NumericClassifierClasses)
    comptime assert not conforms_to(MultinomialNB[StringDomain, DType.float64], NumericClassifierClasses)
    comptime assert not conforms_to(ComplementNB[StringDomain, DType.float64], NumericClassifierClasses)
    comptime assert not conforms_to(BernoulliNB[StringDomain, DType.float64], NumericClassifierClasses)
    comptime assert not conforms_to(CategoricalNB[StringDomain, DType.float64], NumericClassifierClasses)

    var X = Array(nm.Shape(36, 2))
    var y = Array(nm.Shape(36))
    var weights = Array(nm.Shape(36))
    for i in range(36):
        var label = Float64(i % 2)
        X[nm.Item(i, 0)] = label * 1.5 + Float64((i * 7) % 11) / 4
        X[nm.Item(i, 1)] = Float64((i * 5) % 13) / 2 - label
        y[nm.Item(i)] = 9.0 if label == 0.0 else -3.0
        weights[nm.Item(i)] = Float64(1 + i % 5)

    var query = Array(nm.Shape(5, 2))
    for i in range(5):
        query[nm.Item(i, 0)] = Float64(i) / 2
        query[nm.Item(i, 1)] = Float64((i * 7) % 9) / 2

    var gaussian = CalibratedClassifierCV(
        adapt_classifier(make_pipeline(StandardScaler(), GaussianNB())), cv=3,
    )
    check_model(gaussian, "gaussian", X, y, query, sample_weight=weights.copy())
    var means = Array(nm.Shape(len(gaussian.calibrated_classifiers_), 2))
    for i in range(means.shape[0]):
        ref fitted = gaussian.calibrated_classifiers_[i].estimator.estimator()
        ref mean = fitted.transformer.mean_.value()
        for j in range(means.shape[1]):
            means[nm.Item(i, j)] = mean.item(j)
    print(String("result|gaussian_scaler|", encode("means", means)))

    var multinomial = CalibratedClassifierCV(
        adapt_classifier(make_pipeline(
            MinMaxScaler[DType.float32](clip=True),
            MultinomialNB[NumericDomain[DType.int64], DType.float32](),
        )),
        method="isotonic", cv=3, ensemble=False,
    )
    check_model(multinomial, "multinomial", X, y, query)

    var count_classifier = MultinomialNB()
    _ = count_classifier.set_fit_request(sample_weight="training")
    var count_model = CalibratedClassifierCV(
        adapt_classifier(make_pipeline(MinMaxScaler(clip=True), count_classifier^)),
        cv=3,
    )
    _ = count_model.fit(X, y, metadata={"training": weights.copy()})
    print(String(
        "result|list_weights|", encode("classes", count_model.classes_), "|",
        encode("probabilities", count_model.predict_proba(query)), "|",
        encode("predictions", count_model.predict(query)),
    ))

    check_routed[DType.float64, True](X, y, query, weights)
    check_routed[DType.float32, False](X, y, query, weights)

    check_native_numeric_pipeline(X, y, query, weights)

    var gaussian_base = make_pipeline(StandardScaler(), GaussianNB())
    var list_y = List[Int](capacity=y.size)
    for i in range(y.size):
        list_y.append(Int(y.item(i)))
    _ = gaussian_base.fit(X, list_y)
    var list_classes = gaussian_base.get_classes()
    assert_equal(list_classes, [-3, 9])
    list_classes[0] = 0
    assert_equal(gaussian_base.get_classes(), [-3, 9])
    var frozen_list = FrozenEstimator(gaussian_base^)
    comptime assert label_dtype[type_of(frozen_list)] == DType.int64
    check_frozen_pipeline(
        adapt_classifier(frozen_list^), "frozen_list", X + 0.375, y, query, weights,
    )

    var count_base = make_pipeline(
        MinMaxScaler[DType.float32](clip=True),
        MultinomialNB[NumericDomain[DType.float32], DType.float32](),
    )
    comptime assert label_dtype[type_of(count_base)] == DType.float32
    _ = count_base.fit(X.astype[DType.float32](), y.astype[DType.float32]())
    var array_classes = count_base.get_classes()
    assert_equal(array_classes.tolist(), [-3.0, 9.0])
    array_classes[nm.Item(0)] = 0
    assert_equal(count_base.get_classes().tolist(), [-3.0, 9.0])
    var frozen_array = FrozenEstimator(count_base^)
    comptime assert label_dtype[type_of(frozen_array)] == DType.float32
    check_frozen_pipeline(
        adapt_classifier(frozen_array^), "frozen_array", X + 0.375, y, query, weights,
    )


def check_routed[dtype: DType, ensemble: Bool](
    X: Array, y: Array, query: Array, weights: Array,
) raises:
    var base = make_pipeline(
        StandardScaler[dtype](), GaussianNB[NumericDomain[DType.int64], dtype](),
    )
    var backing = Array(nm.Shape(2 * weights.size))
    var training = backing.view_with_layout(
        nm.Shape(weights.size), nm.NDArrayStrides(-2), 2 * (weights.size - 1),
    )
    var scaling = Array(nm.Shape(weights.size))
    for i in range(weights.size):
        training[nm.Item(i)] = Float64(2 + i % 7) / 2
        scaling[nm.Item(i)] = Float64(1 + i % 3)
    comptime if ensemble:
        _ = base.transformer.set_fit_request(sample_weight="scaling")
    else:
        _ = base.transformer.set_fit_request(sample_weight=True)
    var model = CalibratedClassifierCV(
        adapt_classifier(base.copy()), cv=3, n_jobs=2, ensemble=ensemble,
    )
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, y, metadata={"sample_weight": weights.copy()})
    assert_false(model.__sklearn_is_fitted__())

    comptime if ensemble:
        _ = base.estimator.set_fit_request(sample_weight="training")
    else:
        _ = base.estimator.set_fit_request(sample_weight=True)
    _ = model.set_params(estimator=adapt_classifier(base^))
    var metadata = {"sample_weight": weights.copy()}
    comptime if ensemble:
        metadata["scaling"] = scaling.copy()
        metadata["training"] = training.copy()
        with assert_raises(contains="inconsistent classifier sample weights"):
            _ = model.fit(X, y, metadata={"training": X.copy()})
    metadata["typo"] = weights.copy()
    with assert_raises(contains="unexpected metadata"):
        _ = model.fit(X, y, metadata=metadata)
    _ = metadata.pop("typo")
    var cloned = clone(model)
    _ = cloned.fit(X, y, metadata=metadata)
    var classes = cloned.classes_.copy()
    var probabilities = cloned.predict_proba(query)
    var predictions = cloned.predict(query)
    var means = Array(nm.Shape(len(cloned.calibrated_classifiers_), X.shape[1]))
    var counts = Array(nm.Shape(means.shape[0], 2))
    for i in range(means.shape[0]):
        ref fitted = cloned.calibrated_classifiers_[i].estimator.estimator()
        for j in range(means.shape[1]):
            means[nm.Item(i, j)] = fitted.transformer.mean_.value().item(j)
            counts[nm.Item(i, j)] = fitted.estimator.class_count_[nm.Item(j)].cast[DType.float64]()
    var weight_key = "training" if ensemble else "sample_weight"
    with assert_raises(contains="inconsistent classifier sample weights"):
        _ = cloned.fit(X, y, metadata={weight_key: Array(nm.Shape(1))})
    assert_equal(cloned.predict_proba(query).tolist(), probabilities.tolist())
    _ = cloned.fit(X, y + 2.0, metadata=metadata)
    assert_equal(cloned.predict(query).tolist(), (predictions + 2.0).tolist())
    var name = "aliased_ensemble" if ensemble else "shared_pooled"
    print(String(
        "result|", name, "|", encode("classes", classes),
        "|", encode("probabilities", probabilities), "|", encode("predictions", predictions),
        "|", encode("means", means), "|", encode("counts", counts),
    ))
