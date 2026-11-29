# SPDX-License-Identifier: BSD-3-Clause
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.calibration import CalibratedClassifierCV, CalibrationEstimator, adapt_classifier
from moxie.naive_bayes import GaussianNB, MultinomialNB, NumericDomain
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler, StandardScaler
from parity_io import encode

comptime Array = nm.NDArray[DType.float64]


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
