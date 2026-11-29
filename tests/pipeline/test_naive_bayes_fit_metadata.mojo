# SPDX-License-Identifier: BSD-3-Clause
"""Route independent dense sample weights to StandardScaler and GaussianNB."""
from numojo import NDArray, NDArrayStrides, Item, Shape
from std.testing import assert_equal, assert_false, assert_raises

from moxie.base import clone
from moxie.model_selection import FixedThresholdClassifier
from moxie.naive_bayes import GaussianNB, NumericDomain
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from parity_io import ResultLine


def check[dtype: DType]() raises:
    var X = NDArray[dtype](Shape(12, 2))
    var y = NDArray[DType.int64](Shape(12))
    var scale = NDArray[dtype](Shape(12))
    var backing = NDArray[dtype](Shape(24))
    var train = backing.view_with_layout(Shape(12), NDArrayStrides(-2), 22)
    for i in range(12):
        X[Item(i, 0)] = Scalar[dtype](i % 4 + i % 2)
        X[Item(i, 1)] = Scalar[dtype]((i * 7) % 13)
        y[Item(i)] = -2 if i % 2 == 0 else 7
        scale[Item(i)] = Scalar[dtype](1 + i % 3)
        train[Item(i)] = Scalar[dtype](1 + i % 5) / 2

    var pipe = make_pipeline(
        StandardScaler[dtype](), GaussianNB[NumericDomain[DType.int64], dtype](),
    )
    _ = pipe.transformer.set_fit_request(sample_weight=True)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit(X, y, metadata={"sample_weight": scale.copy()})
    assert_false(pipe.transformer.__sklearn_is_fitted__())

    _ = pipe.transformer.set_fit_request(sample_weight="scale_weights")
    _ = pipe.estimator.set_fit_request(sample_weight="train_weights")
    var metadata = {"scale_weights": scale.copy(), "train_weights": train.copy()}
    with assert_raises(contains="unexpected metadata"):
        _ = pipe.fit(X, y, metadata={"typo": scale.copy()})
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    with assert_raises(contains="one-dimensional"):
        _ = pipe.fit(X, y, metadata={"train_weights": X.copy()})
    assert_false(pipe.__sklearn_is_fitted__())

    var fresh = clone(pipe)
    var result = ResultLine(String(dtype))
    _ = fresh.fit(X, y, metadata=metadata)
    result.add("mean", fresh.transformer.mean_.value())
    result.add("counts", fresh.estimator.class_count_)
    result.add("classes", fresh.get_classes())
    result.add("predictions", fresh.predict(X))
    result.add("probabilities", fresh.predict_proba(X))

    var fixed = FixedThresholdClassifier(clone(pipe), threshold=0.7)
    _ = fixed.fit(X, y, metadata=metadata)
    result.add("fixed_predictions", fixed.predict(X))
    result.add("fixed_probabilities", fixed.predict_proba(X))

    _ = fresh.fit(X, y, metadata={"scale_weights": scale.copy()})
    result.add("scale_only_counts", fresh.estimator.class_count_)
    _ = fresh.fit(X, y, metadata={"train_weights": train.copy()})
    result.add("train_only_mean", fresh.transformer.mean_.value())

    _ = fresh.transformer.set_fit_request(sample_weight=True)
    _ = fresh.estimator.set_fit_request(sample_weight=True)
    _ = fresh.fit(X, y, metadata={"sample_weight": scale.copy()})
    result.add("shared_counts", fresh.estimator.class_count_)
    assert_equal(fresh.get_classes().tolist(), [-2, 7])
    result.emit()


def main() raises:
    check[DType.float64]()
    check[DType.float32]()
