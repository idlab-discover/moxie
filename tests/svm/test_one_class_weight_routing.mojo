"""Exercise OneClassSVM's weighted fit capabilities through Pipeline."""

from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.svm import OneClassSVM
from numojo import Item, Shape, zeros


def main() raises:
    var X = zeros[DType.float64](Shape(9, 2))
    var values: List[Float64] = [
        -6, -3, -5, -2, -4, -3, -3, -2, 3, 3, 4, 2, 5, 3, 6, 2, 0, 9,
    ]
    var scale_weight = zeros[DType.float64](Shape(9))
    var svm_weight = zeros[DType.float64](Shape(9))
    for row in range(9):
        X[Item(row, 0)] = values[2 * row]
        X[Item(row, 1)] = values[2 * row + 1]
        scale_weight[Item(row)] = Float64(row + 1)
        svm_weight[Item(row)] = Float64(row + 1) if row < 8 else 0.0

    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="scale_weight")
    var model = OneClassSVM(nu=0.6)
    var unset = make_pipeline(scaler.copy(), clone(model))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit(X, metadata={"sample_weight": svm_weight.copy()})
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit_predict(X, metadata={"sample_weight": svm_weight.copy()})
    assert_false(unset.transformer.__sklearn_is_fitted__())

    _ = model.set_fit_request(sample_weight="svm_weight")
    var pipe = make_pipeline(scaler^, model^)
    with assert_raises(contains="unexpected"):
        _ = pipe.fit_predict(X, metadata={"unknown_weight": svm_weight.copy()})
    assert_false(pipe.transformer.__sklearn_is_fitted__())

    var metadata = {"scale_weight": scale_weight^, "svm_weight": svm_weight.copy()}
    _ = pipe.fit(X, metadata=metadata)
    var fitted_labels = pipe.predict(X)
    var fresh = clone(pipe)
    var fitted_and_predicted_labels = fresh.fit_predict(X, metadata=metadata)
    var transformed = pipe.transformer.transform(X)
    var direct = OneClassSVM(nu=0.6)
    var direct_labels = direct.fit_predict(
        transformed, sample_weight=Optional(svm_weight.copy()),
    )
    _ = direct.fit(transformed, sample_weight=Optional(svm_weight^))
    var direct_fit_labels = direct.predict(transformed)

    assert_equal(fitted_and_predicted_labels.ndim, 1)
    assert_equal(fitted_and_predicted_labels.size, X.shape[0])
    for row in range(X.shape[0]):
        assert_equal(fitted_and_predicted_labels.item(row), direct_labels.item(row))
        assert_equal(fitted_labels.item(row), direct_fit_labels.item(row))
        print("label", fitted_labels.item(row), fitted_and_predicted_labels.item(row))
    for index in range(pipe.estimator.support_.size):
        print("support", pipe.estimator.support_.item(index))
    print("offset", pipe.estimator.offset_.item(0))
