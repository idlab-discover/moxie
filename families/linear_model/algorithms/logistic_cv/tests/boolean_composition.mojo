"""Boolean targets in public StandardScaler pipelines for both logistic estimators."""

from std.testing import assert_almost_equal, assert_equal
from numojo import NDArray, Shape, zeros
from moxie.linear_model import LogisticRegression, LogisticRegressionCV
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def check[dtype: DType]() raises:
    var X = zeros[dtype](Shape(12, 1))
    var y = zeros[DType.bool](Shape(12))
    for i in range(12):
        X.unsafe_set(i, Scalar[dtype](i))
        y.unsafe_set(i, Scalar[DType.bool](i >= 6))

    var ordinary = make_pipeline(
        StandardScaler[dtype](), LogisticRegression[dtype, DType.bool](tol=1e-9),
    )
    var selection = make_pipeline(
        StandardScaler[dtype](), LogisticRegressionCV[dtype, DType.bool](Cs=[1.0], cv=3, tol=1e-9),
    )
    var ordinary_prediction: NDArray[DType.bool] = ordinary.fit(X, y).predict(X)
    var selection_prediction: NDArray[DType.bool] = selection.fit(X, y).predict(X)
    assert_equal(ordinary.score(X, y), 1.0)
    assert_equal(selection.score(X, y), 1.0)
    for i in range(12):
        assert_equal(ordinary_prediction.unsafe_get(i), y.unsafe_get(i))
        assert_equal(selection_prediction.unsafe_get(i), y.unsafe_get(i))
    var ordinary_probability = ordinary.predict_proba(X)
    var selection_probability = selection.predict_proba(X)
    assert_equal(ordinary_probability.shape, Shape(12, 2))
    assert_equal(selection_probability.shape, ordinary_probability.shape)
    # Pinned sklearn's Float64 fits after standardizing the same input.
    assert_almost_equal(Float64(ordinary_probability.unsafe_get(0)), 0.9283216959982625, atol=2e-6)
    assert_almost_equal(Float64(selection_probability.unsafe_get(0)), 0.9283216961460558, atol=2e-6)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    print("PASS: StandardScaler pipelines with Boolean LogisticRegression and LogisticRegressionCV targets")
