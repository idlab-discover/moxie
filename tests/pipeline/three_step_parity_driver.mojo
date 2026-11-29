"""Contracts and parity driver for the three-argument supervised factory."""
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.decomposition import PCA
from moxie.decomposition._pca import ComponentCount
from moxie.linear_model import LinearRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape
from parity_io import Fixture, ResultLine, fixture_lines


def check[dtype: DType](fixture: Fixture) raises:
    var X = fixture.array[dtype]("X")
    var y = fixture.array[dtype]("y")
    var query = fixture.array[dtype]("query")
    var pipe = make_pipeline(
        StandardScaler[dtype](), PCA[dtype](2, svd_solver="full"), LinearRegression[dtype](),
    )
    assert_equal(len(pipe), 2)
    assert_equal(pipe.estimator_name, "tail")
    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(query)
    _ = pipe.fit(X, y)
    var names = [pipe.transformer_name, pipe.estimator.transformer_name, pipe.estimator.estimator_name]
    print("names", fixture.id, names[0], names[1], names[2])

    ref fitted_pca = pipe.estimator.named_step[PCA[dtype]]("pca")
    assert_equal(fitted_pca.components_.value().shape, Shape(2, X.shape[1]))
    var fresh = clone(pipe)
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    assert_false(fresh.estimator.transformer.__sklearn_is_fitted__())
    assert_false(fresh.estimator.estimator.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.estimator.transformer.n_components = ComponentCount(1)
    _ = fresh.set_params(params).fit(X, y)
    assert_equal(fresh.estimator.transformer.components_.value().shape, Shape(1, X.shape[1]))
    assert_equal(fitted_pca.components_.value().shape, Shape(2, X.shape[1]))

    var prediction: NDArray[dtype] = pipe.predict(query)
    var result = ResultLine(fixture.id)
    result.add("predict", prediction)
    result.add("refit_predict", fresh.predict(query))
    result.scalar("score", pipe.score(X, y))
    result.integer("width", pipe.n_features_in_())
    result.emit()

    var duplicate = make_pipeline(
        StandardScaler[dtype](), StandardScaler[dtype](), LinearRegression[dtype](),
    )
    print("duplicates", fixture.id, duplicate.transformer_name,
          duplicate.estimator.transformer_name, duplicate.estimator.estimator_name)


def main() raises:
    for line in fixture_lines():
        var fixture = Fixture(line)
        if fixture.bits == 32:
            check[DType.float32](fixture)
        else:
            check[DType.float64](fixture)
