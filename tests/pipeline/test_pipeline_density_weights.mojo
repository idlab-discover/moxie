"""Fit metadata for direct and nested KernelDensity pipelines."""
from moxie.base import FitPredictor, FitTransformer, clone
from moxie.neighbors import KernelDensity
from moxie.pipeline import UnsupervisedPipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArrayStrides, Shape, full, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_false, assert_raises
from unsupervised_fixtures import query_data, training_data


def check_weights[dtype: DType](name: String) raises:
    var X = training_data[dtype]()
    var query = query_data[dtype]()
    var backing = full[dtype](Shape(2 * X.shape[0]), -1)
    var weights = backing.view_with_layout(Shape(X.shape[0]), NDArrayStrides(2), 1)
    for i in range(X.shape[0]):
        weights.unsafe_set(2 * i, Scalar[dtype](i + 1))

    comptime DensityPipeline = UnsupervisedPipeline[StandardScaler[dtype], KernelDensity[dtype]]
    comptime assert not conforms_to(DensityPipeline, FitPredictor)
    comptime assert not conforms_to(DensityPipeline, FitTransformer)
    var direct = make_pipeline(StandardScaler[dtype](), KernelDensity[dtype](bandwidth=0.45))
    _ = direct.transformer.set_fit_request(sample_weight=False)
    var metadata = {"sample_weight": weights.view()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = direct.fit(X, metadata=metadata)
    assert_false(direct.transformer.__sklearn_is_fitted__())
    assert_false(direct.estimator.__sklearn_is_fitted__())

    _ = direct.estimator.set_fit_request(sample_weight=True)
    with assert_raises(contains="sample_weight shape mismatch"):
        _ = direct.fit(X, metadata={"sample_weight": zeros[dtype](Shape(1))})
    _ = direct.fit(X, metadata=metadata)
    var line = ResultLine(name)
    line.add("direct", direct.score_samples(query))
    line.scalar("score", direct.score(query))

    var fresh = clone(direct)
    assert_false(fresh.__sklearn_is_fitted__())
    var request = fresh.estimator.get_metadata_routing()
    request.set(False)
    _ = fresh.fit(X, metadata=metadata)
    line.add("clone", fresh.score_samples(query))
    _ = direct.fit(X)
    line.add("refit", direct.score_samples(query))

    var density = KernelDensity[dtype](bandwidth=0.45)
    _ = density.set_fit_request(sample_weight="density_weight")
    var outer = StandardScaler[dtype]()
    _ = outer.set_fit_request(sample_weight="scale_weight")
    var nested = make_pipeline(
        outer^, make_pipeline(StandardScaler[dtype](with_mean=False), density^),
    )
    var scale_weights = full[dtype](Shape(X.shape[0]), 1)
    scale_weights.unsafe_set(8, 5)
    _ = nested.fit(X, metadata={"scale_weight": scale_weights^, "density_weight": weights^})
    line.add("nested", nested.score_samples(query))
    for i in range(X.shape[0]):
        assert_equal(backing.unsafe_get(2 * i), Scalar[dtype](-1))
        assert_equal(backing.unsafe_get(2 * i + 1), Scalar[dtype](i + 1))
    line.emit()


def main() raises:
    check_weights[DType.float32]("kde_f32")
    check_weights[DType.float64]("kde_f64")
