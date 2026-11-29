"""Inverse transforms of borrowed pipeline slices across changing feature widths."""
from moxie.decomposition import PCA
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_raises
from unsupervised_fixtures import query_data, training_data


def check[dtype: DType]() raises:
    var X = training_data[dtype]()
    var query = query_data[dtype]()
    var pipe = make_pipeline(
        StandardScaler[dtype](), PCA[dtype](n_components=1), StandardScaler[dtype](with_mean=False),
    )
    var prefix = pipe.flat_slice[stop=-1]()
    var full = pipe.flat_slice[]()
    var tail = pipe.flat_slice[1]()
    var leaf = pipe.flat_slice[1, 2]()
    var latent = zeros[dtype](Shape(3, 1))
    with assert_raises(contains="NotFittedError"):
        _ = prefix.inverse_transform(latent)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.slice[]().inverse_transform(latent)
    _ = pipe.fit(X)
    with assert_raises(contains="ValueError: inverse_transform shape mismatch"):
        _ = prefix.inverse_transform(query)

    var scaled = pipe.step[0]().transform(query)
    var projected = prefix.transform(query)
    var transformed = full.transform(query)
    var reconstructed = prefix.inverse_transform(projected)
    comptime assert type_of(reconstructed) == NDArray[dtype]
    assert_equal(projected.shape, Shape(3, 1))
    assert_equal(reconstructed.shape, Shape(3, 2))
    var result = ResultLine("float32" if dtype == DType.float32 else "float64")
    result.add("prefix", reconstructed)
    result.add("full", full.inverse_transform(transformed))
    result.add("tail", tail.inverse_transform(transformed))
    result.add("leaf", leaf.inverse_transform(projected))
    result.add("immediate_full", pipe.slice[]().inverse_transform(transformed))
    result.add("immediate_prefix", pipe.slice[stop=-1]().inverse_transform(scaled))
    result.add("immediate_tail", pipe.slice[-1]().inverse_transform(transformed))

    _ = pipe.fit(X + 2.0)
    result.add("refitted_prefix", prefix.inverse_transform(prefix.transform(query)))
    result.emit()


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
