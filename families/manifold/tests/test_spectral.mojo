from std.math import abs
from std.testing import assert_equal, assert_raises, assert_true
from numojo import NDArray, NDArrayStrides, Shape, zeros
from moxie.base import clone
from moxie.manifold import SpectralEmbedding, SpectralEmbeddingParams, spectral_embedding


def _check_close[dtype: DType](left: NDArray[dtype], right: NDArray[dtype]) raises:
    assert_equal(left.shape[0], right.shape[0])
    assert_equal(left.shape[1], right.shape[1])
    for i in range(left.size):
        assert_true(abs(Float64(left.unsafe_get(i)) - Float64(right.unsafe_get(i))) < 1e-6)


def _weighted_graph[dtype: DType]() raises -> NDArray[dtype]:
    var graph = zeros[dtype](Shape(4, 4))
    for i in range(4):
        graph.unsafe_set(i * 4 + i, 11)
    for i in range(3):
        graph.unsafe_set(i * 4 + i + 1, SIMD[dtype, 1](i + 1))
        graph.unsafe_set((i + 1) * 4 + i, SIMD[dtype, 1](i + 1))
    return graph^


def _lifecycle[dtype: DType]() raises:
    var graph = _weighted_graph[dtype]()
    var model = SpectralEmbedding[dtype](affinity="precomputed", eigen_solver="dense")
    assert_true(model.pairwise_input())
    with assert_raises(contains="AttributeError"):
        _ = model.get_n_features_in()

    var result = model.fit_transform(graph)
    var expected = spectral_embedding(graph, n_components=2, eigen_solver="dense")
    _check_close(result, expected)
    assert_equal(model.get_n_features_in(), 4)
    assert_equal(len(model.fit_warnings), 0)
    assert_true(not model.gamma_)
    result.unsafe_set(0, 99)
    graph.unsafe_set(0, 99)
    _check_close(model.embedding_.value(), expected)
    assert_equal(Float64(model.affinity_matrix_.value().unsafe_get(0)), 11.0)

    var fresh = clone(model)
    assert_true(not fresh.__sklearn_is_fitted__())
    assert_true(not fresh.affinity_matrix_)
    assert_true(fresh.pairwise_input())

    # Failed fits preserve the prior snapshot and warnings.
    _ = model.set_params(n_components=0)
    with assert_raises(contains="n_components"):
        _ = model.fit(graph)
    _check_close(model.embedding_.value(), expected)
    assert_equal(len(model.fit_warnings), 0)

    _ = model.set_params(n_components=1, affinity="rbf", gamma=0.0)
    var features = zeros[dtype](Shape(3, 2))
    features.unsafe_set(4, 3)
    _ = model.fit(features, y=features.copy())
    assert_true(not model.pairwise_input())
    assert_equal(model.get_n_features_in(), 2)
    assert_equal(model.gamma_.value(), 0.0)
    assert_equal(model.embedding_.value().shape[1], 1)
    for i in range(9):
        assert_equal(Float64(model.affinity_matrix_.value().unsafe_get(i)), 1.0)
    var params: SpectralEmbeddingParams[dtype] = model.get_params()
    params.gamma = None
    _ = model.set_params(params)
    _ = model.fit(features)
    assert_equal(model.gamma_.value(), 0.5)


def _strides_and_warnings() raises:
    var graph = _weighted_graph[DType.float64]()
    var reversed = graph.view_with_layout(Shape(4, 4), NDArrayStrides(-4, -1), 15)
    var model = SpectralEmbedding(affinity="precomputed", eigen_solver="dense")
    var strided = model.fit_transform(reversed)
    _check_close(strided, model.fit_transform(reversed.contiguous()))

    graph.unsafe_set(1, 0)
    graph.unsafe_set(4, 0)
    graph.unsafe_set(6, 1)
    _ = model.fit(graph)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].category, "UserWarning")
    assert_true("not symmetric" in model.fit_warnings[0].message)
    assert_true("not fully connected" in model.fit_warnings[1].message)
    assert_equal(Float64(model.affinity_matrix_.value().unsafe_get(6)), 1.0)
    var copied = model.copy()
    _ = model.fit(_weighted_graph[DType.float64]())
    assert_equal(len(model.fit_warnings), 0)
    assert_equal(len(copied.fit_warnings), 2)


def _invalid_and_unsupported() raises:
    var graph = _weighted_graph[DType.float64]()
    var default_model = SpectralEmbedding()
    assert_equal(default_model.get_params().affinity, "nearest_neighbors")
    assert_true(not default_model.get_params().eigen_solver)
    assert_true(not default_model.get_params().eigen_tol)
    with assert_raises(contains="requires sparse graphs"):
        _ = default_model.fit(graph)
    _check_close(
        spectral_embedding(graph, n_components=2, random_state=17),
        spectral_embedding(graph, n_components=2, eigen_solver="arpack", random_state=89),
    )
    var excluded: List[String] = ["lobpcg", "amg"]
    for solver in excluded:
        with assert_raises(contains="NotImplementedError"):
            _ = spectral_embedding(graph, n_components=2, eigen_solver=solver.copy())
    with assert_raises(contains="eigen_tol"):
        _ = spectral_embedding(graph, n_components=2, eigen_solver="dense", eigen_tol=-1.0)
    with assert_raises(contains="random_state"):
        _ = spectral_embedding(graph, n_components=2, eigen_solver="dense", random_state=-1)
    with assert_raises(contains="n_components"):
        _ = spectral_embedding(graph, n_components=0, eigen_solver="dense")
    assert_equal(
        spectral_embedding(graph, n_components=9, eigen_solver="dense").shape[1],
        3,
    )
    assert_equal(
        spectral_embedding(zeros[DType.float64](Shape(1, 1)), eigen_solver="dense").shape[1],
        0,
    )
    assert_equal(
        spectral_embedding(graph, n_components=4, drop_first=False, eigen_solver="dense").shape[1],
        4,
    )
    var invalid_shape = zeros[DType.float64](Shape(4, 3))
    with assert_raises(contains="square"):
        _ = spectral_embedding(invalid_shape, n_components=2, eigen_solver="dense")
    graph.unsafe_set(1, -3)
    with assert_raises(contains="normalized spectral graph degree"):
        _ = spectral_embedding(graph, n_components=2, eigen_solver="dense")
    graph.unsafe_set(1, Float64("nan"))
    with assert_raises(contains="finite"):
        _ = spectral_embedding(graph, n_components=2, eigen_solver="dense")


def _affinity_view[dtype: DType](X: NDArray[dtype]) raises -> NDArray[dtype]:
    return X.view_with_layout(X.shape, X.strides, X.offset)


def _wrong_sample_count[dtype: DType](X: NDArray[dtype]) raises -> NDArray[dtype]:
    return zeros[dtype](Shape(2, 2))


def _failed_affinity[dtype: DType](X: NDArray[dtype]) raises -> NDArray[dtype]:
    raise Error("callback failed")


def _callable_affinity[dtype: DType]() raises:
    var graph = _weighted_graph[dtype]()
    graph.unsafe_set(1, 2)
    var reversed = graph.view_with_layout(Shape(4, 4), NDArrayStrides(-4, -1), 15)
    var model = SpectralEmbedding[dtype](
        affinity="callable", affinity_function=_affinity_view[dtype], eigen_solver="dense",
    )
    assert_true(not model.pairwise_input())
    var expected = spectral_embedding(reversed, n_components=2, eigen_solver="dense")
    _check_close(model.fit_transform(reversed), expected)
    assert_equal(model.get_n_features_in(), 4)
    assert_equal(len(model.fit_warnings), 1)
    assert_true(not model.gamma_)
    var fresh = clone(model)
    assert_true(not fresh.__sklearn_is_fitted__())
    _check_close(fresh.fit_transform(reversed), expected)

    graph.unsafe_set(0, -1)
    assert_equal(Float64(model.affinity_matrix_.value().unsafe_get(15)), 11.0)
    graph.unsafe_set(1, -5)
    with assert_raises(contains="normalized spectral graph degree"):
        _ = model.fit(reversed)
    with assert_raises(contains="finite"):
        graph.unsafe_set(0, SIMD[dtype, 1](Float64("nan")))
        _ = model.fit(reversed)
    _ = model.set_params(affinity_function=_wrong_sample_count[dtype])
    with assert_raises(contains="one row per sample"):
        _ = model.fit(_weighted_graph[dtype]())
    _ = model.set_params(affinity_function=_failed_affinity[dtype])
    with assert_raises(contains="callback failed"):
        _ = model.fit(_weighted_graph[dtype]())
    _check_close(model.embedding_.value(), expected)
    assert_equal(len(model.fit_warnings), 1)

    _ = model.set_params(affinity="rbf", gamma=0.0)
    with assert_raises(contains="affinity_function requires"):
        _ = model.fit(_weighted_graph[dtype]())
    var params = model.get_params()
    params.affinity_function = None
    _ = model.set_params(params).fit(_weighted_graph[dtype]())
    assert_equal(model.gamma_.value(), 0.0)
    assert_equal(len(model.fit_warnings), 0)
    with assert_raises(contains="requires affinity_function"):
        _ = model.set_params(affinity="callable").fit(_weighted_graph[dtype]())


def main() raises:
    _lifecycle[DType.float32]()
    _lifecycle[DType.float64]()
    _strides_and_warnings()
    _invalid_and_unsupported()
    _callable_affinity[DType.float32]()
    _callable_affinity[DType.float64]()
    print("PASS: dense spectral contracts")
