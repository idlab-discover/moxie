from std.math import abs, isfinite, nan, sqrt
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from numojo import NDArray, NDArrayStrides, Shape, zeros
from moxie.utils._random import seed_global_random_state
from moxie.base import clone
from moxie.decomposition._matrix import machine_epsilon
from moxie.manifold import TSNE, TSNEMetricParams
from moxie.manifold._t_sne import _neighbor_probabilities, _squared_distances
from moxie.neighbors._distance import at


def points[dtype: DType]() raises -> NDArray[dtype]:
    var X = zeros[dtype](Shape(6, 3))
    for i in range(6):
        X.unsafe_set(i * 3, SIMD[dtype, 1](i))
        X.unsafe_set(i * 3 + 1, SIMD[dtype, 1](i % 3))
        X.unsafe_set(i * 3 + 2, SIMD[dtype, 1](i * (i % 2)))
    return X^


def repeat_and_clone[dtype: DType](method: String) raises:
    var X = points[dtype]()
    var model = TSNE[dtype](perplexity=2, method=method, init="random", random_state=17,
                           max_iter=260, learning_rate=2.0)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = model.get_feature_names_out()
    with assert_raises(contains="AttributeError"):
        _ = model.get_n_features_in()
    var Y = model.fit_transform(X)
    var expected: NDArray[DType.float32] = Y.copy()
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(model.get_n_features_in(), 3)
    assert_equal(model.n_iter_, 259)
    assert_equal(model.learning_rate_, 2.0)
    assert_true(isfinite(model.kl_divergence_))
    assert_equal(model.get_feature_names_out()[1], "tsne1")
    var wrong: List[String] = ["wrong"]
    with assert_raises(contains="ValueError: input_features should have length equal to number of features (3), got 1"):
        _ = model.get_feature_names_out(wrong^)

    Y.unsafe_set(0, 10000)
    assert_equal(model.embedding_.value().unsafe_get(0), expected.unsafe_get(0))
    _ = model.fit(X, y=X.copy())
    for i in range(expected.size):
        assert_equal(model.embedding_.value().unsafe_get(i), expected.unsafe_get(i))

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().max_iter, 260)
    _ = fresh.set_params(n_components=1).fit(X)
    assert_equal(fresh.embedding_.value().shape[1], 1)
    assert_equal(model.embedding_.value().shape[1], 2)

    var backwards = X.view_with_layout(Shape(6, 3), NDArrayStrides(-3, 1), 15)
    var packed = zeros[dtype](Shape(6, 3))
    for i in range(6):
        for j in range(3):
            packed.unsafe_set(i * 3 + j, X.unsafe_get((5 - i) * 3 + j))
    var strided_result = model.fit_transform(backwards)
    var packed_result = model.fit_transform(packed)
    for i in range(strided_result.size):
        assert_equal(strided_result.unsafe_get(i), packed_result.unsafe_get(i))


def explicit_configuration() raises:
    var X = points[DType.float64]()
    var storage = zeros[DType.float64](Shape(6, 3))
    storage.unsafe_set(0, 0.01)
    var init = storage.view_with_layout(Shape(6, 2), NDArrayStrides(-3, 1), 15)
    var model = TSNE[DType.float64, DType.float64](
        perplexity=2, method="exact", init=init^, max_iter=260, learning_rate=2.0,
    )
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    storage.unsafe_set(0, 8.0)
    var params = model.get_params()
    params.init[NDArray[DType.float64]].unsafe_set(0, 10.0)
    # Both construction and get_params detach their array configuration.
    assert_equal(model.init[NDArray[DType.float64]].unsafe_get(-15), 0.01)
    assert_equal(fresh.init[NDArray[DType.float64]].unsafe_get(0), 0.0)
    params.metric = "minkowski"
    params.metric_params = TSNEMetricParams[DType.float64](p=1.5)
    _ = model.set_params(params)
    params.init[NDArray[DType.float64]].unsafe_set(0, 20.0)
    assert_equal(model.init[NDArray[DType.float64]].unsafe_get(0), 10.0)
    var result: NDArray[DType.float64] = model.fit_transform(X)
    assert_equal(result.shape[0], 6)
    _ = model.set_params(n_components=3)
    with assert_raises(contains="init shape"):
        _ = model.fit(X)
    assert_equal(model.embedding_.value().unsafe_get(0), result.unsafe_get(0))


def fit_validation() raises:
    var X = points[DType.float64]()
    var model = TSNE()
    assert_equal(model.method, "barnes_hut")
    with assert_raises(contains="perplexity"):
        _ = model.fit(X)
    _ = model.set_params(perplexity=2.0, n_components=4)
    with assert_raises(contains="n_components must be at most 3"):
        _ = model.fit(X)
    _ = model.set_params(n_components=2, max_iter=251)
    assert_true(isfinite(model.fit(X).kl_divergence_))
    _ = model.set_params(method="exact")
    _ = model.set_params(perplexity=2.0, max_iter=249)
    with assert_raises(contains="max_iter"):
        _ = model.fit(X)
    _ = model.set_params(max_iter=260, metric="precomputed")
    with assert_raises(contains='init="pca"'):
        _ = model.fit(X)
    model.init = "random"
    with assert_raises(contains="square pairwise matrix"):
        _ = model.fit(X)
    var distances = zeros[DType.float64](Shape(6, 6))
    distances.unsafe_set(1, -1)
    with assert_raises(contains="nonnegative"):
        _ = model.fit(distances)
    for i in range(6):
        for j in range(6):
            distances.unsafe_set(i * 6 + j, Float64(abs(i - j)))
    distances.unsafe_set(1, 2)
    _ = model.fit(distances)
    assert_equal(model.n_features_in_, 6)
    assert_equal(distances.unsafe_get(1), 2)
    _ = model.set_params(metric="unknown")
    with assert_raises(contains="unsupported dense TSNE metric"):
        _ = model.fit(X)
    _ = model.set_params(metric="euclidean")
    X.unsafe_set(0, nan[DType.float64]())
    with assert_raises(contains="finite"):
        _ = model.fit(X)


def barnes_hut_bounds() raises:
    var X = points[DType.float64]()
    var init = zeros[DType.float64](Shape(6, 2))
    for i in range(6):
        # Adjacent representable Float32 values near 1024 are farther apart
        # than the duplicate threshold and must split into separate leaves.
        init.unsafe_set(i * 2, 1024 + Float64(i) * 0.0001220703125)
    var model = TSNE[DType.float64, DType.float64](
        init=init.copy(), perplexity=2, max_iter=251, learning_rate=0.5, angle=0.0,
    )
    var embedding: NDArray[DType.float64] = model.fit_transform(X)
    assert_true(isfinite(model.kl_divergence_))
    assert_equal(embedding.shape[0], 6)
    assert_true(embedding.unsafe_get(0) != embedding.unsafe_get(2))

    _ = model.set_params(angle=1.1)
    with assert_raises(contains="angle must be in"):
        _ = model.fit(X)
    assert_equal(model.embedding_.value().unsafe_get(0), embedding.unsafe_get(0))
    init.unsafe_set(0, 1e50)
    var params = model.get_params()
    params.angle = 0.5
    params.init = init^
    _ = model.set_params(params)
    with assert_raises(contains="coordinates must fit in Float32"):
        _ = model.fit(X)


def global_stream() raises:
    var X = points[DType.float64]()
    var seeded = TSNE(method="exact", init="random", perplexity=2, random_state=17,
                      max_iter=260, learning_rate=2.0)
    var default_stream = TSNE(method="exact", init="random", perplexity=2,
                              max_iter=260, learning_rate=2.0)
    seed_global_random_state(17)
    var expected = seeded.fit_transform(X)
    var first = default_stream.fit_transform(X)
    var second = default_stream.fit_transform(X)
    for i in range(first.size):
        assert_equal(first.unsafe_get(i), expected.unsafe_get(i))
    assert_true(first.unsafe_get(0) != second.unsafe_get(0))
    default_stream.set_output(transform="default")
    with assert_raises(contains="native array output"):
        default_stream.set_output(transform="pandas")
    with assert_raises(contains="metadata routing"):
        default_stream.get_metadata_routing()


def first_feature_distance(
    X: NDArray[DType.float64], i: Int, Y: NDArray[DType.float64], j: Int,
) raises -> Float64:
    return abs(at(X, i, 0) - at(Y, j, 0))


def invalid_distance(
    X: NDArray[DType.float64], i: Int, Y: NDArray[DType.float64], j: Int,
) raises -> Float64:
    return -1


def ordered_distance(
    X: NDArray[DType.float64], i: Int, Y: NDArray[DType.float64], j: Int,
) raises -> Float64:
    return first_feature_distance(X, i, Y, j) + Float64(i + 1)


def invalid_reverse_distance(
    X: NDArray[DType.float64], i: Int, Y: NDArray[DType.float64], j: Int,
) raises -> Float64:
    return -1 if i > j else 1


def ordered_callable_contract() raises:
    var X = points[DType.float64]()
    var view = X.view_with_layout(Shape(6, 3), NDArrayStrides(-3, 1), 15)
    var options = Optional(TSNEMetricParams[DType.float64](distance=ordered_distance))
    for jobs in [1, 2]:
        var distances = _squared_distances(view, "callable", options, n_jobs=jobs)
        for i in range(6):
            for j in range(6):
                var left = min(i, j) if jobs == 1 else i
                var right = max(i, j) if jobs == 1 else j
                var distance = ordered_distance(view, left, view, right)
                assert_equal(distances.unsafe_get(i * 6 + j), Float32(distance * distance))

    var model = TSNE(
        method="exact", metric="callable", metric_params=options, init="random",
        perplexity=2, random_state=17, max_iter=260, learning_rate=2.0,
    )
    var embedding = model.fit_transform(view)
    var params = model.get_params()
    params.n_jobs = 2
    params.metric_params = TSNEMetricParams[DType.float64](distance=invalid_reverse_distance)
    with assert_raises(contains="metric callback must return"):
        _ = model.set_params(params).fit(view)
    for i in range(embedding.size):
        assert_equal(model.embedding_.value().unsafe_get(i), embedding.unsafe_get(i))


def pairwise_worker_contract(method: String) raises:
    var X = points[DType.float64]()
    var view = X.view_with_layout(Shape(6, 3), NDArrayStrides(-3, 1), 15)
    var model = TSNE(
        method=method, metric="callable", init="random", perplexity=2,
        random_state=17, max_iter=260, learning_rate=2.0,
        metric_params=TSNEMetricParams[DType.float64](distance=first_feature_distance),
    )
    var serial = model.fit_transform(view)
    for jobs in [2, -1, 20]:
        var parallel = model.set_params(n_jobs=Optional[Int](jobs)).fit_transform(view)
        for i in range(serial.size):
            assert_equal(parallel.unsafe_get(i), serial.unsafe_get(i))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().n_jobs.value(), 20)

    var params = model.get_params()
    params.n_jobs = 2
    params.metric_params = TSNEMetricParams[DType.float64](distance=invalid_distance)
    with assert_raises(contains="metric callback must return"):
        _ = model.set_params(params).fit(view)
    for i in range(serial.size):
        assert_equal(model.embedding_.value().unsafe_get(i), serial.unsafe_get(i))
    _ = model.set_params(n_jobs=Optional[Int](0))
    with assert_raises(contains="n_jobs cannot be zero"):
        _ = model.fit(view)


def callable_metric_contract(method: String) raises:
    var X = points[DType.float64]()
    var view = X.view_with_layout(Shape(6, 1), NDArrayStrides(3, 1), 0)
    var model = TSNE(
        method=method, metric="callable", init="random", perplexity=2,
        random_state=17, max_iter=260, learning_rate=2.0,
    )
    with assert_raises(contains="requires metric_params.distance"):
        _ = model.fit(X)
    var params = model.get_params()
    params.metric_params = TSNEMetricParams[DType.float64](distance=first_feature_distance)
    var expected = model.set_params(params).fit_transform(X)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var viewed = fresh.fit_transform(view)
    for i in range(expected.size):
        assert_equal(viewed.unsafe_get(i), expected.unsafe_get(i))
    _ = model.set_params(metric="euclidean")
    with assert_raises(contains="metric_params do not match"):
        _ = model.fit(X)
    params.metric_params = TSNEMetricParams[DType.float64](distance=invalid_distance)
    _ = model.set_params(params)
    with assert_raises(contains="finite nonnegative distance"):
        _ = model.fit(X)
    assert_equal(model.embedding_.value().unsafe_get(0), expected.unsafe_get(0))


def bray_curtis_contract[dtype: DType]() raises:
    var X = points[dtype]()
    for feature in range(3):
        X.unsafe_set(feature, -X.unsafe_get(3 + feature))
    var model = TSNE[dtype](
        method="exact", metric="braycurtis", init="random", perplexity=2,
        random_state=17, max_iter=260, learning_rate=2.0,
    )
    # Opposite rows have a zero SciPy denominator but a valid neighbor distance.
    with assert_raises(contains="finite nonnegative squared distances"):
        _ = model.fit(X)
    assert_false(model.__sklearn_is_fitted__())
    var fitted = model.set_params(method="barnes_hut").fit_transform(X)
    assert_true(isfinite(model.kl_divergence_))
    assert_equal(fitted.shape[0], 6)

    X.unsafe_set(0, -2)
    var reversed = X.view_with_layout(Shape(6, 3), NDArrayStrides(-3, 1), 15)
    var packed = zeros[dtype](Shape(6, 3))
    for row in range(6):
        for feature in range(3):
            packed.unsafe_set(row * 3 + feature, X.unsafe_get((5 - row) * 3 + feature))
    for method in ["exact", "barnes_hut"]:
        _ = model.set_params(method=method)
        var from_view = model.fit_transform(reversed)
        var from_packed = model.fit_transform(packed)
        for i in range(from_view.size):
            assert_equal(from_view.unsafe_get(i), from_packed.unsafe_get(i))


def matching_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var model = TSNE[dtype](
        method="exact", metric="matching", init="random", perplexity=2,
        random_state=17, max_iter=260, learning_rate=2.0,
    )
    var matching = model.fit_transform(X)
    var matching_kl = model.kl_divergence_
    _ = model.set_params(method="barnes_hut")
    with assert_raises(contains="unsupported dense TSNE metric: matching"):
        _ = model.fit(X)
    assert_equal(model.kl_divergence_, matching_kl)
    var hamming = model.set_params(method="exact", metric="hamming").fit_transform(X)
    assert_equal(model.kl_divergence_, matching_kl)
    for i in range(matching.size):
        assert_equal(matching.unsafe_get(i), hamming.unsafe_get(i))


def weighted_hamming_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var backing = zeros[dtype](Shape(5))
    backing.unsafe_set(0, 3)
    backing.unsafe_set(2, 1)
    var weights = backing.view_with_layout(Shape(3), NDArrayStrides(-2), 4)
    var options = TSNEMetricParams[dtype](w=weights.copy())
    var model = TSNE[dtype](
        method="exact", metric="hamming", metric_params=options.copy(), init="random",
        perplexity=2, random_state=17, max_iter=260, learning_rate=2.0,
    )
    var distances = _squared_distances(X, "hamming", model.metric_params)
    assert_equal(at(distances, 0, 3), Float64(0.5625))
    assert_equal(at(distances, 0, 4), Float64(0.0625))
    var hamming = model.fit_transform(X)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var matching = fresh.set_params(metric="matching").fit_transform(X)
    for i in range(hamming.size):
        assert_equal(hamming.unsafe_get(i), matching.unsafe_get(i))

    var bad_shape = TSNEMetricParams[dtype](w=zeros[dtype](Shape(1, 3)))
    var short_weights = zeros[dtype](Shape(2))
    short_weights.unsafe_set(0, 1)
    var wrong_length = TSNEMetricParams[dtype](w=short_weights^)
    var zero_sum = TSNEMetricParams[dtype](w=zeros[dtype](Shape(3)))
    var invalid = zeros[dtype](Shape(3))
    invalid.unsafe_set(0, -1)
    var negative = TSNEMetricParams[dtype](w=invalid.copy())
    invalid.unsafe_set(0, nan[dtype]())
    var nonfinite = TSNEMetricParams[dtype](w=invalid^)
    var extra = TSNEMetricParams[dtype](w=weights^, p=2.0)
    var params = model.get_params()
    with assert_raises(contains="must be a vector"):
        params.metric_params = bad_shape^
        _ = model.set_params(params).fit(X)
    with assert_raises(contains="must match features"):
        params.metric_params = wrong_length^
        _ = model.set_params(params).fit(X)
    with assert_raises(contains="finite positive sum"):
        params.metric_params = zero_sum^
        _ = model.set_params(params).fit(X)
    for bad in [negative^, nonfinite^]:
        with assert_raises(contains="finite and nonnegative"):
            params.metric_params = bad.copy()
            _ = model.set_params(params).fit(X)
    with assert_raises(contains="metric_params do not match"):
        params.metric_params = extra^
        _ = model.set_params(params).fit(X)
    for i in range(hamming.size):
        assert_equal(model.embedding_.value().unsafe_get(i), hamming.unsafe_get(i))

    params.method = "barnes_hut"
    params.metric_params = options^
    var embedding = model.set_params(params).fit_transform(X)
    var fitted_kl = model.kl_divergence_
    var barnes_hut_clone = clone(model)
    assert_false(barnes_hut_clone.__sklearn_is_fitted__())
    var repeated = barnes_hut_clone.fit_transform(X)
    for i in range(embedding.size):
        assert_equal(embedding.unsafe_get(i), repeated.unsafe_get(i))
    params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(3)))
    with assert_raises(contains="finite positive sum"):
        _ = model.set_params(params).fit(X)
    assert_equal(model.kl_divergence_, fitted_kl)


def weighted_ratio_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var backing = zeros[dtype](Shape(5))
    backing.unsafe_set(0, 1)
    backing.unsafe_set(4, 2)
    var weights = backing.view_with_layout(Shape(3), NDArrayStrides(-2), 4)
    var options = TSNEMetricParams[dtype](w=weights.copy())
    for metric in ["canberra", "braycurtis"]:
        var model = TSNE[dtype](
            method="exact", metric=metric, metric_params=options.copy(),
            init="random", perplexity=2, random_state=17, max_iter=260,
        )
        var distances = _squared_distances(X, metric, model.metric_params)
        var expected = Float32(25.0 / 9.0) if metric == "canberra" else Float32(9.0 / 49.0)
        assert_equal(distances.unsafe_get(1 * 6 + 2), expected)
        assert_equal(distances.unsafe_get(2 * 6 + 1), expected)
        assert_equal(model.fit_transform(X).shape[0], 6)
        var fitted_kl = model.kl_divergence_
        var fresh = clone(model)
        assert_false(fresh.__sklearn_is_fitted__())
        _ = fresh.fit(X)
        assert_equal(fresh.kl_divergence_, fitted_kl)
        var params = model.get_params()
        with assert_raises(contains="must be a vector"):
            params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(1, 3)))
            _ = model.set_params(params).fit(X)
        with assert_raises(contains="must match features"):
            params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(2)))
            _ = model.set_params(params).fit(X)
        var invalid = zeros[dtype](Shape(3))
        for value in [SIMD[dtype, 1](-1), nan[dtype]()]:
            invalid.unsafe_set(0, value)
            with assert_raises(contains="finite and nonnegative"):
                params.metric_params = TSNEMetricParams[dtype](w=invalid.copy())
                _ = model.set_params(params).fit(X)
        with assert_raises(contains="metric_params do not match"):
            params.metric_params = TSNEMetricParams[dtype](w=weights.copy(), p=2.0)
            _ = model.set_params(params).fit(X)
        params.method = "barnes_hut"
        params.metric_params = options.copy()
        with assert_raises(contains="metric_params do not match"):
            _ = model.set_params(params).fit(X)
        assert_equal(model.kl_divergence_, fitted_kl)

    var zero_weights = Optional(TSNEMetricParams[dtype](w=zeros[dtype](Shape(3))))
    var canberra = _squared_distances(X, "canberra", zero_weights)
    for i in range(canberra.size):
        assert_equal(canberra.unsafe_get(i), Float32(0))
    with assert_raises(contains="finite nonnegative squared distances"):
        _ = _squared_distances(X, "braycurtis", zero_weights)


def weighted_feature_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var backing = zeros[dtype](Shape(5))
    backing.unsafe_set(2, 0.5)
    backing.unsafe_set(4, 2)
    var weights = backing.view_with_layout(Shape(3), NDArrayStrides(-2), 4)
    var options = TSNEMetricParams[dtype](w=weights.copy())
    backing.unsafe_set(4, 100)
    for metric in ["chebyshev", "sqeuclidean"]:
        var model = TSNE[dtype](
            method="exact", metric=metric, metric_params=options.copy(),
            init="random", perplexity=2, random_state=17, max_iter=260,
        )
        var distances = _squared_distances(X, metric, model.metric_params)
        # Rows 2 and 3 differ by (1, 2, 3). The final feature is masked.
        var expected = Float32(4) if metric == "chebyshev" else Float32(16)
        assert_equal(distances.unsafe_get(2 * 6 + 3), expected)
        assert_equal(distances.unsafe_get(3 * 6 + 2), expected)
        assert_equal(model.fit_transform(X).shape[0], 6)
        var fitted_kl = model.kl_divergence_
        var fresh = clone(model)
        assert_false(fresh.__sklearn_is_fitted__())
        _ = fresh.fit(X)
        assert_equal(fresh.kl_divergence_, fitted_kl)
        var params = model.get_params()
        params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(3)))
        var zero_distances = _squared_distances(X, metric, params.metric_params)
        for i in range(zero_distances.size):
            assert_equal(zero_distances.unsafe_get(i), Float32(0))
        with assert_raises(contains="ValueError"):
            params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(1, 3)))
            _ = model.set_params(params).fit(X)
        with assert_raises(contains="must match features"):
            params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(2)))
            _ = model.set_params(params).fit(X)
        var invalid = zeros[dtype](Shape(3))
        for value in [SIMD[dtype, 1](-1), nan[dtype]()]:
            invalid.unsafe_set(0, value)
            with assert_raises(contains="ValueError"):
                params.metric_params = TSNEMetricParams[dtype](w=invalid.copy())
                _ = model.set_params(params).fit(X)
        with assert_raises(contains="metric_params do not match"):
            params.metric_params = TSNEMetricParams[dtype](w=weights.copy(), p=2.0)
            _ = model.set_params(params).fit(X)
        if metric == "chebyshev":
            params.method = "barnes_hut"
            params.metric_params = options.copy()
            with assert_raises(contains="metric_params do not match"):
                _ = model.set_params(params).fit(X)
        assert_equal(model.kl_divergence_, fitted_kl)


def barnes_hut_sqeuclidean_weights_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var model = TSNE[dtype](
        metric="sqeuclidean", init="random", perplexity=1.3, random_state=17, max_iter=260,
    )
    assert_equal(len(model.fit_warnings), 0)
    var expected = model.fit_transform(X)
    var expected_kl = model.kl_divergence_
    var params = model.get_params()
    params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(3)))
    _ = model.set_params(params)
    var actual = model.fit_transform(X)
    for i in range(expected.size):
        assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))
    assert_equal(model.kl_divergence_, expected_kl)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.fit_warnings[0].category, "UserWarning")
    assert_equal(model.fit_warnings[0].message, "Barnes–Hut t-SNE ignores feature weights for metric='sqeuclidean'.")

    var fresh = clone(model)
    assert_equal(len(fresh.fit_warnings), 0)
    assert_true(Bool(fresh.get_params().metric_params.value().w))

    params.metric_params.value().p = 2.0
    with assert_raises(contains="metric_params do not match"):
        _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.kl_divergence_, expected_kl)

    params.metric_params.value().p = None
    params.method = "exact"
    _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 0)


def minkowski_warnings_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var model = TSNE[dtype](
        metric="minkowski", init="random", perplexity=1.3, random_state=17, max_iter=260,
    )
    _ = model.fit(X)
    assert_equal(len(model.fit_warnings), 0)
    var params = model.get_params()
    params.metric_params = TSNEMetricParams[dtype](p=0.75)
    _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].category, "SyntaxWarning")
    assert_equal(model.fit_warnings[1].category, "UserWarning")
    var kl = model.kl_divergence_

    var fresh = clone(model)
    assert_equal(len(fresh.fit_warnings), 0)
    assert_equal(fresh.get_params().metric_params.value().p.value(), 0.75)
    params.metric_params.value().p = 0.0
    with assert_raises(contains="ValueError"):
        _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.kl_divergence_, kl)

    params.metric_params.value().p = 1.0
    _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.fit_warnings[0].category, "SyntaxWarning")

    var weights = zeros[dtype](Shape(3))
    weights.unsafe_set(1, 1)
    var infinite = TSNEMetricParams[dtype](p=Float64("inf"), w=weights^)
    params.metric_params = infinite.copy()
    kl = model.kl_divergence_
    with assert_raises(contains="ValueError: MinkowskiDistance requires finite p"):
        _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.kl_divergence_, kl)

    # Exact Minkowski uses only the features with positive weights at p=inf.
    var distances = _squared_distances(X, "minkowski", Optional(infinite.copy()))
    assert_equal(distances.unsafe_get(3), Float32(0))
    assert_equal(distances.unsafe_get(5), Float32(4))
    params.method = "exact"
    _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 0)
    params.metric_params = TSNEMetricParams[dtype](p=0.75)
    _ = model.set_params(params).fit(X)
    assert_equal(len(model.fit_warnings), 0)


def unweighted_correlation_contract[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 5))
    for i in range(X.size):
        X.unsafe_set(i, Scalar[dtype](i % 7))
    var backwards = X.view_with_layout(Shape(6, 5), NDArrayStrides(5, -1), 4)
    var expected = _squared_distances(X, "correlation", None)
    var reversed = _squared_distances(backwards, "correlation", None, n_jobs=2)
    for i in range(expected.size):
        assert_true(abs(expected.unsafe_get(i) - reversed.unsafe_get(i)) < 5e-7)

    for j in range(5):
        X.unsafe_set(j, Scalar[dtype](1.7))
    for method in ["exact", "barnes_hut"]:
        for jobs in [1, 2]:
            var model = TSNE[dtype](
                method=method, metric="correlation", init="random", perplexity=2,
                random_state=7, max_iter=250, n_jobs=jobs,
            )
            with assert_raises(contains="nonconstant rows"):
                _ = model.fit(backwards)
            assert_false(model.__sklearn_is_fitted__())


def weighted_correlation_contract[dtype: DType]() raises:
    var X = points[dtype]()
    # On weighted features 0 and 1, rows 0 and 1 descend and row 2 ascends.
    X.unsafe_set(0, 1)
    X.unsafe_set(3, 2)
    X.unsafe_set(6, 1)
    for row in range(3, 6):
        X.unsafe_set(row * 3, 8)
    var backing = zeros[dtype](Shape(5))
    backing.unsafe_set(2, 3)
    backing.unsafe_set(4, 1)
    var weights = backing.view_with_layout(Shape(3), NDArrayStrides(-2), 4)
    var options = TSNEMetricParams[dtype](w=weights.copy())
    backing.unsafe_set(4, 0)
    var distances = _squared_distances(X, "correlation", Optional(options.copy()))
    assert_true(distances.unsafe_get(1) < Float32(1e-28))
    assert_equal(distances.unsafe_get(2), Float32(4))
    assert_equal(distances.unsafe_get(12), Float32(4))
    assert_equal(distances.unsafe_get(14), Float32(0))

    for method in ["exact", "barnes_hut"]:
        var model = TSNE[dtype](
            method=method, metric="correlation", metric_params=options.copy(),
            init="random", perplexity=2, random_state=17, max_iter=260,
        )
        assert_equal(model.fit_transform(X).shape[0], 6)
        var fitted_kl = model.kl_divergence_
        var fresh = clone(model)
        assert_false(fresh.__sklearn_is_fitted__())
        _ = fresh.fit(X)
        assert_equal(fresh.kl_divergence_, fitted_kl)
        var params = model.get_params()
        var bad_weights = zeros[dtype](Shape(2))
        bad_weights.unsafe_set(0, 1)
        params.metric_params = TSNEMetricParams[dtype](w=bad_weights^)
        with assert_raises(contains="must match features"):
            _ = model.set_params(params).fit(X)
        params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(3)))
        with assert_raises(contains="finite positive sum"):
            _ = model.set_params(params).fit(X)
        params.metric_params = TSNEMetricParams[dtype](w=options.w, p=2.0)
        with assert_raises(contains="metric_params do not match"):
            _ = model.set_params(params).fit(X)
        var constant = X.copy()
        constant.unsafe_set(0, 0)
        params.metric_params = options.copy()
        with assert_raises(contains="nonconstant rows"):
            _ = model.set_params(params).fit(constant)
        assert_equal(model.kl_divergence_, fitted_kl)


def uncentered_correlation_contract[dtype: DType]() raises:
    var X = points[dtype]()
    # One weighted feature makes centering undefined. Without centering,
    # same-sign rows have distance zero and opposite-sign rows distance two.
    for row in range(6):
        X.unsafe_set(row * 3, SIMD[dtype, 1](1 if row < 3 else -1))
    var weights = zeros[dtype](Shape(3))
    weights.unsafe_set(0, 1)
    var options = TSNEMetricParams[dtype](w=weights^, centered=False)
    var distances = _squared_distances(X, "correlation", Optional(options.copy()))
    assert_equal(distances.unsafe_get(1), Float32(0))
    assert_equal(distances.unsafe_get(3), Float32(4))

    for method in ["exact", "barnes_hut"]:
        var model = TSNE[dtype](
            method=method, metric="correlation", metric_params=options.copy(),
            init="random", perplexity=2, random_state=17, max_iter=260, n_jobs=2,
        )
        _ = model.fit(X)
        var fitted_kl = model.kl_divergence_
        var fresh = clone(model)
        assert_false(fresh.__sklearn_is_fitted__())
        _ = fresh.fit(X)
        assert_equal(fresh.kl_divergence_, fitted_kl)
        var params = model.get_params()
        params.metric_params = TSNEMetricParams[dtype](w=options.w, centered=True)
        with assert_raises(contains="nonconstant rows"):
            _ = model.set_params(params).fit(X)
        params.metric_params = TSNEMetricParams[dtype](centered=False)
        with assert_raises(contains="centered requires"):
            _ = model.set_params(params).fit(X)
        params.metric_params = options.copy()
        params.metric = "cosine"
        with assert_raises(contains="centered requires"):
            _ = model.set_params(params).fit(X)
        params.metric = "correlation"
        var zero_row = X.copy()
        zero_row.unsafe_set(0, 0)
        with assert_raises(contains="requires nonzero rows"):
            _ = model.set_params(params).fit(zero_row)
        assert_equal(model.kl_divergence_, fitted_kl)


def l2_norm_cache_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var backing = zeros[DType.float64](Shape(12))
    var left = backing.view_with_layout(Shape(6), NDArrayStrides(-2), 10)
    var right = zeros[DType.float64](Shape(6))
    for i in range(6):
        var norm: Float64 = 0
        for j in range(X.shape[1]):
            var value = at(X, i, j)
            norm += value * value
        left.unsafe_set(-2 * i, norm + 2)
        right.unsafe_set(i, norm + 4)

    var options = TSNEMetricParams[dtype](X_norm_squared=left.view(), Y_norm_squared=right.view(), squared=True)
    left.unsafe_set(0, nan[DType.float64]())
    var serial = _squared_distances(X, "l2", Optional(options.copy()))
    var parallel = _squared_distances(X, "l2", Optional(options.copy()), n_jobs=2)
    assert_equal(serial.unsafe_get(1), Float32(49))
    assert_equal(parallel.unsafe_get(1), Float32(81))
    assert_equal(parallel.unsafe_get(0), Float32(0))

    var model = TSNE[dtype](method="exact", metric="l2", metric_params=options.copy(),
                           init="random", perplexity=2, random_state=17, max_iter=260, n_jobs=2)
    _ = model.fit(X)
    var fitted_kl = model.kl_divergence_
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X)
    assert_equal(fresh.kl_divergence_, fitted_kl)
    var params = model.get_params()
    params.metric = "euclidean"
    params.metric_params = TSNEMetricParams[dtype](X_norm_squared=right.view())
    with assert_raises(contains="squared row norms require"):
        _ = model.set_params(params).fit(X)
    params.metric = "l2"
    params.method = "barnes_hut"
    with assert_raises(contains="squared row norms require"):
        _ = model.set_params(params).fit(X)
    params.method = "exact"
    params.n_jobs = 1
    params.metric_params = TSNEMetricParams[dtype](Y_norm_squared=zeros[DType.float64](Shape(6, 1)))
    with assert_raises(contains="must be a vector"):
        _ = model.set_params(params).fit(X)
    right.unsafe_set(0, -1)
    params.metric_params = TSNEMetricParams[dtype](Y_norm_squared=right.view())
    with assert_raises(contains="finite and nonnegative"):
        _ = model.set_params(params).fit(X)
    assert_equal(model.kl_divergence_, fitted_kl)


def squared_l2_contract[dtype: DType]() raises:
    var X = points[dtype]()
    var options = Optional(TSNEMetricParams[dtype](squared=True))
    var distances = _squared_distances(X, "l2", options, n_jobs=2)
    assert_equal(distances.unsafe_get(1), Float32(9))
    assert_equal(distances.unsafe_get(6), Float32(9))
    assert_equal(distances.unsafe_get(0), Float32(0))
    var euclidean = _squared_distances(X, "euclidean", options)
    assert_equal(euclidean.unsafe_get(1), Float32(3))

    var model = TSNE[dtype](
        method="exact", metric="l2", metric_params=options,
        init="random", perplexity=2, random_state=17, max_iter=260,
    )
    _ = model.fit(X)
    var fitted_kl = model.kl_divergence_
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.get_params().metric_params.value().squared.or_else(False))
    _ = fresh.fit(X)
    assert_equal(fresh.kl_divergence_, fitted_kl)
    with assert_raises(contains="squared requires"):
        _ = model.set_params(method="barnes_hut").fit(X)
    var params = model.get_params()
    params.method = "exact"
    params.metric = "cosine"
    params.metric_params = TSNEMetricParams[dtype](squared=False)
    with assert_raises(contains="squared requires"):
        _ = model.set_params(params).fit(X)
    assert_equal(model.kl_divergence_, fitted_kl)


def squared_nan_euclidean_contract[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 2))
    for row in range(6):
        X.unsafe_set(row * 2, Scalar[dtype](3 * row))
        X.unsafe_set(row * 2 + 1, Scalar[dtype](-99 if row == 0 else row))
    var options = Optional(TSNEMetricParams[dtype](missing_values=-99.0, squared=True))
    var distances = _squared_distances(X, "nan_euclidean", options, n_jobs=2)
    assert_equal(distances.unsafe_get(1), Float32(324))
    assert_equal(distances.unsafe_get(6), Float32(324))
    assert_equal(distances.unsafe_get(0), Float32(0))

    var model = TSNE[dtype](
        method="exact", metric="nan_euclidean", metric_params=options,
        init="random", perplexity=2, random_state=17, max_iter=260,
    )
    _ = model.fit(X)
    assert_equal(X.unsafe_get(1), Scalar[dtype](-99))
    var fitted_kl = model.kl_divergence_
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X)
    assert_equal(fresh.kl_divergence_, fitted_kl)
    X.unsafe_set(2, -99)
    with assert_raises(contains="finite nonnegative squared distances"):
        _ = model.fit(X)
    assert_equal(model.kl_divergence_, fitted_kl)


def unsquared_nan_euclidean_contract[dtype: DType]() raises:
    var backing = zeros[dtype](Shape(2, 6))
    var X = backing.view_with_layout(Shape(2, 3), NDArrayStrides(6, -2), 5)
    X.unsafe_set(0, Scalar[dtype](-8.1))
    X.unsafe_set(-2, 1)
    X.unsafe_set(4, 3)
    var options = Optional(TSNEMetricParams[dtype](missing_values=-8.1))
    # The common features have squared differences 4 and 0, scaled by 3/2.
    var root = sqrt(Scalar[dtype](6))
    var expected = Float32(root * root)
    for jobs in [1, 2]:
        var distances = _squared_distances(X, "nan_euclidean", options, n_jobs=jobs)
        assert_equal(distances.unsafe_get(1), expected)
        assert_equal(distances.unsafe_get(2), expected)
    assert_equal(at(X, 0, 0), Float64(Scalar[dtype](-8.1)))


def masked_euclidean_rounding_contract[dtype: DType]() raises:
    var backing = zeros[dtype](Shape(2, 6))
    var X = backing.view_with_layout(Shape(2, 3), NDArrayStrides(6, -2), 5)
    X.unsafe_set(0, 1)
    X.unsafe_set(-2, Scalar[dtype](4096 if dtype == DType.float32 else 134217728))
    X.unsafe_set(6, 3)
    X.unsafe_set(2, 1)
    var options = Optional(TSNEMetricParams[dtype](missing_values=0.0, squared=True))
    for jobs in [1, 2]:
        var distances = _squared_distances(X, "nan_euclidean", options, n_jobs=jobs)
        assert_equal(distances.unsafe_get(1), Float32(81))
        assert_equal(distances.unsafe_get(2), Float32(144))
    assert_equal(at(X, 1, 1), Float64(0))


def barnes_hut_nan_euclidean_contract[dtype: DType](squared: Bool) raises:
    var backing = zeros[dtype](Shape(8, 4))
    var X = backing.view_with_layout(Shape(8, 2), NDArrayStrides(4, -2), 3)
    var marker = Scalar[dtype](-8.1)
    for row in range(8):
        X.unsafe_set(row * 4, Scalar[dtype](row + 1))
        X.unsafe_set(row * 4 - 2, Scalar[dtype](row * row))
    X.unsafe_set(-2, marker)
    X.unsafe_set(4, marker)
    var contiguous = zeros[dtype](X.shape)
    for row in range(8):
        for feature in range(2):
            contiguous.unsafe_set(row * 2 + feature, at(X, row, feature).cast[dtype]())

    var model = TSNE[dtype](
        metric="nan_euclidean",
        metric_params=TSNEMetricParams[dtype](missing_values=-8.1, squared=squared),
        perplexity=1, init="random", random_state=17, max_iter=260,
    )
    var expected = model.fit_transform(contiguous)
    var params = model.get_params()
    assert_equal(params.metric_params.value().squared.or_else(not squared), squared)
    params.n_jobs = 2
    _ = model.set_params(params)
    var actual = model.fit_transform(X)
    for i in range(expected.size):
        assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))
    assert_equal(at(X, 0, 1), Float64(marker))
    assert_equal(at(X, 1, 0), Float64(marker))

    # Row zero has no defined distances once all other rows lack feature zero.
    for row in range(1, 8):
        X.unsafe_set(row * 4, marker)
    var fitted_kl = model.kl_divergence_
    with assert_raises(contains="finite squared neighbor distances"):
        _ = model.fit(X)
    assert_equal(model.kl_divergence_, fitted_kl)


def exact_euclidean_contract[dtype: DType]() raises:
    var backing = zeros[dtype](Shape(4, 4))
    var X = backing.view_with_layout(Shape(4, 2), NDArrayStrides(4, -2), 3)
    for row in range(4):
        X.unsafe_set(row * 4, 134217728)
        X.unsafe_set(row * 4 - 2, Scalar[dtype](row))
    for metric in ["euclidean", "l2"]:
        for jobs in [1, 2]:
            var distances = _squared_distances(X, metric, None, n_jobs=jobs)
            assert_equal(distances.unsafe_get(1), Float32(0))
            assert_equal(distances.unsafe_get(2), Float32(4))
            assert_equal(distances.unsafe_get(11), Float32(0))
            for row in range(4):
                assert_equal(distances.unsafe_get(row * 5), Float32(0))
                assert_equal(at(X, row, 0), Float64(134217728))
                assert_equal(at(X, row, 1), Float64(row))


def cosine_contract[dtype: DType](tiny: Scalar[dtype]) raises:
    var backing = zeros[dtype](Shape(4, 6))
    var X = backing.view_with_layout(Shape(4, 3), NDArrayStrides(6, -2), 5)
    X.unsafe_set(0, tiny)
    X.unsafe_set(6, 4)
    X.unsafe_set(12, -2)
    var packed = zeros[dtype](X.shape)
    for i in range(X.shape[0]):
        packed.unsafe_set(i * 3, at(X, i, 0).cast[dtype]())
    for jobs in [1, 2]:
        var distances = _squared_distances(X, "cosine", None, n_jobs=jobs)
        var expected = _squared_distances(packed, "cosine", None, n_jobs=jobs)
        for i in range(distances.size):
            assert_equal(distances.unsafe_get(i), expected.unsafe_get(i))
        assert_equal(distances.unsafe_get(0), Float32(0))
        var tiny_distance = 1 - tiny
        assert_equal(distances.unsafe_get(1), Float32(tiny_distance * tiny_distance))
        assert_equal(distances.unsafe_get(6), Float32(4))
        assert_equal(distances.unsafe_get(7), Float32(1))
    var model = TSNE[dtype](
        metric="cosine", perplexity=2, init="random", random_state=17, max_iter=260,
    )
    var expected = model.fit_transform(packed)
    var params = model.get_params()
    params.n_jobs = 2
    var actual = model.set_params(params).fit_transform(X)
    for i in range(expected.size):
        assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))
    assert_equal(at(X, 0, 0), Float64(tiny))
    assert_equal(at(X, 1, 0), Float64(4))


def barnes_hut_cosine_self_query_contract() raises:
    var tiny = Float32(9 * machine_epsilon[DType.float32]())
    var packed = zeros[DType.float32](Shape(12, 2))
    var backing = zeros[DType.float32](Shape(12, 4))
    var view = backing.view_with_layout(packed.shape, NDArrayStrides(-4, 2), 45)
    packed.unsafe_set(0, tiny)
    view.unsafe_set(0, tiny)
    for i in range(1, 12):
        packed.unsafe_set(i * 2, 1)
        packed.unsafe_set(i * 2 + 1, Float32(i))
        view.unsafe_set(-i * 4, 1)
        view.unsafe_set(-i * 4 + 2, Float32(i))
    # Row zero's candidate set is strictly closer than its actual self-distance.
    var serial = _neighbor_probabilities(packed, "cosine", None, 2, n_jobs=1)
    var parallel = _neighbor_probabilities(packed, "cosine", None, 2, n_jobs=2)
    var strided = _neighbor_probabilities(view, "cosine", None, 2, n_jobs=2)
    assert_equal(len(strided), len(parallel))
    for i in range(len(strided)):
        assert_equal(strided[i][0], parallel[i][0])
        assert_equal(strided[i][1], parallel[i][1])
        assert_equal(strided[i][2], parallel[i][2])
    assert_equal(serial[0][0], 0)
    assert_equal(serial[0][1], 1)
    assert_equal(parallel[0][0], 0)
    assert_equal(parallel[0][1], 2)


def barnes_hut_euclidean_precision_contract() raises:
    var X = points[DType.float32]()
    var backwards = X.view_with_layout(Shape(6, 3), NDArrayStrides(-3, 1), 15)
    var packed = zeros[DType.float64](backwards.shape)
    for i in range(backwards.shape[0]):
        for j in range(backwards.shape[1]):
            packed.unsafe_set(i * backwards.shape[1] + j, at(backwards, i, j))
    for metric in ["euclidean", "l2", "sqeuclidean"]:
        var model = TSNE[DType.float32](
            metric=metric, perplexity=0.6, init="random", random_state=17,
            max_iter=260, learning_rate=0.125, angle=0,
        )
        var oracle = TSNE[DType.float64](
            metric=metric, perplexity=0.6, init="random", random_state=17,
            max_iter=260, learning_rate=0.125, angle=0,
        )
        var expected = oracle.fit_transform(packed)
        var actual = model.fit_transform(backwards)
        for i in range(expected.size):
            assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))
        assert_equal(model.kl_divergence_, oracle.kl_divergence_)
        assert_equal(model.get_n_features_in(), backwards.shape[1])
    assert_equal(at(backwards, 0, 0), Float64(5))

    var wide = zeros[DType.float32](Shape(6, 16))
    for i in range(6):
        wide.unsafe_set(i * 16, Float32(1 << 30))
        wide.unsafe_set(i * 16 + 1, Float32(39 * i + i * i))
    var reversed_wide = wide.view_with_layout(Shape(6, 16), NDArrayStrides(-16, 1), 80)
    var packed_wide = zeros[DType.float32](reversed_wide.shape)
    for i in range(6):
        for j in range(16):
            packed_wide.unsafe_set(i * 16 + j, Float32(at(reversed_wide, i, j)))
    for metric in ["euclidean", "l2", "sqeuclidean", "minkowski"]:
        var expected_metric = "euclidean" if metric == "minkowski" else metric
        var options: Optional[TSNEMetricParams[DType.float32]] = None
        if metric == "minkowski":
            options = TSNEMetricParams[DType.float32](p=2.0)
        var expected = _neighbor_probabilities(packed_wide, expected_metric, None, 1.25)
        var actual = _neighbor_probabilities(reversed_wide, metric, options, 1.25, n_jobs=2)
        assert_equal(len(actual), len(expected))
        for i in range(len(expected)):
            assert_equal(actual[i][0], expected[i][0])
            assert_equal(actual[i][1], expected[i][1])
            assert_equal(actual[i][2], expected[i][2])

    var weights = zeros[DType.float32](Shape(16))
    var weighted = TSNEMetricParams[DType.float32](p=2.0, w=weights^)
    var uniform = _neighbor_probabilities(reversed_wide, "minkowski", weighted^, 2.0)
    assert_equal(len(uniform), 15)
    for pair in uniform:
        assert_equal(pair[2], uniform[0][2])


def barnes_hut_float32_neighbor_layout_contract() raises:
    comptime rows = 16
    for width in [5, 16]:
        var backing = zeros[DType.float32](Shape(rows, width))
        var backwards = backing.view_with_layout(
            backing.shape, NDArrayStrides(-width, 1), (rows - 1) * width,
        )
        var packed = zeros[DType.float32](backing.shape)
        for i in range(rows):
            for j in range(width):
                var coordinate = Float32((i * i + 3 * i * j + j) % 31) / 13
                backwards.unsafe_set(-i * width + j, coordinate)
                packed.unsafe_set(i * width + j, coordinate)
        for metric in ["manhattan", "cityblock", "l1", "minkowski", "canberra", "braycurtis"]:
            var options: Optional[TSNEMetricParams[DType.float32]] = None
            if metric == "minkowski":
                options = TSNEMetricParams[DType.float32](p=1.0)
            var packed_metric = "manhattan" if metric in ["cityblock", "l1", "minkowski"] else metric
            var expected = _neighbor_probabilities(packed, packed_metric, None, 2)
            var actual = _neighbor_probabilities(backwards, metric, options, 2, n_jobs=2)
            assert_equal(len(actual), len(expected))
            for i in range(len(expected)):
                assert_equal(actual[i][0], expected[i][0])
                assert_equal(actual[i][1], expected[i][1])
                assert_equal(actual[i][2], expected[i][2])
        var expected = _neighbor_probabilities(packed, "chebyshev", None, 2)
        var infinity = TSNEMetricParams[DType.float32](p=Float64("inf"))
        var actual = _neighbor_probabilities(backwards, "minkowski", infinity^, 2, n_jobs=2)
        assert_equal(len(actual), len(expected))
        for i in range(len(expected)):
            assert_equal(actual[i][0], expected[i][0])
            assert_equal(actual[i][1], expected[i][1])
            assert_equal(actual[i][2], expected[i][2])

        var weight_backing = zeros[DType.float32](Shape(2 * width))
        var packed_weights = zeros[DType.float32](Shape(width))
        for j in range(width):
            var weight = Float32(j) / Float32(width)
            weight_backing.unsafe_set(2 * (width - 1 - j), weight)
            packed_weights.unsafe_set(j, weight)
        var strided_weights = weight_backing.view_with_layout(
            Shape(width), NDArrayStrides(-2), 2 * (width - 1),
        )
        var packed_options = TSNEMetricParams[DType.float32](p=3.5, w=packed_weights^)
        var strided_options = TSNEMetricParams[DType.float32](p=3.5, w=strided_weights^)
        expected = _neighbor_probabilities(packed, "minkowski", packed_options^, 2)
        actual = _neighbor_probabilities(backwards, "minkowski", strided_options^, 2, n_jobs=2)
        assert_equal(len(actual), len(expected))
        for i in range(len(expected)):
            assert_equal(actual[i][0], expected[i][0])
            assert_equal(actual[i][1], expected[i][1])
            assert_equal(actual[i][2], expected[i][2])


def barnes_hut_standardized_euclidean_layout_contract() raises:
    comptime rows = 20
    for width in [5, 16]:
        var packed = zeros[DType.float32](Shape(rows, width))
        var backing = zeros[DType.float32](packed.shape)
        var reversed_rows = backing.view_with_layout(
            backing.shape, NDArrayStrides(-width, 1), (rows - 1) * width,
        )
        var variance = zeros[DType.float32](Shape(width))
        var variance_backing = zeros[DType.float32](Shape(2 * width))
        for j in range(width):
            var value = Float32(j + 1) / 3
            variance.unsafe_set(j, value)
            variance_backing.unsafe_set(2 * (width - 1 - j), value)
            for i in range(rows):
                var coordinate = Float32((i * i + 3 * i * j + j) % 31) / 13
                packed.unsafe_set(i * width + j, coordinate)
                reversed_rows.unsafe_set(-i * width + j, coordinate)
        var reversed_variance = variance_backing.view_with_layout(
            Shape(width), NDArrayStrides(-2), 2 * (width - 1),
        )
        var expected = _neighbor_probabilities(
            packed, "seuclidean", TSNEMetricParams[DType.float32](V=variance^), 2,
        )
        var actual = _neighbor_probabilities(
            reversed_rows, "seuclidean", TSNEMetricParams[DType.float32](V=reversed_variance^), 2, n_jobs=2,
        )
        assert_equal(len(actual), len(expected))
        for i in range(len(expected)):
            assert_equal(actual[i][0], expected[i][0])
            assert_equal(actual[i][1], expected[i][1])
            assert_equal(actual[i][2], expected[i][2])
        with assert_raises(contains="requires V"):
            _ = _neighbor_probabilities(reversed_rows, "seuclidean", None, 2, n_jobs=2)
        var invalid = TSNEMetricParams[DType.float32](V=zeros[DType.float32](Shape(width - 1)))
        with assert_raises(contains="V must match features"):
            _ = _neighbor_probabilities(packed, "seuclidean", invalid^, 2)


def barnes_hut_required_covariance_refit_contract() raises:
    var X = zeros[DType.float64](Shape(20, 3))
    for i in range(20):
        for j in range(3):
            X.unsafe_set(i * 3 + j, Float64((i * i + 3 * i * j + j) % 31) / 13)
    var model = TSNE(init="random", random_state=7, perplexity=2, max_iter=251)
    var expected = model.fit_transform(X)
    var kl = model.kl_divergence_
    var iterations = model.n_iter_
    _ = model.set_params(metric="seuclidean")
    with assert_raises(contains="requires V"):
        _ = model.fit(X)
    _ = model.set_params(metric="mahalanobis")
    with assert_raises(contains="Must provide either V or VI"):
        _ = model.fit(X)
    assert_equal(model.kl_divergence_, kl)
    assert_equal(model.n_iter_, iterations)
    assert_equal(model.n_features_in_, 3)
    for i in range(expected.size):
        assert_equal(model.embedding_.value().unsafe_get(i), expected.unsafe_get(i))


def barnes_hut_mahalanobis_layout_contract() raises:
    comptime rows = 20
    for width in [5, 16]:
        var packed = zeros[DType.float32](Shape(rows, width))
        var sample_backing = zeros[DType.float32](packed.shape)
        var reversed_rows = sample_backing.view_with_layout(
            packed.shape, NDArrayStrides(-width, 1), (rows - 1) * width,
        )
        var precision = zeros[DType.float32](Shape(width, width))
        var precision_backing = zeros[DType.float32](precision.shape)
        var reversed_precision = precision_backing.view_with_layout(
            precision.shape, NDArrayStrides(-width, -1), width * width - 1,
        )
        for j in range(width):
            var value = Float32(j + 1)
            precision.unsafe_set(j * width + j, value)
            reversed_precision.unsafe_set(-j * width - j, value)
            for i in range(rows):
                var coordinate = Float32((i * i + 3 * i * j + j) % 31) / 13
                packed.unsafe_set(i * width + j, coordinate)
                reversed_rows.unsafe_set(-i * width + j, coordinate)
        for jobs in [1, 2]:
            var expected = _neighbor_probabilities(
                packed, "mahalanobis", TSNEMetricParams[DType.float32](VI=precision.copy()), 2, n_jobs=jobs,
            )
            var actual = _neighbor_probabilities(
                reversed_rows, "mahalanobis",
                TSNEMetricParams[DType.float32](VI=reversed_precision.copy()), 2, n_jobs=jobs,
            )
            assert_equal(len(actual), len(expected))
            for i in range(len(expected)):
                assert_equal(actual[i][0], expected[i][0])
                assert_equal(actual[i][1], expected[i][1])
                assert_equal(actual[i][2], expected[i][2])
        var invalid = zeros[DType.float32](Shape(width))
        with assert_raises(contains="VI must be a feature-square matrix"):
            _ = _neighbor_probabilities(
                packed, "mahalanobis", TSNEMetricParams[DType.float32](VI=invalid.copy()), 2,
            )
        if width <= 15:
            with assert_raises(contains="V must be a feature-square matrix"):
                _ = _neighbor_probabilities(
                    packed, "mahalanobis", TSNEMetricParams[DType.float32](V=invalid.copy()), 2,
                )
            var options = TSNEMetricParams[DType.float32](V=invalid.copy(), VI=precision.copy())
            var expected = _neighbor_probabilities(
                packed, "mahalanobis", TSNEMetricParams[DType.float32](VI=precision^), 2,
            )
            var actual = _neighbor_probabilities(packed, "mahalanobis", options^, 2)
            assert_equal(len(actual), len(expected))
            for i in range(len(expected)):
                assert_equal(actual[i][0], expected[i][0])
                assert_equal(actual[i][1], expected[i][1])
                assert_equal(actual[i][2], expected[i][2])
        else:
            with assert_raises(contains="metric_params do not match"):
                _ = _neighbor_probabilities(
                    packed, "mahalanobis", TSNEMetricParams[DType.float32](V=precision^), 2,
                )


def barnes_hut_mahalanobis_cutoff_contract() raises:
    var data = zeros[DType.float32](Shape(6, 1))
    data.unsafe_set(0, -1)
    data.unsafe_set(1, 2.98023223876953125e-8)  # 2**-25
    data.unsafe_set(3, -0.75)
    data.unsafe_set(4, -0.72)
    data.unsafe_set(5, -0.70)
    var precision = zeros[DType.float32](Shape(1, 1))
    precision.unsafe_set(0, 1)
    var options = TSNEMetricParams[DType.float32](VI=precision^)
    for jobs in [1, 2]:
        var chose_farther = False
        var chose_nearer = False
        for pair in _neighbor_probabilities(data, "mahalanobis", options.copy(), 1.3, n_jobs=jobs):
            if pair[0] == 0:
                chose_farther = chose_farther or pair[1] == 1
                chose_nearer = chose_nearer or pair[1] == 2
        # Parallel Float32 distances tie here, so the lower sample index wins.
        assert_equal(chose_farther, jobs == 2)
        assert_equal(chose_nearer, jobs == 1)


def barnes_hut_correlation_strided_contract() raises:
    comptime rows = 24
    comptime width = 5
    var packed = zeros[DType.float32](Shape(rows, width))
    var backing = zeros[DType.float32](Shape(rows, 2 * width))
    var view = backing.view_with_layout(
        packed.shape, NDArrayStrides(-2 * width, 2), (rows - 1) * 2 * width + 1,
    )
    for i in range(rows):
        for j in range(width):
            var value = Float32((i * i + i * j * j + 3 * j) % 31) / 13 + 1024 * Float32(i)
            packed.unsafe_set(i * width + j, value)
            view.unsafe_set(-i * 2 * width + j * 2, value)
    var weights = zeros[DType.float32](Shape(width))
    for j in range(width):
        weights.unsafe_set(j, Float32(j))
    var weighted = TSNEMetricParams[DType.float32](w=weights^)
    for options in [Optional[TSNEMetricParams[DType.float32]](None), Optional(weighted^)]:
        for jobs in [1, 2]:
            var expected = _neighbor_probabilities(packed, "correlation", options.copy(), 2, n_jobs=jobs)
            var actual = _neighbor_probabilities(view, "correlation", options.copy(), 2, n_jobs=jobs)
            assert_equal(len(actual), len(expected))
            for i in range(len(expected)):
                assert_equal(actual[i][0], expected[i][0])
                assert_equal(actual[i][1], expected[i][1])
                assert_equal(actual[i][2], expected[i][2])


def weighted_callable_distance(
    X: NDArray[DType.float32], i: Int, Y: NDArray[DType.float32], j: Int,
) raises -> Float64:
    var distance: Float64 = 0
    for feature in range(X.shape[1]):
        distance += Float64(feature + 1) * abs(at(X, i, feature) - at(Y, j, feature))
    return distance


def barnes_hut_callable_strided_contract() raises:
    comptime rows = 24
    comptime width = 5
    var packed = zeros[DType.float32](Shape(rows, width))
    var backing = zeros[DType.float32](Shape(rows, 2 * width))
    var view = backing.view_with_layout(
        packed.shape, NDArrayStrides(-2 * width, 2), (rows - 1) * 2 * width + 1,
    )
    for i in range(rows):
        for j in range(width):
            var value = Float32((i * i + i * j * j + 3 * j) % 31) / 13
            packed.unsafe_set(i * width + j, value)
            view.unsafe_set(-i * 2 * width + j * 2, value)
    var options = Optional(TSNEMetricParams[DType.float32](distance=weighted_callable_distance))
    # The smaller neighborhood uses BallTree precision. The larger one
    # uses brute-force precision at the same input width.
    var perplexities: List[Float64] = [2, 5]
    for perplexity in perplexities:
        for jobs in [1, 2]:
            var expected = _neighbor_probabilities(packed, "callable", options, perplexity, n_jobs=jobs)
            var actual = _neighbor_probabilities(view, "callable", options, perplexity, n_jobs=jobs)
            assert_equal(len(actual), len(expected))
            for i in range(len(expected)):
                assert_equal(actual[i][0], expected[i][0])
                assert_equal(actual[i][1], expected[i][1])
                assert_equal(actual[i][2], expected[i][2])


def barnes_hut_discrete_strided_contract() raises:
    comptime rows = 12
    comptime width = 5
    var packed = zeros[DType.float32](Shape(rows, width))
    var backing = zeros[DType.float32](Shape(rows, 2 * width))
    var view = backing.view_with_layout(
        packed.shape, NDArrayStrides(-2 * width, 2), (rows - 1) * 2 * width + 1,
    )
    for i in range(rows):
        for j in range(width):
            var value = Float32((i * i + i * j * j + 3 * j) % 7 - 3)
            packed.unsafe_set(i * width + j, value)
            view.unsafe_set(-i * 2 * width + j * 2, value)
    var weights = zeros[DType.float32](Shape(width))
    for j in range(width):
        weights.unsafe_set(j, Float32(j + 1))
    var weighted = TSNEMetricParams[DType.float32](w=weights^)
    for options in [Optional[TSNEMetricParams[DType.float32]](None), Optional(weighted^)]:
        for metric in ["hamming", "jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule"]:
            for jobs in [1, 2]:
                var expected = _neighbor_probabilities(packed, metric, options, 2, n_jobs=jobs)
                var actual = _neighbor_probabilities(view, metric, options, 2, n_jobs=jobs)
                assert_equal(len(actual), len(expected))
                for i in range(len(expected)):
                    assert_equal(actual[i][0], expected[i][0])
                    assert_equal(actual[i][1], expected[i][1])
                    assert_equal(actual[i][2], expected[i][2])


def barnes_hut_haversine_contract() raises:
    for rows in [12, 40]:
        var packed = zeros[DType.float32](Shape(rows, 2))
        var backing = zeros[DType.float32](Shape(rows, 4))
        var view = backing.view_with_layout(packed.shape, NDArrayStrides(-4, 2), (rows - 1) * 4 + 1)
        for i in range(rows):
            for j in range(2):
                var coordinate = Float32((i * i + 3 * i * j + j) % 31) / 13 - 1
                packed.unsafe_set(i * 2 + j, coordinate)
                view.unsafe_set(-i * 4 + j * 2, coordinate)
        for jobs in [1, 2]:
            var expected = _neighbor_probabilities(packed, "haversine", None, 2, n_jobs=jobs)
            var actual = _neighbor_probabilities(view, "haversine", None, 2, n_jobs=jobs)
            assert_equal(len(actual), len(expected))
            for i in range(len(expected)):
                assert_equal(actual[i][0], expected[i][0])
                assert_equal(actual[i][1], expected[i][1])
                assert_equal(actual[i][2], expected[i][2])

    var model = TSNE[DType.float32](metric="haversine", init="random", perplexity=1.3, random_state=0)
    with assert_raises(contains="haversine requires two features"):
        _ = model.fit(zeros[DType.float32](Shape(3, 3)))

    var antipodes = zeros[DType.float32](Shape(3, 2))
    antipodes.unsafe_set(3, 3.141592653589793)
    antipodes.unsafe_set(5, 1)
    for pair in _neighbor_probabilities(antipodes, "haversine", None, 1.3):
        assert_true(isfinite(pair[2]))

    var cutoff = zeros[DType.float32](Shape(6, 2))
    cutoff.unsafe_set(1, -1)
    cutoff.unsafe_set(3, 2.98023223876953125e-8)  # 2**-25
    cutoff.unsafe_set(7, -0.75)
    cutoff.unsafe_set(9, -0.72)
    cutoff.unsafe_set(11, -0.70)
    var chose_lower_index = False
    for pair in _neighbor_probabilities(cutoff, "haversine", None, 1.3):
        if pair[0] == 0:
            # Two longitude deltas round to one radian at the cutoff.
            assert_false(pair[1] == 2)
            chose_lower_index = chose_lower_index or pair[1] == 1
    assert_true(chose_lower_index)


def barnes_hut_chebyshev_order_contract() raises:
    comptime width = 16
    var data = zeros[DType.float32](Shape(6, width))
    data.unsafe_set(0, -1)
    data.unsafe_set(width, 2.98023223876953125e-8)  # 2**-25
    data.unsafe_set(3 * width, -0.25)
    data.unsafe_set(4 * width, -0.28)
    data.unsafe_set(5 * width, -0.30)
    var saw_lower_index = False
    var saw_higher_index = False
    # The fourth neighbor of row zero is tied after Float32 subtraction.
    for pair in _neighbor_probabilities(data, "chebyshev", None, 1.3):
        if pair[0] == 0:
            saw_lower_index = saw_lower_index or pair[1] == 1
            saw_higher_index = saw_higher_index or pair[1] == 2
    assert_true(saw_lower_index)
    assert_true(not saw_higher_index)


def barnes_hut_minkowski_order_contract() raises:
    comptime width = 16
    var data = zeros[DType.float32](Shape(6, width))
    data.unsafe_set(width, 1)
    data.unsafe_set(width + 1, 0.01)
    data.unsafe_set(2 * width, 1)
    data.unsafe_set(3 * width, 0.25)
    data.unsafe_set(4 * width, 0.28)
    data.unsafe_set(5 * width, 0.30)
    var options = TSNEMetricParams[DType.float32](p=3.5)
    var saw_lower_index = False
    var saw_higher_index = False
    # The fourth neighbor of row zero would be tied if rooted before selection.
    for pair in _neighbor_probabilities(data, "minkowski", options^, 1.3):
        if pair[0] == 0:
            saw_lower_index = saw_lower_index or pair[1] == 1
            saw_higher_index = saw_higher_index or pair[1] == 2
    assert_true(not saw_lower_index)
    assert_true(saw_higher_index)


def weighted_boolean_contract[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 5))
    for row in range(6):
        X.unsafe_set(row * 5, SIMD[dtype, 1](-2 if row % 2 == 0 else 3))
        X.unsafe_set(row * 5 + 1 + row % 2, -7)
        X.unsafe_set(row * 5 + 4, SIMD[dtype, 1](row % 2))
    var backing = zeros[dtype](Shape(9))
    for feature in range(4):
        backing.unsafe_set(8 - 2 * feature, SIMD[dtype, 1](feature + 1))
    var weights = backing.view_with_layout(Shape(5), NDArrayStrides(-2), 8)
    var options = TSNEMetricParams[dtype](w=weights.copy())
    backing.unsafe_set(8, 0)
    var names = ["jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule"]
    var expected: List[Float64] = [5.0 / 6, 5.0 / 7, 10.0 / 15, 9.0 / 10, 10.0 / 11, 12.0 / 10]
    var zero_weights = Optional(TSNEMetricParams[dtype](w=zeros[dtype](Shape(5))))
    for index in range(len(names)):
        var name = names[index]
        var distances = _squared_distances(X, name, Optional(options.copy()))
        var squared = Float32(expected[index] * expected[index])
        assert_equal(distances.unsafe_get(1), squared)
        assert_equal(distances.unsafe_get(6), squared)
        assert_equal(distances.unsafe_get(0), Float32(0))
        if name == "jaccard" or name == "yule":
            var zero_distances = _squared_distances(X, name, zero_weights)
            assert_equal(zero_distances.unsafe_get(1), Float32(0))
        else:
            with assert_raises(contains="finite nonnegative squared distances"):
                _ = _squared_distances(X, name, zero_weights)
        for method in ["exact", "barnes_hut"]:
            var model = TSNE[dtype](
                method=method, metric=name, metric_params=options.copy(),
                init="random", perplexity=1.25, random_state=17, max_iter=260,
            )
            assert_equal(model.fit_transform(X).shape[0], 6)
            var fitted_kl = model.kl_divergence_
            var fresh = clone(model)
            assert_false(fresh.__sklearn_is_fitted__())
            _ = fresh.fit(X)
            assert_equal(fresh.kl_divergence_, fitted_kl)
            var params = model.get_params()
            params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(4)))
            with assert_raises(contains="must match features"):
                _ = model.set_params(params).fit(X)
            params.metric_params = TSNEMetricParams[dtype](w=zeros[dtype](Shape(1, 5)))
            with assert_raises(contains="weights must be a vector"):
                _ = model.set_params(params).fit(X)
            var invalid = weights.copy()
            for value in [SIMD[dtype, 1](-1), nan[dtype]()]:
                invalid.unsafe_set(0, value)
                params.metric_params = TSNEMetricParams[dtype](w=invalid.copy())
                with assert_raises(contains="weights must be finite and nonnegative"):
                    _ = model.set_params(params).fit(X)
            params.metric_params = TSNEMetricParams[dtype](w=weights.copy(), p=2.0)
            with assert_raises(contains="metric_params do not match"):
                _ = model.set_params(params).fit(X)
            assert_equal(model.kl_divergence_, fitted_kl)


def exact_standardized_euclidean_contract() raises:
    var X = points[DType.float32]()
    for i in range(6):
        X.unsafe_set(i * 3, 16777216 + Float32(2 * i))
    var backwards = X.view_with_layout(Shape(6, 3), NDArrayStrides(-3, 1), 15)
    var packed = zeros[DType.float32](Shape(6, 3))
    for i in range(6):
        for j in range(3):
            packed.unsafe_set(i * 3 + j, X.unsafe_get((5 - i) * 3 + j))
    var strided = _squared_distances(backwards, "seuclidean", None, n_jobs=2)
    var contiguous = _squared_distances(packed, "seuclidean", None, n_jobs=2)
    for i in range(strided.size):
        assert_equal(strided.unsafe_get(i), contiguous.unsafe_get(i))

    var variances = zeros[DType.float32](Shape(3))
    for j in range(3):
        variances.unsafe_set(j, 1)
    var explicit = TSNEMetricParams[DType.float32](V=variances^)
    var squared = _squared_distances(X, "seuclidean", explicit.copy())
    assert_equal(squared.unsafe_get(1), 6.0)
    assert_true(squared.unsafe_get(1) != _squared_distances(X, "seuclidean", None).unsafe_get(1))
    for i in range(6):
        X.unsafe_set(i * 3 + 2, 1)
    with assert_raises(contains="finite nonnegative squared distances"):
        _ = _squared_distances(X, "seuclidean", None)
    assert_equal(_squared_distances(X, "seuclidean", explicit^).unsafe_get(1), 5.0)


def main() raises:
    for method in ["exact", "barnes_hut"]:
        repeat_and_clone[DType.float64](method)
        repeat_and_clone[DType.float32](method)
        callable_metric_contract(method)
    bray_curtis_contract[DType.float32]()
    bray_curtis_contract[DType.float64]()
    matching_contract[DType.float32]()
    matching_contract[DType.float64]()
    weighted_hamming_contract[DType.float32]()
    weighted_hamming_contract[DType.float64]()
    weighted_ratio_contract[DType.float32]()
    weighted_ratio_contract[DType.float64]()
    weighted_feature_contract[DType.float32]()
    weighted_feature_contract[DType.float64]()
    barnes_hut_sqeuclidean_weights_contract[DType.float32]()
    barnes_hut_sqeuclidean_weights_contract[DType.float64]()
    minkowski_warnings_contract[DType.float32]()
    minkowski_warnings_contract[DType.float64]()
    unweighted_correlation_contract[DType.float32]()
    unweighted_correlation_contract[DType.float64]()
    weighted_correlation_contract[DType.float32]()
    weighted_correlation_contract[DType.float64]()
    uncentered_correlation_contract[DType.float32]()
    uncentered_correlation_contract[DType.float64]()
    ordered_callable_contract()
    l2_norm_cache_contract[DType.float32]()
    l2_norm_cache_contract[DType.float64]()
    exact_euclidean_contract[DType.float32]()
    exact_euclidean_contract[DType.float64]()
    exact_standardized_euclidean_contract()
    squared_l2_contract[DType.float32]()
    squared_l2_contract[DType.float64]()
    squared_nan_euclidean_contract[DType.float32]()
    squared_nan_euclidean_contract[DType.float64]()
    unsquared_nan_euclidean_contract[DType.float32]()
    unsquared_nan_euclidean_contract[DType.float64]()
    masked_euclidean_rounding_contract[DType.float32]()
    masked_euclidean_rounding_contract[DType.float64]()
    for squared in [False, True]:
        barnes_hut_nan_euclidean_contract[DType.float32](squared)
        barnes_hut_nan_euclidean_contract[DType.float64](squared)
    cosine_contract[DType.float32](1e-7)
    cosine_contract[DType.float64](1e-16)
    barnes_hut_cosine_self_query_contract()
    barnes_hut_euclidean_precision_contract()
    barnes_hut_float32_neighbor_layout_contract()
    barnes_hut_standardized_euclidean_layout_contract()
    barnes_hut_required_covariance_refit_contract()
    barnes_hut_mahalanobis_layout_contract()
    barnes_hut_mahalanobis_cutoff_contract()
    barnes_hut_haversine_contract()
    barnes_hut_correlation_strided_contract()
    barnes_hut_discrete_strided_contract()
    barnes_hut_callable_strided_contract()
    barnes_hut_chebyshev_order_contract()
    barnes_hut_minkowski_order_contract()
    weighted_boolean_contract[DType.float32]()
    weighted_boolean_contract[DType.float64]()
    for method in ["exact", "barnes_hut"]:
        pairwise_worker_contract(method)
    var X = points[DType.float64]()
    var model = TSNE(n_jobs=0, init="random", perplexity=2)
    with assert_raises(contains="n_jobs cannot be zero"):
        _ = model.fit(X)
    _ = model.set_params(metric="precomputed")
    with assert_raises(contains="n_jobs cannot be zero"):
        _ = model.fit(zeros[DType.float64](Shape(6, 6)))
    explicit_configuration()
    fit_validation()
    barnes_hut_bounds()
    global_stream()
    print("PASS: native exact and Barnes–Hut TSNE contracts")
