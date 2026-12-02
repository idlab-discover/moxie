"""Drive public dense spectral clustering and verify native lifecycle contracts."""

from std.math import abs
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from numojo import Item, NDArray, Shape, Strides, empty, zeros
from moxie import clone
from moxie._kernel_ridge._api import KernelParameterValue, KernelParameters
from moxie._kernel_ridge._kernels import pairwise
from moxie.utils._random import RandomState, check_random_state, seed_global_random_state
from moxie.cluster import Clusterer, SpectralClustering, spectral_clustering


def _fit_labels[C: Clusterer](
    mut model: C, x: C.Input, y: Optional[C.Target],
) raises -> C.Labels:
    return model.fit_predict(x, y)


def _scaled_affinity(
    x: NDArray[DType.float64], params: Optional[KernelParameters],
) raises -> NDArray[DType.float64]:
    var scale = params.value()["scale"][Float64]
    return pairwise(x, x, "laplacian", scale, same_data=True)


def _wrong_shape(
    x: NDArray[DType.float64], params: Optional[KernelParameters],
) raises -> NDArray[DType.float64]:
    return x.copy()


def _row_affinity(
    x: NDArray[DType.float64], i: Int, j: Int, params: Optional[KernelParameters],
) raises -> Float64:
    var scale = params.value()["scale"][Float64]
    var distance = Float64(0)
    for column in range(x.shape[1]):
        distance += abs(x.item(i, column) - x.item(j, column))
    return 1 / (1 + scale * distance) + 0.01 * (x.item(i, 0) - x.item(j, 0))


def _nonfinite_affinity(
    x: NDArray[DType.float64], i: Int, j: Int, params: Optional[KernelParameters],
) raises -> Float64:
    return Float64("nan")


def _random_affinity(
    x: NDArray[DType.float64], i: Int, j: Int, params: Optional[KernelParameters],
) raises -> Float64:
    var distance = abs(x.item(i, 0) - x.item(j, 0))
    with check_random_state() as rng:
        return (1 + 0.01 * rng[].random_sample()) / (1 + distance)


def _kernel_params(scale: Float64) -> KernelParameters:
    var params = KernelParameters()
    params["scale"] = KernelParameterValue(scale)
    return params^


def _contracts[dtype: DType]() raises:
    var x = zeros[dtype](Shape(6, 1))
    for row in range(3, 6):
        x.unsafe_set(row, 3)

    var model = SpectralClustering[dtype](2, eigen_solver="dense", random_state=5)
    assert_false(model.__sklearn_is_fitted__())
    assert_false(Bool(model.affinity_matrix_))
    assert_false(model.pairwise_input())
    with assert_raises():
        _ = model.get_n_features_in()
    var original_defaults = SpectralClustering[dtype]().get_params()
    assert_equal(original_defaults.n_clusters, 8)
    assert_equal(original_defaults.n_init, 10)
    assert_equal(original_defaults.gamma, 1)
    assert_equal(original_defaults.affinity, "rbf")
    assert_equal(original_defaults.assign_labels, "kmeans")
    assert_false(Bool(original_defaults.eigen_solver))
    assert_false(Bool(original_defaults.eigen_tol))
    var default_solver = SpectralClustering[dtype](2, assign_labels="cluster_qr")
    var stream = RandomState(5)
    var expected_stream = RandomState(5)
    var borrowed_labels = default_solver.fit_predict(x, random_state=stream)
    for _ in range(x.shape[0]):
        _ = expected_stream.random_sample()
    assert_equal(stream.next_uint32(), expected_stream.next_uint32())
    var default_labels = default_solver.labels_.copy()
    borrowed_labels.unsafe_set(0, -1)
    assert_equal(default_solver.labels_.unsafe_get(0), default_labels.unsafe_get(0))
    var default_params = default_solver.get_params()
    default_params.eigen_solver = "arpack"
    _ = default_solver.set_params(default_params).fit(x)
    for i in range(x.shape[0]):
        assert_equal(default_solver.labels_.unsafe_get(i), default_labels.unsafe_get(i))
    _ = default_solver.set_params(random_state=Optional[Int](-1))
    with assert_raises(contains="random_state must be between"):
        _ = default_solver.fit(x)
    _ = default_solver.fit(x, random_state=stream)
    assert_equal(default_solver.get_params().random_state.value(), -1)

    var ignored_y = zeros[dtype](Shape(1))
    var labels = _fit_labels(model, x, Optional(ignored_y^))
    assert_equal(labels.size, 6)
    assert_equal(model.get_n_features_in(), 1)
    assert_equal(labels.unsafe_get(0), labels.unsafe_get(2))
    assert_equal(labels.unsafe_get(3), labels.unsafe_get(5))
    assert_true(labels.unsafe_get(0) != labels.unsafe_get(3))
    var first = labels.unsafe_get(0)
    labels.unsafe_set(0, -1)
    assert_equal(model.labels_.unsafe_get(0), first)
    _ = model.fit(x)
    assert_equal(model.labels_.unsafe_get(0), first)
    var invalid_rank = zeros[dtype](Shape(6))
    with assert_raises():
        _ = model.fit(invalid_rank)
    assert_equal(model.get_n_features_in(), 1)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().random_state.value(), 5)
    var fitted_copy = model.copy()
    model.labels_.unsafe_set(0, -1)
    assert_equal(fitted_copy.labels_.unsafe_get(0), first)

    _ = model.set_params(assign_labels="cluster_qr").fit(x)
    var params = model.get_params()
    params.affinity = "precomputed"
    params.assign_labels = "discretize"
    var adjacency = fitted_copy.affinity_matrix_.value().astype[dtype]()
    _ = model.set_params(params).fit(adjacency)
    assert_true(model.pairwise_input())
    assert_equal(model.get_n_features_in(), 6)
    assert_equal(model.labels_.size, 6)
    assert_equal(model.affinity_matrix_.value().unsafe_get(0), 1)
    adjacency.unsafe_set(0, 0)
    assert_equal(model.affinity_matrix_.value().unsafe_get(0), 1)
    with assert_raises():
        _ = model.fit(x)
    assert_true(model.__sklearn_is_fitted__())
    assert_equal(model.get_n_features_in(), 6)
    assert_equal(model.labels_.size, 6)

    _ = model.set_params(random_state=Optional[Int](), n_components=Optional[Int](2))
    assert_false(Bool(model.get_params().random_state))
    var rng = RandomState(5)
    _ = model.fit(adjacency, random_state=rng)
    assert_equal(model.labels_.size, 6)

    var custom = SpectralClustering[dtype](
        2, eigen_solver="dense", random_state=5, affinity="callable",
        affinity_function=_scaled_affinity, kernel_params=_kernel_params(2),
    )
    var callback_clone = clone(custom)
    assert_false(callback_clone.__sklearn_is_fitted__())
    assert_false(callback_clone.pairwise_input())
    _ = callback_clone.fit(x)
    var weight = callback_clone.affinity_matrix_.value().item(0, 5)
    assert_true(weight < 0.01 and weight > 0)
    _ = callback_clone.set_params(affinity_function=_wrong_shape)
    with assert_raises():
        _ = callback_clone.fit(x)
    assert_equal(callback_clone.affinity_matrix_.value().item(0, 5), weight)
    var callback_params = callback_clone.get_params()
    callback_params.affinity_function = None
    with assert_raises():
        _ = callback_clone.set_params(callback_params).fit(x)
    callback_params.affinity = "laplacian"
    _ = callback_clone.set_params(callback_params).fit(x)
    assert_true(callback_clone.affinity_matrix_.value().item(0, 5) > weight)

    var row_model = SpectralClustering[dtype](
        2, eigen_solver="dense", affinity="callable", affinity_kernel=_row_affinity,
        kernel_params=_kernel_params(2), assign_labels="cluster_qr",
    )
    var row_clone = clone(row_model)
    assert_false(row_clone.__sklearn_is_fitted__())
    _ = row_clone.fit(x)
    var row_weight = row_clone.affinity_matrix_.value().item(0, 5)
    assert_equal(row_clone.affinity_matrix_.value().item(5, 0), row_weight)
    assert_equal(row_clone.affinity_matrix_.value().item(5, 5), 1)
    assert_equal(row_clone.get_n_features_in(), 1)
    var previous_label = row_clone.labels_.unsafe_get(5)
    assert_true(previous_label != row_clone.labels_.unsafe_get(0))
    _ = row_clone.set_params(affinity_function=_scaled_affinity)
    with assert_raises(contains="requires exactly one"):
        _ = row_clone.fit(x)
    _ = row_clone.set_params(affinity_function=None, affinity_kernel=_nonfinite_affinity)
    with assert_raises(contains="nonfinite callable result"):
        _ = row_clone.fit(x)
    assert_equal(row_clone.affinity_matrix_.value().item(0, 5), row_weight)
    assert_equal(row_clone.labels_.unsafe_get(5), previous_label)
    _ = row_clone.set_params(affinity_kernel=None)
    with assert_raises(contains="requires exactly one"):
        _ = row_clone.fit(x)
    _ = row_clone.set_params(affinity="rbf").fit(x)
    assert_true(row_clone.affinity_matrix_.value().item(0, 5) < row_weight)


def _compare[dtype: DType]() raises:
    var args = argv()
    var rows = Int(args[2])
    var columns = Int(args[3])
    var affinity = String(args[4])
    var assignment = String(args[5])
    var clusters = Int(args[6])
    var components: Optional[Int] = None
    if args[7] != "-":
        components = Int(args[7])
    var seed = Int(args[8])
    var gamma = Float64(args[9])
    var n_init = Int(args[10])
    var layout = args[11]
    var operation = args[12]
    var solver: Optional[String] = None
    if args[13] != "-":
        solver = String(args[13])

    var degree = Float64(args[14])
    var coef0 = Float64(args[15])
    var x = empty[dtype](Shape(rows, columns))
    for index in range(rows * columns):
        x.unsafe_set(index, Float64(args[16 + index]).cast[dtype]())
    if layout == "strided":
        var stride = 2 * columns + 1
        var backing = zeros[dtype](Shape(rows, stride))
        # Reverse both axes and skip every other column, with a nonzero offset.
        for row in range(rows):
            for column in range(columns):
                backing[Item(rows - 1 - row, 2 * (columns - column))] = x.item(row, column)
        x = backing.view_with_layout(
            x.shape, Strides(-stride, -2), (rows - 1) * stride + 2 * columns,
        )
    if operation == "function":
        var labels = spectral_clustering(
            x, n_clusters=clusters, n_components=components, eigen_solver=solver,
            random_state=seed, n_init=n_init, assign_labels=assignment,
        )
        for index in range(labels.size):
            print(labels.unsafe_get(index))
        return

    if operation == "callback_stream":
        seed_global_random_state(seed)
        var model = SpectralClustering[dtype](
            clusters, affinity="callable", affinity_kernel=_random_affinity,
            eigen_solver=solver, n_init=n_init, assign_labels=assignment,
        )
        for _ in range(2):
            var labels = model.fit_predict(x)
            with check_random_state() as rng:
                print(rng[].next_uint32())
            ref graph = model.affinity_matrix_.value()
            for index in range(graph.size):
                print(graph.unsafe_get(index))
            for index in range(labels.size):
                print(labels.unsafe_get(index))
        return

    if operation == "estimator_stream" or operation == "function_stream":
        var rng = RandomState(seed)
        for _ in range(3):
            _ = rng.random_sample()
        var model = SpectralClustering[dtype](
            clusters, affinity="precomputed", n_components=components,
            eigen_solver=solver, random_state=-1, n_init=n_init,
            assign_labels=assignment,
        )
        for _ in range(2):
            var labels: NDArray[DType.int64]
            if operation == "estimator_stream":
                labels = model.fit_predict(x, random_state=rng)
                assert_equal(model.get_params().random_state.value(), -1)
            else:
                labels = spectral_clustering(
                    x, n_clusters=clusters, n_components=components,
                    eigen_solver=solver, random_state=rng, n_init=n_init,
                    assign_labels=assignment,
                )
            print(rng.next_uint32())
            for index in range(labels.size):
                print(labels.unsafe_get(index))
        return

    var model = SpectralClustering[dtype](
        clusters, affinity="callable" if affinity == "row_callable" else affinity,
        n_components=components, eigen_solver=solver,
        random_state=seed, n_init=n_init, assign_labels=assignment, gamma=gamma,
        degree=degree, coef0=coef0,
        kernel_params=_kernel_params(gamma),
    )
    if affinity == "callable":
        _ = model.set_params(affinity_function=_scaled_affinity)
    elif affinity == "row_callable":
        _ = model.set_params(affinity_kernel=_row_affinity)
    var labels = model.fit_predict(x)
    print(model.get_n_features_in(), len(model.fit_warnings))
    for warning in model.fit_warnings:
        print(warning.category)
        print(warning.message)
    ref learned_affinity = model.affinity_matrix_.value()
    print(learned_affinity.shape[0], learned_affinity.shape[1], String(DType.float64))
    for index in range(learned_affinity.size):
        print(learned_affinity.unsafe_get(index))
    for index in range(labels.size):
        print(labels.unsafe_get(index))


def main() raises:
    if argv()[1] == "contracts":
        _contracts[DType.float32]()
        _contracts[DType.float64]()
        print("PASS: Float32 and Float64 spectral clustering lifecycle and ownership")
    elif argv()[1] == "32":
        _compare[DType.float32]()
    else:
        _compare[DType.float64]()
