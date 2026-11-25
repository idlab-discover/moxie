"""Drive public dense spectral clustering and verify native lifecycle contracts."""

from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from numojo import Item, Shape, Strides, empty, zeros
from moxie import clone
from moxie._random import RandomState
from moxie.cluster import Clusterer, SpectralClustering, spectral_clustering


def _fit_labels[C: Clusterer](
    mut model: C, x: C.Input, y: Optional[C.Target],
) raises -> C.Labels:
    return model.fit_predict(x, y)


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
    var default_solver = SpectralClustering[dtype](2)
    with assert_raises():
        _ = default_solver.fit(x)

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

    var x = empty[dtype](Shape(rows, columns))
    for index in range(rows * columns):
        x.unsafe_set(index, Float64(args[14 + index]).cast[dtype]())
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

    var model = SpectralClustering[dtype](
        clusters, affinity=affinity, n_components=components, eigen_solver=solver,
        random_state=seed, n_init=n_init, assign_labels=assignment, gamma=gamma,
    )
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
