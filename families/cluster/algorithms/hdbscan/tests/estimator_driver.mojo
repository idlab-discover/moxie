import numojo as nm
from std.math import abs, isnan
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie import clone
from moxie.cluster import Clusterer, HDBSCAN
from moxie.cluster._hdbscan import HDBSCANCopy, HDBSCANDistance
from moxie.neighbors._distance import Metric

def _distance(X: nm.NDArray[DType.float64], i: Int, j: Int) raises -> Float64:
    # Nonzero diagonal and an order-dependent term exercise the callable
    # pairwise convention independently of the named metric paths.
    if abs(X.item(i, 0) - X.item(j, 0)) >= 100:
        return Float64("inf")
    var distance = Float64(0.125)
    for k in range(X.shape[1]):
        distance += Float64(k + 1) * abs(X.item(i, k) - X.item(j, k))
    return distance + 0.01 * abs(X.item(i, 0))


def _failing_distance(X: nm.NDArray[DType.float64], i: Int, j: Int) raises -> Float64:
    raise Error("callback failure")


def _undefined_distance(X: nm.NDArray[DType.float64], i: Int, j: Int) raises -> Float64:
    return Float64("nan")


def _upper_triangle_distance(X: nm.NDArray[DType.float64], i: Int, j: Int) raises -> Float64:
    if i > j:
        raise Error("callback received a lower-triangle pair")
    return _distance(X, i, j)


def _fit_labels[C: Clusterer](mut model: C, X: C.Input, y: Optional[C.Target]) raises -> C.Labels:
    return model.fit_predict(X, y)


def _contract[dtype: DType]() raises:
    var x = nm.zeros[dtype](nm.Shape(6, 1))
    for i in range(3, 6):
        x.unsafe_set(i, SIMD[dtype, 1](10))
    var model = HDBSCAN[dtype](2, copy="warn")
    assert_false(model.__sklearn_is_fitted__())
    try:
        _ = model.dbscan_clustering(1)
        raise Error("unexpected successful cut")
    except error:
        assert_true(String(error).startswith("NotFittedError:"))
    var y = nm.zeros[dtype](nm.Shape(1))
    var old_params = model.get_params()
    assert_equal(old_params.min_cluster_size, 2)
    assert_false(Bool(old_params.min_samples))
    _ = model.set_params(store_centers=Optional[String](String("both"))).fit(x, y^)
    assert_equal(model.fit_warnings[0].category, "FutureWarning")
    assert_equal(model.centroids_.value().shape[0], 2)
    assert_equal(model.medoids_.value().shape[0], 2)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(Bool(fresh.centroids_))
    assert_equal(len(fresh.fit_warnings), 0)
    assert_equal(fresh.get_params().store_centers.value(), "both")
    var fitted = model.copy()
    model.labels_.unsafe_set(0, -1)
    assert_equal(fitted.labels_.item(0), 0)
    var predicted = _fit_labels(fitted, x, None)
    predicted.unsafe_set(0, -1)
    assert_equal(fitted.labels_.item(0), 0)
    var labels = model.set_params(old_params).fit(x).dbscan_clustering(1, 2)
    assert_equal(labels.item(5), 1)
    assert_false(Bool(model.centroids_))
    assert_false(Bool(model.medoids_))
    var invalid = nm.zeros[dtype](nm.Shape(1, 1))
    try:
        _ = model.fit(invalid)
        raise Error("unexpected successful fit")
    except error:
        assert_true(String(error).startswith("ValueError:"))
    assert_equal(model.labels_.size, 6)
    assert_equal(model.fit_warnings[0].category, "FutureWarning")
    _ = model.set_params(copy=HDBSCANCopy(False), min_samples=Optional[Int](3)).fit(x)
    assert_equal(len(model.fit_warnings), 0)
    _ = model.set_params(min_samples=Optional[Int]())
    assert_false(Bool(model.get_params().min_samples))
    var minkowski = HDBSCAN[dtype](2, metric="minkowski", copy=True)
    var default_power = minkowski.fit_predict(x)
    for i in range(default_power.size):
        assert_equal(default_power.item(i), model.labels_.item(i))
    var custom = HDBSCAN[dtype](2, metric="callable", metric_function=_distance, copy=True)
    var fresh_custom = clone(custom)
    assert_false(fresh_custom.__sklearn_is_fitted__())
    var custom_labels = _fit_labels(fresh_custom, x, None)
    assert_equal(custom_labels.item(0), 0)
    assert_equal(custom_labels.item(5), 1)
    _ = fresh_custom.set_params(metric_function=Optional[HDBSCANDistance](_failing_distance))
    try:
        _ = fresh_custom.fit(x)
        raise Error("unexpected successful fit")
    except error:
        assert_equal(String(error), "callback failure")
    assert_equal(fresh_custom.labels_.item(5), 1)
    _ = fresh_custom.set_params(metric_function=Optional[HDBSCANDistance](_undefined_distance))
    try:
        _ = fresh_custom.fit(x)
        raise Error("unexpected successful fit")
    except error:
        assert_true(String(error).startswith("ValueError: HDBSCAN metric produced"))
    assert_equal(fresh_custom.labels_.item(5), 1)
    _ = fresh_custom.set_params(
        metric_function=Optional[HDBSCANDistance](_upper_triangle_distance),
    ).fit(x)
    _ = fresh_custom.set_params(n_jobs=Optional[Int](2))
    with assert_raises(contains="callback received a lower-triangle pair"):
        _ = fresh_custom.fit(x)
    assert_equal(fresh_custom.labels_.item(5), 1)
    _ = fresh_custom.set_params(metric="euclidean", metric_function=Optional[HDBSCANDistance]())
    _ = fresh_custom.fit(x)
    assert_false(Bool(fresh_custom.get_params().metric_function))


def _correlation_contract[dtype: DType]() raises:
    # Constant rows have defined uncentered distances, including antipodal rows.
    var x = nm.full[dtype](nm.Shape(6, 2), 1)
    for i in range(6, x.size):
        x.unsafe_set(i, SIMD[dtype, 1](-1))
    var params = Metric[DType.float64](
        "correlation", w=nm.ones[DType.float64](nm.Shape(2)),
    )
    var model = HDBSCAN[dtype](2, metric="correlation", metric_params=params^, copy=True)
    var centered = model.get_params()
    assert_true(centered.correlation_centered)
    _ = model.set_params(correlation_centered=False).fit(x)
    var uncentered = model.get_params()
    assert_false(uncentered.correlation_centered)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(fresh.get_params().correlation_centered)
    _ = fresh.fit(x)
    assert_equal(fresh.labels_.item(0), model.labels_.item(0))
    assert_equal(fresh.labels_.item(5), model.labels_.item(5))
    assert_true(fresh.labels_.item(0) >= 0)
    assert_true(fresh.labels_.item(5) >= 0)
    assert_true(fresh.labels_.item(0) != fresh.labels_.item(5))
    try:
        _ = model.set_params(centered).fit(x)
        raise Error("unexpected successful centered fit")
    except error:
        assert_true(String(error).startswith("ValueError: HDBSCAN metric produced"))
    assert_equal(model.labels_.item(5), fresh.labels_.item(5))
    _ = model.set_params(uncentered).fit(x)
    assert_equal(model.labels_.item(5), fresh.labels_.item(5))


def _print_centers(values: Optional[nm.NDArray[DType.float64]]) raises:
    if not values:
        print(-1)
        return
    ref centers = values.value()
    print(centers.shape[0], centers.shape[1])
    for i in range(centers.shape[0]):
        for j in range(centers.shape[1]):
            print(centers.item(i, j))


def _run[dtype: DType]() raises:
    var args = argv()
    var rows = Int(args[2])
    var columns = Int(args[3])
    var metric = String(args[4])
    var algorithm = String(args[5])
    var method = String(args[6])
    var store = String(args[7])
    var min_size = Int(args[8])
    var samples = Int(args[9])
    var alpha = Float64(args[10])
    var epsilon = Float64(args[11])
    var max_size = Int(args[12])
    var allow_root = args[13] == "1"
    var leaf_size = Int(args[14])
    var power = Float64(args[15])
    var layout = args[16]
    var warn = args[17] == "warn"
    var copy_value = args[17] == "true"
    var n_jobs = Int(args[18])
    var parameter = args[19]
    var count = Int(args[20])
    var parameter_values = nm.empty[DType.float64](nm.Shape(count))
    for i in range(count):
        parameter_values.unsafe_set(i, Float64(args[21 + i]))
    var correlation_centered = args[21 + count] == "1"
    var input_offset = 22 + count
    var input = nm.empty[dtype](nm.Shape(rows, columns))
    for i in range(rows * columns):
        input.unsafe_set(i, Float64(args[input_offset + i]).cast[dtype]())

    var features = input.view()
    if layout == "strided":
        var backing = nm.zeros[dtype](nm.Shape(rows, 2 * columns))
        for i in range(rows):
            for j in range(columns):
                backing[nm.Item(rows - 1 - i, 2 * j)] = input.item(i, j)
        features = backing.view_with_layout(
            nm.Shape(rows, columns), nm.Strides(-2 * columns, 2),
            (rows - 1) * 2 * columns,
        )
    elif layout == "flat":
        features = input.reshape(nm.Shape(rows * columns))

    if layout == "strided" and parameter == "w" and count > 0:
        var backing = nm.zeros[DType.float64](nm.Shape(2 * count))
        for i in range(count):
            backing.unsafe_set(2 * (count - 1 - i), parameter_values.item(i))
        parameter_values = backing.view_with_layout(
            nm.Shape(count), nm.Strides(-2), 2 * (count - 1),
        )

    var metric_params = Optional[Metric[DType.float64]]()
    if metric == "minkowski" or metric == "p":
        var weights = Optional[nm.NDArray[DType.float64]]()
        if parameter == "w":
            weights = parameter_values.copy()
        metric_params = Metric[DType.float64]("minkowski", p=power, w=weights^)
    elif parameter == "w":
        metric_params = Metric[DType.float64](
            "hamming" if metric == "matching" else metric, w=parameter_values^,
        )
    elif parameter == "V":
        if metric == "mahalanobis":
            parameter_values = parameter_values.reshape(nm.Shape(columns, columns))
        metric_params = Metric[DType.float64](metric, V=parameter_values.copy())
    elif parameter == "VI":
        metric_params = Metric[DType.float64](
            metric, VI=parameter_values.reshape(nm.Shape(columns, columns))
        )
    elif parameter == "missing_values":
        metric_params = Metric[DType.float64](metric, missing_values=parameter_values.item(0))
    var model = HDBSCAN[dtype](
        min_size, None if samples == -1 else Optional[Int](samples), epsilon,
        None if max_size == -1 else Optional[Int](max_size), metric, metric_params,
        alpha, algorithm, leaf_size, None if n_jobs == 1 else Optional[Int](n_jobs),
        method, allow_root, None if store == "-" else Optional[String](store),
        metric_function=Optional[HDBSCANDistance](_distance) if metric == "callable" else None,
        correlation_centered=correlation_centered,
    )
    if not warn:
        _ = model.set_params(copy=HDBSCANCopy(copy_value))
    var labels = model.fit_predict(features)
    assert_equal(model.n_features_in_, columns)
    assert_equal(labels.size, rows)
    print("points")
    for i in range(rows):
        print(labels.item(i), model.probabilities_.item(i))
        for j in range(columns):
            var value = features.item(i, j)
            var original = Float64(args[input_offset + i * columns + j]).cast[dtype]()
            assert_true(value == original or (isnan(value) and isnan(original)))
    print("centroids")
    _print_centers(model.centroids_)
    print("medoids")
    _print_centers(model.medoids_)
    print("warnings")
    for warning in model.fit_warnings:
        print(warning.category)
    var arg = input_offset + rows * columns
    while arg + 1 < len(args):
        var cut = Float64(args[arg])
        var min_count = Int(args[arg + 1])
        var result = model.dbscan_clustering(cut, min_count)
        print("cut")
        for i in range(rows):
            print(result.item(i))
        arg += 2


def main() raises:
    if argv()[1] == "contracts":
        _contract[DType.float32]()
        _contract[DType.float64]()
        _correlation_contract[DType.float32]()
        _correlation_contract[DType.float64]()
        print("PASS: Float32/Float64 HDBSCAN lifecycle contracts")
    elif argv()[1] == "32":
        _run[DType.float32]()
    else:
        _run[DType.float64]()
