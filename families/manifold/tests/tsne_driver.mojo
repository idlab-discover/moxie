"""Native t-SNE entry points used by the pinned sklearn comparison."""
from std.sys import argv
from std.math import abs
from numojo import NDArray, Shape, zeros
from moxie.manifold import TSNE, TSNEMetricParams
from moxie.manifold._t_sne import (
    _gradient_descent, _joint_probabilities, _kl_divergence, _neighbor_probabilities, _squared_distances,
)
from moxie.manifold._barnes_hut_tsne import _barnes_hut_objective
from moxie.neighbors._distance import at

from trustworthiness_driver import read_matrix


def weighted_distance[dtype: DType](
    X: NDArray[dtype], i: Int, Y: NDArray[dtype], j: Int,
) raises -> Float64:
    var distance: Float64 = 0
    for feature in range(X.shape[1]):
        distance += Float64(feature + 1) * abs(at(X, i, feature) - at(Y, j, feature))
    return distance


def callback_params[dtype: DType](metric: String) -> Optional[TSNEMetricParams[dtype]]:
    if metric == "callable":
        return TSNEMetricParams[dtype](distance=weighted_distance[dtype])
    if metric == "ordered_callable":
        return TSNEMetricParams[dtype](distance=ordered_distance[dtype])
    return None


def ordered_distance[dtype: DType](
    X: NDArray[dtype], i: Int, Y: NDArray[dtype], j: Int,
) raises -> Float64:
    return weighted_distance(X, i, Y, j) + 1 + at(X, i, 0) * 0.25


def weight_params[dtype: DType](
    path: String, centered: Optional[Bool] = None,
) raises -> TSNEMetricParams[dtype]:
    var row = read_matrix[dtype](path)
    return TSNEMetricParams[dtype](w=row.reshape(Shape(row.size)), centered=centered)


def variance_params[dtype: DType](path: String) raises -> TSNEMetricParams[dtype]:
    var row = read_matrix[dtype](path)
    return TSNEMetricParams[dtype](V=row.reshape(Shape(row.size)))


def norm_cache(path: String) raises -> Optional[NDArray[DType.float64]]:
    if path == "-":
        return None
    var row = read_matrix[DType.float64](path)
    return row.reshape(Shape(row.size))


def write_array[dtype: DType](array: NDArray[dtype]):
    for i in range(array.size):
        print(Float64(array.unsafe_get(i)))


def fit[input_dtype: DType, output_dtype: DType]() raises:
    var args = argv()
    var X = read_matrix[input_dtype](String(args[4]))
    var init = String(args[5])
    var components = Int(String(args[6]))
    var metric = String(args[7])
    var minimum_gradient = Float64(String(args[11]))
    var perplexity = Float64(String(args[14]))
    var method = "exact"
    var angle: Float64 = 0.5
    if len(args) > 16:
        method = String(args[15])
        angle = Float64(String(args[16]))
    var params = callback_params[input_dtype](metric)
    if metric == "ordered_callable":
        metric = "callable"
    if len(args) > 19 and args[19] == "norms":
        params = TSNEMetricParams[input_dtype](
            squared=args[22] == "squared",
            X_norm_squared=norm_cache(String(args[20])),
            Y_norm_squared=norm_cache(String(args[21])),
        )
    elif len(args) > 19 and args[19] == "missing":
        params = TSNEMetricParams[input_dtype](missing_values=Float64(String(args[20])))
    elif len(args) > 19 and args[19] == "p":
        var minkowski = (
            TSNEMetricParams[input_dtype]() if args[17] == "-"
            else weight_params[input_dtype](String(args[17]))
        )
        minkowski.p = Float64(String(args[20]))
        params = minkowski^
    elif len(args) > 19 and (args[19] == "squared" or args[19] == "unsquared"):
        var missing_values: Optional[Float64] = None
        if len(args) > 20:
            missing_values = Float64(String(args[20]))
        params = TSNEMetricParams[input_dtype](
            squared=args[19] == "squared", missing_values=missing_values,
        )
    elif len(args) > 17 and args[17] != "-" and metric == "seuclidean":
        params = variance_params[input_dtype](String(args[17]))
    elif len(args) > 17 and args[17] != "-" and metric == "mahalanobis":
        var matrix = read_matrix[input_dtype](String(args[17]))
        if len(args) > 19 and args[19] == "covariance":
            params = TSNEMetricParams[input_dtype](V=matrix^)
        else:
            params = TSNEMetricParams[input_dtype](VI=matrix^)
    elif len(args) > 17 and args[17] != "-":
        var centered: Optional[Bool] = None
        if len(args) > 19:
            centered = args[19] == "centered"
        params = weight_params[input_dtype](String(args[17]), centered)
    var n_jobs: Optional[Int] = None
    if len(args) > 18:
        n_jobs = Int(String(args[18]))
    var model = TSNE[input_dtype, output_dtype](
        components, method=method, angle=angle, perplexity=perplexity, metric=metric,
        metric_params=params^, n_jobs=n_jobs,
        max_iter=Int(String(args[8])), early_exaggeration=Float64(String(args[9])),
        min_grad_norm=minimum_gradient, n_iter_without_progress=Int(String(args[12])),
        random_state=Int(String(args[13])),
    )
    if not (init == "pca" or init == "random"):
        model.init = read_matrix[output_dtype](init)
    else:
        model.init = init
    if args[10] != "auto":
        model.learning_rate = Float64(String(args[10]))
    if args[1] == "init":
        write_array(model._initial_coordinates(X))
        return
    var Y = model.fit_transform(X)
    print(model.n_iter_, model.kl_divergence_, model.learning_rate_, model.n_features_in_)
    print(Y.shape[0], Y.shape[1], String(output_dtype))
    write_array(Y)
    if args[1] == "fit_warnings":
        for warning in model.fit_warnings:
            print(warning.category)
            print(warning.message)


def pairwise[input_dtype: DType]() raises:
    var args = argv()
    var X = read_matrix[input_dtype](String(args[3]))
    var metric = String(args[4])
    var params = callback_params[input_dtype](metric)
    if metric == "ordered_callable":
        metric = "callable"
    var n_jobs: Optional[Int] = None
    if args[1] == "norm_distances":
        n_jobs = Int(String(args[5]))
        params = TSNEMetricParams[input_dtype](
            X_norm_squared=norm_cache(String(args[6])),
            Y_norm_squared=norm_cache(String(args[7])),
            squared=args[8] == "squared",
        )
    elif args[1] == "parallel_distances" or args[1] == "squared_distances":
        n_jobs = Int(String(args[5]))
        if args[1] == "squared_distances":
            var missing_values: Optional[Float64] = None
            if len(args) > 7:
                missing_values = Float64(String(args[7]))
            params = TSNEMetricParams[input_dtype](
                squared=args[6] == "squared", missing_values=missing_values,
            )
    elif len(args) > 5:
        if metric == "minkowski":
            params = TSNEMetricParams[input_dtype](p=Float64(String(args[5])))
        else:
            var centered: Optional[Bool] = None
            if len(args) > 6:
                centered = args[6] == "centered"
            params = weight_params[input_dtype](String(args[5]), centered)
    write_array(_squared_distances(X, metric, params, n_jobs=n_jobs))


def objective[dtype: DType]() raises:
    var args = argv()
    var Y = read_matrix[dtype](String(args[3]))
    var P = _joint_probabilities(
        read_matrix[DType.float32](String(args[4])), Float64(String(args[5])),
    )
    var weights = zeros[DType.float64](Shape(P.size))
    var gradient = zeros[DType.float64](Y.shape)
    var dof = Float64(max(Y.shape[1] - 1, 1))
    print(_kl_divergence(Y, P, weights, gradient, dof, True))
    for i in range(gradient.size):
        print(Float64(gradient.unsafe_get(i).cast[dtype]() * SIMD[dtype, 1](2 * (dof + 1) / dof)))
    write_array(P)


def barnes_hut_objective[dtype: DType]() raises:
    var args = argv()
    var X = read_matrix[dtype](String(args[3]))
    var Y = read_matrix[DType.float32](String(args[4]))
    var angle = Float32(Float64(String(args[7])))
    var params = callback_params[dtype](String(args[5]))
    var n_jobs: Optional[Int] = None
    if len(args) > 8:
        if args[5] == "nan_euclidean":
            n_jobs = Int(String(args[8]))
            if len(args) > 9:
                var missing_values: Optional[Float64] = None
                if len(args) > 10:
                    missing_values = Float64(String(args[10]))
                var squared: Optional[Bool] = None
                if args[9] != "default":
                    squared = args[9] == "squared"
                params = TSNEMetricParams[dtype](squared=squared, missing_values=missing_values)
        elif args[5] == "seuclidean":
            n_jobs = Int(String(args[8]))
            params = variance_params[dtype](String(args[9]))
        elif args[5] == "mahalanobis":
            n_jobs = Int(String(args[8]))
            var matrix = read_matrix[dtype](String(args[9]))
            if len(args) > 10 and args[10] == "covariance":
                params = TSNEMetricParams[dtype](V=matrix^)
            else:
                params = TSNEMetricParams[dtype](VI=matrix^)
        elif args[5] in [
            "correlation", "hamming", "jaccard", "dice", "rogerstanimoto",
            "russellrao", "sokalsneath", "yule", "sqeuclidean",
        ]:
            n_jobs = Int(String(args[8]))
            if len(args) > 9:
                params = weight_params[dtype](String(args[9]))
                if args[5] == "correlation" and len(args) > 10:
                    params.value().centered = args[10] == "centered"
        elif args[5] in ["callable", "cosine", "precomputed", "euclidean", "l2",
                         "minkowski", "manhattan", "cityblock", "l1", "canberra", "braycurtis",
                         "chebyshev", "haversine"]:
            n_jobs = Int(String(args[8]))
            if args[5] == "minkowski" and len(args) > 9:
                var minkowski = (
                    weight_params[dtype](String(args[10])) if len(args) > 10
                    else TSNEMetricParams[dtype]()
                )
                minkowski.p = Float64(String(args[9]))
                params = minkowski^
        else:
            params = weight_params[dtype](String(args[8]))
    var P = _neighbor_probabilities(X, String(args[5]), params, Float64(String(args[6])), n_jobs=n_jobs)
    var gradient = zeros[DType.float64](Y.shape)
    print(_barnes_hut_objective(Y, P, 1, gradient, angle, True))
    var dof = Float32(max(Y.shape[1] - 1, 1))
    for i in range(gradient.size):
        print(Float32(gradient.unsafe_get(i)) * (2 * (dof + 1) / dof))
    for pair in P:
        print(pair[0], pair[1], pair[2])


def descent() raises:
    var args = argv()
    var Y = read_matrix[DType.float64](String(args[2]))
    var n = Y.shape[0]
    # Zero probabilities give a constant loss and a nonzero gradient.
    var P = zeros[DType.float64](Shape(n * (n - 1) // 2))
    var weights = zeros[DType.float64](Shape(P.size))
    var gradient = zeros[DType.float64](Y.shape)
    var loss, iteration = _gradient_descent(Y, P, weights, gradient, 1, 0, 150, -1, 0.8, 2.0, 0, 0)
    print(loss, iteration)
    write_array(Y)


def main() raises:
    var args = argv()
    if args[1] == "descent":
        descent()
    elif args[1] in ["distances", "parallel_distances", "squared_distances", "norm_distances"]:
        if args[2] == "float32":
            pairwise[DType.float32]()
        else:
            pairwise[DType.float64]()
    elif args[1] == "barnes_hut_objective":
        if args[2] == "float32":
            barnes_hut_objective[DType.float32]()
        else:
            barnes_hut_objective[DType.float64]()
    elif args[1] == "objective":
        if args[2] == "float32":
            objective[DType.float32]()
        else:
            objective[DType.float64]()
    elif args[2] == "float32":
        fit[DType.float32, DType.float32]()
    elif args[3] == "float32":
        fit[DType.float64, DType.float32]()
    else:
        fit[DType.float64, DType.float64]()
