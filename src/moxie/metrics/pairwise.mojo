# Pairwise semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Dense distance matrices and matching-row distances."""

from std.math import isfinite, isnan, nan, sqrt

from moxie._kernel_ridge._kernels import pairwise as _kernel_matrix
from moxie._kernel_ridge._validation import dense_cast, epsilon
from moxie.neighbors._distance import Metric, at, canonical_metric
from numojo import NDArray, Shape, zeros


def _result_dtype(x: DType, y: DType) -> DType:
    if x == DType.float32 and y == DType.float32:
        return DType.float32
    return DType.float64


def _validate_matrix[dtype: DType](
    X: NDArray[dtype], allow_nan: Bool,
) raises:
    comptime assert (
        dtype == DType.float32 or dtype == DType.float64 or dtype.is_integral()
    ), "expected Float32, Float64, or integer data"
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise Error("ValueError: expected a nonempty rank-two matrix")
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            var value = at(X, i, j)
            if not (isfinite(value) or (allow_nan and isnan(value))):
                raise Error("ValueError: invalid nonfinite input")


def _cosine_matrix[dtype: DType](
    X: NDArray[dtype], Y: NDArray[dtype], same: Bool,
) raises -> NDArray[dtype]:
    var values = _kernel_matrix(X, Y, kernel="cosine", same_data=same)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            var index = i * values.shape[1] + j
            var distance = Scalar[dtype](1) - values.unsafe_get(index)
            values.unsafe_set(index, 0 if same and i == j else distance.clamp(0, 2))
    return values^


def _distance_matrix[
    dtype: DType, //, out_dtype: DType,
](
    X: NDArray[dtype], Y: NDArray[dtype], same: Bool, name: String, p: Float64,
    missing_values: Float64, squared: Bool,
) raises -> NDArray[out_dtype]:
    if name == "cosine":
        var distances = _cosine_matrix(X, Y, same)
        comptime if dtype == out_dtype:
            return rebind_var[NDArray[out_dtype]](distances^)
        else:
            return distances.astype[out_dtype]()

    # The reference compares a scalar sentinel in the input dtype.
    var sentinel = Float64(Scalar[dtype](missing_values))
    var metric = Metric[dtype](name, p=p, missing_values=sentinel)
    var values = zeros[out_dtype](Shape(X.shape[0], Y.shape[0]))
    for i in range(X.shape[0]):
        for j in range(i if same else 0, Y.shape[0]):
            var distance = metric.distance(X, i, Y, j)
            if squared:
                distance *= distance
            var value = Scalar[out_dtype](distance)
            values.unsafe_set(i * Y.shape[0] + j, value)
            if same and i != j:
                values.unsafe_set(j * Y.shape[0] + i, value)
    return values^


def _pairwise[
    x_dtype: DType, y_dtype: DType, //, out_dtype: DType,
](
    X: NDArray[x_dtype], Y: NDArray[y_dtype], name: String, *,
    p: Optional[Float64] = None, squared: Bool = False,
    missing_values: Optional[Float64] = None,
) raises -> NDArray[out_dtype]:
    var metric = canonical_metric(name)
    if metric not in [
        String("euclidean"), "sqeuclidean", "manhattan", "cosine",
        "haversine", "nan_euclidean", "minkowski", "chebyshev", "precomputed",
    ] or name == "infinity":
        raise Error("ValueError: unsupported pairwise metric: " + name)
    if p and metric != "minkowski":
        raise Error("ValueError: p requires metric=minkowski")
    if squared and metric not in [String("euclidean"), "nan_euclidean"]:
        raise Error("ValueError: squared requires a Euclidean metric")
    if missing_values and metric != "nan_euclidean":
        raise Error("ValueError: missing_values requires metric=nan_euclidean")
    var missing = missing_values.or_else(nan[DType.float64]())
    var allow_nan = metric == "nan_euclidean" and isnan(missing)
    var same = Int(Pointer(to=X)) == Int(Pointer(to=Y))
    _validate_matrix(X, allow_nan)
    if not same:
        _validate_matrix(Y, allow_nan)
    if metric == "precomputed":
        if X.shape[1] != Y.shape[0]:
            raise Error("ValueError: precomputed columns must match reference rows")
        var values = zeros[out_dtype](X.shape)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                var value = at(X, i, j)
                if value < 0.0:
                    raise Error("ValueError: precomputed distances must be nonnegative")
                values.unsafe_set(i * X.shape[1] + j, Scalar[out_dtype](value))
        return values^
    if X.shape[1] != Y.shape[1]:
        raise Error("ValueError: inputs must have the same number of features")
    if metric == "haversine" and X.shape[1] != 2:
        raise Error("ValueError: haversine requires two features")
    var distance_name = metric
    if squared and metric == "euclidean":
        distance_name = "sqeuclidean"
    var power = p.or_else(2.0)
    var square_missing = squared and metric == "nan_euclidean"
    comptime if x_dtype == y_dtype and x_dtype.is_floating_point():
        return _distance_matrix[out_dtype](
            X, rebind[NDArray[x_dtype]](Y), same, distance_name, power, missing,
            square_missing,
        )
    elif x_dtype == DType.float64:
        return _distance_matrix[out_dtype](
            rebind[NDArray[DType.float64]](X), dense_cast[DType.float64](Y),
            False, distance_name, power, missing, square_missing,
        )
    elif y_dtype == DType.float64:
        return _distance_matrix[out_dtype](
            dense_cast[DType.float64](X), rebind[NDArray[DType.float64]](Y),
            False, distance_name, power, missing, square_missing,
        )
    else:
        var left = dense_cast[DType.float64](X)
        if same:
            return _distance_matrix[out_dtype](
                left, left, True, distance_name, power, missing, square_missing,
            )
        return _distance_matrix[out_dtype](
            left, dense_cast[DType.float64](Y), False, distance_name, power,
            missing, square_missing,
        )


def pairwise_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype], *, metric: String = "euclidean",
    p: Optional[Float64] = None, squared: Bool = False,
    missing_values: Optional[Float64] = None,
) raises -> NDArray[DType.float64]:
    """Return an owned Float64 matrix with one row per X and one column per Y."""
    return _pairwise[DType.float64](
        X, Y, metric, p=p, squared=squared, missing_values=missing_values,
    )


def pairwise_distances[dtype: DType](
    X: NDArray[dtype], *, metric: String = "euclidean", p: Optional[Float64] = None,
    squared: Bool = False, missing_values: Optional[Float64] = None,
) raises -> NDArray[DType.float64]:
    """Return a square matrix comparing X to itself."""
    return pairwise_distances(
        X, X, metric=metric, p=p, squared=squared, missing_values=missing_values,
    )


def euclidean_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype], *, squared: Bool = False,
) raises -> NDArray[_result_dtype(x_dtype, y_dtype)]:
    """Compute Euclidean distances or squared Euclidean distances between rows."""
    return _pairwise[_result_dtype(x_dtype, y_dtype)](X, Y, "euclidean", squared=squared)


def euclidean_distances[dtype: DType](
    X: NDArray[dtype], *, squared: Bool = False,
) raises -> NDArray[_result_dtype(dtype, dtype)]:
    """Compute Euclidean distances between rows of X."""
    return euclidean_distances(X, X, squared=squared)


def manhattan_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype],
) raises -> NDArray[DType.float64]:
    """Compute L1 distances between rows."""
    return _pairwise[DType.float64](X, Y, "manhattan")


def manhattan_distances[dtype: DType](X: NDArray[dtype]) raises -> NDArray[DType.float64]:
    """Compute L1 distances between rows of X."""
    return manhattan_distances(X, X)


def cosine_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype],
) raises -> NDArray[_result_dtype(x_dtype, y_dtype)]:
    """Compute one minus cosine similarity, clipped to [0, 2]."""
    return _pairwise[_result_dtype(x_dtype, y_dtype)](X, Y, "cosine")


def cosine_distances[dtype: DType](
    X: NDArray[dtype],
) raises -> NDArray[_result_dtype(dtype, dtype)]:
    """Compute cosine distances between rows of X with a zero diagonal."""
    return cosine_distances(X, X)


def haversine_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype],
) raises -> NDArray[DType.float64]:
    """Compute great-circle angles for latitude and longitude in radians."""
    return _pairwise[DType.float64](X, Y, "haversine")


def haversine_distances[dtype: DType](X: NDArray[dtype]) raises -> NDArray[DType.float64]:
    """Compute great-circle angles between rows of X."""
    return haversine_distances(X, X)


def nan_euclidean_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype], *, squared: Bool = False,
    missing_values: Float64 = nan[DType.float64](),
) raises -> NDArray[_result_dtype(x_dtype, y_dtype)]:
    """Compute Euclidean distances scaled by the fraction of shared features."""
    return _pairwise[_result_dtype(x_dtype, y_dtype)](
        X, Y, "nan_euclidean", squared=squared, missing_values=missing_values,
    )


def nan_euclidean_distances[dtype: DType](
    X: NDArray[dtype], *, squared: Bool = False,
    missing_values: Float64 = nan[DType.float64](),
) raises -> NDArray[_result_dtype(dtype, dtype)]:
    """Compute missing-aware Euclidean distances between rows of X."""
    return nan_euclidean_distances(X, X, squared=squared, missing_values=missing_values)


def _validate_paired[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype],
) raises:
    _validate_matrix(X, False)
    _validate_matrix(Y, False)
    if X.shape != Y.shape:
        raise Error("ValueError: paired distances require matching shapes")


def _paired[
    x_dtype: DType, y_dtype: DType, //, metric: StaticString,
](X: NDArray[x_dtype], Y: NDArray[y_dtype]) raises -> NDArray[
    _result_dtype(x_dtype, y_dtype)
]:
    _validate_paired(X, Y)
    comptime dtype = _result_dtype(x_dtype, y_dtype)
    var distances = zeros[dtype](Shape(X.shape[0]))
    for i in range(X.shape[0]):
        var x_norm = Scalar[dtype](1)
        var y_norm = Scalar[dtype](1)
        comptime if metric == "cosine":
            var x_squared = Scalar[dtype](0)
            var y_squared = Scalar[dtype](0)
            for j in range(X.shape[1]):
                var x = Scalar[dtype](at(X, i, j))
                var y = Scalar[dtype](at(Y, i, j))
                x_squared += x * x
                y_squared += y * y
            x_norm = sqrt(x_squared)
            y_norm = sqrt(y_squared)
            if x_norm < 10 * epsilon[dtype]():
                x_norm = 1
            if y_norm < 10 * epsilon[dtype]():
                y_norm = 1

        var total = Scalar[dtype](0)
        for j in range(X.shape[1]):
            var x = Scalar[dtype](at(X, i, j))
            var y = Scalar[dtype](at(Y, i, j))
            comptime if metric == "cosine":
                x /= x_norm
                y /= y_norm
            var difference = x - y
            comptime if metric == "manhattan":
                total += abs(difference)
            else:
                total += difference * difference
        comptime if metric == "euclidean":
            total = sqrt(total)
        elif metric == "cosine":
            total *= 0.5
        distances.unsafe_set(i, total)
    return distances^


def paired_euclidean_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype],
) raises -> NDArray[_result_dtype(x_dtype, y_dtype)]:
    """Return Euclidean distances between corresponding rows."""
    return _paired["euclidean"](X, Y)


def paired_manhattan_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype],
) raises -> NDArray[_result_dtype(x_dtype, y_dtype)]:
    """Return L1 distances between corresponding rows."""
    return _paired["manhattan"](X, Y)


def paired_cosine_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype],
) raises -> NDArray[_result_dtype(x_dtype, y_dtype)]:
    """Return half the squared Euclidean distance between normalized rows."""
    return _paired["cosine"](X, Y)


def paired_distances[x_dtype: DType, y_dtype: DType](
    X: NDArray[x_dtype], Y: NDArray[y_dtype], *, metric: String = "euclidean",
) raises -> NDArray[_result_dtype(x_dtype, y_dtype)]:
    """Return one distance per pair of corresponding rows."""
    var name = canonical_metric(metric)
    if name == "euclidean":
        return paired_euclidean_distances(X, Y)
    if name == "manhattan":
        return paired_manhattan_distances(X, Y)
    if name == "cosine":
        return paired_cosine_distances(X, Y)
    raise Error("ValueError: unsupported paired metric: " + metric)


def paired_distances[
    x_dtype: DType, y_dtype: DType,
    MetricFn: def(NDArray[x_dtype], NDArray[y_dtype], Int) raises -> Float64,
](
    X: NDArray[x_dtype], Y: NDArray[y_dtype], *, metric: MetricFn,
) raises -> NDArray[DType.float64]:
    """Call a native metric with borrowed input matrices and a shared row index."""
    _validate_paired(X, Y)
    var distances = zeros[DType.float64](Shape(X.shape[0]))
    for i in range(X.shape[0]):
        distances.unsafe_set(i, metric(X, Y, i))
    return distances^
