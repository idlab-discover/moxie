from moxie.cross_decomposition import CCA, PLSCanonical, PLSRegression
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray, Shape


def emit_score[flavor: Int](
    model: _PLS[flavor], name: String,
    X: NDArray[DType.float64], y: NDArray[DType.float64],
    weights: Optional[NDArray[DType.float64]] = None,
):
    try:
        var score = model.score(X, y, sample_weight=weights)
        print(model.name() + "|" + name + "|" + String(score))
    except error:
        print(model.name() + "|" + name + "|" + String(error))


def check_score[flavor: Int](var model: _PLS[flavor]) raises:
    var X = NDArray[DType.float64](Shape(3, 1))
    var y = NDArray[DType.float64](Shape(3))
    for row in range(3):
        var x = Float64(row - 1)
        X.unsafe_set(row, x)
        y.unsafe_set(row, 4.0 * x)
    _ = model.fit(X, y)

    var weights = NDArray[DType.float64](Shape(3))
    weights.unsafe_set(0, 0.0)
    weights.unsafe_set(1, -0.0)
    weights.unsafe_set(2, 0.0)
    emit_score(model, "all_zero", X, y, weights.copy())

    weights.unsafe_set(0, -1.0)
    weights.unsafe_set(2, 1.0)
    emit_score(model, "cancelling", X, y, weights.copy())

    weights.unsafe_set(1, 2.0)
    y.unsafe_set(0, -3.0)
    y.unsafe_set(1, -1.0)
    emit_score(model, "signed", X, y, weights^)

    var constant_query = NDArray[DType.float64](Shape(3, 1))
    var extremes = NDArray[DType.float64](Shape(3))
    var extreme_weights = NDArray[DType.float64](Shape(3))
    for row in range(3):
        constant_query.unsafe_set(row, 0.0)
        extremes.unsafe_set(row, Float64(row + 1) * 1e-200)
        extreme_weights.unsafe_set(row, 1e200)
    emit_score(model, "square_underflow", constant_query, extremes, extreme_weights.copy())

    extremes.unsafe_set(0, 1e200)
    extremes.unsafe_set(1, -1.0)
    extremes.unsafe_set(2, 1.0)
    extreme_weights.unsafe_set(0, 1e-200)
    extreme_weights.unsafe_set(1, 1.0)
    extreme_weights.unsafe_set(2, 1.0)
    emit_score(model, "square_overflow", constant_query, extremes, extreme_weights.copy())
    extreme_weights.unsafe_set(0, 0.0)
    emit_score(model, "zero_weight_square_overflow", constant_query, extremes, extreme_weights^)

    var query = NDArray[DType.float64](Shape(1, 1))
    var target = NDArray[DType.float64](Shape(1))
    var zero_weight = NDArray[DType.float64](Shape(1))
    query.unsafe_set(0, 0.0)
    target.unsafe_set(0, 0.0)
    zero_weight.unsafe_set(0, 0.0)
    emit_score(model, "single_zero", query, target, zero_weight^)
    emit_score(model, "single", query, target)

    query.unsafe_set(0, 1e308)
    emit_score(model, "overflow", query, target)


def main() raises:
    check_score(PLSRegression(n_components=1))
    check_score(PLSCanonical(n_components=1))
    check_score(CCA(n_components=1))
