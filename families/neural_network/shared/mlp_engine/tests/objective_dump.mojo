from std.math import inf, isfinite, nan
from std.testing import assert_equal, assert_raises, assert_true
from numojo import NDArray, NDArrayStrides, Shape, zeros

from moxie.utils._random import RandomState
from moxie.neural_network._mlp_engine import (
    _activate, _hidden_derivative, _loss_and_delta, allocate, forward,
    initialize, loss_gradient, pack, unpack,
)
from moxie.neural_network._plumbing import LayerLayout, LayerTensors


def finite_differences[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], mut params: LayerTensors[dtype],
    output: String, loss: String, weights: NDArray[dtype], alpha: Float64,
    analytical: NDArray[DType.float64],
) raises:
    comptime step = 0.002 if dtype == DType.float32 else 0.00001
    comptime tolerance = 0.0002 if dtype == DType.float32 else 0.00000001
    var vector = pack(params)
    for i in range(vector.size):
        var original = vector.unsafe_get(i)
        vector.unsafe_set(i, original + step)
        unpack(vector, params)
        var above = loss_gradient(X, y, params, "tanh", output, loss, alpha, weights)
        vector.unsafe_set(i, original - step)
        unpack(vector, params)
        var below = loss_gradient(X, y, params, "tanh", output, loss, alpha, weights)
        vector.unsafe_set(i, original)
        var numerical = (above[0] - below[0]) / (2 * step)
        var expected = analytical.unsafe_get(i)
        assert_true(
            abs(numerical - expected) < tolerance,
            String(loss, " gradient ", i, ": finite difference ", numerical, " vs ", expected),
        )
    unpack(vector, params)


def check[dtype: DType](hidden: String, kind: Int) raises:
    var width = 1
    var output = String("identity")
    var loss = String("squared_error")
    if kind == 1:
        output = "logistic"
        loss = "binary_log_loss"
        width = 2
    elif kind == 2:
        output = "softmax"
        loss = "log_loss"
        width = 3
    elif kind == 3:
        output = "exp"
        loss = "poisson"
        width = 2
    elif kind == 4:
        width = 2

    var params = allocate[dtype](LayerLayout([2, 3, 2, width]))
    var rng = RandomState(42)
    initialize(params, rng, hidden)
    # Exercise reversed inputs, targets and weights as well as independent outputs.
    var input_data = zeros[dtype](Shape(8))
    var target_data = zeros[dtype](Shape(4 * width))
    var weight_data = zeros[dtype](Shape(4))
    var X = input_data.view_with_layout(Shape(4, 2), NDArrayStrides(-2, 1), 6)
    var y = target_data.view_with_layout(Shape(4, width), NDArrayStrides(width, -1), width - 1)
    var weights = weight_data.view_with_layout(Shape(4), NDArrayStrides(-1), 3)
    for i in range(4):
        weights.unsafe_set(-i, SIMD[dtype, 1](i - 1 if i < 2 else i))
        for j in range(2):
            X.unsafe_set(-2 * i + j, SIMD[dtype, 1](2 * i - 3 * j - 2) / 4)
        for j in range(width):
            var target = SIMD[dtype, 1](i + j) / 4
            if kind == 1:
                target = SIMD[dtype, 1]((i + j) % 2)
            elif kind == 2:
                target = SIMD[dtype, 1](Int(i % width == j))
            y.unsafe_set(i * width - j, target)

    var prediction = forward(X, params, hidden, output)
    assert_equal(prediction.shape[0], 4)
    assert_equal(prediction.shape[1], width)
    var alpha: Float64 = 0.17
    var result = loss_gradient(X, y, params, hidden, output, loss, alpha, weights)
    var packed = pack(result[1])
    var unweighted = loss_gradient(X, y, params, hidden, output, loss)
    var unweighted_grad = pack(unweighted[1])
    if hidden == "tanh" and kind != 4:
        finite_differences(X, y, params, output, loss, weights, alpha, packed)

    for i in range(prediction.size):
        print(Float64(prediction.unsafe_get(i)))
    print(result[0])
    for i in range(packed.size):
        print(packed.unsafe_get(i))
    print(unweighted[0])
    for i in range(unweighted_grad.size):
        print(unweighted_grad.unsafe_get(i))


def check_errors_and_extremes[dtype: DType]() raises:
    var params = allocate[dtype](LayerLayout([1, 2]))
    var X = zeros[dtype](Shape(1, 1))
    var y = zeros[dtype](Shape(1, 2))
    var wrong_width = zeros[dtype](Shape(1, 2))
    var bad_weights = zeros[dtype](Shape(1))
    with assert_raises():
        _ = forward(wrong_width, params, "identity", "identity")
    with assert_raises():
        _ = forward(X, params, "identity", "invalid")
    with assert_raises():
        _ = loss_gradient(X, y, params, "identity", "exp", "squared_error")
    with assert_raises():
        _ = loss_gradient(X, y, params, "identity", "identity", "squared_error", 0, bad_weights)
    with assert_raises():
        _ = loss_gradient(X, y, params, "identity", "identity", "squared_error", 0, wrong_width)
    with assert_raises():
        _ = loss_gradient(X, X, params, "identity", "identity", "squared_error")
    with assert_raises():
        _ = loss_gradient(X, y, params, "identity", "identity", "squared_error", -1)
    bad_weights.unsafe_set(0, inf[dtype]())
    with assert_raises():
        _ = loss_gradient(X, y, params, "identity", "identity", "squared_error", 0, bad_weights)
    y.unsafe_set(0, -1)
    with assert_raises():
        _ = loss_gradient(X, y, params, "identity", "exp", "poisson")

    # Noncontiguous coefficients and bias with a nonzero offset.
    var coef_data = zeros[dtype](Shape(5))
    coef_data.unsafe_set(3, 1)
    coef_data.unsafe_set(1, -1)
    params.coefs[0] = coef_data.view_with_layout(Shape(1, 2), NDArrayStrides(1, -2), 3)
    var bias_data = zeros[dtype](Shape(5))
    bias_data.unsafe_set(3, 1000)
    bias_data.unsafe_set(1, -1000)
    params.intercepts[0] = bias_data.view_with_layout(Shape(2), NDArrayStrides(-2), 3)
    X.unsafe_set(0, 2)
    var logits = forward(X, params, "identity", "identity")
    assert_equal(logits.unsafe_get(0), 1002)
    assert_equal(logits.unsafe_get(1), -1002)
    var probability = forward(X, params, "identity", "softmax")
    assert_equal(probability.unsafe_get(0), 1)
    assert_equal(probability.unsafe_get(1), 0)
    y.unsafe_set(0, 0)
    y.unsafe_set(1, 1)
    var saturated = loss_gradient(X, y, params, "identity", "logistic", "binary_log_loss")
    assert_true(isfinite(saturated[0]))
    var grad = pack(saturated[1])
    assert_equal(grad.unsafe_get(0), 2)
    assert_equal(grad.unsafe_get(1), -2)
    assert_equal(grad.unsafe_get(2), 1)
    assert_equal(grad.unsafe_get(3), -1)


def dump_logistic_tails[dtype: DType]() raises:
    comptime overflow = -88.72283935546875 if dtype == DType.float32 else -710.0
    comptime finite = -88.72283172607422 if dtype == DType.float32 else -709.0
    var logits: List[Float64] = [overflow, finite, -2, 0, 2, -finite, -overflow]
    var X = zeros[dtype](Shape(len(logits), 1))
    for i in range(len(logits)):
        X.unsafe_set(i, Scalar[dtype](logits[i]))
    var params = allocate[dtype](LayerLayout([1, 1]))
    params.coefs[0].unsafe_set(0, 1)
    var probabilities = forward(X, params, "identity", "logistic")
    for i in range(probabilities.size):
        print(Float64(probabilities.unsafe_get(i)))

def dump_logistic_grid[dtype: DType](radius: Int, divisor: Int) raises:
    var logits = zeros[dtype](Shape(2 * radius + 1, 1))
    for i in range(logits.size):
        logits.unsafe_set(i, Scalar[dtype](i - radius) / Scalar[dtype](divisor))
    _activate(logits, "logistic")
    for i in range(logits.size):
        print(Float64(logits.unsafe_get(i)))


def dump_hidden_activation_edges[dtype: DType]() raises:
    var activated = zeros[dtype](Shape(1, 1))
    var delta = zeros[dtype](Shape(1, 1))
    activated.unsafe_set(0, 0.1)
    delta.unsafe_set(0, 0.1)
    _hidden_derivative(delta, activated, "logistic")
    print(Float64(delta.unsafe_get(0)))

    activated = zeros[dtype](Shape(1, 6))
    delta = zeros[dtype](Shape(1, 6))
    var logits: List[Scalar[dtype]] = [-1, -0.0, 0, 1, nan[dtype](), inf[dtype]()]
    var errors: List[Scalar[dtype]] = [inf[dtype](), nan[dtype](), -1, 2, 3, 4]
    for i in range(len(logits)):
        activated.unsafe_set(i, logits[i])
        delta.unsafe_set(i, errors[i])
    _activate(activated, "relu")
    _hidden_derivative(delta, activated, "relu")
    for i in range(len(logits)):
        print(Float64(activated.unsafe_get(i)))
    for i in range(len(logits)):
        print(Float64(delta.unsafe_get(i)))


def dump_tanh[dtype: DType](radius: Int) raises:
    var logits = zeros[dtype](Shape(2 * radius + 6, 1))
    logits.unsafe_set(0, -0.0)
    logits.unsafe_set(2, -inf[dtype]())
    logits.unsafe_set(3, inf[dtype]())
    logits.unsafe_set(4, nan[dtype]())
    for i in range(-radius, radius + 1):
        logits.unsafe_set(i + radius + 5, Scalar[dtype](i) / 127)
    _activate(logits, "tanh")
    for i in range(logits.size):
        print(Float64(logits.unsafe_get(i)))


def dump_float32_exp() raises:
    var edges: List[Float32] = [
        -inf[DType.float32](), -103.97208404541015625, -103.972076416015625,
        -100, -90, -0.0, 0.0, 88.72283172607422, 88.72283935546875,
        inf[DType.float32](), nan[DType.float32](),
    ]
    var logits = zeros[DType.float32](Shape(len(edges) + 4001, 1))
    for i in range(len(edges)):
        logits.unsafe_set(i, edges[i])
    for i in range(-2000, 2001):
        logits.unsafe_set(i + 2000 + len(edges), Float32(i) / 127)
    _activate(logits, "exp")
    for i in range(logits.size):
        print(Float64(logits.unsafe_get(i)))


def dump_float32_softmax() raises:
    var logits = zeros[DType.float32](Shape(3, 17))
    for row in range(3):
        for column in range(17):
            logits.unsafe_set(row * 17 + column, Float32((column * (row + 2)) % 17 - 8) / 5)
    _activate(logits, "softmax")
    for i in range(logits.size):
        print(Float64(logits.unsafe_get(i)))


def dump_poisson_loss_edges[dtype: DType]() raises:
    comptime above = 1.000000071494503e25 if dtype == DType.float32 else 1.0000000000000003e25
    comptime below = 9.999998409102022e24 if dtype == DType.float32 else 9.999999999999999e24
    var targets: List[Scalar[dtype]] = [1e25, 1e25, 0, 0, 1, 1, 0]
    var estimates: List[Scalar[dtype]] = [
        Scalar[dtype](above), Scalar[dtype](below), 0, 1, 0, inf[dtype](), inf[dtype](),
    ]
    var y = zeros[dtype](Shape(1, 1))
    var prediction = zeros[dtype](Shape(1, 1))
    var delta = zeros[dtype](Shape(1, 1))
    var weights: Optional[ImmPointer[NDArray[dtype], ImmStaticOrigin]] = None
    for i in range(len(targets)):
        y.unsafe_set(0, targets[i])
        prediction.unsafe_set(0, estimates[i])
        print(_loss_and_delta(prediction, y, weights, 1, "poisson", delta))
        print(Float64(delta.unsafe_get(0)))


def dump_cross_entropy_edges[dtype: DType]() raises:
    var y = zeros[dtype](Shape(1, 1))
    var prediction = zeros[dtype](Shape(1, 1))
    var delta = zeros[dtype](Shape(1, 1))
    var no_weights: Optional[ImmPointer[NDArray[dtype], ImmStaticOrigin]] = None
    var targets: List[Scalar[dtype]] = [0.25, 0, 1, 0, 1]
    var estimates: List[Scalar[dtype]] = [0.125, 0, 1, nan[dtype](), nan[dtype]()]
    for i in range(len(targets)):
        y.unsafe_set(0, targets[i])
        prediction.unsafe_set(0, estimates[i])
        print(_loss_and_delta(prediction, y, no_weights, 1, "binary_log_loss", delta))
        print(Float64(delta.unsafe_get(0)))

    var weights = zeros[dtype](Shape(2))
    weights.unsafe_set(0, 1)
    weights.unsafe_set(1, 2)
    dump_weighted_cross_entropy(weights)


def dump_weighted_cross_entropy[dtype: DType, weight_origin: ImmOrigin](
    ref[weight_origin] weights: NDArray[dtype],
) raises:
    var y = zeros[dtype](Shape(2, 2))
    var prediction = zeros[dtype](Shape(2, 2))
    var delta = zeros[dtype](Shape(2, 2))
    y.unsafe_set(0, 1)
    y.unsafe_set(3, 1)
    prediction.unsafe_set(0, 0.125)
    prediction.unsafe_set(1, 0.875)
    prediction.unsafe_set(2, 0.75)
    prediction.unsafe_set(3, 0.25)
    var sample_weight: Optional[ImmPointer[NDArray[dtype], weight_origin]] = Pointer(to=weights)
    print(_loss_and_delta(prediction, y, sample_weight, 3, "log_loss", delta))
    print(_loss_and_delta(prediction, y, sample_weight, 3, "binary_log_loss", delta))
    for i in range(delta.size):
        print(Float64(delta.unsafe_get(i)))


def dump_binary_loss_reductions[dtype: DType]() raises:
    comptime near_zero = 1.1920928955078125e-7 if dtype == DType.float32 else 2.220446049250313e-16
    var sizes: List[Int] = [7, 8, 127, 128, 129, 173]
    for rows in sizes:
        var y = zeros[dtype](Shape(rows, 1))
        var prediction = zeros[dtype](Shape(rows, 1))
        var delta = zeros[dtype](Shape(rows, 1))
        var weights = zeros[dtype](Shape(rows))
        var weight_sum = 0
        for row in range(rows):
            prediction.unsafe_set(row, 0.5 if row % 8 == 0 else Scalar[dtype](near_zero))
            var weight = 1 + row % 2
            weights.unsafe_set(row, Scalar[dtype](weight))
            weight_sum += weight
        var no_weights: Optional[ImmPointer[NDArray[dtype], ImmStaticOrigin]] = None
        print(_loss_and_delta(prediction, y, no_weights, Float64(rows), "binary_log_loss", delta))
        dump_weighted_loss(prediction, y, weights, Float64(weight_sum), "binary_log_loss", delta)


def dump_boolean_binary_loss() raises:
    var shapes: List[Tuple[Int, Int]] = [(7, 1), (8, 1), (129, 1), (129, 3), (17, 9)]
    for shape in shapes:
        var rows = shape[0]
        var width = shape[1]
        var y = zeros[DType.float32](Shape(rows, width))
        var prediction = zeros[DType.float32](Shape(rows, width))
        var delta = zeros[DType.float32](Shape(rows, width))
        var backing = zeros[DType.float32](Shape(rows + 2))
        for row in range(rows):
            backing.unsafe_set(rows - row, Float32(16777216 if row == 0 else 1))
            for column in range(width):
                var index = row * width + column
                y.unsafe_set(index, Float32((row + column) % 2))
                prediction.unsafe_set(index, Float32((row + 3 * column) % 17) / 16)
        var weights = backing.view_with_layout(Shape(rows), NDArrayStrides(-1), rows)
        var no_weights: Optional[ImmPointer[NDArray[DType.float32], ImmStaticOrigin]] = None
        print(_loss_and_delta[boolean_binary=True](
            prediction, y, no_weights, Float64(rows), "binary_log_loss", delta,
        ))
        dump_weighted_loss[boolean_binary=True](
            prediction, y, weights, Float64(rows), "binary_log_loss", delta,
        )
        for index in range(delta.size):
            print(Float64(delta.unsafe_get(index)))


def check_boolean_loss_zero_weight_sum() raises:
    var X = zeros[DType.float32](Shape(4, 1))
    var params = allocate[DType.float32](LayerLayout([1, 1]))
    var weights = zeros[DType.float32](Shape(4))
    weights.unsafe_set(0, 16777216)
    weights.unsafe_set(1, 1)
    weights.unsafe_set(2, -16777216)
    weights.unsafe_set(3, -1)
    # The Float32 reduction rounds to -1, but the loss sees a zero sum.
    with assert_raises(contains="nonzero sum in the loss dtype"):
        _ = loss_gradient(X, X, params, "identity", "logistic", "boolean_binary_log_loss", 0, weights)


def dump_weighted_loss[
    dtype: DType, weight_origin: ImmOrigin, boolean_binary: Bool = False,
](
    prediction: NDArray[dtype], y: NDArray[dtype],
    ref[weight_origin] weights: NDArray[dtype], weight_sum: Float64,
    loss: String, mut delta: NDArray[dtype],
) raises:
    var sample_weight: Optional[ImmPointer[NDArray[dtype], weight_origin]] = Pointer(to=weights)
    print(_loss_and_delta[boolean_binary=boolean_binary](
        prediction, y, sample_weight, weight_sum, loss, delta,
    ))


def dump_regression_loss_reductions[dtype: DType](losses: List[String]) raises:
    var shapes: List[Tuple[Int, Int]] = [(7, 1), (8, 1), (129, 1), (129, 3), (17, 9)]
    for shape in shapes:
        var rows = shape[0]
        var width = shape[1]
        var y = zeros[dtype](Shape(rows, width))
        var prediction = zeros[dtype](Shape(rows, width))
        var delta = zeros[dtype](Shape(rows, width))
        var weights = zeros[dtype](Shape(rows))
        var weight_sum = 0
        for row in range(rows):
            var weight = 1 + row % 2
            weights.unsafe_set(row, Scalar[dtype](weight))
            weight_sum += weight
            for j in range(width):
                var estimate = 94906266 if (row + j) % 8 == 0 else 1 + j % 3
                prediction.unsafe_set(row * width + j, Scalar[dtype](estimate))
        var no_weights: Optional[ImmPointer[NDArray[dtype], ImmStaticOrigin]] = None
        for loss in losses:
            print(_loss_and_delta(prediction, y, no_weights, Float64(rows), loss, delta))
            dump_weighted_loss(prediction, y, weights, Float64(weight_sum), loss, delta)


def dump_bias_gradients[dtype: DType](width: Int, hidden: Bool) raises:
    comptime large = 16777216 if dtype == DType.float32 else 9007199254740992
    var residuals: List[Scalar[dtype]] = [Scalar[dtype](large), 1, Scalar[dtype](-large), 1]
    var sizes: List[Int] = [7, 8, 127, 128, 129, 173]
    for rows in sizes:
        var X = zeros[dtype](Shape(rows, 1))
        var weights = zeros[dtype](Shape(rows))
        var y = zeros[dtype](Shape(rows, width))
        var units: List[Int] = [1, width, width] if hidden else [1, width]
        var params = allocate[dtype](LayerLayout(units))
        if hidden:
            # Backpropagate the output residuals through an identity matrix
            # to isolate the hidden bias reduction from matmul rounding.
            for j in range(width):
                params.coefs[1].unsafe_set(j * width + j, 1)
        for i in range(rows):
            weights.unsafe_set(i, Scalar[dtype](1 + i % 2))
            for j in range(width):
                y.unsafe_set(i * width + j, -residuals[(i + j) % 4])
        var result = loss_gradient(X, y, params, "identity", "identity", "squared_error")
        var weighted = loss_gradient(
            X, y, params, "identity", "identity", "squared_error", 0, weights,
        )
        for j in range(width):
            print(result[1].intercepts[0].unsafe_get(j))
        for j in range(width):
            print(weighted[1].intercepts[0].unsafe_get(j))


def dump_regularized_loss[dtype: DType](grouped: Bool) raises:
    comptime large = 4096 if dtype == DType.float32 else 134217728
    var units: List[Int] = [1, 3, 1] if grouped else [1, 1, 1, 1, 1]
    var params = allocate[dtype](LayerLayout(units))
    params.coefs[0].unsafe_set(0, Scalar[dtype](large))
    for layer in range(1, len(params.coefs)):
        for i in range(params.coefs[layer].size):
            params.coefs[layer].unsafe_set(i, 1)
    var X = zeros[dtype](Shape(3, 1))
    var y = zeros[dtype](Shape(3, 1))
    var weights = zeros[dtype](Shape(3))
    for row in range(3):
        y.unsafe_set(row, 1)
        weights.unsafe_set(row, Scalar[dtype](row + 2) / 2)
    var ordinary = loss_gradient(X, y, params, "identity", "identity", "squared_error", 0.03)
    var weighted = loss_gradient(X, y, params, "identity", "identity", "squared_error", 0.03, weights)
    print(ordinary[0], weighted[0])


def dump_float64_coefficient_norms() raises:
    var sizes: List[Int] = [15, 16, 17, 31, 32, 33, 173]
    for size in sizes:
        var X = zeros[DType.float64](Shape(2, size))
        var y = zeros[DType.float64](Shape(2, 1))
        var params = allocate[DType.float64](LayerLayout([size, 1]))
        var storage = zeros[DType.float64](Shape(2 * size))
        for i in range(size):
            var value = Float64(1) if i > 0 else Float64(134217728)
            params.coefs[0].unsafe_set(i, value)
            storage.unsafe_set(2 * (size - i) - 1, value)
        # Two samples and alpha=4 make the penalty equal to the squared norm.
        var dense = loss_gradient(
            X, y, params, "identity", "identity", "squared_error", alpha=4,
        )
        params.coefs[0] = storage.view_with_layout(
            Shape(size, 1), NDArrayStrides(-2, 1), 2 * size - 1,
        )
        var strided = loss_gradient(
            X, y, params, "identity", "identity", "squared_error", alpha=4,
        )
        # Subtract the exact leading square before printing to preserve low bits.
        comptime leading_square = Float64(18014398509481984)
        print(dense[0] - leading_square, strided[0] - leading_square)


def dump_float32_coefficient_norms() raises:
    var sizes: List[Int] = [7, 11, 31, 32, 33, 63, 64, 65, 173]
    var widths: List[Int] = [1, 3]
    for cols in widths:
        for rows in sizes:
            var X = zeros[DType.float32](Shape(2, rows))
            var y = zeros[DType.float32](Shape(2, cols))
            var params = allocate[DType.float32](LayerLayout([rows, cols]))
            var size = rows * cols
            var storage = zeros[DType.float32](Shape(2 * size))
            for i in range(size):
                var value = Float32(8192) if i == 0 else Float32(1) + Float32(i % 7) / 31
                params.coefs[0].unsafe_set(i, value)
                storage.unsafe_set(2 * (size - i) - 1, value)
            # Two samples and alpha=4 isolate the squared coefficient norm.
            var dense = loss_gradient(
                X, y, params, "identity", "identity", "squared_error", alpha=4,
            )
            params.coefs[0] = storage.view_with_layout(
                Shape(rows, cols), NDArrayStrides(-2 * cols, -2), 2 * size - 1,
            )
            var strided = loss_gradient(
                X, y, params, "identity", "identity", "squared_error", alpha=4,
            )
            print(dense[0], strided[0])


def dump_weight_normalization[dtype: DType]() raises:
    comptime large = 16777216.0 if dtype == DType.float32 else 9007199254740992.0
    var pattern: List[Scalar[dtype]] = [Scalar[dtype](large), 1, Scalar[dtype](-large), 1]
    var sizes: List[Int] = [7, 8, 127, 128, 129, 173]
    var strides: List[Int] = [1, -1]
    var params = allocate[dtype](LayerLayout([1, 1]))
    params.coefs[0].unsafe_set(0, 1)
    for rows in sizes:
        var X = zeros[dtype](Shape(rows, 1))
        var y = zeros[dtype](Shape(rows, 1))
        X.unsafe_set(1, 1)
        y.unsafe_set(1, 2)
        for stride in strides:
            var storage = zeros[dtype](Shape(rows + 2))
            var weights = storage.view_with_layout(
                Shape(rows), NDArrayStrides(stride), 1 if stride == 1 else rows,
            )
            for row in range(rows):
                weights.unsafe_set(row * stride, pattern[row % 4])
            if rows == 7:
                with assert_raises(contains="sample weights need a finite nonzero sum"):
                    _ = loss_gradient(X, y, params, "identity", "identity", "squared_error", 0.5, weights)
            else:
                var result = loss_gradient(
                    X, y, params, "identity", "identity", "squared_error", 0.5, weights,
                )
                var gradient = pack(result[1])
                print(result[0], gradient.unsafe_get(0), gradient.unsafe_get(1))


def dump_softmax_reductions[dtype: DType]() raises:
    comptime gap = 17 if dtype == DType.float32 else 37
    var widths: List[Int] = [7, 8, 127, 128, 129, 173]
    for width in widths:
        var logits = zeros[dtype](Shape(2, width))
        for j in range(width):
            logits.unsafe_set(j, 0 if j == 0 else Scalar[dtype](-gap))
            logits.unsafe_set(width + j, 4 if j == 1 else Scalar[dtype](4 - gap))
        _activate(logits, "softmax")
        print(Float64(logits.unsafe_get(0)), Float64(logits.unsafe_get(width + 1)))


def main() raises:
    check_errors_and_extremes[DType.float32]()
    check_errors_and_extremes[DType.float64]()
    var activations: List[String] = ["identity", "logistic", "tanh", "relu"]
    for hidden in activations:
        for kind in range(5):
            check[DType.float32](hidden, kind)
            check[DType.float64](hidden, kind)
    dump_logistic_tails[DType.float32]()
    dump_logistic_tails[DType.float64]()
    dump_logistic_grid[DType.float32](64, 8)
    dump_logistic_grid[DType.float64](1000, 127)
    dump_hidden_activation_edges[DType.float32]()
    dump_hidden_activation_edges[DType.float64]()
    dump_tanh[DType.float32](2000)
    dump_tanh[DType.float64](1000)
    dump_float32_exp()
    dump_float32_softmax()
    dump_poisson_loss_edges[DType.float32]()
    dump_poisson_loss_edges[DType.float64]()
    dump_cross_entropy_edges[DType.float32]()
    dump_cross_entropy_edges[DType.float64]()
    dump_binary_loss_reductions[DType.float32]()
    dump_binary_loss_reductions[DType.float64]()
    check_boolean_loss_zero_weight_sum()
    dump_boolean_binary_loss()
    for width in range(1, 4):
        dump_bias_gradients[DType.float64](width, False)
        dump_bias_gradients[DType.float32](width, False)
        dump_bias_gradients[DType.float64](width, True)
        dump_bias_gradients[DType.float32](width, True)
    dump_regression_loss_reductions[DType.float64](["squared_error", "poisson"])
    dump_regression_loss_reductions[DType.float32](["squared_error", "poisson"])
    var groupings: List[Bool] = [False, True]
    for grouped in groupings:
        dump_regularized_loss[DType.float32](grouped)
        dump_regularized_loss[DType.float64](grouped)
    dump_float64_coefficient_norms()
    dump_float32_coefficient_norms()
    dump_weight_normalization[DType.float32]()
    dump_weight_normalization[DType.float64]()
    dump_softmax_reductions[DType.float32]()
    dump_softmax_reductions[DType.float64]()
