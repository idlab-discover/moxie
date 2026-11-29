"""Dense MLP parameters, forward propagation and batch gradients.

Adapted from scikit-learn (BSD-3-Clause; see LICENSES).
"""
from numojo import NDArray, Shape, empty, transpose, zeros
from std.math import clamp, fma, inf, isfinite, isnan, nan, sqrt, tanh
from std.memory import bitcast
from std.sys import llvm_intrinsic
from moxie._dense import sum_axis2d
from moxie._random import RandomState
from moxie.neural_network._plumbing import LayerLayout, LayerTensors, validate_matrix


def allocate[dtype: DType](layout: LayerLayout) raises -> LayerTensors[dtype]:
    var coefs = List[NDArray[dtype]]()
    var intercepts = List[NDArray[dtype]]()
    for l in range(len(layout.units) - 1):
        coefs.append(zeros[dtype](Shape(layout.units[l], layout.units[l + 1])))
        intercepts.append(zeros[dtype](Shape(layout.units[l + 1])))
    return LayerTensors[dtype](layout, coefs, intercepts)


def validate_tensors[dtype: DType](params: LayerTensors[dtype]) raises:
    """Validate public mutable metadata before unsafe element access."""
    if len(params.coefs) == 0 or len(params.coefs) != len(params.intercepts):
        raise Error("ValueError: inconsistent tensor counts")
    for l in range(len(params.coefs)):
        if params.coefs[l].ndim != 2 or params.intercepts[l].ndim != 1:
            raise Error("ValueError: coefficient matrix and bias vector required")
        if params.coefs[l].shape[0] <= 0 or params.coefs[l].shape[1] <= 0:
            raise Error("ValueError: empty layer")
        if params.intercepts[l].shape[0] != params.coefs[l].shape[1]:
            raise Error("ValueError: bias width mismatch")
        if l > 0:
            if params.coefs[l - 1].shape[1] != params.coefs[l].shape[0]:
                raise Error("ValueError: disconnected layers")


def initialize[dtype: DType](mut params: LayerTensors[dtype], mut rng: RandomState, activation: String) raises:
    validate_tensors(params)
    _validate_hidden_activation(activation)
    var factor = Float64(6)
    if activation == "logistic":
        factor = 2
    for l in range(len(params.coefs)):
        var bound = sqrt(factor / Float64(params.coefs[l].shape[0] + params.coefs[l].shape[1]))
        for i in range(params.coefs[l].shape[0]):
            for j in range(params.coefs[l].shape[1]):
                var index = i * Int(params.coefs[l].strides[0]) + j * Int(params.coefs[l].strides[1])
                params.coefs[l].unsafe_set(index, rng.uniform(-bound, bound).cast[dtype]())
        for j in range(params.intercepts[l].shape[0]):
            params.intercepts[l].unsafe_set(j * Int(params.intercepts[l].strides[0]), rng.uniform(-bound, bound).cast[dtype]())


def parameter_count[dtype: DType](params: LayerTensors[dtype]) raises -> Int:
    validate_tensors(params)
    var count = 0
    for l in range(len(params.coefs)):
        count += params.coefs[l].shape[0] * params.coefs[l].shape[1] + params.intercepts[l].shape[0]
    return count


def pack[dtype: DType](params: LayerTensors[dtype]) raises -> NDArray[DType.float64]:
    """Return an independent Float64 vector: all coefficients, then biases."""
    var result = zeros[DType.float64](Shape(parameter_count(params)))
    _pack_into(params, result)
    return result^


def _pack_into[dtype: DType](params: LayerTensors[dtype], mut result: NDArray[DType.float64]) raises:
    """Write validated tensors to a contiguous, correctly sized vector."""
    var k = 0
    for l in range(len(params.coefs)):
        for i in range(params.coefs[l].shape[0]):
            for j in range(params.coefs[l].shape[1]):
                result.unsafe_set(k, Float64(params.coefs[l].unsafe_get(i * Int(params.coefs[l].strides[0]) + j * Int(params.coefs[l].strides[1]))))
                k += 1
    for l in range(len(params.intercepts)):
        for j in range(params.intercepts[l].shape[0]):
            result.unsafe_set(k, Float64(params.intercepts[l].unsafe_get(j * Int(params.intercepts[l].strides[0]))))
            k += 1


def unpack[dtype: DType](packed: NDArray[DType.float64], mut params: LayerTensors[dtype]) raises:
    """Validate the whole vector before mutating parameters; preserve layouts."""
    var count = parameter_count(params)
    if packed.ndim != 1:
        raise Error("ValueError: packed parameters must be rank one")
    if packed.shape[0] != count:
        raise Error("ValueError: packed parameter count mismatch")
    for k in range(count):
        var value = packed.unsafe_get(k * Int(packed.strides[0]))
        if not isfinite(value) or not isfinite(value.cast[dtype]()):
            raise Error("ValueError: nonfinite packed parameter or dtype overflow")
    var k = 0
    for l in range(len(params.coefs)):
        for i in range(params.coefs[l].shape[0]):
            for j in range(params.coefs[l].shape[1]):
                params.coefs[l].unsafe_set(i * Int(params.coefs[l].strides[0]) + j * Int(params.coefs[l].strides[1]), packed.unsafe_get(k * Int(packed.strides[0])).cast[dtype]())
                k += 1
    for l in range(len(params.intercepts)):
        for j in range(params.intercepts[l].shape[0]):
            params.intercepts[l].unsafe_set(j * Int(params.intercepts[l].strides[0]), packed.unsafe_get(k * Int(packed.strides[0])).cast[dtype]())
            k += 1


# The locked std.math exp/log lose Float64 precision on these objectives.
def _exp[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return llvm_intrinsic["llvm.exp", Scalar[dtype], has_side_effect=False](x)


def _array_exp[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    """Evaluate the exponential used by NumPy-backed activations."""
    comptime if dtype == DType.float32:
        # NumPy 2.5.3 x86 FMA path, BSD-3-Clause (shared/random/LICENSES/NumPy.txt).
        # Reduce to a small interval, where a rational approximation is accurate.
        if isnan(x):
            return x
        if x >= 88.72283935546875:
            return inf[dtype]()
        if x <= -103.97208404541015625:
            return 0
        var exponent = x * 1.4426950408889634
        exponent = (exponent + 12582912.0) - 12582912.0  # Round to nearest even.
        var reduced = fma(exponent, -0.693145752, x)
        reduced = fma(exponent, -0.00000142860677, reduced)
        var numerator = fma(Scalar[dtype](0.0005082762527590694), reduced, 0.006757896990527505)
        numerator = fma(numerator, reduced, 0.05114512081637298)
        numerator = fma(numerator, reduced, 0.24736154348955208)
        numerator = fma(numerator, reduced, 0.7257664613233124)
        numerator = fma(numerator, reduced, 1.0)
        var denominator = fma(Scalar[dtype](0.0215950937568583), reduced, -0.27423353904116675)
        denominator = fma(denominator, reduced, 1.0)
        # Float64 represents the full exponent range here. The scaling is exact
        # before rounding to Float32, including when the result is subnormal.
        var scale = bitcast[DType.float64](UInt64(Int(exponent) + 1023) << 52)
        return Scalar[dtype](Float64(numerator / denominator) * scale)
    else:
        return _exp(x)


def _log[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return llvm_intrinsic["llvm.log", Scalar[dtype], has_side_effect=False](x)


def _xlogy[dtype: DType](x: Scalar[dtype], y: Scalar[dtype]) -> Scalar[dtype]:
    return 0 if x == 0 and not isnan(y) else x * _log(y)


def _validate_hidden_activation(activation: String) raises:
    if activation not in ("identity", "logistic", "tanh", "relu"):
        raise Error("ValueError: unsupported hidden activation")


def _validate_forward[dtype: DType](
    X: NDArray[dtype], params: LayerTensors[dtype], hidden_activation: String,
) raises:
    validate_tensors(params)
    validate_matrix(X)
    _validate_hidden_activation(hidden_activation)
    if X.shape[1] != params.coefs[0].shape[0]:
        raise Error("ValueError: input width differs from the first layer")


def _activate_tanh_float32[dtype: DType](mut values: NDArray[dtype]):
    comptime assert dtype == DType.float32
    # Port of NumPy 2.5.3's Float32 native-FMA tanh (see THIRD_PARTY_NOTICES).
    # Degree-six coefficients in descending order, then the interval center.
    var table: InlineArray[UInt32, 248] = [
        0xbc0e2f66, 0x3e0910e9, 0xb76dd6b9, 0xbeaaaaa5, 0xb0343c7b, 0x3f800000, 0x0, 0x0,
        0x460bda12, 0x43761143, 0xbe1c276d, 0xbeab0612, 0xbd6ee69d, 0x3f7f1f84, 0x3d6fb9c9, 0x3d700000,
        0x43d638ef, 0x4165ecdc, 0x3c1dcf2f, 0xbea7f01f, 0xbd8f0da7, 0x3f7ebd11, 0x3d8fc35f, 0x3d900000,
        0xc3e11c3e, 0xc190f756, 0x3dc1a78d, 0xbea4e120, 0xbdae477d, 0x3f7e1e5f, 0x3daf9169, 0x3db00000,
        0xc2baa4e9, 0xc08c097d, 0x3d96f985, 0xbea387b7, 0xbdcd2a1f, 0x3f7d609f, 0x3dcf49ab, 0x3dd00000,
        0xc249da2d, 0xc02ba813, 0x3da2b61b, 0xbea15962, 0xbdeba80d, 0x3f7c842d, 0x3deee849, 0x3df00000,
        0xc1859b82, 0xbf7f6bda, 0x3dc13397, 0xbe9d57f7, 0xbe0c443b, 0x3f7b00e5, 0x3e0f0ee8, 0x3e100000,
        0x40dd5b57, 0x3f2b1dc0, 0x3dd2f670, 0xbe976b5a, 0xbe293cf3, 0x3f789580, 0x3e2e4984, 0x3e300000,
        0x40494640, 0x3ece105d, 0x3df48a0a, 0xbe90230d, 0xbe44f282, 0x3f75b8ad, 0x3e4d2f8e, 0x3e500000,
        0x40c730a8, 0x3f426a94, 0x3e06c5a8, 0xbe880dff, 0xbe5f3651, 0x3f726fd9, 0x3e6bb32e, 0x3e700000,
        0xbf0f160e, 0xbadb0dc4, 0x3e1a3aba, 0xbe7479b3, 0xbe81c7c0, 0x3f6cc59b, 0x3e8c51cd, 0x3e900000,
        0x3e30e76f, 0x3da43b17, 0x3e27c405, 0xbe4c3d88, 0xbe96d7ca, 0x3f63fb92, 0x3ea96163, 0x3eb00000,
        0xbea81387, 0xbd51ab88, 0x3e2e78d0, 0xbe212482, 0xbea7fb8e, 0x3f59ff97, 0x3ec543f1, 0x3ed00000,
        0xbdb26a1c, 0xbcaea23d, 0x3e2c3e44, 0xbdeb8cba, 0xbeb50e9e, 0x3f4f11d7, 0x3edfd735, 0x3ef00000,
        0xbd351e57, 0xbd3b6d8d, 0x3e1d3097, 0xbd5e78ad, 0xbec12efe, 0x3f3d7573, 0x3f028438, 0x3f100000,
        0xbb4c01a0, 0xbd6caaad, 0x3df4a8f4, 0x3c6b5e6e, 0xbec4be92, 0x3f24f360, 0x3f18abf0, 0x3f300000,
        0x3c1d7bfb, 0xbd795bed, 0x3da38508, 0x3d839143, 0xbebce070, 0x3f0cbfe7, 0x3f2bc480, 0x3f500000,
        0x3c722cd1, 0xbd5fddda, 0x3d31416a, 0x3dc21ee1, 0xbead510e, 0x3eec1a69, 0x3f3bec1c, 0x3f700000,
        0x3c973f1c, 0xbd038f3b, 0x3b562657, 0x3de347af, 0xbe8ef7d6, 0x3eb0a801, 0x3f4f2e5b, 0x3f900000,
        0x3c33a31b, 0xbc1cad63, 0xbcaeeac9, 0x3dcbec96, 0xbe4b8704, 0x3e6753a2, 0x3f613c53, 0x3fb00000,
        0x3b862ef4, 0x3abb4766, 0xbcce9419, 0x3d99ef2d, 0xbe083237, 0x3e132f1a, 0x3f6ce37d, 0x3fd00000,
        0x3a27b3d0, 0x3b95f10b, 0xbcaaeac4, 0x3d542ea1, 0xbdaf7449, 0x3db7e7d3, 0x3f743c4f, 0x3ff00000,
        0xba3b5907, 0x3b825873, 0xbc49e7d0, 0x3cdde701, 0xbd2e1ec4, 0x3d320845, 0x3f7a5feb, 0x40100000,
        0xba0efc22, 0x3afaea66, 0xbba71ddd, 0x3c2cca67, 0xbc83bf06, 0x3c84d3d4, 0x3f7dea85, 0x40300000,
        0xb97f9f0f, 0x3a49f878, 0xbb003b0e, 0x3b81cb27, 0xbbc3e0b5, 0x3bc477b7, 0x3f7f3b3d, 0x40500000,
        0xb8c8af50, 0x39996bf3, 0xba3f9a05, 0x3ac073a1, 0xbb10aadc, 0x3b10d3da, 0x3f7fb78c, 0x40700000,
        0xb7bdddfb, 0x388f3e6c, 0xb92c08a7, 0x39ac3032, 0xba0157db, 0x3a01601e, 0x3f7fefd4, 0x40900000,
        0xb64f2950, 0x371bb0e3, 0xb7ba9232, 0x383a94d9, 0xb88c18f2, 0x388c1a3b, 0x3f7ffdd0, 0x40b00000,
        0xb4e085b1, 0x35a8a5e6, 0xb64a0b0f, 0x36ca081d, 0xb717b096, 0x3717b0da, 0x3f7fffb4, 0x40d00000,
        0xb3731dfa, 0x34369b17, 0xb4dac169, 0x355abd4c, 0xb5a43bae, 0x35a43bce, 0x3f7ffff6, 0x40f00000,
        0xb15a1f04, 0x322487b0, 0xb2ab78ac, 0x332b3cb6, 0xb383012c, 0x338306c6, 0x3f7fffff, 0x41100000,
    ]
    for i in range(values.size):
        var value = values.unsafe_get(i).cast[DType.float32]()
        if isnan(value):
            values.unsafe_set(i, nan[dtype]())
            continue
        var bits = bitcast[DType.uint32](value)
        var sign = bits & 0x80000000
        var magnitude = bits & 0x7fffffff
        # The exponent and two leading fraction bits locate the interval.
        var interval_bits = Int(magnitude & 0x7fe00000)
        var interval = max(interval_bits - 0x3d400000, 0) >> 21
        if interval >= 31:
            values.unsafe_set(i, bitcast[dtype](UInt32(0x3f800000) | sign))
            continue
        var offset = interval * 8
        var center = bitcast[DType.float32](table[offset + 7])
        var residual = bitcast[DType.float32](magnitude) - center
        var result = bitcast[DType.float32](table[offset])
        for coefficient in range(1, 7):
            result = fma(
                result, residual, bitcast[DType.float32](table[offset + coefficient]),
            )
        values.unsafe_set(i, bitcast[dtype](bitcast[DType.uint32](result) | sign))


def _activate[dtype: DType](
    mut values: NDArray[dtype], activation: String,
) raises:
    comptime assert dtype.is_floating_point()
    if activation == "identity":
        return
    comptime if dtype == DType.float32:
        if activation == "tanh":
            _activate_tanh_float32(values)
            return
    var width = values.shape[1]
    if activation == "softmax":
        for row in range(values.shape[0]):
            var start = row * width
            var largest = values.unsafe_get(start)
            for j in range(1, width):
                largest = max(largest, values.unsafe_get(start + j))
            for j in range(width):
                var value = _array_exp(values.unsafe_get(start + j) - largest)
                values.unsafe_set(start + j, value)
            var total = _sum_contiguous(values, start, width)
            for j in range(width):
                values.unsafe_set(start + j, values.unsafe_get(start + j) / total)
        return

    for i in range(values.size):
        var x = values.unsafe_get(i)
        if activation == "logistic":
            # Match SciPy expit: evaluate the reciprocal in the working dtype,
            # including zero when exp(-x) overflows.
            values.unsafe_set(i, 1 / (1 + _exp(-x)))
        elif activation == "tanh":
            comptime if dtype == DType.float64:
                # Use the CPU libm operation for Float64 activation precision.
                values.unsafe_set(
                    i, llvm_intrinsic["llvm.tanh", Scalar[dtype], has_side_effect=False](x),
                )
            else:
                values.unsafe_set(i, tanh(x))
        elif activation == "relu":
            values.unsafe_set(i, 0 if x <= 0 else x)
        else:
            values.unsafe_set(i, _array_exp(x))


def _layer[dtype: DType](
    X: NDArray[dtype], coefs: NDArray[dtype], intercepts: NDArray[dtype],
    activation: String,
) raises -> NDArray[dtype]:
    var result = X @ coefs
    var width = result.shape[1]
    var bias_stride = Int(intercepts.strides[0])
    for row in range(result.shape[0]):
        for j in range(width):
            var index = row * width + j
            result.unsafe_set(index, result.unsafe_get(index) + intercepts.unsafe_get(j * bias_stride))
    _activate(result, activation)
    return result^


def forward[dtype: DType](
    X: NDArray[dtype], params: LayerTensors[dtype], hidden_activation: String,
    output_activation: String,
) raises -> NDArray[dtype]:
    """Return the final activation without retaining earlier layers."""
    _validate_forward(X, params, hidden_activation)
    if output_activation not in ("identity", "logistic", "softmax", "exp"):
        raise Error("ValueError: unsupported output activation")
    var last = len(params.coefs) - 1
    var output = _layer(
        X, params.coefs[0], params.intercepts[0],
        output_activation if last == 0 else hidden_activation,
    )
    for layer in range(1, last + 1):
        output = _layer(
            output, params.coefs[layer], params.intercepts[layer],
            output_activation if layer == last else hidden_activation,
        )
    return output^


def _weight_sum[dtype: DType, weight_origin: ImmOrigin, batch_objective: Bool = False](
    sample_weight: Optional[ImmPointer[NDArray[dtype], weight_origin]], rows: Int,
) raises -> Float64:
    if not sample_weight:
        return Float64(rows)
    ref weights = sample_weight.value()[]
    if weights.ndim != 1 or weights.shape[0] != rows:
        raise Error("ValueError: sample weights must be a vector with one entry per row")
    var stride = Int(weights.strides[0])
    var total: Float64 = 0
    for i in range(rows):
        var weight = weights.unsafe_get(i * stride)
        if not isfinite(weight):
            raise Error("ValueError: sample weights must be finite")
        comptime if not batch_objective:
            total += Float64(weight)
    comptime if batch_objective:
        # sklearn compacts weights before fit and sums them in their dtype.
        if stride == 1:
            total = Float64(_sum_contiguous(weights, 0, rows))
        else:
            var contiguous = weights.contiguous()
            total = Float64(_sum_contiguous(contiguous, 0, rows))
    if total == 0 or not isfinite(total):
        raise Error("ValueError: sample weights need a finite nonzero sum")
    return total


def _loss_and_delta[
    dtype: DType, weight_origin: ImmOrigin, boolean_binary: Bool = False,
](
    prediction: NDArray[dtype], y: NDArray[dtype],
    sample_weight: Optional[ImmPointer[NDArray[dtype], weight_origin]],
    normalizer: Float64, loss: String,
    mut delta: NDArray[dtype],
) raises -> Float64:
    comptime assert dtype.is_floating_point()
    comptime loss_dtype = DType.float64 if boolean_binary else dtype
    var width = prediction.shape[1]
    var cross_entropy = loss == "log_loss" or loss == "binary_log_loss"
    # For a single output NumPy reduces along the contiguous sample axis.
    var rows = prediction.shape[0]
    var pairwise = width == 1 and rows >= 8
    var terms: Optional[NDArray[loss_dtype]] = (
        empty[loss_dtype](Shape(rows)) if pairwise else None
    )
    var column_sums = zeros[loss_dtype](Shape(width))
    # sklearn clips probabilities at machine epsilon in the reported loss.
    comptime epsilon = 1.1920928955078125e-7 if dtype == DType.float32 else 2.220446049250313e-16
    for row in range(rows):
        var weight = SIMD[dtype, 1](1)
        if sample_weight:
            ref weights = sample_weight.value()[]
            weight = weights.unsafe_get(row * Int(weights.strides[0]))
        for j in range(width):
            var index = row * width + j
            var target = y.unsafe_get(row * Int(y.strides[0]) + j * Int(y.strides[1]))
            var estimate = prediction.unsafe_get(index)
            var residual = estimate - target
            delta.unsafe_set(index, residual * weight)
            var contribution: Scalar[loss_dtype]
            if loss == "squared_error":
                contribution = (residual * residual).cast[loss_dtype]()
            elif loss == "poisson":
                if target < 0:
                    raise Error("ValueError: Poisson targets must be nonnegative")
                contribution = ((_xlogy(target, target / estimate) - target) + estimate).cast[loss_dtype]()
            else:
                var p = estimate
                if not isnan(p):
                    p = clamp(p, Scalar[dtype](epsilon), Scalar[dtype](1 - epsilon))
                contribution = _xlogy(target, p).cast[loss_dtype]()
                if loss == "binary_log_loss":
                    # sklearn's 1 - boolean target is Int64. SciPy promotes
                    # that xlogy term after the probability complement rounds.
                    contribution += _xlogy(
                        (1 - target).cast[loss_dtype](), (1 - p).cast[loss_dtype](),
                    )
            var weighted = weight.cast[loss_dtype]() * contribution
            if terms:
                terms.value().unsafe_set(row, weighted)
            else:
                column_sums.unsafe_set(j, column_sums.unsafe_get(j) + weighted)
    if terms:
        column_sums.unsafe_set(0, Scalar[loss_dtype](0) + _sum_contiguous(terms.value(), 0, rows))
    var divisor = normalizer.cast[loss_dtype]()
    comptime if boolean_binary:
        if sample_weight:
            ref weights = sample_weight.value()[]
            var promoted = empty[loss_dtype](Shape(rows))
            for row in range(rows):
                promoted.unsafe_set(
                    row, weights.unsafe_get(row * Int(weights.strides[0])).cast[loss_dtype](),
                )
            divisor = Scalar[loss_dtype](0) + _sum_contiguous(promoted, 0, rows)
            if divisor == 0:
                raise Error("ValueError: sample weights need a nonzero sum in the loss dtype")
    for j in range(width):
        column_sums.unsafe_set(j, column_sums.unsafe_get(j) / divisor)
    var mean_sum = Scalar[loss_dtype](0) + _sum_contiguous(column_sums, 0, width)
    # sklearn averages the squared loss across outputs, but uses the
    # unscaled residual for its gradient even in multioutput regression.
    if loss == "squared_error":
        return Float64(0.5 * (mean_sum / Scalar[loss_dtype](width)))
    return -Float64(mean_sum) if cross_entropy else Float64(mean_sum)


def _hidden_derivative[dtype: DType](
    mut delta: NDArray[dtype], activated: NDArray[dtype], activation: String,
):
    if activation == "identity":
        return
    for i in range(delta.size):
        var value = activated.unsafe_get(i)
        if activation == "logistic":
            # sklearn multiplies the backpropagated error before the second factor.
            var scaled_delta = delta.unsafe_get(i) * value
            delta.unsafe_set(i, scaled_delta * (1 - value))
        elif activation == "tanh":
            delta.unsafe_set(i, delta.unsafe_get(i) * (1 - value * value))
        elif value == 0:
            # Assign zero even if the incoming error is infinite or NaN.
            delta.unsafe_set(i, 0)


def _sum_contiguous[dtype: DType](
    values: NDArray[dtype], start: Int, count: Int,
) -> Scalar[dtype]:
    # NumPy 2.5.3 loops_utils.h.src, BSD-3-Clause (shared/random/LICENSES/NumPy.txt).
    # The eight lanes preserve the reference's addition order within each leaf.
    if count > 128:
        var midpoint = (count // 16) * 8
        return _sum_contiguous(values, start, midpoint) + _sum_contiguous(
            values, start + midpoint, count - midpoint,
        )
    var total = Scalar[dtype](-0.0)
    var offset = 0
    if count >= 8:
        var lanes = values.unsafe_load[width=8](start)
        var end = count - count % 8
        offset = 8
        while offset < end:
            lanes += values.unsafe_load[width=8](start + offset)
            offset += 8
        total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + (
            (lanes[4] + lanes[5]) + (lanes[6] + lanes[7])
        )
    while offset < count:
        total += values.unsafe_get(start + offset)
        offset += 1
    return total


def _coefficient_norm[dtype: DType, //](
    coefs: NDArray[dtype],
) raises -> Scalar[dtype]:
    # Follow the pinned oracle's OpenBLAS dot order (see notices).
    comptime block_size = 32 if dtype == DType.float32 else 16
    var contiguous = coefs.is_c_contiguous()
    var cols = coefs.shape[1]
    var row_stride = Int(coefs.strides[0])
    var col_stride = Int(coefs.strides[1])

    def coefficient(index: Int) {
        imm coefs, imm contiguous, imm cols, imm row_stride, imm col_stride,
    } -> Scalar[dtype]:
        if contiguous:
            return coefs.unsafe_get(index)
        return coefs.unsafe_get(index // cols * row_stride + index % cols * col_stride)

    var lanes = SIMD[dtype, block_size](0)
    var tail = coefs.size - coefs.size % block_size
    for start in range(0, tail, block_size):
        var values: SIMD[dtype, block_size]
        if contiguous:
            values = coefs.unsafe_load[width=block_size](start)
        else:
            values = 0
            for lane in range(block_size):
                values[lane] = coefficient(start + lane)
        lanes = fma(values, values, lanes)
    var total = Scalar[dtype](0)
    comptime if dtype == DType.float32:
        # Fold each eight-lane group to four before combining groups.
        var folded = SIMD[dtype, 4](0)
        comptime for i in range(4):
            folded[i] = ((lanes[i] + lanes[i + 4]) + (lanes[i + 8] + lanes[i + 12])) + (
                (lanes[i + 16] + lanes[i + 20]) + (lanes[i + 24] + lanes[i + 28])
            )
        total = (folded[0] + folded[1]) + (folded[2] + folded[3])
        # Each tail product rounds to Float32 before the Float64 sum.
        var tail_sum = Float64(0)
        for index in range(tail, coefs.size):
            var value = coefficient(index)
            tail_sum += Float64(value * value)
        return (tail_sum + Float64(total)).cast[dtype]()
    if tail > 0:
        var even = ((lanes[0] + lanes[2]) + (lanes[4] + lanes[6])) + (
            (lanes[8] + lanes[10]) + (lanes[12] + lanes[14])
        )
        var odd = ((lanes[1] + lanes[3]) + (lanes[5] + lanes[7])) + (
            (lanes[9] + lanes[11]) + (lanes[13] + lanes[15])
        )
        total = even + odd
    for index in range(tail, coefs.size):
        var value = coefficient(index)
        total += value * value
    return total


def loss_gradient[dtype: DType, x_origin: ImmOrigin](
    ref[x_origin] X: NDArray[dtype], y: NDArray[dtype],
    params: LayerTensors[dtype], hidden_activation: String,
    output_activation: String, loss: String, alpha: Float64 = 0.0,
) raises -> Tuple[Float64, LayerTensors[dtype]]:
    """Return the unweighted batch loss and gradients on encoded targets."""
    var weights: Optional[ImmPointer[NDArray[dtype], x_origin]] = None
    return _loss_gradient(X, y, params, hidden_activation, output_activation, loss, alpha, weights)


def loss_gradient[dtype: DType, weight_origin: ImmOrigin](
    X: NDArray[dtype], y: NDArray[dtype], params: LayerTensors[dtype],
    hidden_activation: String, output_activation: String, loss: String,
    alpha: Float64, ref[weight_origin] sample_weight: NDArray[dtype],
) raises -> Tuple[Float64, LayerTensors[dtype]]:
    """Return the sample-weighted batch loss and gradients on encoded targets."""
    var weights: Optional[ImmPointer[NDArray[dtype], weight_origin]] = Pointer(to=sample_weight)
    return _loss_gradient(X, y, params, hidden_activation, output_activation, loss, alpha, weights)


def _loss_gradient[
    dtype: DType, weight_origin: ImmOrigin, widen_hidden_bias: Bool = False,
](
    X: NDArray[dtype], y: NDArray[dtype], params: LayerTensors[dtype],
    hidden_activation: String, output_activation: String, loss: String,
    alpha: Float64, sample_weight: Optional[ImmPointer[NDArray[dtype], weight_origin]],
    *, training_weight_sum: Optional[Float64] = None,
) raises -> Tuple[Float64, LayerTensors[dtype]]:
    _validate_forward(X, params, hidden_activation)
    validate_matrix(y)
    var last = len(params.coefs) - 1
    if y.shape[0] != X.shape[0] or y.shape[1] != params.coefs[last].shape[1]:
        raise Error("ValueError: target shape differs from the network output shape")
    if (loss, output_activation) not in (
        ("squared_error", "identity"), ("poisson", "exp"),
        ("binary_log_loss", "logistic"), ("boolean_binary_log_loss", "logistic"),
        ("log_loss", "softmax"),
    ):
        raise Error("ValueError: unsupported loss and output activation pair")
    if output_activation == "softmax" and y.shape[1] < 2:
        raise Error("ValueError: categorical targets require at least two columns")
    if not isfinite(alpha) or alpha < 0:
        raise Error("ValueError: alpha must be finite and nonnegative")
    var loss_weight_sum = _weight_sum[batch_objective=True](sample_weight, X.shape[0])
    var normalizer = training_weight_sum.or_else(loss_weight_sum)

    var activations = List[NDArray[dtype]]()
    activations.append(_layer(
        X, params.coefs[0], params.intercepts[0],
        output_activation if last == 0 else hidden_activation,
    ))
    for layer in range(1, last + 1):
        var activated = _layer(
            activations[layer - 1], params.coefs[layer], params.intercepts[layer],
            output_activation if layer == last else hidden_activation,
        )
        activations.append(activated^)

    var delta = zeros[dtype](y.shape)
    var objective: Float64
    if loss == "boolean_binary_log_loss":
        objective = _loss_and_delta[boolean_binary=dtype == DType.float32](
            activations[last], y, sample_weight, loss_weight_sum, "binary_log_loss", delta,
        )
    else:
        objective = _loss_and_delta(
            activations[last], y, sample_weight, loss_weight_sum, loss, delta,
        )
    var units = List[Int]()
    units.append(X.shape[1])
    for coefs in params.coefs:
        units.append(coefs.shape[1])
    var gradients = allocate[dtype](LayerLayout(units))
    var layer_norms = List[Scalar[dtype]](capacity=len(params.coefs))
    for layer in range(last, -1, -1):
        ref coefs = params.coefs[layer]
        var input_transposed = transpose(X) if layer == 0 else transpose(activations[layer - 1])
        var grad = input_transposed @ delta
        layer_norms.append(_coefficient_norm(coefs))
        for i in range(coefs.shape[0]):
            for j in range(coefs.shape[1]):
                var value = coefs.unsafe_get(i * Int(coefs.strides[0]) + j * Int(coefs.strides[1]))
                var index = i * coefs.shape[1] + j
                var numerator = grad.unsafe_get(index) + alpha.cast[dtype]() * value
                grad.unsafe_set(index, (Float64(numerator) / normalizer).cast[dtype]())
        gradients.coefs[layer] = grad^

        ref bias_grad = gradients.intercepts[layer]
        var width = delta.shape[1]
        if width == 1:
            var total = Scalar[dtype](0) + _sum_contiguous(delta, 0, delta.shape[0])
            bias_grad.unsafe_set(0, total / normalizer.cast[dtype]())
        elif widen_hidden_bias and layer < last:
            var hidden_bias_grad = sum_axis2d(delta, 0)
            for j in range(width):
                hidden_bias_grad.unsafe_set(
                    j, (Float64(hidden_bias_grad.unsafe_get(j)) / normalizer).cast[dtype](),
                )
            bias_grad = hidden_bias_grad^
        else:
            # Both output and hidden deltas are row-major. NumPy reduces
            # each strided column in sample order in the delta dtype.
            for row in range(delta.shape[0]):
                for j in range(width):
                    bias_grad.unsafe_set(j, bias_grad.unsafe_get(j) + delta.unsafe_get(row * width + j))
            for j in range(width):
                bias_grad.unsafe_set(j, bias_grad.unsafe_get(j) / normalizer.cast[dtype]())
        if layer > 0:
            delta = delta @ transpose(coefs)
            _hidden_derivative(delta, activations[layer - 1], hidden_activation)
    # Backprop visits the layers in reverse, so reverse the stored norms
    # when accumulating the loss in network order.
    var total: Scalar[dtype] = 0
    for layer in range(last, -1, -1):
        total += layer_norms[layer]
    var penalty = (0.5 * alpha).cast[dtype]() * total / normalizer.cast[dtype]()
    if loss == "boolean_binary_log_loss":
        return (objective + Float64(penalty), gradients^)
    return (Float64(objective.cast[dtype]() + penalty), gradients^)
