"""Compare native dense batches with pinned sklearn forward and backprop."""
import ast
from itertools import chain
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import numpy as np

try:
    from threadpoolctl import threadpool_info
except ImportError:
    # The engine-only environment can validate the native order without BLAS introspection.
    def threadpool_info():
        return []

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT.parents[4] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
MODULE = ORACLE / "sklearn/neural_network/_multilayer_perceptron.py"
BASE = MODULE.with_name("_base.py")


def reference_functions(*additional_methods):
    assert subprocess.check_output(
        ["git", "-C", str(ORACLE), "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    assert not subprocess.check_output(
        ["git", "-C", str(ORACLE), "status", "--porcelain", "--", str(MODULE), str(BASE)],
        text=True,
    ).strip()
    tree = ast.parse(MODULE.read_text())
    estimator = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BaseMultilayerPerceptron"
    )
    names = {"_init_coef", "_forward_pass", "_compute_loss_grad", "_backprop", *additional_methods}
    methods = [
        node for node in estimator.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    pack = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_pack"
    )
    namespace = runpy.run_path(str(BASE))
    # The dense branch of safe_sparse_dot is the NumPy matrix product.
    namespace.update(chain=chain, safe_sparse_dot=np.matmul)
    exec(compile(ast.Module(body=[*methods, pack], type_ignores=[]), str(MODULE), "exec"), namespace)
    return namespace


def expected_case(reference, hidden, kind, dtype):
    width, output, loss = [
        (1, "identity", "squared_error"),
        (2, "logistic", "log_loss"),
        (3, "softmax", "log_loss"),
        (2, "exp", "poisson"),
        (2, "identity", "squared_error"),
    ][kind]
    units = [2, 3, 2, width]
    X = np.fromfunction(lambda i, j: (2 * i - 3 * j - 2) / 4, (4, 2)).astype(dtype)
    y = np.fromfunction(lambda i, j: (i + j) / 4, (4, width)).astype(dtype)
    if kind == 1:
        y = np.fromfunction(lambda i, j: (i + j) % 2, (4, width)).astype(dtype)
    elif kind == 2:
        y = np.eye(width, dtype=dtype)[np.arange(4) % width]

    model = SimpleNamespace(
        activation=hidden, out_activation_=output, loss=loss,
        n_layers_=len(units), _random_state=np.random.RandomState(42),
    )
    for name in ("_forward_pass", "_compute_loss_grad"):
        setattr(model, name, reference[name].__get__(model))
    model.coefs_, model.intercepts_ = zip(*[
        reference["_init_coef"](model, n_in, n_out, dtype)
        for n_in, n_out in zip(units, units[1:])
    ])
    count = len(units) - 1
    yield model._forward_pass([X] + [None] * count)[-1].ravel()
    for model.alpha, weights in [(0.17, np.array([-1, 0, 2, 3], dtype=dtype)), (0.0, None)]:
        loss_value, coefs, biases = reference["_backprop"](
            model, X, y, weights, [X] + [None] * count,
            [None] * count, [None] * count, [None] * count,
        )
        yield [loss_value]
        yield reference["_pack"](coefs, biases)


def expected_bias_gradients(reference, rows, width, dtype):
    exponent = 24 if dtype == np.float32 else 53
    large = 2**exponent
    residuals = np.array([large, 1, -large, 1], dtype=dtype)
    row = np.arange(rows)
    delta = residuals[(row[:, None] + np.arange(width)) % 4]
    weights = (1 + row % 2).astype(dtype)
    X = np.zeros((rows, 1), dtype=dtype)
    model = SimpleNamespace(alpha=0, coefs_=[np.zeros((1, width), dtype=dtype)])
    biases = []
    for deltas, divisor in ((delta, rows), (delta * weights[:, None], weights.sum())):
        intercept_grads = [None]
        reference["_compute_loss_grad"](model, 0, divisor, [X], [deltas], [None], intercept_grads)
        biases.extend(intercept_grads[0])
    return biases


def expected_regularized_loss(reference, dtype, grouped, weights):
    X = np.zeros((3, 1), dtype=dtype)
    y = np.ones_like(X)
    large = 4096 if dtype == np.float32 else 134217728
    coefficients = ([[large, 0, 0]], [[1], [1], [1]]) if grouped else (
        [[large]], [[1]], [[1]], [[1]],
    )
    coefs = [np.array(layer, dtype=dtype) for layer in coefficients]
    n_layers = len(coefs) + 1
    model = SimpleNamespace(
        activation="identity", out_activation_="identity", loss="squared_error",
        n_layers_=n_layers, alpha=0.03, coefs_=coefs,
        intercepts_=[np.zeros(layer.shape[1], dtype=dtype) for layer in coefs],
    )
    for name in ("_forward_pass", "_compute_loss_grad"):
        setattr(model, name, reference[name].__get__(model))
    loss, _, _ = reference["_backprop"](
        model, X, y, weights, [X] + [None] * len(coefs),
        [None] * len(coefs), [None] * len(coefs), [None] * len(coefs),
    )
    return loss


def expected_weighted_batch(reference, dtype, weights):
    X = np.zeros((len(weights), 1), dtype=dtype)
    y = np.zeros_like(X)
    X[1, 0] = 1
    y[1, 0] = 2
    model = SimpleNamespace(
        activation="identity", out_activation_="identity", loss="squared_error",
        n_layers_=2, alpha=0.5, coefs_=[np.ones((1, 1), dtype=dtype)],
        intercepts_=[np.zeros(1, dtype=dtype)],
    )
    for name in ("_forward_pass", "_compute_loss_grad"):
        setattr(model, name, reference[name].__get__(model))
    loss, coefs, biases = reference["_backprop"](
        model, X, y, weights, [X, None], [None], [None], [None],
    )
    return [float(loss), *reference["_pack"](coefs, biases)]


def main():
    actual = np.fromstring(
        subprocess.check_output([str(ROOT / "builds/objective_dump")], text=True), sep="\n"
    )
    reference = reference_functions()
    offset = 0
    for hidden in ("identity", "logistic", "tanh", "relu"):
        for kind in range(5):
            for dtype in (np.float32, np.float64):
                tolerance = 3e-6 if dtype == np.float32 else 2e-12
                for block, expected in enumerate(expected_case(reference, hidden, kind, dtype)):
                    end = offset + len(expected)
                    np.testing.assert_allclose(
                        actual[offset:end], expected, rtol=tolerance, atol=tolerance,
                        err_msg=f"{hidden=}, {kind=}, {dtype=}, {block=}",
                    )
                    offset = end
    for dtype, overflow, finite, tolerance in [
        (np.float32, -88.72283935546875, -88.72283172607422, 5e-7),
        (np.float64, -710, -709, 6e-16),
    ]:
        expected = np.array([overflow, finite, -2, 0, 2, -finite, -overflow], dtype=dtype)
        reference["inplace_logistic"](expected)
        end = offset + len(expected)
        # A zero absolute tolerance distinguishes exact zero from a subnormal
        # probability and keeps nonzero tails on their own relative scale.
        np.testing.assert_allclose(
            actual[offset:end], expected.astype(np.float64),
            rtol=tolerance, atol=0, err_msg=f"logistic saturation in {dtype}",
        )
        offset = end
    for dtype, radius, divisor in [(np.float32, 64, 8), (np.float64, 1000, 127)]:
        expected = np.arange(-radius, radius + 1, dtype=dtype) / dtype(divisor)
        reference["inplace_logistic"](expected)
        end = offset + len(expected)
        np.testing.assert_array_equal(
            actual[offset:end].astype(dtype), expected,
            err_msg=f"{dtype.__name__} logistic rounding on the locked toolchain",
        )
        offset = end
    for dtype in (np.float32, np.float64):
        activated = np.array([[0.1]], dtype=dtype)
        delta = np.array([[0.1]], dtype=dtype)
        reference["inplace_logistic_derivative"](activated, delta)
        np.testing.assert_equal(actual[offset], float(delta[0, 0]))
        offset += 1

        activated = np.array([[-1, -0.0, 0, 1, np.nan, np.inf]], dtype=dtype)
        delta = np.array([[np.inf, np.nan, -1, 2, 3, 4]], dtype=dtype)
        reference["inplace_relu"](activated)
        reference["inplace_relu_derivative"](activated, delta)
        expected = np.concatenate((activated.ravel(), delta.ravel()))
        end = offset + len(expected)
        observed = actual[offset:end]
        np.testing.assert_array_equal(observed, expected)
        zero_mask = expected == 0
        np.testing.assert_array_equal(
            np.signbit(observed[zero_mask]), np.signbit(expected[zero_mask]),
        )
        offset = end
    float32_tanh_dispatch = np.lib.introspect.opt_func_info(func_name="^tanh$")["tanh"]["ff"]["current"]
    for dtype, radius in ((np.float32, 2000), (np.float64, 1000)):
        edges = np.array([-0.0, 0.0, -np.inf, np.inf, np.nan], dtype=dtype)
        grid = np.arange(-radius, radius + 1, dtype=dtype) / dtype(127)
        expected = np.concatenate((edges, grid))
        reference["inplace_tanh"](expected)
        end = offset + len(expected)
        observed = actual[offset:end].astype(dtype)
        np.testing.assert_array_equal(observed[:5], expected[:5])
        np.testing.assert_array_equal(np.signbit(observed[:2]), np.signbit(expected[:2]))
        if dtype == np.float32 and float32_tanh_dispatch in ("X86_V3", "X86_V4"):
            np.testing.assert_array_equal(observed[5:], expected[5:])
        else:
            np.testing.assert_array_max_ulp(observed[5:], expected[5:], maxulp=2)
        offset = end
    exp_edges = np.array([
        -np.inf, -103.97208404541015625, -103.972076416015625, -100, -90,
        -0.0, 0.0, 88.72283172607422, 88.72283935546875, np.inf, np.nan,
    ], dtype=np.float32)
    exp_grid = np.arange(-2000, 2001, dtype=np.float32) / np.float32(127)
    expected_exp = np.concatenate((exp_edges, exp_grid))
    with np.errstate(over="ignore", under="ignore"):
        reference["inplace_exp"](expected_exp)
    end = offset + len(expected_exp)
    actual_exp = actual[offset:end].astype(np.float32)
    exp_dispatch = np.lib.introspect.opt_func_info(func_name="^exp$")["exp"]["ff"]["current"]
    if exp_dispatch in ("X86_V3", "X86_V4"):
        np.testing.assert_array_equal(actual_exp, expected_exp)
    else:
        for classify in (np.isnan, np.isposinf, np.isfinite):
            np.testing.assert_array_equal(classify(actual_exp), classify(expected_exp))
        finite = np.isfinite(expected_exp)
        np.testing.assert_array_equal(actual_exp == 0, expected_exp == 0)
        np.testing.assert_array_max_ulp(actual_exp[finite], expected_exp[finite], maxulp=3)
    offset = end
    softmax_logits = (
        (np.arange(17)[None, :] * np.arange(2, 5)[:, None]) % 17 - 8
    ).astype(np.float32) / np.float32(5)
    reference["inplace_softmax"](softmax_logits)
    end = offset + softmax_logits.size
    actual_softmax = actual[offset:end].astype(np.float32).reshape(softmax_logits.shape)
    if exp_dispatch in ("X86_V3", "X86_V4"):
        np.testing.assert_array_equal(actual_softmax, softmax_logits)
    else:
        np.testing.assert_allclose(actual_softmax, softmax_logits, rtol=8e-7, atol=0)
    offset = end
    for dtype in (np.float32, np.float64):
        target = dtype(1e25)
        targets = np.array([target, target, 0, 0, 1, 1, 0], dtype=dtype)
        estimates = np.array([
            np.nextafter(target, dtype(np.inf)), np.nextafter(target, dtype(-np.inf)),
            0, 1, 0, np.inf, np.inf,
        ], dtype=dtype)
        with np.errstate(divide="ignore", invalid="ignore"):
            expected_loss = [
                reference["poisson_loss"](y.reshape(1, 1), p.reshape(1, 1))
                for y, p in zip(targets, estimates, strict=True)
            ]
        end = offset + 2 * len(targets)
        observed = actual[offset:end].reshape(-1, 2)
        np.testing.assert_array_equal(
            observed[:, 0], expected_loss, err_msg=f"Poisson loss in {dtype}",
        )
        np.testing.assert_array_equal(
            observed[:, 1], estimates - targets, err_msg=f"Poisson delta in {dtype}",
        )
        offset = end
    for dtype in (np.float32, np.float64):
        targets = np.array([0.25, 0, 1, 0, 1], dtype=dtype)
        estimates = np.array([0.125, 0, 1, np.nan, np.nan], dtype=dtype)
        end = offset + 2 * len(targets)
        expected_loss = [
            reference["binary_log_loss"](y.reshape(1, 1), p.reshape(1, 1))
            for y, p in zip(targets, estimates, strict=True)
        ]
        observed = actual[offset:end].reshape(-1, 2)
        np.testing.assert_array_equal(observed[:, 0], expected_loss)
        np.testing.assert_array_equal(observed[:, 1], estimates - targets)
        offset = end

        targets = np.eye(2, dtype=dtype)
        estimates = np.array([[0.125, 0.875], [0.75, 0.25]], dtype=dtype)
        weights = np.array([1, 2], dtype=dtype)
        expected = [
            reference[loss](targets, estimates, weights)
            for loss in ("log_loss", "binary_log_loss")
        ]
        np.testing.assert_array_equal(actual[offset:offset + 2], expected)
        offset += 2
        np.testing.assert_array_equal(
            actual[offset:offset + 4], ((estimates - targets) * weights[:, None]).ravel(),
        )
        offset += 4
    for dtype in (np.float32, np.float64):
        for rows in (7, 8, 127, 128, 129, 173):
            row = np.arange(rows)
            targets = np.zeros((rows, 1), dtype=dtype)
            estimates = np.full_like(targets, np.finfo(dtype).eps)
            estimates[::8] = 0.5
            weights = (1 + row % 2).astype(dtype)
            expected = [
                reference["binary_log_loss"](targets, estimates, sample_weight)
                for sample_weight in (None, weights)
            ]
            np.testing.assert_array_equal(
                actual[offset:offset + 2], expected, err_msg=f"binary loss, {dtype=}, {rows=}",
            )
            offset += 2
    for rows, width in ((7, 1), (8, 1), (129, 1), (129, 3), (17, 9)):
        row, col = np.ogrid[:rows, :width]
        targets = ((row + col) % 2).astype(bool)
        estimates = (((row + 3 * col) % 17) / 16).astype(np.float32)
        weights = np.ones(rows, dtype=np.float32)
        weights[0] = 2**24
        expected = [
            reference["binary_log_loss"](targets, estimates, sample_weight)
            for sample_weight in (None, weights)
        ]
        np.testing.assert_array_equal(
            actual[offset:offset + 2], expected,
            err_msg=f"Float32 boolean binary loss, {rows=}, {width=}",
        )
        offset += 2
        end = offset + estimates.size
        np.testing.assert_array_equal(
            actual[offset:end], ((estimates - targets) * weights[:, None]).ravel(),
        )
        offset = end
    for width in (1, 2, 3):
        for layer in ("output", "hidden"):
            for dtype in (np.float64, np.float32):
                for rows in (7, 8, 127, 128, 129, 173):
                    expected = expected_bias_gradients(reference, rows, width, dtype)
                    end = offset + len(expected)
                    np.testing.assert_array_equal(
                        actual[offset:end].astype(dtype), expected,
                        err_msg=f"{layer} bias gradient, {dtype=}, {rows=}, {width=}",
                    )
                    offset = end
    for dtype in (np.float64, np.float32):
        for rows, width in ((7, 1), (8, 1), (129, 1), (129, 3), (17, 9)):
            row, col = np.ogrid[:rows, :width]
            estimates = np.where((row + col) % 8 == 0, 94906266, 1 + col % 3).astype(dtype)
            targets = np.zeros_like(estimates)
            weights = (1 + row.ravel() % 2).astype(dtype)
            for loss in ("squared_loss", "poisson_loss"):
                expected = [
                    reference[loss](targets, estimates, sample_weight)
                    for sample_weight in (None, weights)
                ]
                np.testing.assert_array_equal(
                    actual[offset:offset + 2], expected, err_msg=f"{loss=}, {dtype=}, {rows=}, {width=}",
                )
                offset += 2
    for grouped in (False, True):
        for dtype in (np.float32, np.float64):
            weights = np.array([1, 1.5, 2], dtype=dtype)
            expected = [
                expected_regularized_loss(reference, dtype, grouped, w) for w in (None, weights)
            ]
            np.testing.assert_array_equal(
                actual[offset:offset + 2], expected, err_msg=f"L2 loss, {dtype=}, {grouped=}",
            )
            offset += 2
    zen_order = any(
        pool["internal_api"] == "openblas" and pool.get("architecture") in ("Zen", "Haswell")
        for pool in threadpool_info()
    )
    norms = ((15, 0), (16, 12), (17, 12), (31, 12), (32, 28), (33, 28), (173, 148))
    for size, small_squares in norms:
        # The zero data loss and unit penalty scale isolate sklearn's np.dot.
        coefs = np.ones(size, dtype=np.float64)
        coefs[0] = 2**27
        expected = float(2**54 + small_squares)
        np.testing.assert_array_equal(
            actual[offset:offset + 2], [small_squares, small_squares],
            err_msg=f"Float64 L2, {size=}",
        )
        oracle = np.dot(coefs, coefs)
        if zen_order:
            np.testing.assert_equal(expected, oracle, err_msg=f"Float64 L2 oracle, {size=}")
        else:
            # Each product is exact. Allow a rounding error per addition
            # when the reference uses a different BLAS reduction tree.
            np.testing.assert_allclose(expected, oracle, rtol=size * np.finfo(np.float64).eps, atol=0)
        offset += 2
    # Excess above the leading square in the locked Haswell/Zen reduction.
    norms32 = (
        (1, (8, 8, 32, 32, 32, 72, 72, 72, 208)),
        (3, (24, 32, 104, 112, 112, 224, 224, 224, 608)),
    )
    for cols, remainders in norms32:
        for rows, remainder in zip((7, 11, 31, 32, 33, 63, 64, 65, 173), remainders, strict=True):
            size = rows * cols
            coefs = np.float32(1) + (np.arange(size) % 7).astype(np.float32) / np.float32(31)
            coefs[0] = 8192
            expected = float(2**26 + remainder)
            oracle = np.dot(coefs, coefs)
            context = f"Float32 L2, {rows=}, {cols=}"
            np.testing.assert_array_equal(
                actual[offset:offset + 2], [expected, expected], err_msg=context,
            )
            if zen_order:
                np.testing.assert_equal(expected, oracle, err_msg=context)
            else:
                # The probe has one dominant square. Bound reassociation by
                # one relative rounding error per product and addition.
                np.testing.assert_allclose(
                    expected, oracle,
                    rtol=(size + 1) * np.finfo(np.float32).eps, atol=0, err_msg=context,
                )
            offset += 2
    for dtype, precision in ((np.float32, 24), (np.float64, 53)):
        large = 2**precision
        pattern = np.array([large, 1, -large, 1], dtype=dtype)
        with np.testing.assert_raises(ZeroDivisionError):
            expected_weighted_batch(reference, dtype, np.resize(pattern, 7))
        for rows in (8, 127, 128, 129, 173):
            weights = np.resize(pattern, rows)
            expected = expected_weighted_batch(reference, dtype, weights)
            for stride in (1, -1):
                np.testing.assert_array_equal(
                    actual[offset:offset + 3], expected, err_msg=f"{dtype=}, {rows=}, {stride=}",
                )
                offset += 3
    for dtype, gap in ((np.float32, 17), (np.float64, 37)):
        for width in (7, 8, 127, 128, 129, 173):
            logits = np.full((2, width), -gap, dtype=dtype)
            logits[1] += 4
            logits[0, 0], logits[1, 1] = 0, 4
            reference["inplace_softmax"](logits)
            np.testing.assert_array_equal(
                actual[offset:offset + 2], logits[[0, 1], [0, 1]],
                err_msg=f"softmax maximum probabilities, {dtype=}, {width=}",
            )
            offset += 2
    assert offset == len(actual)
    print("PASS 40 dense forward/gradient fixtures, weighted and unweighted, against pinned sklearn")
    print("PASS Float32 and Float64 logistic saturation against pinned sklearn")
    print("PASS 129 Float32 and 2001 Float64 logistic values against pinned sklearn exactly")
    print("PASS 4001 Float32 and 2001 Float64 tanh values against pinned sklearn, plus exact edge values")
    print("PASS 4001 Float32 exponential values and 11 edge values against pinned sklearn")
    print("PASS 51 Float32 softmax probabilities against pinned sklearn")
    print("PASS Float32 and Float64 hidden logistic and ReLU edges against pinned sklearn")
    print("PASS Float32 and Float64 Poisson loss and residual edges against pinned sklearn")
    print("PASS Float32 and Float64 classifier loss, clipping and residual edges against pinned sklearn")
    print("PASS 24 single-output binary loss reduction cases against pinned sklearn")
    print("PASS 10 Float32 boolean binary loss and weighted residual cases against pinned sklearn")
    print("PASS 144 weighted and unweighted Float32 and Float64 output and hidden bias reductions against pinned sklearn")
    print("PASS 40 weighted and unweighted Float32 and Float64 regression loss reductions against pinned sklearn")
    print("PASS 8 Float32 and Float64 per-layer regularized loss reductions against pinned sklearn")
    print("PASS 14 dense and strided Float64 coefficient norms against the pinned L2 dot"
          + (" exactly" if zen_order else " within the BLAS reduction bound"))
    print("PASS 36 dense and strided Float32 coefficient norms against the pinned L2 dot"
          + (" exactly" if zen_order else " within the BLAS reduction bound"))
    print("PASS 20 weighted objectives and 2 zero-sum cases against pinned sklearn")
    print("PASS 24 Float32 and Float64 softmax maximum probabilities against pinned sklearn")


if __name__ == "__main__":
    main()
