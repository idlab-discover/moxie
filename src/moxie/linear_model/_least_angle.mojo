# Adapted from sklearn/linear_model/_least_angle.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense least-angle paths and fixed-dictionary coding."""

from std.math import abs, isfinite, round, sqrt

from moxie._linalg import triangular_solve_inplace
from numojo import NDArray, NDArrayStrides, Shape, zeros
from moxie.warnings import FitWarning

from ._linear_base import _entry, check_finite, gram_matrix, target_matrix, transpose_product


comptime _CHOLESKY_EPS = 2.220446049250313e-16


@fieldwise_init
struct LeastAnglePathResult[dtype: DType](Movable):
    """Owned least-angle knots, final active set, and iteration diagnostics."""

    var alphas: NDArray[Self.dtype]
    var active: List[Int]
    var coefs: NDArray[Self.dtype]
    var n_iter: Int
    var warnings: List[FitWarning]


struct _PathBuffer[dtype: DType]:
    var alphas: List[Scalar[Self.dtype]]
    var rows: List[Scalar[Self.dtype]]
    var active: List[Int]
    var warnings: List[FitWarning]
    var keep_knots: Bool
    var n_iter: Int

    def __init__(out self, keep_knots: Bool = False):
        self.alphas = []
        self.rows = []
        self.active = []
        self.warnings = []
        self.keep_knots = keep_knots
        self.n_iter = 0

    def record(mut self, alpha: Scalar[Self.dtype], code: NDArray[Self.dtype], row: Int, features: Int):
        self.alphas.append(alpha)
        if self.keep_knots:
            for j in range(features):
                self.rows.append(code.unsafe_get(row + j))


def _column_product[dtype: DType](
    left: NDArray[dtype], col: Int, right: NDArray[dtype], other_col: Int,
) raises -> Scalar[dtype]:
    var total = Scalar[dtype](0)
    for row in range(left.shape[0]):
        total += _entry(left, row, col) * _entry(right, row, other_col)
    return total


def _cross_product[dtype: DType, *, direct: Bool](
    matrix: NDArray[dtype], first: Int, second: Int,
) raises -> Scalar[dtype]:
    comptime if direct:
        return _column_product(matrix, first, matrix, second)
    else:
        return _entry(matrix, first, second)


def _extend_factor[dtype: DType, *, direct: Bool](
    matrix: NDArray[dtype], order: List[Int], atom: Int, active: Int,
    eps: Scalar[dtype], mut factor: NDArray[dtype],
) raises -> Bool:
    var width = factor.shape[1]
    var pivot = _cross_product[direct=direct](matrix, atom, atom)
    if active > 0:
        var lower = factor.view_with_layout(
            Shape(active, active), NDArrayStrides(width, 1), 0
        )
        var border = zeros[dtype](Shape(active))
        for j in range(active):
            border.unsafe_set(j, _cross_product[direct=direct](matrix, atom, order[j]))
        triangular_solve_inplace(lower, border)
        var squared = Scalar[dtype](0)
        for j in range(active):
            var value = border.unsafe_get(j)
            factor.unsafe_set(active * width + j, value)
            squared += value * value
        pivot -= squared
    var diagonal = max(sqrt(abs(pivot)), eps)
    if diagonal < Scalar[dtype](1e-7):
        return False
    if not isfinite(diagonal):
        raise Error("ValueError: LARS Cholesky pivot must remain finite")
    factor.unsafe_set(active * width + active, diagonal)
    return True


def _least_angle_target[dtype: DType, *, capture: Bool = False, direct: Bool = False](
    matrix: NDArray[dtype], covariance: NDArray[dtype], sample: Int,
    n_features: Int, alpha_min: Float64, max_iter: Int, lasso: Bool,
    positive: Bool, eps: Scalar[dtype], mut code: NDArray[dtype],
    mut factor: NDArray[dtype], mut path: _PathBuffer[dtype],
) raises:
    var atoms = covariance.shape[0]
    var row = sample * atoms
    var order = List[Int](capacity=atoms)
    var signs = zeros[dtype](Shape(factor.shape[1]))
    var correlations = zeros[dtype](Shape(atoms))
    var slopes = zeros[dtype](Shape(atoms))
    var previous = zeros[dtype](Shape(atoms))
    var sample_direction = zeros[dtype](Shape(matrix.shape[0] if direct else 0, 1))
    for j in range(atoms):
        order.append(j)
        correlations.unsafe_set(j, _entry(covariance, j, sample))

    comptime tiny = Scalar[dtype](1.1754943508222875e-38)
    comptime equality_tol = Scalar[dtype](1.1920928955078125e-7)
    comptime rounding_scale = Scalar[dtype](1e6 if dtype == DType.float32 else 1e15)
    var target = Scalar[dtype](alpha_min)
    var previous_alpha = Scalar[dtype](0)
    var active = 0
    var iteration = 0
    var crossed = False
    var alpha: Scalar[dtype]
    while True:
        var candidate = active
        var peak = Scalar[dtype](0)
        for j in range(active, atoms):
            var correlation = correlations.unsafe_get(order[j])
            var magnitude = correlation if positive else abs(correlation)
            if j == active or magnitude > peak:
                candidate = j
                peak = magnitude
        alpha = peak / Scalar[dtype](n_features)
        if alpha <= target + equality_tol:
            if abs(alpha - target) > equality_tol:
                if iteration > 0:
                    var fraction = (previous_alpha - target) / (previous_alpha - alpha)
                    for j in range(atoms):
                        var old = previous.unsafe_get(j)
                        code.unsafe_set(row + j, old + fraction * (code.unsafe_get(row + j) - old))
                alpha = target
            break
        if iteration >= max_iter or active == atoms:
            break
        if not crossed:
            var atom = order[candidate]
            if not _extend_factor[direct=direct](matrix, order, atom, active, eps, factor):
                comptime if capture:
                    path.warnings.append(FitWarning(
                        "ConvergenceWarning",
                        String(t"Regressors in active set degenerate. Dropping a regressor after {iteration} iterations at alpha={alpha}."),
                    ))
                correlations.unsafe_set(atom, 0)
                continue
            order[candidate] = order[active]
            order[active] = atom
            signs.unsafe_set(active, Scalar[dtype](1) if correlations.unsafe_get(atom) > 0 else Scalar[dtype](-1))
            active += 1
        if lasso and iteration > 0 and alpha > previous_alpha:
            comptime if capture:
                path.warnings.append(FitWarning(
                    "ConvergenceWarning",
                    String(t"Early stopping the lars path at iteration {iteration}. Alpha increased from {previous_alpha} to {alpha}."),
                ))
            break
        comptime if capture:
            if path.keep_knots:
                path.record(alpha, code, row, atoms)

        var direction = zeros[dtype](Shape(active))
        for j in range(active):
            direction.unsafe_set(j, signs.unsafe_get(j))
        var lower = factor.view_with_layout(
            Shape(active, active), NDArrayStrides(factor.shape[1], 1), 0
        )
        triangular_solve_inplace(lower, direction)
        triangular_solve_inplace(lower, direction, transpose=True)
        var signed_sum = Scalar[dtype](0)
        for j in range(active):
            signed_sum += direction.unsafe_get(j) * signs.unsafe_get(j)
        var angular = 1 / sqrt(signed_sum)
        if angular <= 0 or not isfinite(angular):
            raise Error("ValueError: LARS equiangular direction must remain finite")
        for j in range(active):
            direction.unsafe_set(j, direction.unsafe_get(j) * angular)

        comptime if direct:
            for i in range(matrix.shape[0]):
                var value = Scalar[dtype](0)
                for k in range(active):
                    value += _entry(matrix, i, order[k]) * direction.unsafe_get(k)
                sample_direction.unsafe_set(i, value)

        var step = peak / angular
        for j in range(active, atoms):
            var atom = order[j]
            var slope = Scalar[dtype](0)
            comptime if direct:
                slope = _column_product(matrix, atom, sample_direction, 0)
            else:
                for k in range(active):
                    slope += _entry(matrix, atom, order[k]) * direction.unsafe_get(k)
            slope = round(slope * rounding_scale) / rounding_scale
            slopes.unsafe_set(atom, slope)
            var correlation = correlations.unsafe_get(atom)
            var forward = (peak - correlation) / (angular - slope + tiny)
            if forward > 0:
                step = min(step, forward)
            if not positive:
                var backward = (peak + correlation) / (angular + slope + tiny)
                if backward > 0:
                    step = min(step, backward)

        var crossing = Scalar[dtype].MAX
        for j in range(active):
            var event = -code.unsafe_get(row + order[j]) / (direction.unsafe_get(j) + tiny)
            slopes.unsafe_set(order[j], event)
            if event > 0:
                crossing = min(crossing, event)
        crossed = crossing < step
        if crossed and lasso:
            step = crossing

        for j in range(atoms):
            previous.unsafe_set(j, code.unsafe_get(row + j))
        for j in range(active):
            var atom = order[j]
            var value = previous.unsafe_get(atom) + step * direction.unsafe_get(j)
            if not isfinite(value):
                raise Error("ValueError: LARS coefficients must remain finite")
            code.unsafe_set(row + atom, value)
        for j in range(active, atoms):
            var atom = order[j]
            var updated = correlations.unsafe_get(atom) - step * slopes.unsafe_get(atom)
            if not isfinite(updated):
                raise Error("ValueError: LARS residual correlations must remain finite")
            correlations.unsafe_set(atom, updated)

        if crossed:
            var previous_active = active
            for j in range(active - 1, -1, -1):
                var atom = order[j]
                if slopes.unsafe_get(atom) != crossing:
                    continue
                if not lasso:
                    signs.unsafe_set(j, -signs.unsafe_get(j))
                    continue
                # Move the dropped atom to the inactive prefix. Its next
                # correlation is computed from the original column products and target.
                code.unsafe_set(row + atom, 0)
                active -= 1
                for k in range(j, active):
                    order[k] = order[k + 1]
                    signs.unsafe_set(k, signs.unsafe_get(k + 1))
                order[active] = atom
            if lasso:
                for j in range(active):
                    if not _extend_factor[direct=direct](matrix, order, order[j], j, eps, factor):
                        raise Error("ValueError: LARS active Gram became singular after a drop")
                for j in range(active, previous_active):
                    var atom = order[j]
                    var residual = _entry(covariance, atom, sample)
                    for k in range(active):
                        residual -= _cross_product[direct=direct](matrix, atom, order[k]) * code.unsafe_get(row + order[k])
                    correlations.unsafe_set(atom, residual)
        previous_alpha = alpha
        iteration += 1
    comptime if capture:
        path.record(alpha, code, row, atoms)
        for j in range(active):
            path.active.append(order[j])
        path.n_iter = iteration


def lars_path_gram[dtype: DType](
    Xy: NDArray[dtype], Gram: NDArray[dtype], *, n_samples: Int,
    max_iter: Int = 500, alpha_min: Float64 = 0, method: String = "lar",
    eps: Float64 = _CHOLESKY_EPS, return_path: Bool = True,
    positive: Bool = False,
) raises -> LeastAnglePathResult[dtype]:
    """Compute the least-angle path from borrowed sufficient statistics."""
    if Xy.ndim != 1 or Xy.shape[0] == 0:
        raise Error("ValueError: Xy must be a nonempty vector")
    var features = Xy.shape[0]
    if Gram.ndim != 2 or Gram.shape[0] != features or Gram.shape[1] != features:
        raise Error("ValueError: Gram and Xy shapes do not match")
    if n_samples < 1:
        raise Error("ValueError: n_samples must be positive")
    _validate_path_options[dtype](max_iter, alpha_min, method, eps, positive)
    check_finite(Gram, "Gram", "lars_path_gram")
    check_finite(Xy, "Xy", "lars_path_gram")
    return _path_result[direct=False](
        Gram, Xy, n_samples, max_iter, alpha_min, method, eps, return_path, positive,
    )


def lars_path[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], *, max_iter: Int = 500,
    alpha_min: Float64 = 0, method: String = "lar", eps: Float64 = _CHOLESKY_EPS,
    return_path: Bool = True, positive: Bool = False,
    precompute: Optional[Bool] = False,
) raises -> LeastAnglePathResult[dtype]:
    """Compute a least-angle path for a borrowed, uncentered design and target."""
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise Error("ValueError: X must be a nonempty matrix")
    var samples = X.shape[0]
    if y.ndim != 1 or y.shape[0] != samples:
        raise Error("ValueError: y must be a vector with one entry per sample")
    _validate_path_options[dtype](max_iter, alpha_min, method, eps, positive)
    check_finite(X, "X", "lars_path")
    check_finite(y, "y", "lars_path")
    var covariance = transpose_product(X, y)
    check_finite(covariance, "X.T @ y", "lars_path")
    if precompute.or_else(samples > X.shape[1]):
        var gram = gram_matrix(X)
        check_finite(gram, "Gram", "lars_path")
        return _path_result[direct=False](
            gram, covariance, samples, max_iter, alpha_min, method, eps, return_path, positive,
        )
    return _path_result[direct=True](
        X, covariance, samples, max_iter, alpha_min, method, eps, return_path, positive,
    )


def _validate_path_options[dtype: DType](
    max_iter: Int, alpha_min: Float64, method: String, eps: Float64, positive: Bool,
    *, allow_zero_eps: Bool = False,
) raises:
    if max_iter < 0:
        raise Error("ValueError: max_iter must be nonnegative")
    if alpha_min < 0 or not isfinite(Scalar[dtype](alpha_min)):
        raise Error("ValueError: alpha_min must be finite and nonnegative")
    var epsilon = Scalar[dtype](eps)
    if eps < 0 or (epsilon == 0 and not allow_zero_eps) or not isfinite(epsilon):
        raise Error("ValueError: eps must be positive and finite in the input dtype")
    if method != "lar" and method != "lasso":
        raise Error("ValueError: method must be 'lar' or 'lasso'")
    if positive and method != "lasso":
        raise Error("ValueError: Positive constraint not supported for 'lar' coding method.")


def _path_result[dtype: DType, *, direct: Bool](
    matrix: NDArray[dtype], Xy: NDArray[dtype], n_samples: Int, max_iter: Int,
    alpha_min: Float64, method: String, eps: Float64, return_path: Bool, positive: Bool,
) raises -> LeastAnglePathResult[dtype]:
    var features = Xy.shape[0]
    var capacity = min(features, max_iter)
    var factor = zeros[dtype](Shape(capacity, capacity))
    var code = zeros[dtype](Shape(features))
    var path = _PathBuffer[dtype](return_path)
    _least_angle_target[capture=True, direct=direct](
        matrix, target_matrix(Xy), 0, n_samples, alpha_min, max_iter, method == "lasso",
        positive, Scalar[dtype](eps), code, factor, path,
    )
    var count = len(path.alphas)
    var alphas = zeros[dtype](Shape(count))
    for knot in range(count):
        alphas.unsafe_set(knot, path.alphas[knot])
    var coefs = code^
    if return_path:
        coefs = zeros[dtype](Shape(features, count))
        for feature in range(features):
            for knot in range(count):
                coefs.unsafe_set(feature * count + knot, path.rows[knot * features + feature])
    return LeastAnglePathResult(alphas^, path.active.copy(), coefs^, path.n_iter, path.warnings.copy())


def least_angle_gram_codes[dtype: DType](
    gram: NDArray[dtype], covariance: NDArray[dtype], n_features: Int,
    penalty: Float64, max_iter: Int, *, lasso: Bool, positive: Bool = False,
) raises -> NDArray[dtype]:
    """Return endpoint rows from a borrowed Gram and one target per covariance column."""
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.shape[0] == 0:
        raise Error("ValueError: LARS gram must have shape (atoms, atoms)")
    var atoms = gram.shape[0]
    if covariance.ndim != 2 or covariance.shape[0] != atoms or covariance.shape[1] == 0:
        raise Error("ValueError: LARS cov must have shape (atoms, samples)")
    if n_features < 1 or max_iter < 0 or penalty < 0 or not isfinite(penalty):
        raise Error("ValueError: invalid LARS feature count, iteration limit or penalty")
    if positive and not lasso:
        raise Error("ValueError: Positive constraint not supported for 'lars' coding method.")
    check_finite(gram, "gram", "LARS")
    check_finite(covariance, "cov", "LARS")
    var samples = covariance.shape[1]
    var capacity = min(atoms, max_iter)
    var factor = zeros[dtype](Shape(capacity, capacity))
    var code = zeros[dtype](Shape(samples, atoms))
    var path = _PathBuffer[dtype]()
    for sample in range(samples):
        _least_angle_target(
            gram, covariance, sample, n_features, penalty / Float64(n_features),
            max_iter, lasso, positive, Scalar[dtype](_CHOLESKY_EPS),
            code, factor, path,
        )
    return code^
