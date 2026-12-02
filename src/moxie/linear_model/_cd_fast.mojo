# Adapted from sklearn/linear_model/_cd_fast.pyx, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense elastic-net residual updates and Gap Safe screening."""
from numojo import NDArray, Shape, zeros
from numojo.routines.manipulation import transpose
from std.math import sqrt, max, isfinite, copysign, hypot
from moxie.utils._random import our_rand_r
from moxie.linear_model._contracts import validate_xy
from moxie.linear_model._linear_base import check_finite, compact_vector


@fieldwise_init
struct CoordinateResult[dtype: DType](Movable):
    var coef: NDArray[Self.dtype]
    var dual_gap: Float64
    var iterations: Int
    var converged: Bool


def _gap[dtype: DType](X: NDArray[dtype], y: NDArray[dtype], w: NDArray[dtype], residual: NDArray[dtype], alpha: Scalar[dtype], beta: Scalar[dtype], positive: Bool, roundoff: Bool, mut correlations: NDArray[dtype]) raises -> Tuple[Scalar[dtype], Scalar[dtype]]:
    var n = y.shape[0]
    var p = w.shape[0]
    var r2 = Scalar[dtype](0)
    var ry = Scalar[dtype](0)
    var w2 = Scalar[dtype](0)
    var w1 = Scalar[dtype](0)
    var dualnorm = Scalar[dtype](0)
    for i in range(n):
        var r = residual.unsafe_get(i)
        r2 += r * r
        ry += r * y.unsafe_get(i)
    for j in range(p):
        var v = w.unsafe_get(j)
        w2 += v * v
        w1 += abs(v)
        var corr = Scalar[dtype](0)
        for i in range(n):
            corr += X.unsafe_get(j * n + i) * residual.unsafe_get(i)
        if alpha != 0:
            corr -= beta * v
            dualnorm = max(dualnorm, corr if positive else abs(corr))
        else:
            dualnorm += corr * corr
        correlations.unsafe_set(j, corr)
    return (_dual_gap(r2, ry, w2, w1, dualnorm, alpha, beta, roundoff), dualnorm)


def _dual_gap[dtype: DType](
    r2: Scalar[dtype], ry: Scalar[dtype], w2: Scalar[dtype], w1: Scalar[dtype],
    dualnorm: Scalar[dtype], alpha: Scalar[dtype], beta: Scalar[dtype], roundoff: Bool,
) -> Scalar[dtype]:
    if alpha == 0 and beta == 0:
        return dualnorm
    var primal = 0.5 * (r2 + beta * w2) + alpha * w1
    var dual: Scalar[dtype]
    if alpha == 0:
        dual = -0.5 * r2 + ry - dualnorm / (2 * beta)
    else:
        var scale = alpha / dualnorm if dualnorm > alpha else Scalar[dtype](1)
        dual = -0.5 * scale * scale * (r2 + beta * w2) + scale * ry
    var gap = primal - dual
    var eps = Scalar[dtype](1.1920928955078125e-7 if dtype == DType.float32 else 2.220446049250313e-16)
    if roundoff and abs(gap) <= 2 * eps * primal:
        gap = 0
    return gap


struct _CoordinateDesign[dtype: DType](Movable):
    var columns: NDArray[Self.dtype]
    var norms: NDArray[Self.dtype]
    var target: NDArray[Self.dtype]
    var target_norm: Scalar[Self.dtype]

    def __init__(
        out self, X: NDArray[Self.dtype], y: NDArray[Self.dtype]
    ) raises:
        validate_xy(X, y)
        if y.ndim != 1:
            raise Error("ValueError: coordinate solver needs vector y")
        check_finite(X, "X", "coordinate_descent")
        check_finite(y, "y", "coordinate_descent")
        var n = X.shape[0]
        var p = X.shape[1]
        self.columns = zeros[Self.dtype](Shape(p, n))
        self.norms = zeros[Self.dtype](Shape(p))
        self.target = compact_vector(y)
        self.target_norm = 0
        for i in range(n):
            self.target_norm += self.target.unsafe_get(i) * self.target.unsafe_get(i)
        for j in range(p):
            var norm = Scalar[Self.dtype](0)
            for i in range(n):
                var x = X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1]))
                self.columns.unsafe_set(j * n + i, x)
                norm += x * x
            self.norms.unsafe_set(j, norm)

    def max_correlation(self, positive: Bool) raises -> Float64:
        var n = self.target.shape[0]
        var largest = Float64(0)
        for j in range(self.columns.shape[0]):
            var correlation = Float64(0)
            for i in range(n):
                correlation += Float64(self.columns.unsafe_get(j * n + i)) * Float64(
                    self.target.unsafe_get(i)
                )
            largest = max(largest, correlation if positive else abs(correlation))
        return largest

    def solve(
        self,
        initial: NDArray[Self.dtype],
        alpha: Float64,
        beta: Float64,
        max_iter: Int,
        tol: Float64,
        positive: Bool,
        *,
        early_stopping: Bool = True,
        random_seed: Optional[UInt32] = None,
    ) raises -> CoordinateResult[Self.dtype]:
        var n = self.target.shape[0]
        var p = self.columns.shape[0]
        if initial.ndim != 1 or initial.shape[0] != p:
            raise Error("ValueError: coordinate solver needs coef (n_features,)")
        if not isfinite(alpha) or not isfinite(beta) or alpha < 0 or beta < 0 or not isfinite(tol) or tol < 0 or max_iter < 1:
            raise Error("ValueError: invalid coordinate penalties, tolerance or iteration limit")
        check_finite(initial, "initial", "coordinate_descent")
        ref columns = self.columns
        ref target = self.target
        ref norms = self.norms
        var w = compact_vector(initial)
        var residual = target.copy()
        var correlations = zeros[Self.dtype](Shape(p))
        var active = List[Int]()
        for j in range(p):
            active.append(j)
            var coefficient = w.unsafe_get(j)
            if coefficient != 0:
                for i in range(n):
                    var x = columns.unsafe_get(j * n + i)
                    residual.unsafe_set(i, residual.unsafe_get(i) - x * coefficient)
        var a = Scalar[Self.dtype](alpha)
        var b = Scalar[Self.dtype](beta)
        var threshold = Scalar[Self.dtype](tol) * self.target_norm
        var pair = _gap(columns, target, w, residual, a, b, positive, False, correlations)
        var gap = pair[0]
        var dualnorm = pair[1]
        if early_stopping and gap <= threshold:
            return CoordinateResult[Self.dtype](w^, Float64(gap), 0, True)
        var iterations = 0
        var converged = False
        var random = Bool(random_seed)
        var state = random_seed.value() if random else UInt32(0)
        if a > 0:
            active = self._screen_active(active, correlations, a, b, gap, dualnorm, w, residual)
        for iteration in range(max_iter):
            var largest = Scalar[Self.dtype](0)
            var change = Scalar[Self.dtype](0)
            for position in range(len(active)):
                var index = Int(our_rand_r(state)) % len(active) if random else position
                var j = active[index]
                var norm = norms.unsafe_get(j)
                if norm == 0:
                    continue
                var old = w.unsafe_get(j)
                var corr = Scalar[Self.dtype](0)
                for i in range(n):
                    corr += columns.unsafe_get(j * n + i) * residual.unsafe_get(i)
                corr += old * norm
                var value = Scalar[Self.dtype](0)
                if not positive or corr >= 0:
                    var sign = Scalar[Self.dtype](1 if corr >= 0 else -1)
                    value = sign * max(abs(corr) - a, Scalar[Self.dtype](0)) / (norm + b)
                w.unsafe_set(j, value)
                if value != old:
                    for i in range(n):
                        residual.unsafe_set(i, residual.unsafe_get(i) + (old - value) * columns.unsafe_get(j * n + i))
                change = max(change, abs(value - old))
                largest = max(largest, abs(value))
            iterations = iteration + 1
            if largest == 0 or change <= Scalar[Self.dtype](tol) * largest or iterations == max_iter or len(active) <= 1:
                pair = _gap(columns, target, w, residual, a, b, positive, True, correlations)
                gap = pair[0]
                dualnorm = pair[1]
                if gap <= threshold:
                    converged = True
                    break
                if a > 0:
                    # The reference screens after the final failed gap check too.
                    active = self._screen_active(active, correlations, a, b, gap, dualnorm, w, residual)
        check_finite(w, "coef", "coordinate_descent")
        if not isfinite(gap):
            raise Error("ValueError: coordinate descent produced a nonfinite dual gap")
        return CoordinateResult[Self.dtype](w^, Float64(gap), iterations, converged)

    def _screen_active(
        self,
        active: List[Int],
        correlations: NDArray[Self.dtype],
        alpha: Scalar[Self.dtype],
        beta: Scalar[Self.dtype],
        gap: Scalar[Self.dtype],
        dualnorm: Scalar[Self.dtype],
        mut coef: NDArray[Self.dtype],
        mut residual: NDArray[Self.dtype],
    ) raises -> List[Int]:
        var retained = List[Int](capacity=len(active))
        var radius = sqrt(max(Scalar[Self.dtype](0), 2 * gap)) / alpha
        var normalization = max(alpha, dualnorm)
        var n = self.target.shape[0]
        for j in active:
            var norm = self.norms.unsafe_get(j)
            if norm > 0:
                var theta = correlations.unsafe_get(j) / normalization
                var distance = (1 - abs(theta)) / sqrt(norm + beta)
                if distance <= radius:
                    retained.append(j)
                    continue
            var old = coef.unsafe_get(j)
            if old != 0:
                for i in range(n):
                    residual.unsafe_set(i, residual.unsafe_get(i) + old * self.columns.unsafe_get(j * n + i))
                coef.unsafe_set(j, 0)
        return retained^


def coordinate_descent[dtype: DType](
    X: NDArray[dtype],
    y: NDArray[dtype],
    initial: NDArray[dtype],
    alpha: Float64,
    beta: Float64,
    max_iter: Int,
    tol: Float64,
    positive: Bool = False,
    *,
    early_stopping: Bool = True,
    random_seed: Optional[UInt32] = None,
) raises -> CoordinateResult[dtype]:
    """Solve 0.5||y-Xw||² + alpha||w||₁ + 0.5 beta||w||².

    X and y are already centered/rescaled. Penalties are unnormalized.
    """
    var design = _CoordinateDesign[dtype](X, y)
    return design.solve(
        initial, alpha, beta, max_iter, tol, positive,
        early_stopping=early_stopping, random_seed=random_seed,
    )


def _gram_gap[dtype: DType](
    coef: NDArray[dtype], product: NDArray[dtype], cross: NDArray[dtype],
    target_norm2: Scalar[dtype], alpha: Scalar[dtype], beta: Scalar[dtype], positive: Bool, roundoff: Bool,
    mut correlations: NDArray[dtype],
) -> Tuple[Scalar[dtype], Scalar[dtype]]:
    var cross_dot = Scalar[dtype](0)
    var gram_dot = Scalar[dtype](0)
    var w1 = Scalar[dtype](0)
    var w2 = Scalar[dtype](0)
    var dualnorm = Scalar[dtype](0)
    for j in range(coef.size):
        var value = coef.unsafe_get(j)
        var q = cross.unsafe_get(j)
        var qw = product.unsafe_get(j)
        cross_dot += q * value
        gram_dot += qw * value
        w1 += abs(value)
        w2 += value * value
        var correlation = q - qw
        if alpha != 0:
            correlation -= beta * value
            dualnorm = max(dualnorm, correlation if positive else abs(correlation))
        else:
            dualnorm += correlation * correlation
        correlations.unsafe_set(j, correlation)
    var r2 = target_norm2 + gram_dot - 2 * cross_dot
    var ry = target_norm2 - cross_dot
    return (_dual_gap(r2, ry, w2, w1, dualnorm, alpha, beta, roundoff), dualnorm)


def _update_gram_product[dtype: DType](
    gram: NDArray[dtype], column: Int, delta: Scalar[dtype],
    mut product: NDArray[dtype],
):
    # The symmetric Gram is contiguous, so this column update reads a row.
    var offset = column * product.size
    for j in range(product.size):
        product.unsafe_set(j, product.unsafe_get(j) + delta * gram.unsafe_get(offset + j))


def _screen_gram[dtype: DType](
    gram: NDArray[dtype], correlations: NDArray[dtype], active: List[Int],
    alpha: Scalar[dtype], beta: Scalar[dtype], gap: Scalar[dtype], dualnorm: Scalar[dtype],
    mut coef: NDArray[dtype], mut product: NDArray[dtype],
) -> List[Int]:
    var radius = sqrt(2 * abs(gap)) / alpha
    var scale = max(alpha, dualnorm)
    var retained = List[Int](capacity=len(active))
    for j in active:
        var diagonal = gram.unsafe_get(j * coef.size + j)
        var theta = correlations.unsafe_get(j) / scale
        if diagonal != 0 and (1 - abs(theta)) <= radius * sqrt(diagonal + beta):
            retained.append(j)
        else:
            var old = coef.unsafe_get(j)
            if old != 0:
                _update_gram_product(gram, j, -old, product)
                coef.unsafe_set(j, 0)
    return retained^


def coordinate_descent_gram[dtype: DType](
    gram: NDArray[dtype],
    cross: NDArray[dtype],
    var coef: NDArray[dtype],
    target_norm2: Float64,
    alpha: Float64,
    beta: Float64,
    max_iter: Int,
    tol: Float64,
    *,
    positive: Bool = False,
    early_stopping: Bool = False,
    random_seed: Optional[UInt32] = None,
) raises -> CoordinateResult[dtype]:
    """Elastic-net steps on a contiguous symmetric Gram system.

    Callers supply matching contiguous vectors, the squared target norm and
    unnormalized penalties. The returned result owns the updated coefficients.
    """
    var a = Scalar[dtype](alpha)
    var b = Scalar[dtype](beta)
    var tolerance = Scalar[dtype](tol)
    var norm2 = Scalar[dtype](target_norm2)
    var p = coef.size
    var product = zeros[dtype](Shape(p))
    var correlations = zeros[dtype](Shape(p))
    var active = List[Int](capacity=p)
    for j in range(p):
        var diagonal = gram.unsafe_get(j * p + j)
        if diagonal != 0 and diagonal + b <= 0:
            raise Error("ValueError: Gram coordinate descent requires positive penalized curvature")
        active.append(j)
        var value = coef.unsafe_get(j)
        if value != 0:
            _update_gram_product(gram, j, value, product)
    var threshold = tolerance * norm2
    var gap, dualnorm = _gram_gap(coef, product, cross, norm2, a, b, positive, False, correlations)
    if early_stopping and gap >= 0 and gap <= threshold:
        check_finite(coef, "coef", "coordinate_descent_gram")
        return CoordinateResult[dtype](coef^, Float64(gap), 0, True)
    if a > 0:
        active = _screen_gram(gram, correlations, active, a, b, gap, dualnorm, coef, product)
    var random = Bool(random_seed)
    var state = random_seed.value() if random else UInt32(0)
    for iteration in range(max_iter):
        var largest = Scalar[dtype](0)
        var change = Scalar[dtype](0)
        for position in range(len(active)):
            var index = Int(our_rand_r(state)) % len(active) if random else position
            var j = active[index]
            var diagonal = gram.unsafe_get(j * p + j)
            if diagonal == 0:
                continue
            var old = coef.unsafe_get(j)
            var corr = cross.unsafe_get(j) - product.unsafe_get(j) + old * diagonal
            var value = Scalar[dtype](0)
            if not positive or corr >= 0:
                value = copysign(max(abs(corr) - a, Scalar[dtype](0)), corr) / (diagonal + b)
            coef.unsafe_set(j, value)
            if value != old:
                _update_gram_product(gram, j, value - old, product)
            largest = max(largest, abs(value))
            change = max(change, abs(value - old))
        if largest == 0 or change <= tolerance * largest or len(active) <= 1 or iteration + 1 == max_iter:
            gap, dualnorm = _gram_gap(coef, product, cross, norm2, a, b, positive, True, correlations)
            if gap <= threshold:
                check_finite(coef, "coef", "coordinate_descent_gram")
                return CoordinateResult[dtype](coef^, Float64(gap), iteration + 1, True)
            if a > 0:
                # The reference screens after the final failed gap check too.
                active = _screen_gram(gram, correlations, active, a, b, gap, dualnorm, coef, product)
    check_finite(coef, "coef", "coordinate_descent_gram")
    if not isfinite(gap):
        raise Error("ValueError: Gram coordinate descent produced a nonfinite dual gap")
    return CoordinateResult[dtype](coef^, Float64(gap), max_iter, False)


@fieldwise_init
struct _MultiTaskResult(TrivialRegisterPassable):
    var dual_gap: Float64
    var iterations: Int
    var converged: Bool
    var threshold: Float64


struct _MultiTaskDesign[dtype: DType](Movable):
    var columns: NDArray[Self.dtype]
    var target: NDArray[Self.dtype]
    var norms: NDArray[Self.dtype]
    var samples: Int
    var features: Int
    var tasks: Int

    def __init__(out self, X: NDArray[Self.dtype], y: NDArray[Self.dtype]) raises:
        self.columns = transpose(X)
        self.target = transpose(y)
        self.samples = X.shape[0]
        self.features = X.shape[1]
        self.tasks = y.shape[1]
        self.norms = zeros[Self.dtype](Shape(self.features))
        for feature in range(self.features):
            var norm = Scalar[Self.dtype](0)
            for row in range(self.samples):
                var value = self.columns.unsafe_get(feature * self.samples + row)
                norm += value * value
            if not isfinite(norm):
                raise Error("ValueError: multi-task feature norm exceeds the selected dtype range")
            self.norms.unsafe_set(feature, norm)

    def _correlation(
        self, residual: NDArray[Self.dtype], feature: Int, task: Int
    ) -> Scalar[Self.dtype]:
        var product = Scalar[Self.dtype](0)
        for row in range(self.samples):
            product += self.columns.unsafe_get(feature * self.samples + row) * residual.unsafe_get(
                task * self.samples + row
            )
        return product

    def max_correlation(self, cross: Optional[NDArray[Self.dtype]]) raises -> Float64:
        var largest = Float64(0)
        for feature in range(self.features):
            var norm = Float64(0)
            for task in range(self.tasks):
                var value: Scalar[Self.dtype]
                if cross:
                    ref product = cross.value()
                    value = product.unsafe_get(
                        feature * Int(product.strides[0]) + task * Int(product.strides[1])
                    )
                else:
                    value = self._correlation(self.target, feature, task)
                norm = hypot(norm, Float64(value))
            if not isfinite(norm):
                return norm
            largest = max(largest, norm)
        return largest

    def _add_to_residual(
        self, mut residual: NDArray[Self.dtype], feature: Int, task: Int,
        delta: Scalar[Self.dtype],
    ):
        if delta != 0:
            for row in range(self.samples):
                var index = task * self.samples + row
                residual.unsafe_set(
                    index,
                    residual.unsafe_get(index)
                    + delta * self.columns.unsafe_get(feature * self.samples + row),
                )

    def _gap(
        self, coef: NDArray[Self.dtype], residual: NDArray[Self.dtype],
        alpha: Scalar[Self.dtype], beta: Scalar[Self.dtype], roundoff: Bool,
        mut group_norms: NDArray[Self.dtype],
    ) -> Tuple[Scalar[Self.dtype], Scalar[Self.dtype]]:
        var residual_squared = Scalar[Self.dtype](0)
        var residual_target = Scalar[Self.dtype](0)
        for index in range(self.target.size):
            var value = residual.unsafe_get(index)
            residual_squared += value * value
            residual_target += value * self.target.unsafe_get(index)

        var coef_squared = Scalar[Self.dtype](0)
        var coef_group_sum = Scalar[Self.dtype](0)
        var dual_norm = Scalar[Self.dtype](0)
        for feature in range(self.features):
            var coef_norm = Float64(0)
            var correlation_norm = Float64(0)
            for task in range(self.tasks):
                var value = coef.unsafe_get(task * self.features + feature)
                var correlation = self._correlation(residual, feature, task)
                if beta > 0:
                    coef_squared += value * value
                if alpha == 0:
                    dual_norm += correlation * correlation
                else:
                    coef_norm = hypot(coef_norm, Float64(value))
                    correlation_norm = hypot(correlation_norm, Float64(correlation - beta * value))
            if alpha > 0:
                coef_group_sum += Scalar[Self.dtype](coef_norm)
                dual_norm = max(dual_norm, Scalar[Self.dtype](correlation_norm))
                group_norms.unsafe_set(feature, Scalar[Self.dtype](correlation_norm))
        return (
            _dual_gap(
                residual_squared, residual_target, coef_squared, coef_group_sum,
                dual_norm, alpha, beta, roundoff,
            ),
            dual_norm,
        )

    def _screen(
        self, active: List[Int], correlations: NDArray[Self.dtype],
        alpha: Scalar[Self.dtype], beta: Scalar[Self.dtype],
        gap: Scalar[Self.dtype], dual_norm: Scalar[Self.dtype],
        mut coef: NDArray[Self.dtype], mut residual: NDArray[Self.dtype],
    ) -> List[Int]:
        var retained = List[Int](capacity=len(active))
        var radius = sqrt(max(Scalar[Self.dtype](0), 2 * gap)) / alpha
        var normalization = max(alpha, dual_norm)
        for feature in active:
            var norm = self.norms.unsafe_get(feature)
            if norm > 0:
                var theta = correlations.unsafe_get(feature) / normalization
                var distance = (1 - theta) / sqrt(norm + beta)
                if distance <= radius:
                    retained.append(feature)
                    continue
            for task in range(self.tasks):
                var index = task * self.features + feature
                self._add_to_residual(residual, feature, task, coef.unsafe_get(index))
                coef.unsafe_set(index, 0)
        return retained^

    def solve(
        self, mut coef: NDArray[Self.dtype], alpha: Scalar[Self.dtype],
        beta: Scalar[Self.dtype], max_iter: Int, tol: Scalar[Self.dtype],
        random_seed: Optional[UInt32], *, early_stopping: Bool = True,
    ) raises -> _MultiTaskResult:
        var residual = self.target.copy()
        var group_norms = zeros[Self.dtype](Shape(self.features))
        var correlations = zeros[Self.dtype](Shape(self.tasks))
        var active = List[Int](capacity=self.features)
        var target_squared = Scalar[Self.dtype](0)
        for row in range(self.target.size):
            var value = self.target.unsafe_get(row)
            target_squared += value * value
        var threshold = tol * target_squared
        if not isfinite(threshold) or not isfinite(alpha) or not isfinite(beta):
            raise Error("ValueError: multi-task objective exceeds the selected dtype range")

        for feature in range(self.features):
            active.append(feature)
            for task in range(self.tasks):
                var coefficient = coef.unsafe_get(task * self.features + feature)
                self._add_to_residual(residual, feature, task, -coefficient)
        var gap, dual_norm = self._gap(coef, residual, alpha, beta, False, group_norms)
        var iterations = 0
        var random = Bool(random_seed)
        var state = random_seed.or_else(UInt32(0))
        if early_stopping and gap <= threshold:
            if not isfinite(gap):
                raise Error("ValueError: multi-task coordinate descent produced a nonfinite dual gap")
            return _MultiTaskResult(Float64(gap), 0, True, Float64(threshold))
        if alpha > 0:
            active = self._screen(active, group_norms, alpha, beta, gap, dual_norm, coef, residual)
        for iteration in range(max_iter):
            var largest = Scalar[Self.dtype](0)
            var change = Scalar[Self.dtype](0)
            for position in range(len(active)):
                var feature = active[Int(our_rand_r(state)) % len(active) if random else position]
                var norm = self.norms.unsafe_get(feature)
                if norm == 0:
                    continue
                var group_norm = Float64(0)
                for task in range(self.tasks):
                    var old = coef.unsafe_get(task * self.features + feature)
                    var correlation = self._correlation(residual, feature, task) + norm * old
                    correlations.unsafe_set(task, correlation)
                    group_norm = hypot(group_norm, Float64(correlation))
                var scale = Scalar[Self.dtype](0)
                if group_norm > Float64(alpha):
                    scale = Scalar[Self.dtype](1 - Float64(alpha) / group_norm) / (norm + beta)
                for task in range(self.tasks):
                    var index = task * self.features + feature
                    var value = correlations.unsafe_get(task) * scale
                    var delta = coef.unsafe_get(index) - value
                    coef.unsafe_set(index, value)
                    self._add_to_residual(residual, feature, task, delta)
                    change = max(change, abs(delta))
                    largest = max(largest, abs(value))

            iterations = iteration + 1
            if (
                largest == 0 or change / largest <= tol
                or iterations == max_iter or len(active) <= 1
            ):
                gap, dual_norm = self._gap(coef, residual, alpha, beta, True, group_norms)
                if gap <= threshold:
                    break
                if alpha > 0:
                    active = self._screen(
                        active, group_norms, alpha, beta, gap, dual_norm, coef, residual,
                    )
        check_finite(coef, "coef", "multi-task coordinate descent")
        if not isfinite(gap):
            raise Error("ValueError: multi-task coordinate descent produced a nonfinite dual gap")
        return _MultiTaskResult(Float64(gap), iterations, gap <= threshold, Float64(threshold))
