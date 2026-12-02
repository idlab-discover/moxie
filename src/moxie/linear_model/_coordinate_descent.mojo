# Adapted from sklearn/linear_model/_coordinate_descent.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense elastic-net estimators using the family coordinate engine."""
from numojo import NDArray, NDArrayStrides, Shape, full, logspace, zeros
from std.builtin.sort import sort
from std.math import isfinite, log10
from moxie.utils._random import RandomStateHandle, check_random_state
from moxie.base import WeightedSupervisedEstimator
from moxie.utils.validation import check_is_fitted
from moxie.linear_model._base import LinearRegressor
from moxie.linear_model._contracts import validate_weights, validate_xy
from moxie.linear_model._linear_base import (
    preprocess_data, set_intercept, canonical_coef, public_coef, linear_decision,
    public_prediction, check_predict_input, r2_score, check_finite,
    compact_vector, compact_matrix, gram_matrix, transpose_product,
)
from moxie.linear_model._cd_fast import (
    CoordinateResult, _CoordinateDesign, _MultiTaskDesign, coordinate_descent,
    coordinate_descent_gram,
)


@fieldwise_init
struct CoordinatePathResult[dtype: DType](Movable):
    """Regularization path with the alpha axis last."""

    var alphas: NDArray[DType.float64]
    var coefs: NDArray[Self.dtype]
    var dual_gaps: NDArray[DType.float64]
    var n_iters: Optional[List[Int]]


def _path_alphas(
    alphas: Optional[NDArray[DType.float64]],
    n_alphas: Int,
    alpha_max: Float64,
    eps: Float64,
) raises -> NDArray[DType.float64]:
    if alphas:
        ref supplied = alphas.value()
        if supplied.ndim != 1 or supplied.shape[0] == 0:
            raise Error("ValueError: alphas must be a nonempty vector")
        var ordered = List[Float64](capacity=supplied.shape[0])
        for i in range(supplied.shape[0]):
            var alpha = supplied.unsafe_get(i * Int(supplied.strides[0]))
            if not isfinite(alpha) or alpha < 0:
                raise Error("ValueError: alphas must be finite and nonnegative")
            ordered.append(alpha)
        sort(Span(ordered))
        var result = zeros[DType.float64](Shape(len(ordered)))
        for i in range(len(ordered)):
            result.unsafe_set(i, ordered[len(ordered) - 1 - i])
        return result^

    if not isfinite(alpha_max):
        raise Error("ValueError: automatic alpha grid exceeds Float64 range")
    comptime resolution = Float64(1e-15)
    if alpha_max <= resolution or n_alphas == 1:
        return full[DType.float64](Shape(n_alphas), max(alpha_max, resolution))
    var endpoint = alpha_max * eps
    if not isfinite(endpoint) or endpoint == 0:
        raise Error("ValueError: automatic alpha endpoint exceeds Float64 range")
    var grid = logspace[DType.float64](log10(alpha_max), log10(endpoint), n_alphas)
    grid.unsafe_set(0, alpha_max)
    grid.unsafe_set(n_alphas - 1, endpoint)
    return grid^


def _random_selection(selection: String, random_state: Optional[Int]) raises -> Bool:
    if selection != "cyclic" and selection != "random":
        raise Error("ValueError: selection must be cyclic or random")
    if random_state and (random_state.value() < 0 or random_state.value() > 4294967295):
        raise Error("ValueError: random_state must be in [0, 2**32 - 1]")
    return selection == "random"


def _normalized_coordinate_weights[dtype: DType](
    sample_weight: NDArray[dtype], n_samples: Int,
) raises -> NDArray[dtype]:
    validate_weights(sample_weight, n_samples)
    var stride = Int(sample_weight.strides[0])
    var largest = Float64(0)
    for i in range(n_samples):
        largest = max(largest, Float64(sample_weight.unsafe_get(i * stride)))
    # Scale before summation so even finite weights near Float64.max normalize.
    var total = Float64(0)
    for i in range(n_samples):
        total += Float64(sample_weight.unsafe_get(i * stride)) / largest
    var scale = Float64(n_samples) / total
    var weights = zeros[dtype](Shape(n_samples))
    for i in range(n_samples):
        var relative = Float64(sample_weight.unsafe_get(i * stride)) / largest
        weights.unsafe_set(i, Scalar[dtype](relative * scale))
    return weights^


def enet_path[dtype: DType](
    X: NDArray[dtype],
    y: NDArray[dtype],
    *,
    l1_ratio: Float64 = 0.5,
    eps: Float64 = 1e-3,
    n_alphas: Int = 100,
    alphas: Optional[NDArray[DType.float64]] = None,
    precompute: Optional[Bool] = Optional[Bool](False),
    gram: Optional[NDArray[dtype]] = None,
    Xy: Optional[NDArray[dtype]] = None,
    coef_init: Optional[NDArray[dtype]] = None,
    return_n_iter: Bool = False,
    positive: Bool = False,
    max_iter: Int = 1000,
    tol: Float64 = 1e-4,
    early_stopping: Bool = True,
    selection: String = "cyclic",
    random_state: Optional[Int] = None,
    sample_weight: Optional[NDArray[dtype]] = None,
) raises -> CoordinatePathResult[dtype]:
    """Fit a warm-started elastic-net path for vector or matrix targets."""
    if not isfinite(l1_ratio) or l1_ratio < 0 or l1_ratio > 1:
        raise Error("ValueError: l1_ratio must be in [0, 1]")
    if not isfinite(eps) or eps <= 0 or n_alphas < 1:
        raise Error("ValueError: eps and n_alphas must be positive")
    if not alphas and l1_ratio == 0:
        raise Error("ValueError: automatic alpha grids require l1_ratio > 0")
    if max_iter < 1 or not isfinite(tol) or tol < 0:
        raise Error("ValueError: max_iter must be positive and tol finite and nonnegative")

    var random = _random_selection(selection, random_state)
    validate_xy(X, y)
    var path_X = X.view_with_layout(X.shape, X.strides, X.offset)
    var path_y = y.view_with_layout(y.shape, y.strides, y.offset)
    if sample_weight:
        var normalized = _normalized_coordinate_weights(sample_weight.value(), X.shape[0])
        var prepared = preprocess_data(X, y, normalized^, fit_intercept=False)
        path_X = prepared.X.view()
        var prepared_y = prepared.y.view()
        if y.ndim == 1:
            prepared_y = prepared_y.view_with_layout(
                Shape(X.shape[0]), NDArrayStrides(1), prepared_y.offset,
            )
        path_y = prepared_y^
    if y.ndim == 2:
        if positive:
            raise Error("ValueError: positive=True requires a vector target")
        if gram:
            _ = _prepare_gram(path_X, False, gram)
        if Xy:
            ref cross = Xy.value()
            if cross.ndim != 2 or cross.shape[0] != X.shape[1] or cross.shape[1] != y.shape[1]:
                raise Error("ValueError: Xy must have shape (n_features, n_tasks)")
            check_finite(cross, "Xy", "coordinate_descent")
        var use_cross = Bool(gram) or precompute.or_else(X.shape[0] > X.shape[1])
        return _multitask_path(
            path_X, path_y, l1_ratio, eps, n_alphas, alphas, Xy, use_cross, coef_init,
            return_n_iter, max_iter, tol, early_stopping, random, random_state,
        )
    var n = Float64(X.shape[0])
    var p = X.shape[1]
    var start: NDArray[dtype]
    if coef_init:
        ref initial = coef_init.value()
        if initial.ndim != 1 or initial.shape[0] != p:
            raise Error("ValueError: coordinate solver needs coef (n_features,)")
        check_finite(initial, "initial", "coordinate_descent")
        start = compact_vector(initial)
    else:
        start = zeros[dtype](Shape(p))
    if Xy:
        ref cross = Xy.value()
        if cross.ndim != 1 or cross.shape[0] != p:
            raise Error("ValueError: Xy must have shape (n_features,)")
        check_finite(cross, "Xy", "coordinate_descent")

    var use_gram = Bool(gram) or precompute.or_else(X.shape[0] > p)
    var design = Optional[_CoordinateDesign[dtype]]()
    var path_gram = Optional[NDArray[dtype]]()
    var cross = zeros[dtype](Shape(0))
    var norm = Float64(0)
    var max_correlation = Float64(0)
    if use_gram:
        check_finite(path_X, "X", "coordinate_descent")
        check_finite(path_y, "y", "coordinate_descent")
        path_gram = _prepare_gram(path_X, True, gram)
        if Xy:
            cross = compact_vector(Xy.value())
        else:
            cross = transpose_product(path_X, path_y)
            check_finite(cross, "Xy", "coordinate_descent")
        norm = _gram_target_norm(path_y)
        if not alphas:
            for j in range(p):
                var value = Float64(cross.unsafe_get(j))
                max_correlation = max(max_correlation, value if positive else abs(value))
    else:
        design = _CoordinateDesign(path_X, path_y)
        if not alphas:
            max_correlation = design.value().max_correlation(positive)

    var alpha_max = max_correlation / (n * l1_ratio) if not alphas else 0.0
    var grid = _path_alphas(alphas, n_alphas, alpha_max, eps)
    var count = grid.shape[0]
    var coefs = zeros[dtype](Shape(p, count))
    var gaps = zeros[DType.float64](Shape(count))
    var iterations = List[Int]()
    var rng = Optional[RandomStateHandle[MutUntrackedOrigin]]()
    if random:
        rng = check_random_state(random_state)
    for i in range(count):
        var alpha = grid.unsafe_get(i)
        var seed = Optional[UInt32]()
        if random:
            seed = UInt32(rng.value()[].randint(2147483647))
        var l1 = alpha * l1_ratio * n
        var l2 = alpha * (1 - l1_ratio) * n
        var solved: CoordinateResult[dtype]
        if path_gram:
            if not isfinite(Scalar[dtype](l1)) or not isfinite(Scalar[dtype](l2)):
                raise Error("ValueError: coordinate penalties exceed the Gram solver dtype range")
            solved = coordinate_descent_gram(
                path_gram.value(), cross, start.copy(), norm, l1, l2, max_iter, tol,
                positive=positive, early_stopping=early_stopping, random_seed=seed,
            )
        else:
            solved = design.value().solve(
                start, l1, l2, max_iter, tol, positive,
                early_stopping=early_stopping, random_seed=seed,
            )
        for j in range(p):
            coefs.unsafe_set(j * count + i, solved.coef.unsafe_get(j))
        gaps.unsafe_set(i, solved.dual_gap / n)
        if return_n_iter:
            iterations.append(solved.iterations)
        swap(start, solved.coef)
    var counts = Optional[List[Int]](iterations^) if return_n_iter else None
    return CoordinatePathResult[dtype](grid^, coefs^, gaps^, counts^)


def _multitask_path[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], l1_ratio: Float64, eps: Float64,
    n_alphas: Int, alphas: Optional[NDArray[DType.float64]],
    Xy: Optional[NDArray[dtype]], use_cross: Bool,
    coef_init: Optional[NDArray[dtype]], return_n_iter: Bool, max_iter: Int,
    tol: Float64, early_stopping: Bool, random: Bool, random_state: Optional[Int],
) raises -> CoordinatePathResult[dtype]:
    check_finite(X, "X", "coordinate_descent")
    check_finite(y, "y", "coordinate_descent")
    var samples = Float64(X.shape[0])
    var features = X.shape[1]
    var tasks = y.shape[1]
    var start: NDArray[dtype]
    if coef_init:
        ref initial = coef_init.value()
        if initial.ndim != 2 or initial.shape[0] != tasks or initial.shape[1] != features:
            raise Error("ValueError: initial coefficients must have shape (n_tasks, n_features)")
        check_finite(initial, "initial", "coordinate_descent")
        start = compact_matrix(initial)
    else:
        start = zeros[dtype](Shape(tasks, features))

    var design = _MultiTaskDesign(X, y)
    var alpha_max = Float64(0)
    if not alphas:
        var largest = design.max_correlation(Xy) if use_cross else design.max_correlation(None)
        alpha_max = largest / (samples * l1_ratio)
    var grid = _path_alphas(alphas, n_alphas, alpha_max, eps)
    var count = grid.shape[0]
    var coefs = zeros[dtype](Shape(tasks, features, count))
    var gaps = zeros[DType.float64](Shape(count))
    var iterations = List[Int]()
    var rng = Optional[RandomStateHandle[MutUntrackedOrigin]]()
    if random:
        rng = check_random_state(random_state)
    for i in range(count):
        var alpha = grid.unsafe_get(i)
        var seed = Optional[UInt32]()
        if random:
            seed = UInt32(rng.value()[].randint(2147483647))
        var solved = design.solve(
            start, Scalar[dtype](alpha * l1_ratio * samples),
            Scalar[dtype](alpha * (1 - l1_ratio) * samples),
            max_iter, Scalar[dtype](tol), seed, early_stopping=early_stopping,
        )
        for j in range(start.size):
            coefs.unsafe_set(j * count + i, start.unsafe_get(j))
        gaps.unsafe_set(i, solved.dual_gap / samples)
        if return_n_iter:
            iterations.append(solved.iterations)
    var counts = Optional[List[Int]](iterations^) if return_n_iter else None
    return CoordinatePathResult[dtype](grid^, coefs^, gaps^, counts^)


def lasso_path[dtype: DType](
    X: NDArray[dtype],
    y: NDArray[dtype],
    *,
    eps: Float64 = 1e-3,
    n_alphas: Int = 100,
    alphas: Optional[NDArray[DType.float64]] = None,
    precompute: Optional[Bool] = Optional[Bool](False),
    gram: Optional[NDArray[dtype]] = None,
    Xy: Optional[NDArray[dtype]] = None,
    coef_init: Optional[NDArray[dtype]] = None,
    return_n_iter: Bool = False,
    positive: Bool = False,
    max_iter: Int = 1000,
    tol: Float64 = 1e-4,
    early_stopping: Bool = True,
    selection: String = "cyclic",
    random_state: Optional[Int] = None,
    sample_weight: Optional[NDArray[dtype]] = None,
) raises -> CoordinatePathResult[dtype]:
    """Fit a warm-started Lasso path for vector or matrix targets."""
    return enet_path(
        X, y, l1_ratio=1, eps=eps, n_alphas=n_alphas, alphas=alphas,
        precompute=precompute, gram=gram, Xy=Xy, coef_init=coef_init,
        return_n_iter=return_n_iter, positive=positive,
        max_iter=max_iter, tol=tol, early_stopping=early_stopping,
        selection=selection, random_state=random_state, sample_weight=sample_weight,
    )


@fieldwise_init
struct _FitResult[dtype: DType](Movable):
    var coef: NDArray[Self.dtype]
    var intercept: NDArray[Self.dtype]
    var gaps: NDArray[Self.dtype]
    var iterations: List[Int]
    var converged: List[Bool]


def _prepare_gram[dtype: DType](
    X: NDArray[dtype],
    var precompute: Bool,
    supplied: Optional[NDArray[dtype]],
    offset: Optional[NDArray[dtype]] = None,
) raises -> Optional[NDArray[dtype]]:
    var p = X.shape[1]
    if supplied:
        ref input_gram = supplied.value()
        var centered = False
        var first = p // 2
        var second = min(first + 1, p - 1)
        var first_offset = Float64(0)
        var second_offset = Float64(0)
        if offset:
            ref means = offset.value()
            for j in range(p):
                centered |= abs(Float64(means.unsafe_get(j))) > 1e-8
            first_offset = Float64(means.unsafe_get(first))
            second_offset = Float64(means.unsafe_get(second))
        if not centered:
            if input_gram.ndim != 2 or input_gram.shape[0] != p or input_gram.shape[1] != p:
                raise Error("ValueError: gram must have shape (n_features, n_features)")
            check_finite(input_gram, "gram", "ElasticNet")
            var gram = compact_matrix(input_gram)
            # Match sklearn's sampled-entry check on the prepared design.
            var expected = Float64(0)
            for i in range(X.shape[0]):
                var row = i * Int(X.strides[0])
                expected += (
                    (Float64(X.unsafe_get(row + first * Int(X.strides[1]))) - first_offset)
                    * (Float64(X.unsafe_get(row + second * Int(X.strides[1]))) - second_offset)
                )
            var actual = Float64(gram.unsafe_get(first * p + second))
            comptime relative = 1e-4 if dtype == DType.float32 else 1e-7
            if not isfinite(expected) or abs(expected - actual) > 1e-5 + relative * abs(actual):
                raise Error("ValueError: gram does not match the prepared design")
            return Optional(gram^)
        # The reference switches to auto when centering invalidates a supplied Gram.
        precompute = X.shape[0] > p
    if precompute:
        var computed = gram_matrix(X)
        check_finite(computed, "gram", "ElasticNet")
        return Optional(computed^)
    return None


def _gram_target_norm[dtype: DType](y: NDArray[dtype]) raises -> Float64:
    var norm = Float64(0)
    for i in range(y.shape[0]):
        var value = Float64(y.unsafe_get(i * Int(y.strides[0])))
        norm += value * value
    if not isfinite(Scalar[dtype](norm)):
        raise Error("ValueError: squared target norm exceeds the Gram solver dtype range")
    return norm


def _fit_coordinate[dtype: DType](
    X: NDArray[dtype],
    y: NDArray[dtype],
    sample_weight: Optional[NDArray[dtype]],
    initial: Optional[NDArray[dtype]],
    alpha: Float64,
    l1_ratio: Float64,
    fit_intercept: Bool,
    precompute: Bool,
    max_iter: Int,
    tol: Float64,
    positive: Bool,
    random_state: Optional[Int],
    selection: String,
    supplied_gram: Optional[NDArray[dtype]],
) raises -> _FitResult[dtype]:
    if not isfinite(alpha) or alpha < 0 or not isfinite(l1_ratio) or l1_ratio < 0 or l1_ratio > 1:
        raise Error("ValueError: alpha must be finite and nonnegative; l1_ratio must be in [0, 1]")
    if max_iter < 1 or not isfinite(tol) or tol < 0:
        raise Error("ValueError: max_iter must be positive and tol finite and nonnegative")
    var random = _random_selection(selection, random_state)
    var normalized = Optional[NDArray[dtype]](None)
    if sample_weight:
        if X.ndim != 2:
            raise Error("ValueError: X must be a matrix")
        normalized = _normalized_coordinate_weights(sample_weight.value(), X.shape[0])
    var data = preprocess_data(X, y, normalized, fit_intercept)
    var n = data.X.shape[0]
    var p = data.X.shape[1]
    var k = data.y.shape[1]
    var gram = _prepare_gram(data.X, precompute, supplied_gram, data.X_offset.view())
    var products = Optional[NDArray[dtype]]()
    if gram:
        check_finite(data.y, "y", "ElasticNet")
        var cross = transpose_product(data.X, data.y)
        check_finite(cross, "X.T @ y", "ElasticNet")
        products = cross^
    var coef = zeros[dtype](Shape(k, p))
    if initial:
        coef = canonical_coef(initial.value())
        if coef.shape[0] != k or coef.shape[1] != p:
            raise Error("ValueError: warm_start coefficients have incompatible target/feature shape")
    var gaps = zeros[dtype](Shape(k))
    var iterations = List[Int]()
    var converged = List[Bool]()
    for t in range(k):
        var target = zeros[dtype](Shape(n))
        var start = zeros[dtype](Shape(p))
        for i in range(n):
            target.unsafe_set(i, data.y.unsafe_get(i * k + t))
        for j in range(p):
            start.unsafe_set(j, coef.unsafe_get(t * p + j))
        var seed = Optional[UInt32]()
        if random:
            # Each independent target is a separate path in ElasticNet.fit.
            with check_random_state(random_state) as rng:
                seed = UInt32(rng[].randint(2147483647))
        var l1 = alpha * l1_ratio * Float64(n)
        var l2 = alpha * (1 - l1_ratio) * Float64(n)
        var solved: CoordinateResult[dtype]
        if gram:
            ref cross = products.value()
            var column = zeros[dtype](Shape(p))
            for j in range(p):
                column.unsafe_set(j, cross.unsafe_get(j * k + t))
            solved = coordinate_descent_gram(
                gram.value(), column, start^, _gram_target_norm(target), l1, l2, max_iter, tol,
                positive=positive, early_stopping=True, random_seed=seed,
            )
        else:
            solved = coordinate_descent(
                data.X, target, start, l1, l2, max_iter, tol, positive, random_seed=seed,
            )
        for j in range(p):
            coef.unsafe_set(t * p + j, solved.coef.unsafe_get(j))
        gaps.unsafe_set(t, Scalar[dtype](solved.dual_gap / Float64(n)))
        iterations.append(solved.iterations)
        converged.append(solved.converged)
    var intercept = set_intercept(coef, data.X_offset, data.y_offset, data.X_scale, fit_intercept)
    check_finite(intercept, "intercept", "ElasticNet")
    return _FitResult[dtype](public_coef(coef, k == 1), intercept^, gaps^, iterations^, converged^)

@fieldwise_init
struct ElasticNetParams(Copyable, Movable):
    var alpha: Float64
    var l1_ratio: Float64
    var fit_intercept: Bool
    var precompute: Bool
    var max_iter: Int
    var copy_X: Bool
    var tol: Float64
    var warm_start: Bool
    var positive: Bool
    var random_state: Optional[Int]
    var selection: String


struct ElasticNet[dtype: DType = DType.float64](Copyable, LinearRegressor, WeightedSupervisedEstimator):
    """ElasticNet with dense coordinate descent; see docs/api.md for typed diagnostics."""
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = ElasticNetParams
    comptime path = enet_path[Self.dtype]

    var alpha: Float64
    var l1_ratio: Float64
    var fit_intercept: Bool
    var precompute: Bool
    var max_iter: Int
    var copy_X: Bool
    var tol: Float64
    var warm_start: Bool
    var positive: Bool
    var random_state: Optional[Int]
    var selection: String
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var dual_gap_: NDArray[Self.dtype]
    var n_iter_: List[Int]
    var converged_: List[Bool]
    var n_features_in_: Int
    var _fitted: Bool

    def __init__(out self, alpha: Float64 = 1.0, *,
        l1_ratio: Float64 = 0.5,
        fit_intercept: Bool = True,
        precompute: Bool = False,
        max_iter: Int = 1000,
        copy_X: Bool = True,
        tol: Float64 = 1e-4,
        warm_start: Bool = False,
        positive: Bool = False,
        random_state: Optional[Int] = None,
        var selection: String = "cyclic",
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64, "Float32/Float64 required"
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.max_iter = max_iter
        self.copy_X = copy_X
        self.tol = tol
        self.warm_start = warm_start
        self.positive = positive
        self.random_state = random_state
        self.selection = selection^
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.dual_gap_ = zeros[Self.dtype](Shape(0))
        self.n_iter_ = List[Int]()
        self.converged_ = List[Bool]()
        self.n_features_in_ = 0
        self._fitted = False

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.alpha, self.l1_ratio, self.fit_intercept, self.precompute, self.max_iter, self.copy_X, self.tol, self.warm_start, self.positive, self.random_state, self.selection.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.alpha = params.alpha
        self.l1_ratio = params.l1_ratio
        self.fit_intercept = params.fit_intercept
        self.precompute = params.precompute
        self.max_iter = params.max_iter
        self.copy_X = params.copy_X
        self.tol = params.tol
        self.warm_start = params.warm_start
        self.positive = params.positive
        self.random_state = params.random_state
        self.selection = params.selection.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        alpha: Optional[Float64] = None,
        l1_ratio: Optional[Float64] = None,
        fit_intercept: Optional[Bool] = None,
        precompute: Optional[Bool] = None,
        max_iter: Optional[Int] = None,
        copy_X: Optional[Bool] = None,
        tol: Optional[Float64] = None,
        warm_start: Optional[Bool] = None,
        positive: Optional[Bool] = None,
        random_state: Optional[Int] = None,
        selection: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Update supplied keywords. Use the Params record to clear random_state."""
        if alpha:
            self.alpha = alpha.value()
        if l1_ratio:
            self.l1_ratio = l1_ratio.value()
        if fit_intercept:
            self.fit_intercept = fit_intercept.value()
        if precompute:
            self.precompute = precompute.value()
        if max_iter:
            self.max_iter = max_iter.value()
        if copy_X:
            self.copy_X = copy_X.value()
        if tol:
            self.tol = tol.value()
        if warm_start:
            self.warm_start = warm_start.value()
        if positive:
            self.positive = positive.value()
        if random_state:
            self.random_state = random_state
        if selection:
            self.selection = selection.value().copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(alpha=self.alpha, l1_ratio=self.l1_ratio, fit_intercept=self.fit_intercept, precompute=self.precompute, max_iter=self.max_iter, copy_X=self.copy_X, tol=self.tol, warm_start=self.warm_start, positive=self.positive, random_state=self.random_state, selection=self.selection.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self:
        self._fit(X, y, Optional(sample_weight.copy()))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Float64) raises -> ref[self] Self:
        # The reference explicitly ignores scalar weights (normalization cancels).
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, gram_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[gram_origin] gram: Self.Input,
    ) raises -> ref[self] Self:
        """Fit using a Gram matrix prepared for this design."""
        self._fit_gram(X, y, gram, None)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        gram_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[gram_origin] gram: Self.Input, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit_gram(X, y, gram, Optional(sample_weight.copy()))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, gram_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[gram_origin] gram: Self.Input, sample_weight: Float64,
    ) raises -> ref[self] Self:
        # Scalar weights cancel in the normalized objective.
        return self.fit(X, y, gram=gram)

    def _fit_gram(
        mut self, X: Self.Input, y: Self.Target, gram: Self.Input,
        sample_weight: Optional[Self.SampleWeight],
    ) raises:
        var gram_view = gram.view_with_layout(gram.shape, gram.strides, gram.offset)
        self._fit(X, y, sample_weight, supplied_gram=Optional(gram_view^))

    def _fit(
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        supplied_gram: Optional[Self.Input] = None,
    ) raises:
        var initial = Optional[NDArray[Self.dtype]](None)
        if self.warm_start and self._fitted:
            initial = self.coef_.copy()
        var solved = _fit_coordinate(
            X, y, sample_weight, initial, self.alpha, self.l1_ratio, self.fit_intercept,
            self.precompute, self.max_iter, self.tol, self.positive, self.random_state,
            self.selection, supplied_gram,
        )
        self.coef_ = solved.coef.copy()
        self.intercept_ = solved.intercept.copy()
        self.dual_gap_ = solved.gaps.copy()
        self.n_iter_ = solved.iterations.copy()
        self.converged_ = solved.converged.copy()
        self.n_features_in_ = X.shape[1]
        self._fitted = True

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, "ElasticNet")
        return public_prediction(linear_decision(X, canonical_coef(self.coef_), self.intercept_), self.coef_.ndim == 1)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)


@fieldwise_init
struct LassoParams(Copyable, Movable):
    var alpha: Float64
    var fit_intercept: Bool
    var precompute: Bool
    var max_iter: Int
    var copy_X: Bool
    var tol: Float64
    var warm_start: Bool
    var positive: Bool
    var random_state: Optional[Int]
    var selection: String


struct Lasso[dtype: DType = DType.float64](Copyable, LinearRegressor, WeightedSupervisedEstimator):
    """Lasso with dense coordinate descent; see docs/api.md for typed diagnostics."""
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = LassoParams
    comptime path = lasso_path[Self.dtype]

    var alpha: Float64
    var fit_intercept: Bool
    var precompute: Bool
    var max_iter: Int
    var copy_X: Bool
    var tol: Float64
    var warm_start: Bool
    var positive: Bool
    var random_state: Optional[Int]
    var selection: String
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var dual_gap_: NDArray[Self.dtype]
    var n_iter_: List[Int]
    var converged_: List[Bool]
    var n_features_in_: Int
    var _fitted: Bool

    def __init__(out self, alpha: Float64 = 1.0, *,
        fit_intercept: Bool = True,
        precompute: Bool = False,
        max_iter: Int = 1000,
        copy_X: Bool = True,
        tol: Float64 = 1e-4,
        warm_start: Bool = False,
        positive: Bool = False,
        random_state: Optional[Int] = None,
        var selection: String = "cyclic",
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64, "Float32/Float64 required"
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.max_iter = max_iter
        self.copy_X = copy_X
        self.tol = tol
        self.warm_start = warm_start
        self.positive = positive
        self.random_state = random_state
        self.selection = selection^
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.dual_gap_ = zeros[Self.dtype](Shape(0))
        self.n_iter_ = List[Int]()
        self.converged_ = List[Bool]()
        self.n_features_in_ = 0
        self._fitted = False

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.alpha, self.fit_intercept, self.precompute, self.max_iter, self.copy_X, self.tol, self.warm_start, self.positive, self.random_state, self.selection.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.alpha = params.alpha
        self.fit_intercept = params.fit_intercept
        self.precompute = params.precompute
        self.max_iter = params.max_iter
        self.copy_X = params.copy_X
        self.tol = params.tol
        self.warm_start = params.warm_start
        self.positive = params.positive
        self.random_state = params.random_state
        self.selection = params.selection.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        alpha: Optional[Float64] = None,
        fit_intercept: Optional[Bool] = None,
        precompute: Optional[Bool] = None,
        max_iter: Optional[Int] = None,
        copy_X: Optional[Bool] = None,
        tol: Optional[Float64] = None,
        warm_start: Optional[Bool] = None,
        positive: Optional[Bool] = None,
        random_state: Optional[Int] = None,
        selection: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Update supplied keywords. Use the Params record to clear random_state."""
        if alpha:
            self.alpha = alpha.value()
        if fit_intercept:
            self.fit_intercept = fit_intercept.value()
        if precompute:
            self.precompute = precompute.value()
        if max_iter:
            self.max_iter = max_iter.value()
        if copy_X:
            self.copy_X = copy_X.value()
        if tol:
            self.tol = tol.value()
        if warm_start:
            self.warm_start = warm_start.value()
        if positive:
            self.positive = positive.value()
        if random_state:
            self.random_state = random_state
        if selection:
            self.selection = selection.value().copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(alpha=self.alpha, fit_intercept=self.fit_intercept, precompute=self.precompute, max_iter=self.max_iter, copy_X=self.copy_X, tol=self.tol, warm_start=self.warm_start, positive=self.positive, random_state=self.random_state, selection=self.selection.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self:
        self._fit(X, y, Optional(sample_weight.copy()))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Float64) raises -> ref[self] Self:
        # The reference explicitly ignores scalar weights (normalization cancels).
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, gram_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[gram_origin] gram: Self.Input,
    ) raises -> ref[self] Self:
        """Fit using a Gram matrix prepared for this design."""
        self._fit_gram(X, y, gram, None)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        gram_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[gram_origin] gram: Self.Input, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit_gram(X, y, gram, Optional(sample_weight.copy()))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, gram_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[gram_origin] gram: Self.Input, sample_weight: Float64,
    ) raises -> ref[self] Self:
        # Scalar weights cancel in the normalized objective.
        return self.fit(X, y, gram=gram)

    def _fit_gram(
        mut self, X: Self.Input, y: Self.Target, gram: Self.Input,
        sample_weight: Optional[Self.SampleWeight],
    ) raises:
        var gram_view = gram.view_with_layout(gram.shape, gram.strides, gram.offset)
        self._fit(X, y, sample_weight, supplied_gram=Optional(gram_view^))

    def _fit(
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        supplied_gram: Optional[Self.Input] = None,
    ) raises:
        var initial = Optional[NDArray[Self.dtype]](None)
        if self.warm_start and self._fitted:
            initial = self.coef_.copy()
        var solved = _fit_coordinate(
            X, y, sample_weight, initial, self.alpha, 1.0, self.fit_intercept,
            self.precompute, self.max_iter, self.tol, self.positive, self.random_state,
            self.selection, supplied_gram,
        )
        self.coef_ = solved.coef.copy()
        self.intercept_ = solved.intercept.copy()
        self.dual_gap_ = solved.gaps.copy()
        self.n_iter_ = solved.iterations.copy()
        self.converged_ = solved.converged.copy()
        self.n_features_in_ = X.shape[1]
        self._fitted = True

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, "Lasso")
        return public_prediction(linear_decision(X, canonical_coef(self.coef_), self.intercept_), self.coef_.ndim == 1)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)
