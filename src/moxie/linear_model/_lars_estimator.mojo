# Adapted from sklearn/linear_model/_least_angle.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense least-angle and Lasso regression estimators."""

from std.math import isfinite

from numojo import NDArray, NDArrayStrides, Shape, zeros

from moxie.utils._random import check_random_state
from moxie.utils.validation import EstimatorClassName, check_is_fitted
from moxie.warnings import FitWarning

from ._base import LinearRegressor
from ._contracts import PreparedData, validate_xy
from ._least_angle import _CHOLESKY_EPS, _path_result, _validate_path_options
from ._linear_base import (
    canonical_coef,
    check_finite,
    check_float_dtype,
    check_predict_input,
    gram_matrix,
    linear_decision,
    preprocess_data,
    public_coef,
    public_prediction,
    r2_score,
    set_intercept,
    target_matrix,
    transpose_product,
)


@fieldwise_init
struct LeastAngleParams[dtype: DType](Copyable, Movable):
    """Configuration for a dense least-angle estimator."""

    var fit_intercept: Bool
    var verbose: Int
    var precompute: Optional[Bool]
    var gram: Optional[NDArray[Self.dtype]]
    var copy_X: Bool
    var fit_path: Bool
    var eps: Float64
    var jitter: Optional[Float64]
    var random_state: Optional[Int]
    var n_nonzero_coefs: Int
    var alpha: Float64
    var max_iter: Int
    var positive: Bool


def _jitter_target[dtype: DType](
    y: NDArray[dtype], jitter: Float64, seed: Optional[Int],
) raises -> NDArray[dtype]:
    """Apply the reference's NumPy broadcasting before centering."""
    var rows = y.shape[0]
    var outputs = y.shape[1] if y.ndim == 2 else 1
    if outputs != 1 and outputs != rows:
        raise Error("ValueError: jitter cannot broadcast across the target columns")
    var noise = List[Float64](capacity=rows)
    with check_random_state(seed) as rng:
        for _ in range(rows):
            noise.append(rng[].uniform(high=jitter))
    var target = target_matrix(y)
    var width = rows if y.ndim == 2 else 1
    var result = zeros[dtype](Shape(rows, width))
    for row in range(rows):
        for column in range(width):
            var source_column = 0 if outputs == 1 else column
            var offset = noise[row if y.ndim == 1 else column]
            result.unsafe_set(
                row * width + column,
                Scalar[dtype](Float64(target.unsafe_get(row * outputs + source_column)) + offset),
            )
    return result^


struct _LeastAngle[lasso: Bool, dtype: DType](Copyable, EstimatorClassName, LinearRegressor):
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = LeastAngleParams[Self.dtype]
    comptime _name = "LassoLars" if Self.lasso else "Lars"

    @staticmethod
    def name() -> String:
        return Self._name

    var _params: Self.Params
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var alphas_: List[NDArray[Self.dtype]]
    var active_: List[List[Int]]
    var coef_path_: List[NDArray[Self.dtype]]
    var n_iter_: List[Int]
    var fit_warnings: List[FitWarning]
    var n_features_in_: Int
    var _fitted: Bool

    def __init__(
        out self, *, fit_intercept: Bool = True, verbose: Int = 0,
        precompute: Optional[Bool] = None, n_nonzero_coefs: Int = 500,
        eps: Float64 = _CHOLESKY_EPS, copy_X: Bool = True, fit_path: Bool = True,
        jitter: Optional[Float64] = None, random_state: Optional[Int] = None,
        gram: Optional[NDArray[Self.dtype]] = None,
    ) raises where not Self.lasso:
        self = Self(Self.Params(
            fit_intercept, verbose, precompute, gram.copy(), copy_X, fit_path,
            eps, jitter, random_state, n_nonzero_coefs, 0.0, 500, False,
        ))

    def __init__(
        out self, alpha: Float64 = 1.0, *, fit_intercept: Bool = True, verbose: Int = 0,
        precompute: Optional[Bool] = None, max_iter: Int = 500,
        eps: Float64 = _CHOLESKY_EPS, copy_X: Bool = True, fit_path: Bool = True,
        positive: Bool = False, jitter: Optional[Float64] = None,
        random_state: Optional[Int] = None, gram: Optional[NDArray[Self.dtype]] = None,
    ) raises where Self.lasso:
        self = Self(Self.Params(
            fit_intercept, verbose, precompute, gram.copy(), copy_X, fit_path,
            eps, jitter, random_state, 500, alpha, max_iter, positive,
        ))

    def __init__(out self, var params: Self.Params) raises:
        check_float_dtype[Self.dtype]()
        self._params = params^
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.alphas_ = []
        self.active_ = []
        self.coef_path_ = []
        self.n_iter_ = []
        self.fit_warnings = []
        self.n_features_in_ = 0
        self._fitted = False

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, fit_intercept: Optional[Bool] = None,
        verbose: Optional[Int] = None, precompute: Optional[Bool] = None,
        copy_X: Optional[Bool] = None, fit_path: Optional[Bool] = None,
        eps: Optional[Float64] = None, jitter: Optional[Float64] = None,
        random_state: Optional[Int] = None, n_nonzero_coefs: Optional[Int] = None,
        alpha: Optional[Float64] = None, max_iter: Optional[Int] = None,
        positive: Optional[Bool] = None, gram: Optional[NDArray[Self.dtype]] = None,
    ) raises -> ref[self] Self:
        """Update supplied values. Use the record to clear optional settings."""
        comptime if Self.lasso:
            if n_nonzero_coefs:
                raise Error("ValueError: LassoLars uses max_iter")
        else:
            if alpha or max_iter or positive:
                raise Error("ValueError: Lars uses n_nonzero_coefs")
        self._params.fit_intercept = fit_intercept.or_else(self._params.fit_intercept)
        self._params.verbose = verbose.or_else(self._params.verbose)
        self._params.copy_X = copy_X.or_else(self._params.copy_X)
        self._params.fit_path = fit_path.or_else(self._params.fit_path)
        self._params.eps = eps.or_else(self._params.eps)
        self._params.n_nonzero_coefs = n_nonzero_coefs.or_else(self._params.n_nonzero_coefs)
        self._params.alpha = alpha.or_else(self._params.alpha)
        self._params.max_iter = max_iter.or_else(self._params.max_iter)
        self._params.positive = positive.or_else(self._params.positive)
        if precompute:
            self._params.precompute = precompute
        if jitter:
            self._params.jitter = jitter
        if random_state:
            self._params.random_state = random_state
        if gram:
            self._params.gram = gram.copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        Xy: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, Xy.view_with_layout(Xy.shape, Xy.strides, Xy.offset))
        return self

    def _fit(mut self, X: Self.Input, y: Self.Target, Xy: Optional[Self.Target]) raises:
        ref config = self._params
        var iterations = config.max_iter if Self.lasso else config.n_nonzero_coefs
        var alpha = config.alpha if Self.lasso else 0.0
        if not Self.lasso and iterations < 1:
            raise Error("ValueError: n_nonzero_coefs must be positive")
        self._fit_at(X, y, Xy, iterations, alpha)

    def _fit_at(
        mut self, X: Self.Input, y: Self.Target, Xy: Optional[Self.Target],
        iterations: Int, alpha: Float64,
    ) raises:
        ref config = self._params
        var method = "lasso" if Self.lasso else "lar"
        var positive = Self.lasso and config.positive
        _validate_path_options[Self.dtype](
            iterations, alpha, method, config.eps, positive, allow_zero_eps=True,
        )
        if config.verbose < 0:
            raise Error("ValueError: verbose must be nonnegative")
        if config.random_state:
            var seed = config.random_state.value()
            if seed < 0 or seed > 4294967295:
                raise Error("ValueError: random_state must be between 0 and 2**32 - 1")

        var data: PreparedData[Self.dtype]
        if config.jitter:
            var jitter = config.jitter.value()
            if not isfinite(jitter) or jitter < 0:
                raise Error("ValueError: jitter must be finite and nonnegative")
            validate_xy(X, y)
            check_finite(X, "X", Self._name)
            check_finite(y, "y", Self._name)
            var prepared_y = _jitter_target(y, jitter, config.random_state)
            data = preprocess_data(X, prepared_y, None, config.fit_intercept, owner=Self._name)
        else:
            data = preprocess_data(X, y, None, config.fit_intercept, owner=Self._name)
        var samples = data.X.shape[0]
        var features = data.X.shape[1]
        var outputs = data.y.shape[1]
        check_finite(data.X, "centered X", Self._name)
        check_finite(data.y, "centered y", Self._name)

        var covariances: NDArray[Self.dtype]
        if Xy:
            covariances = target_matrix(Xy.value())
            if covariances.shape != Shape(features, outputs):
                raise Error("ValueError: Xy must have shape (features, targets)")
        else:
            covariances = transpose_product(data.X, data.y)
        check_finite(covariances, "Xy", Self._name)

        var use_gram = Bool(config.gram) or config.precompute.or_else(samples > features or outputs > 1)
        var gram = zeros[Self.dtype](Shape(0, 0))
        if config.gram:
            ref supplied = config.gram.value()
            if supplied.ndim != 2 or supplied.shape != Shape(features, features):
                raise Error("ValueError: Gram must have shape (features, features)")
            gram = supplied.view_with_layout(supplied.shape, supplied.strides, supplied.offset)
        elif use_gram:
            gram = gram_matrix(data.X)
        if use_gram:
            check_finite(gram, "Gram", Self._name)

        var coef = zeros[Self.dtype](Shape(outputs, features))
        var alphas = List[NDArray[Self.dtype]](capacity=outputs)
        var active = List[List[Int]]()
        var paths = List[NDArray[Self.dtype]]()
        var n_iter = List[Int](capacity=outputs)
        var diagnostics = List[FitWarning]()
        for target in range(outputs):
            var xy = covariances.view_with_layout(
                Shape(features), NDArrayStrides(outputs), target,
            )
            var path = _path_result[direct=False](
                gram, xy, samples, iterations, alpha, method, config.eps, config.fit_path, positive,
            ) if use_gram else _path_result[direct=True](
                data.X, xy, samples, iterations, alpha, method, config.eps, config.fit_path, positive,
            )
            var knots = path.alphas.shape[0]
            for feature in range(features):
                var endpoint = (feature + 1) * knots - 1
                coef.unsafe_set(target * features + feature, path.coefs.unsafe_get(endpoint))
            for warning in path.warnings:
                diagnostics.append(warning.copy())
            n_iter.append(path.n_iter)
            alphas.append(path.alphas.view())
            if config.fit_path:
                active.append(path.active.copy())
                paths.append(path.coefs.view())
        var intercept = set_intercept(
            coef, data.X_offset, data.y_offset, data.X_scale, config.fit_intercept,
        )
        check_finite(coef, "coef", Self._name)
        check_finite(intercept, "intercept", Self._name)
        var coefficients = public_coef(coef, outputs == 1 and config.fit_path)

        self.coef_ = coefficients^
        self.intercept_ = intercept^
        self.alphas_ = alphas^
        self.active_ = active^
        self.coef_path_ = paths^
        self.n_iter_ = n_iter^
        self.fit_warnings = diagnostics^
        self.n_features_in_ = features
        self._fitted = True

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, Self._name)
        var decision = linear_decision(X, canonical_coef(self.coef_), self.intercept_)
        return public_prediction(decision, self.coef_.ndim == 1)

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)


comptime Lars[dtype: DType = DType.float64] = _LeastAngle[False, dtype]
comptime LassoLars[dtype: DType = DType.float64] = _LeastAngle[True, dtype]
