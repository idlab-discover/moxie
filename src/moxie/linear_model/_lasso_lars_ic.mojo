# Adapted from sklearn/linear_model/_least_angle.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense Lasso model selection with Akaike or Bayesian information criteria."""

from std.math import abs, isfinite, isnan, nan

from numax.core.libm import log
from numojo import NDArray, Shape, zeros

from moxie.utils.validation import check_is_fitted
from moxie.warnings import FitWarning

from ._base import LinearRegressor
from ._least_angle import (
    LeastAnglePathResult,
    _CHOLESKY_EPS,
    _path_result,
    _validate_path_options,
)
from ._least_squares import LinearRegression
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
    transpose_product,
)


@fieldwise_init
struct LassoLarsICParams[dtype: DType](Copyable, Movable):
    """Configuration for information-criterion selection along the Lasso path."""

    var criterion: String
    var fit_intercept: Bool
    var verbose: Int
    var precompute: Optional[Bool]
    var max_iter: Int
    var eps: Float64
    var copy_X: Bool
    var positive: Bool
    var noise_variance: Optional[Float64]
    var gram: Optional[NDArray[Self.dtype]]


def _residual_sum_squares[dtype: DType](
    target: NDArray[dtype], prediction: NDArray[dtype],
) raises -> Float64:
    var total = Float64(0)
    for row in range(target.shape[0]):
        var residual = Float64(target.unsafe_get(row) - prediction.unsafe_get(row))
        total += residual * residual
    return total


def _estimate_noise_variance[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], fit_intercept: Bool, positive: Bool,
) raises -> Float64:
    var degrees_of_freedom = X.shape[0] - X.shape[1] - Int(fit_intercept)
    if degrees_of_freedom <= 0:
        raise Error(
            "ValueError: LassoLarsIC cannot estimate noise variance when "
            "n_samples <= n_features + fit_intercept. Supply noise_variance."
        )
    var ols = LinearRegression[dtype](fit_intercept=False, positive=positive)
    return _residual_sum_squares(y, ols.fit(X, y).predict(X)) / Float64(degrees_of_freedom)


def _criterion_path[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], path: NDArray[dtype],
    noise_variance: Float64, penalty: Float64, mut values: NDArray[DType.float64],
) raises -> Int:
    comptime epsilon = Scalar[dtype](
        1.1920928955078125e-7 if dtype == DType.float32 else 2.220446049250313e-16
    )
    comptime two_pi = Float64(6.283185307179586)
    var features = path.shape[0]
    var knots = path.shape[1]
    var coefficients = zeros[dtype](Shape(features, 1))
    var constant = Float64(X.shape[0]) * log(two_pi * noise_variance)
    var best = 0
    var best_value = nan[DType.float64]()
    for knot in range(knots):
        # The reference's log(0) and division by zero yield NaN for every knot.
        var value = nan[DType.float64]()
        if noise_variance != 0:
            var degrees_of_freedom = 0
            for feature in range(features):
                var coefficient = path.unsafe_get(feature * knots + knot)
                coefficients.unsafe_set(feature, coefficient)
                degrees_of_freedom += Int(abs(coefficient) > epsilon)
            var prediction = X @ coefficients
            value = (
                constant + _residual_sum_squares(y, prediction) / noise_variance
                + penalty * Float64(degrees_of_freedom)
            )
        if knot == 0 or value < best_value or (isnan(value) and not isnan(best_value)):
            best = knot
            best_value = value
        values.unsafe_set(knot, value)
    return best


struct LassoLarsIC[dtype: DType = DType.float64](Copyable, LinearRegressor):
    """Select a dense single-target Lasso fit by AIC or BIC."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = LassoLarsICParams[Self.dtype]

    var _params: Self.Params
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var alpha_: Scalar[Self.dtype]
    var alphas_: NDArray[Self.dtype]
    var criterion_: NDArray[DType.float64]
    var noise_variance_: Float64
    var n_iter_: Int
    var n_features_in_: Int
    var fit_warnings: List[FitWarning]
    var _fitted: Bool

    def __init__(
        out self, criterion: String = "aic", *, fit_intercept: Bool = True,
        verbose: Int = 0, precompute: Optional[Bool] = None, max_iter: Int = 500,
        eps: Float64 = _CHOLESKY_EPS, copy_X: Bool = True, positive: Bool = False,
        noise_variance: Optional[Float64] = None,
        gram: Optional[NDArray[Self.dtype]] = None,
    ) raises:
        self = Self(Self.Params(
            criterion, fit_intercept, verbose, precompute, max_iter, eps,
            copy_X, positive, noise_variance, gram.copy(),
        ))

    def __init__(out self, var params: Self.Params) raises:
        check_float_dtype[Self.dtype]()
        self._params = params^
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.alpha_ = 0
        self.alphas_ = zeros[Self.dtype](Shape(0))
        self.criterion_ = zeros[DType.float64](Shape(0))
        self.noise_variance_ = 0
        self.n_iter_ = 0
        self.n_features_in_ = 0
        self.fit_warnings = []
        self._fitted = False

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, criterion: Optional[String] = None,
        fit_intercept: Optional[Bool] = None, verbose: Optional[Int] = None,
        precompute: Optional[Bool] = None, max_iter: Optional[Int] = None,
        eps: Optional[Float64] = None, copy_X: Optional[Bool] = None,
        positive: Optional[Bool] = None, noise_variance: Optional[Float64] = None,
        gram: Optional[NDArray[Self.dtype]] = None,
    ) raises -> ref[self] Self:
        if criterion:
            self._params.criterion = criterion.value().copy()
        self._params.fit_intercept = fit_intercept.or_else(self._params.fit_intercept)
        self._params.verbose = verbose.or_else(self._params.verbose)
        self._params.max_iter = max_iter.or_else(self._params.max_iter)
        self._params.eps = eps.or_else(self._params.eps)
        self._params.copy_X = copy_X.or_else(self._params.copy_X)
        self._params.positive = positive.or_else(self._params.positive)
        if precompute:
            self._params.precompute = precompute
        if noise_variance:
            self._params.noise_variance = noise_variance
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
        return self.fit(X, y, copy_X=None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        copy_X: Optional[Bool],
    ) raises -> ref[self] Self:
        """Fit with borrowed inputs for either copy_X setting."""
        ref config = self._params
        if config.criterion != "aic" and config.criterion != "bic":
            raise Error("ValueError: criterion must be 'aic' or 'bic'")
        if config.verbose < 0:
            raise Error("ValueError: verbose must be nonnegative")
        if config.noise_variance:
            var variance = config.noise_variance.value()
            if not isfinite(variance) or variance < 0:
                raise Error("ValueError: noise_variance must be finite and nonnegative")
        _validate_path_options[Self.dtype](
            config.max_iter, 0, "lasso", config.eps, config.positive, allow_zero_eps=True,
        )
        if y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1):
            raise Error("ValueError: y must be a vector or a one-column matrix")

        var data = preprocess_data(X, y, None, config.fit_intercept, owner="LassoLarsIC")
        var samples = data.X.shape[0]
        var features = data.X.shape[1]
        check_finite(data.X, "centered X", "LassoLarsIC")
        check_finite(data.y, "centered y", "LassoLarsIC")
        var variance: Float64
        if config.noise_variance:
            variance = config.noise_variance.value()
        else:
            variance = _estimate_noise_variance(data.X, data.y, config.fit_intercept, config.positive)

        var xy = transpose_product(data.X, data.y)
        check_finite(xy, "Xy", "LassoLarsIC")
        var path: LeastAnglePathResult[Self.dtype]
        if Bool(config.gram) or config.precompute.or_else(samples > features):
            var gram: Self.Input
            if config.gram:
                ref supplied = config.gram.value()
                if supplied.ndim != 2 or supplied.shape != Shape(features, features):
                    raise Error("ValueError: Gram must have shape (features, features)")
                gram = supplied.view_with_layout(supplied.shape, supplied.strides, supplied.offset)
            else:
                gram = gram_matrix(data.X)
            check_finite(gram, "Gram", "LassoLarsIC")
            path = _path_result[direct=False](
                gram, xy, samples, config.max_iter, 0, "lasso", config.eps, True, config.positive,
            )
        else:
            path = _path_result[direct=True](
                data.X, xy, samples, config.max_iter, 0, "lasso", config.eps, True, config.positive,
            )

        var penalty = 2.0 if config.criterion == "aic" else log(Float64(samples))
        var criteria = zeros[DType.float64](path.alphas.shape)
        var best = _criterion_path(data.X, data.y, path.coefs, variance, penalty, criteria)
        var coefficients = zeros[Self.dtype](Shape(1, features))
        var knots = path.alphas.size
        for feature in range(features):
            coefficients.unsafe_set(feature, path.coefs.unsafe_get(feature * knots + best))
        var intercept = set_intercept(
            coefficients, data.X_offset, data.y_offset, data.X_scale, config.fit_intercept,
        )
        check_finite(coefficients, "coef", "LassoLarsIC")
        check_finite(intercept, "intercept", "LassoLarsIC")
        var coef = public_coef(coefficients, True)

        self.coef_ = coef^
        self.intercept_ = intercept^
        self.alpha_ = path.alphas.unsafe_get(best)
        self.alphas_ = path.alphas.view()
        self.criterion_ = criteria^
        self.noise_variance_ = variance
        self.n_iter_ = path.n_iter
        self.n_features_in_ = features
        self.fit_warnings = path.warnings.copy()
        self._fitted = True
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, "LassoLarsIC")
        return public_prediction(linear_decision(X, canonical_coef(self.coef_), self.intercept_), True)

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)
