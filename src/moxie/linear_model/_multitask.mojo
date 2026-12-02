# Adapted from sklearn/linear_model/_coordinate_descent.py and _cd_fast.pyx.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense multi-task elastic net with feature-wise group shrinkage."""

from std.math import isfinite

from moxie.utils._random import check_random_state
from moxie.base import WeightedSupervisedEstimator
from moxie.linear_model._base import LinearRegressor
from moxie.linear_model._cd_fast import _MultiTaskDesign
from moxie.linear_model._contracts import validate_weights
from moxie.linear_model._coordinate_descent import _random_selection, enet_path
from moxie.linear_model._linear_base import (
    check_finite,
    check_predict_input,
    linear_decision,
    preprocess_data,
    r2_score,
    set_intercept,
)
from moxie.utils.validation import EstimatorClassName, check_is_fitted
from numojo import NDArray, Shape, zeros


@fieldwise_init
struct MultiTaskElasticNetParams(Copyable, Movable):
    var alpha: Float64
    var fit_intercept: Bool
    var copy_X: Bool
    var max_iter: Int
    var tol: Float64
    var warm_start: Bool
    var random_state: Optional[Int]
    var selection: String
    var l1_ratio: Float64


@fieldwise_init
struct MultiTaskLassoParams(Copyable, Movable):
    var alpha: Float64
    var fit_intercept: Bool
    var copy_X: Bool
    var max_iter: Int
    var tol: Float64
    var warm_start: Bool
    var random_state: Optional[Int]
    var selection: String


struct _MultiTask[lasso: Bool, dtype: DType = DType.float64](
    Copyable, EstimatorClassName, LinearRegressor, WeightedSupervisedEstimator
):
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = MultiTaskLassoParams if Self.lasso else MultiTaskElasticNetParams
    comptime path = enet_path[Self.dtype]
    comptime _name = "MultiTaskLasso" if Self.lasso else "MultiTaskElasticNet"

    @staticmethod
    def name() -> String:
        return Self._name

    var alpha: Float64
    var l1_ratio: Float64
    var fit_intercept: Bool
    var copy_X: Bool
    var max_iter: Int
    var tol: Float64
    var warm_start: Bool
    var random_state: Optional[Int]
    var selection: String

    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var dual_gap_: Float64
    var eps_: Float64
    var n_iter_: Int
    var converged_: Bool
    var n_features_in_: Int
    var _fitted: Bool

    def __init__(
        out self, alpha: Float64 = 1.0, *, l1_ratio: Float64 = 0.5,
        fit_intercept: Bool = True, max_iter: Int = 1000, copy_X: Bool = True,
        tol: Float64 = 1e-4, warm_start: Bool = False,
        random_state: Optional[Int] = None, var selection: String = "cyclic",
    ) raises where not Self.lasso:
        self = Self(
            _params=MultiTaskElasticNetParams(
                alpha, fit_intercept, copy_X, max_iter, tol,
                warm_start, random_state, selection^, l1_ratio,
            ),
        )

    def __init__(
        out self, alpha: Float64 = 1.0, *, fit_intercept: Bool = True,
        copy_X: Bool = True, max_iter: Int = 1000, tol: Float64 = 1e-4,
        warm_start: Bool = False, random_state: Optional[Int] = None,
        var selection: String = "cyclic",
    ) raises where Self.lasso:
        self = Self(
            _params=MultiTaskElasticNetParams(
                alpha, fit_intercept, copy_X, max_iter, tol,
                warm_start, random_state, selection^, 1.0,
            ),
        )

    def __init__(out self, *, _params: MultiTaskElasticNetParams) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.dual_gap_ = 0
        self.eps_ = 0
        self.n_iter_ = 0
        self.converged_ = False
        self.n_features_in_ = 0
        self._fitted = False
        self.alpha = _params.alpha
        self.fit_intercept = _params.fit_intercept
        self.copy_X = _params.copy_X
        self.max_iter = _params.max_iter
        self.tol = _params.tol
        self.warm_start = _params.warm_start
        self.random_state = _params.random_state
        self.selection = _params.selection.copy()
        self.l1_ratio = 1.0 if Self.lasso else _params.l1_ratio

    def _elastic_params(self) -> MultiTaskElasticNetParams:
        return MultiTaskElasticNetParams(
            self.alpha, self.fit_intercept, self.copy_X, self.max_iter, self.tol,
            self.warm_start, self.random_state, self.selection.copy(), self.l1_ratio,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        comptime if Self.lasso:
            var params = MultiTaskLassoParams(
                self.alpha, self.fit_intercept, self.copy_X, self.max_iter, self.tol,
                self.warm_start, self.random_state, self.selection.copy(),
            )
            return rebind[Self.Params](params^).copy()
        else:
            var params = self._elastic_params()
            return rebind[Self.Params](params^).copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        comptime if Self.lasso:
            ref config = rebind[MultiTaskLassoParams](params)
            self._set_config(MultiTaskElasticNetParams(
                config.alpha, config.fit_intercept, config.copy_X, config.max_iter, config.tol,
                config.warm_start, config.random_state, config.selection.copy(), 1.0,
            ))
        else:
            self._set_config(rebind[MultiTaskElasticNetParams](params))
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        alpha: Optional[Float64] = None,
        l1_ratio: Optional[Float64] = None,
        fit_intercept: Optional[Bool] = None,
        copy_X: Optional[Bool] = None,
        max_iter: Optional[Int] = None,
        tol: Optional[Float64] = None,
        warm_start: Optional[Bool] = None,
        random_state: Optional[Int] = None,
        selection: Optional[String] = None,
    ) raises -> ref[self] Self:
        comptime if Self.lasso:
            if l1_ratio:
                raise Error("ValueError: MultiTaskLasso fixes l1_ratio at 1")
        self.alpha = alpha.or_else(self.alpha)
        self.l1_ratio = l1_ratio.or_else(self.l1_ratio)
        self.fit_intercept = fit_intercept.or_else(self.fit_intercept)
        self.copy_X = copy_X.or_else(self.copy_X)
        self.max_iter = max_iter.or_else(self.max_iter)
        self.tol = tol.or_else(self.tol)
        self.warm_start = warm_start.or_else(self.warm_start)
        if random_state:
            self.random_state = random_state
        if selection:
            self.selection = selection.value().copy()
        return self

    def _set_config(mut self, params: MultiTaskElasticNetParams):
        self.alpha = params.alpha
        self.fit_intercept = params.fit_intercept
        self.copy_X = params.copy_X
        self.max_iter = params.max_iter
        self.tol = params.tol
        self.warm_start = params.warm_start
        self.random_state = params.random_state
        self.selection = params.selection.copy()
        self.l1_ratio = params.l1_ratio

    def __sklearn_clone__(self) raises -> Self:
        return Self(_params=self._elastic_params())

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        if X.ndim != 2:
            raise Error("ValueError: X must be a dense matrix")
        var samples = X.shape[0]
        validate_weights(sample_weight, samples)
        var weights = zeros[Self.dtype](Shape(samples))
        var stride = Int(sample_weight.strides[0])
        var largest = Float64(0)
        for i in range(samples):
            largest = max(largest, Float64(sample_weight.unsafe_get(i * stride)))
        var total = Float64(0)
        for i in range(samples):
            total += Float64(sample_weight.unsafe_get(i * stride)) / largest
        for i in range(samples):
            var scaled = Float64(sample_weight.unsafe_get(i * stride)) / largest
            weights.unsafe_set(i, Scalar[Self.dtype](scaled * Float64(samples) / total))
        self._fit(X, y, Optional(weights^))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, sample_weight: Float64,
    ) raises -> ref[self] Self:
        # A scalar weight is treated as the unweighted fit by the reference.
        return self.fit(X, y)

    def _fit(
        mut self, X: Self.Input, y: Self.Target, weights: Optional[Self.SampleWeight],
    ) raises:
        if y.ndim != 2:
            raise Error("ValueError: multi-task regression requires a matrix target")
        var ratio = 1.0 if Self.lasso else self.l1_ratio
        if (
            not isfinite(self.alpha) or self.alpha < 0
            or not isfinite(ratio) or ratio < 0 or ratio > 1
        ):
            raise Error("ValueError: alpha must be finite and nonnegative and l1_ratio in [0, 1]")
        if self.max_iter < 1 or not isfinite(self.tol) or self.tol < 0:
            raise Error("ValueError: max_iter must be positive and tol finite and nonnegative")
        var random = _random_selection(self.selection, self.random_state)
        var data = preprocess_data(X, y, weights, self.fit_intercept, owner=Self._name)
        var features = X.shape[1]
        var tasks = y.shape[1]
        var coef: Self.Input
        if self.warm_start and self._fitted:
            if (
                self.coef_.ndim != 2
                or self.coef_.shape[0] != tasks or self.coef_.shape[1] != features
            ):
                raise Error("ValueError: warm_start requires the fitted task and feature counts")
            check_finite(self.coef_, "initial coef", Self._name)
            coef = self.coef_.contiguous()
        else:
            coef = zeros[Self.dtype](Shape(tasks, features))
        var seed = Optional[UInt32]()
        if random:
            with check_random_state(self.random_state) as rng:
                seed = UInt32(rng[].randint(2147483647))
        var samples = Float64(X.shape[0])
        var design = _MultiTaskDesign(data.X, data.y)
        var solved = design.solve(
            coef, Scalar[Self.dtype](self.alpha * ratio * samples),
            Scalar[Self.dtype](self.alpha * (1 - ratio) * samples),
            self.max_iter, Scalar[Self.dtype](self.tol), seed,
        )
        var intercept = set_intercept(
            coef, data.X_offset, data.y_offset, data.X_scale, self.fit_intercept,
        )
        check_finite(intercept, "intercept", Self._name)
        self.intercept_ = intercept^
        self.dual_gap_ = solved.dual_gap / samples
        self.eps_ = solved.threshold
        self.n_iter_ = solved.iterations
        self.converged_ = solved.converged
        self.coef_ = coef^
        self.n_features_in_ = features
        self._fitted = True

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, Self._name)
        return linear_decision(X, self.coef_, self.intercept_)

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)


comptime MultiTaskElasticNet[dtype: DType = DType.float64] = _MultiTask[False, dtype]
comptime MultiTaskLasso[dtype: DType = DType.float64] = _MultiTask[True, dtype]
