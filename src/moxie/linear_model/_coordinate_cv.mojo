# Adapted from sklearn/linear_model/_coordinate_descent.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Cross-validated dense coordinate regression."""

from max.algorithm import parallelize
from numojo import NDArray, Shape, zeros
from std.math import hypot, inf, isfinite
from std.sys import num_logical_cores, stderr
from std.utils import Variant

from moxie.base import WeightedSupervisedEstimator
from moxie.model_selection._indices import IndexSplit
from moxie.model_selection._split import select_rows
from moxie.utils.validation import EstimatorClassName, check_is_fitted

from ._base import LinearRegressor
from ._contracts import validate_weights, validate_xy
from ._coordinate_descent import (
    CoordinatePathResult, _fit_coordinate, _normalized_coordinate_weights, _path_alphas,
    _prepare_gram, _random_selection, enet_path,
)
from ._linear_base import (
    canonical_coef, check_finite, check_float_dtype, check_predict_input,
    linear_decision, preprocess_data, public_prediction, r2_score, transpose_product,
)
from ._linear_cv import LinearCV
from ._multitask import MultiTaskElasticNet

comptime _AlphaGrid = Variant[Int, List[Float64]]
comptime _Ratios = Variant[Float64, List[Float64]]


@fieldwise_init
struct CoordinateCVParams[dtype: DType](Copyable, Movable):
    """Configuration shared by dense coordinate CV estimators."""

    var alphas: _AlphaGrid
    var l1_ratio: _Ratios
    var eps: Float64
    var fit_intercept: Bool
    var precompute: Optional[Bool]
    var gram: Optional[NDArray[Self.dtype]]
    var max_iter: Int
    var tol: Float64
    var copy_X: Bool
    var cv: LinearCV
    var verbose: Int
    var n_jobs: Optional[Int]
    var positive: Bool
    var random_state: Optional[Int]
    var selection: String


def _one_target[dtype: DType](y: NDArray[dtype]) raises -> NDArray[dtype]:
    if y.ndim == 1:
        return y.view_with_layout(y.shape, y.strides, y.offset)
    if y.shape[1] != 1:
        raise Error("ValueError: coordinate CV requires a vector or one-column target")
    return y.view_with_layout(Shape(y.shape[0]), y.strides.pop(1), y.offset)


def _fold_mse[dtype: DType, //, multitask: Bool](
    X: NDArray[dtype], y: NDArray[dtype], weights: Optional[NDArray[dtype]],
    split: IndexSplit, grid: NDArray[DType.float64], ratio: Float64,
    config: CoordinateCVParams[dtype],
) raises -> NDArray[DType.float64]:
    var train_weights = Optional[NDArray[dtype]]()
    var test_weights = Optional[NDArray[dtype]]()
    if weights:
        train_weights = _normalized_coordinate_weights(
            select_rows(weights.value(), split.train), split.train.size,
        )
        test_weights = _normalized_coordinate_weights(
            select_rows(weights.value(), split.test), split.test.size,
        )
    var data = preprocess_data(
        select_rows(X, split.train), select_rows(y, split.train), train_weights,
        config.fit_intercept, owner="coordinate CV",
    )
    var gram = Optional[NDArray[dtype]]()
    var use_gram = False
    comptime if not multitask:
        use_gram = config.precompute.or_else(split.train.size > X.shape[1])
        if config.gram:
            gram = _prepare_gram(data.X, False, config.gram, data.X_offset.view())
            use_gram = Bool(gram)
    var train_y = data.y.view() if multitask else _one_target(data.y)
    var path = enet_path(
        data.X, train_y, l1_ratio=ratio, alphas=grid.copy(),
        precompute=use_gram, gram=gram^, positive=config.positive,
        max_iter=config.max_iter, tol=config.tol, selection=config.selection,
        random_state=config.random_state,
    )
    var test_y = select_rows(y, split.test)
    var test_X = select_rows(X, split.test)
    var count = grid.shape[0]
    var tasks = y.shape[1] if multitask else 1
    var mse = zeros[DType.float64](Shape(count))
    var mass = Float64(split.test.size)
    if test_weights:
        mass = 0
        for row in range(split.test.size):
            mass += Float64(test_weights.value().unsafe_get(row))
    # Keep held-out prediction storage to one task at a time.
    for task in range(tasks):
        var coefs: NDArray[dtype]
        comptime if multitask:
            coefs = path.coefs.view_with_layout(
                Shape(X.shape[1], count), path.coefs.strides.pop(0),
                path.coefs.offset + task * Int(path.coefs.strides[0]),
            )
        else:
            coefs = path.coefs.view()
        var predictions = test_X @ coefs
        var intercepts = transpose_product(coefs, data.X_offset)
        var y_offset = data.y_offset.unsafe_get(task)
        for column in range(count):
            intercepts.unsafe_set(column, y_offset - intercepts.unsafe_get(column))
        for row in range(split.test.size):
            var weight = Float64(1)
            if test_weights:
                weight = Float64(test_weights.value().unsafe_get(row))
            var target = test_y.unsafe_get(row * tasks + task)
            for column in range(count):
                var residual = Float64(
                    predictions.unsafe_get(row * count + column) - target
                    + intercepts.unsafe_get(column),
                )
                mse.unsafe_set(
                    column, mse.unsafe_get(column) + weight * residual * residual,
                )
    for column in range(count):
        mse.unsafe_set(column, mse.unsafe_get(column) / mass / Float64(tasks))
    return mse^


@fieldwise_init
struct _FoldResult(Movable):
    var mse: Optional[NDArray[DType.float64]]
    var error: Optional[String]


def _fold_errors[dtype: DType, //, multitask: Bool](
    X: NDArray[dtype], y: NDArray[dtype], weights: Optional[NDArray[dtype]],
    splits: List[IndexSplit], grid: NDArray[DType.float64], ratio: Float64,
    config: CoordinateCVParams[dtype], workers: Int,
) raises -> List[NDArray[DType.float64]]:
    var results = List[NDArray[DType.float64]](capacity=len(splits))
    if workers == 1:
        for i in range(len(splits)):
            results.append(_fold_mse[multitask](X, y, weights, splits[i], grid, ratio, config))
        return results^
    var slots = List[_FoldResult](capacity=len(splits))
    for _ in range(len(splits)):
        slots.append(_FoldResult(None, None))
    var output = slots.unsafe_ptr()

    def work(fold: Int) {X, y, weights, splits, grid, ratio, config, output}:
        try:
            output[unsafe_offset=fold].mse = _fold_mse[multitask](
                X, y, weights, splits[fold], grid, ratio, config,
            )
        except error:
            output[unsafe_offset=fold].error = String(error)

    parallelize(work, len(splits), workers)
    for i in range(len(slots)):
        if slots[i].error:
            raise Error(slots[i].error.value())
        results.append(slots[i].mse.take())
    return results^


struct _CoordinateCV[lasso: Bool, dtype: DType, multitask: Bool = False](
    Copyable, EstimatorClassName, LinearRegressor, WeightedSupervisedEstimator,
):
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = CoordinateCVParams[Self.dtype]
    comptime _gap_dtype = DType.float64 if Self.multitask else Self.dtype
    comptime _base_name = "LassoCV" if Self.lasso else "ElasticNetCV"
    comptime _name = ("MultiTask" + Self._base_name) if Self.multitask else Self._base_name

    @staticmethod
    def name() -> String:
        return Self._name

    var _params: Self.Params
    var alphas_: NDArray[DType.float64]
    var mse_path_: NDArray[DType.float64]
    var alpha_: Float64
    var l1_ratio_: Float64
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var dual_gap_: Scalar[Self._gap_dtype]
    var n_iter_: Int
    var converged_: Bool
    var n_features_in_: Int

    def __init__(
        out self, *, var l1_ratio: _Ratios = (1.0 if Self.lasso else 0.5),
        var alphas: _AlphaGrid = 100, eps: Float64 = 1e-3,
        fit_intercept: Bool = True, precompute: Optional[Bool] = None,
        gram: Optional[Self.Input] = None, max_iter: Int = 1000, tol: Float64 = 1e-4,
        copy_X: Bool = True, cv: LinearCV = LinearCV(5), verbose: Int = 0,
        n_jobs: Optional[Int] = None, positive: Bool = False,
        random_state: Optional[Int] = None, var selection: String = "cyclic",
    ) raises:
        self = Self(Self.Params(
            alphas^, l1_ratio^, eps, fit_intercept, precompute, gram.copy(),
            max_iter, tol, copy_X, cv.copy(), verbose, n_jobs, positive, random_state,
            selection^,
        ))

    def __init__(out self, var params: Self.Params) raises:
        check_float_dtype[Self.dtype]()
        self._params = params^
        self.alphas_ = zeros[DType.float64](Shape(0))
        self.mse_path_ = zeros[DType.float64](Shape(0, 0))
        self.alpha_ = 0
        self.l1_ratio_ = 0
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.dual_gap_ = 0
        self.n_iter_ = 0
        self.converged_ = False
        self.n_features_in_ = 0

    @staticmethod
    def path(
        X: Self.Input, y: Self.Target, *,
        l1_ratio: Float64 = (1.0 if Self.lasso else 0.5),
        eps: Float64 = 1e-3, n_alphas: Int = 100,
        var alphas: Optional[NDArray[DType.float64]] = None,
        precompute: Optional[Bool] = Optional[Bool](False),
        var gram: Optional[Self.Input] = None, var Xy: Optional[Self.Input] = None,
        var coef_init: Optional[Self.Input] = None, return_n_iter: Bool = False,
        positive: Bool = False, max_iter: Int = 1000, tol: Float64 = 1e-4,
        early_stopping: Bool = True, selection: String = "cyclic",
        random_state: Optional[Int] = None, var sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> CoordinatePathResult[Self.dtype]:
        if Self.lasso and l1_ratio != 1:
            raise Error(String("ValueError: ", Self._name, " fixes l1_ratio at 1"))
        return enet_path(
            X, y, l1_ratio=l1_ratio, eps=eps, n_alphas=n_alphas, alphas=alphas^,
            precompute=precompute, gram=gram^, Xy=Xy^, coef_init=coef_init^,
            return_n_iter=return_n_iter, positive=positive, max_iter=max_iter,
            tol=tol, early_stopping=early_stopping, selection=selection,
            random_state=random_state, sample_weight=sample_weight^,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, l1_ratio: Variant[NoneType, Float64, List[Float64]] = NoneType(),
        alphas: Variant[NoneType, Int, List[Float64]] = NoneType(), eps: Optional[Float64] = None,
        fit_intercept: Optional[Bool] = None, precompute: Optional[Bool] = None,
        gram: Optional[Self.Input] = None, max_iter: Optional[Int] = None,
        tol: Optional[Float64] = None, copy_X: Optional[Bool] = None,
        cv: Variant[NoneType, Int, LinearCV] = NoneType(), verbose: Optional[Int] = None,
        n_jobs: Optional[Int] = None, positive: Optional[Bool] = None,
        random_state: Optional[Int] = None, selection: Optional[String] = None,
    ) raises -> ref[self] Self:
        self._params.eps = eps.or_else(self._params.eps)
        self._params.fit_intercept = fit_intercept.or_else(self._params.fit_intercept)
        self._params.max_iter = max_iter.or_else(self._params.max_iter)
        self._params.tol = tol.or_else(self._params.tol)
        self._params.copy_X = copy_X.or_else(self._params.copy_X)
        self._params.verbose = verbose.or_else(self._params.verbose)
        self._params.positive = positive.or_else(self._params.positive)
        if alphas.isa[Int]():
            self._params.alphas = alphas[Int]
        elif alphas.isa[List[Float64]]():
            self._params.alphas = alphas[List[Float64]].copy()
        if l1_ratio.isa[Float64]():
            self._params.l1_ratio = l1_ratio[Float64]
        elif l1_ratio.isa[List[Float64]]():
            self._params.l1_ratio = l1_ratio[List[Float64]].copy()
        if precompute:
            self._params.precompute = precompute
        if gram:
            self._params.gram = gram.copy()
        if cv.isa[Int]():
            self._params.cv = LinearCV(cv[Int])
        elif cv.isa[LinearCV]():
            self._params.cv = cv[LinearCV].copy()
        if n_jobs:
            self._params.n_jobs = n_jobs
        if random_state:
            self._params.random_state = random_state
        if selection:
            self._params.selection = selection.value().copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return self.n_features_in_ > 0

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var weights = sample_weight.view_with_layout(
            sample_weight.shape, sample_weight.strides, sample_weight.offset,
        )
        self._fit(X, y, weights^)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, sample_weight: Float64,
    ) raises -> ref[self] Self:
        # A scalar weight cancels in every normalized training and test objective.
        return self.fit(X, y)

    def _fit(
        mut self, X: Self.Input, input_y: Self.Target, weights: Optional[Self.SampleWeight],
    ) raises:
        validate_xy(X, input_y)
        var y: Self.Target
        comptime if Self.multitask:
            if input_y.ndim != 2:
                raise Error(String("ValueError: ", Self._name, " requires a matrix target"))
            y = input_y.view_with_layout(input_y.shape, input_y.strides, input_y.offset)
        else:
            y = _one_target(input_y)
        check_finite(X, "X", Self._name)
        check_finite(y, "y", Self._name)
        if weights:
            validate_weights(weights.value(), X.shape[0])
        ref config = self._params
        comptime if Self.multitask:
            if config.precompute.or_else(False) or config.gram or config.positive:
                raise Error("ValueError: multi-task CV does not support Gram or positive fitting")
        if not isfinite(config.eps) or config.eps <= 0:
            raise Error("ValueError: eps must be finite and positive")
        if config.max_iter < 1 or not isfinite(config.tol) or config.tol < 0:
            raise Error("ValueError: max_iter must be positive and tol finite and nonnegative")
        var random = _random_selection(config.selection, config.random_state)
        var workers = config.n_jobs.or_else(1)
        if workers == 0 or config.verbose < 0:
            raise Error("ValueError: n_jobs must be nonzero and verbose nonnegative")
        if workers < 0:
            workers = max(1, num_logical_cores() + 1 + workers)
        # The shared default RNG grants one lease at a time.
        if random and not config.random_state:
            workers = 1

        var ratios = List[Float64]()
        if config.l1_ratio.isa[Float64]():
            ratios.append(config.l1_ratio[Float64])
        else:
            ratios = config.l1_ratio[List[Float64]].copy()
        if len(ratios) == 0:
            raise Error("ValueError: l1_ratio must contain at least one value")
        var automatic = config.alphas.isa[Int]()
        for ratio in ratios:
            if not isfinite(ratio) or ratio < 0 or ratio > 1:
                raise Error("ValueError: l1_ratio must be in [0, 1]")
            if Self.lasso and (ratio != 1 or len(ratios) != 1):
                raise Error(String("ValueError: ", Self._name, " fixes l1_ratio at 1"))
            if automatic and ratio == 0:
                raise Error("ValueError: automatic alpha grids require l1_ratio > 0")

        var count = config.alphas[Int] if automatic else len(config.alphas[List[Float64]])
        if count < 1:
            raise Error("ValueError: alphas must specify a positive count or a nonempty list")
        var correlation = Float64(0)
        var explicit = Optional[NDArray[DType.float64]]()
        if automatic:
            var normalized = Optional[Self.SampleWeight]()
            if weights:
                normalized = _normalized_coordinate_weights(weights.value(), X.shape[0])
            var data = preprocess_data(X, y, normalized, config.fit_intercept, owner=Self._name)
            var prepared_y = data.y.view() if Self.multitask else _one_target(data.y)
            var cross = transpose_product(data.X, prepared_y)
            check_finite(cross, "X.T @ y", Self._name)
            for j in range(X.shape[1]):
                comptime if Self.multitask:
                    var norm = Float64(0)
                    for task in range(y.shape[1]):
                        norm = hypot(norm, Float64(cross.unsafe_get(j * y.shape[1] + task)))
                    correlation = max(correlation, norm)
                else:
                    var value = Float64(cross.unsafe_get(j))
                    correlation = max(correlation, value if config.positive else abs(value))
        else:
            var values = zeros[DType.float64](Shape(count))
            for i in range(count):
                values.unsafe_set(i, config.alphas[List[Float64]][i])
            explicit = _path_alphas(values^, count, 0, config.eps)

        var splits = config.cv._splits(X.shape[0])
        if len(splits) == 0:
            raise Error("ValueError: coordinate CV requires at least one split")
        for i in range(len(splits)):
            ref split = splits[i]
            if split.train.size == 0 or split.test.size == 0:
                raise Error("ValueError: coordinate CV requires nonempty train and test folds")
        var fold_count = len(splits)
        var grid_rows = len(ratios) if automatic else 1
        var grids = zeros[DType.float64](Shape(grid_rows, count))
        var mse = zeros[DType.float64](Shape(len(ratios), count, fold_count))
        var best_error = inf[DType.float64]()
        var best_alpha = Float64(0)
        var best_ratio = Float64(0)
        for r in range(len(ratios)):
            var ratio = ratios[r]
            var grid = (
                _path_alphas(None, count, correlation / (Float64(X.shape[0]) * ratio), config.eps)
                if automatic else explicit.value().copy()
            )
            if automatic or r == 0:
                for i in range(count):
                    grids.unsafe_set(r * count + i, grid.unsafe_get(i))
            if config.verbose > 0:
                print(Self._name, "evaluating ratio", ratio, "over", fold_count, "folds", file=stderr)
            var errors = _fold_errors[Self.multitask](
                X, y, weights, splits, grid, ratio, config, min(workers, fold_count),
            )
            for i in range(count):
                var total = Float64(0)
                for fold in range(fold_count):
                    var value = errors[fold].unsafe_get(i)
                    if not isfinite(value):
                        raise Error("ValueError: coordinate CV fold error exceeds Float64 range")
                    mse.unsafe_set((r * count + i) * fold_count + fold, value)
                    total += value / Float64(fold_count)
                if total < best_error:
                    best_error = total
                    best_alpha = grid.unsafe_get(i)
                    best_ratio = ratio

        if not isfinite(best_error):
            raise Error("ValueError: coordinate CV did not obtain a finite mean fold error")
        if config.verbose > 0:
            print(Self._name, "refitting alpha", best_alpha, "with ratio", best_ratio, file=stderr)
        if grid_rows == 1:
            grids.squeeze(0)
        for axis in range(2, -1, -1):
            if mse.shape[axis] == 1:
                mse.squeeze(axis)
        comptime if Self.multitask:
            var fitted = MultiTaskElasticNet[Self.dtype](
                alpha=best_alpha, l1_ratio=best_ratio, fit_intercept=config.fit_intercept,
                copy_X=config.copy_X, max_iter=config.max_iter, tol=config.tol,
                random_state=config.random_state, selection=config.selection.copy(),
            )
            if weights:
                _ = fitted.fit(X, y, sample_weight=weights.value())
            else:
                _ = fitted.fit(X, y)
            var coef = fitted.coef_.view()
            var intercept = fitted.intercept_.view()
            self.coef_ = coef^
            self.intercept_ = intercept^
            self.dual_gap_ = fitted.dual_gap_.cast[Self._gap_dtype]()
            self.n_iter_ = fitted.n_iter_
            self.converged_ = fitted.converged_
        else:
            var fitted = _fit_coordinate(
                X, y, weights, None, best_alpha, best_ratio, config.fit_intercept,
                config.precompute.or_else(False), config.max_iter, config.tol, config.positive,
                config.random_state, config.selection, config.gram,
            )
            var coef = fitted.coef.view()
            var intercept = fitted.intercept.view()
            self.coef_ = coef^
            self.intercept_ = intercept^
            self.dual_gap_ = fitted.gaps.unsafe_get(0).cast[Self._gap_dtype]()
            self.n_iter_ = fitted.iterations[0]
            self.converged_ = fitted.converged[0]
        self.alphas_ = grids^
        self.mse_path_ = mse^
        self.alpha_ = best_alpha
        self.l1_ratio_ = best_ratio
        self.n_features_in_ = X.shape[1]

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, Self._name)
        comptime if Self.multitask:
            return linear_decision(X, self.coef_, self.intercept_)
        return public_prediction(
            linear_decision(X, canonical_coef(self.coef_), self.intercept_), True,
        )

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)


comptime LassoCV[dtype: DType = DType.float64] = _CoordinateCV[True, dtype]
comptime ElasticNetCV[dtype: DType = DType.float64] = _CoordinateCV[False, dtype]
comptime MultiTaskLassoCV[dtype: DType = DType.float64] = _CoordinateCV[True, dtype, True]
comptime MultiTaskElasticNetCV[dtype: DType = DType.float64] = _CoordinateCV[False, dtype, True]
