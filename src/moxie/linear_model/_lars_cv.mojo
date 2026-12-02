# Adapted from sklearn/linear_model/_least_angle.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Cross-validated dense least-angle and Lasso regression."""

from max.algorithm import parallelize
from numojo import NDArray, Shape, zeros
from std.builtin.sort import sort
from std.math import inf, isfinite, nan
from std.sys import num_logical_cores

from moxie.model_selection._indices import IndexSplit
from moxie.model_selection._split import KFold, select_rows
from moxie.utils.validation import EstimatorClassName, check_is_fitted
from moxie.warnings import FitWarning

from ._base import LinearRegressor
from ._contracts import validate_xy
from ._lars_estimator import LeastAngleParams, _LeastAngle
from ._least_angle import LeastAnglePathResult, _CHOLESKY_EPS, _path_result, _validate_path_options
from ._linear_base import (
    canonical_coef, check_finite, check_float_dtype, check_predict_input,
    gram_matrix, linear_decision, preprocess_data, public_prediction, r2_score,
    target_matrix, transpose_product,
)
from ._linear_cv import LinearCV


@fieldwise_init
struct LeastAngleCVParams[dtype: DType](Copyable, Movable):
    """Cross-validated least-angle estimator configuration."""

    var fit_intercept: Bool
    var verbose: Int
    var max_iter: Int
    var precompute: Optional[Bool]
    var cv: Optional[LinearCV]
    var max_n_alphas: Int
    var n_jobs: Optional[Int]
    var eps: Float64
    var copy_X: Bool
    var positive: Bool
    var gram: Optional[NDArray[Self.dtype]]


@fieldwise_init
struct _Knot[dtype: DType](Comparable, Copyable, Movable):
    var alpha: Scalar[Self.dtype]
    var column: Int

    def __eq__(self, other: Self) -> Bool:
        return self.alpha == other.alpha and self.column == other.column

    def __lt__(self, other: Self) -> Bool:
        return self.alpha < other.alpha or (
            self.alpha == other.alpha and self.column > other.column
        )


@fieldwise_init
struct _FoldPath[dtype: DType](Movable):
    var alphas: NDArray[Self.dtype]
    var residuals: NDArray[Self.dtype]
    var warnings: List[FitWarning]

    def _interpolation_knots(self, grid_max: Scalar[Self.dtype]) raises -> List[_Knot[Self.dtype]]:
        var count = self.alphas.shape[0]
        var knots = List[_Knot[Self.dtype]](capacity=count + 2)
        for column in range(count):
            knots.append(_Knot(self.alphas.unsafe_get(column), column))
        if self.alphas.unsafe_get(count - 1) != 0:
            knots.append(_Knot[Self.dtype](0, count - 1))
        # The grid may have been thinned, so grid_max can fall inside this
        # fold's path. The appended knot still uses the first model's residuals.
        if self.alphas.unsafe_get(0) != grid_max:
            knots.append(_Knot(grid_max, -1))
        sort(Span(knots))
        return knots^

    def _mse(
        self, alpha: Scalar[Self.dtype], knots: List[_Knot[Self.dtype]], mut upper: Int,
    ) raises -> Float64:
        if len(knots) < 2:
            return nan[DType.float64]()
        while upper < len(knots) - 1 and knots[upper].alpha < alpha:
            upper += 1
        ref low = knots[upper - 1]
        ref high = knots[upper]
        var width = high.alpha - low.alpha
        var high_weight = (alpha - low.alpha) / width
        var low_weight = (high.alpha - alpha) / width
        var low_column = max(0, low.column)
        var high_column = max(0, high.column)

        var count = self.alphas.shape[0]
        var rows = self.residuals.shape[0]
        var squared = Float64(0)
        for row in range(rows):
            var low_residual = self.residuals.unsafe_get(row * count + low_column)
            var high_residual = self.residuals.unsafe_get(row * count + high_column)
            var residual = high_weight * high_residual + low_weight * low_residual
            squared += Float64(residual * residual)
        # Round in the feature dtype before storing the mean in the Float64 table.
        return Float64(Scalar[Self.dtype](squared / Float64(rows)))


def _fold_path[dtype: DType](
    X: NDArray[dtype], y: NDArray[dtype], split: IndexSplit,
    params: LeastAngleCVParams[dtype], method: String,
) raises -> _FoldPath[dtype]:
    if split.train.size == 0 or split.test.size == 0:
        raise Error("ValueError: LARS CV requires nonempty train and test folds")
    var data = preprocess_data(
        select_rows(X, split.train), select_rows(y, split.train),
        None, params.fit_intercept, owner="LARS CV",
    )
    check_finite(data.X, "centered X", "LARS CV")
    check_finite(data.y, "centered y", "LARS CV")
    var samples = data.X.shape[0]
    var xy = transpose_product(data.X, data.y)
    check_finite(xy, "Xy", "LARS CV")
    var use_gram = samples > X.shape[1]
    if not params.gram:
        use_gram = params.precompute.or_else(use_gram)
    var path: LeastAnglePathResult[dtype]
    if use_gram:
        var gram = gram_matrix(data.X)
        check_finite(gram, "Gram", "LARS CV")
        path = _path_result[direct=False](
            gram, xy, samples, params.max_iter, 0, method, params.eps, True, params.positive,
        )
    else:
        path = _path_result[direct=True](
            data.X, xy, samples, params.max_iter, 0, method, params.eps, True, params.positive,
        )

    var test_X = select_rows(X, split.test)
    var test_y = target_matrix(select_rows(y, split.test))
    if params.fit_intercept:
        test_X = test_X - data.X_offset
        test_y = test_y - data.y_offset
    var residuals = test_X @ path.coefs
    var knots = path.alphas.shape[0]
    for row in range(test_y.shape[0]):
        var target = test_y.unsafe_get(row)
        for knot in range(knots):
            var index = row * knots + knot
            residuals.unsafe_set(index, residuals.unsafe_get(index) - target)
    return _FoldPath(path.alphas.view(), residuals^, path.warnings.copy())


@fieldwise_init
struct _FoldSlot[dtype: DType](Movable):
    var path: Optional[_FoldPath[Self.dtype]]
    var error: Optional[String]


struct _LeastAngleCV[lasso: Bool, dtype: DType](Copyable, EstimatorClassName, LinearRegressor):
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = LeastAngleCVParams[Self.dtype]
    comptime _name = "LassoLarsCV" if Self.lasso else "LarsCV"

    @staticmethod
    def name() -> String:
        return Self._name

    var _params: Self.Params
    var alpha_: Scalar[Self.dtype]
    var cv_alphas_: NDArray[Self.dtype]
    var mse_path_: NDArray[DType.float64]
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var alphas_: NDArray[Self.dtype]
    var active_: List[Int]
    var coef_path_: NDArray[Self.dtype]
    var n_iter_: Int
    var n_features_in_: Int
    var fit_warnings: List[FitWarning]

    def __init__(
        out self, *, fit_intercept: Bool = True, verbose: Int = 0,
        max_iter: Int = 500, precompute: Optional[Bool] = None,
        cv: Optional[LinearCV] = None, max_n_alphas: Int = 1000,
        n_jobs: Optional[Int] = None, eps: Float64 = _CHOLESKY_EPS,
        copy_X: Bool = True, positive: Bool = False,
        gram: Optional[NDArray[Self.dtype]] = None,
    ) raises:
        self = Self(Self.Params(
            fit_intercept, verbose, max_iter, precompute, cv.copy(), max_n_alphas,
            n_jobs, eps, copy_X, positive, gram.copy(),
        ))

    def __init__(out self, var params: Self.Params) raises:
        check_float_dtype[Self.dtype]()
        self._params = params^
        self.alpha_ = 0
        self.cv_alphas_ = zeros[Self.dtype](Shape(0))
        self.mse_path_ = zeros[DType.float64](Shape(0, 0))
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.alphas_ = zeros[Self.dtype](Shape(0))
        self.active_ = []
        self.coef_path_ = zeros[Self.dtype](Shape(0, 0))
        self.n_iter_ = 0
        self.n_features_in_ = 0
        self.fit_warnings = []

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, fit_intercept: Optional[Bool] = None,
        verbose: Optional[Int] = None, max_iter: Optional[Int] = None,
        precompute: Optional[Bool] = None, cv: Optional[LinearCV] = None,
        max_n_alphas: Optional[Int] = None, n_jobs: Optional[Int] = None,
        eps: Optional[Float64] = None, copy_X: Optional[Bool] = None,
        positive: Optional[Bool] = None, gram: Optional[NDArray[Self.dtype]] = None,
    ) raises -> ref[self] Self:
        self._params.fit_intercept = fit_intercept.or_else(self._params.fit_intercept)
        self._params.verbose = verbose.or_else(self._params.verbose)
        self._params.max_iter = max_iter.or_else(self._params.max_iter)
        self._params.max_n_alphas = max_n_alphas.or_else(self._params.max_n_alphas)
        self._params.eps = eps.or_else(self._params.eps)
        self._params.copy_X = copy_X.or_else(self._params.copy_X)
        self._params.positive = positive.or_else(self._params.positive)
        if precompute:
            self._params.precompute = precompute
        if cv:
            self._params.cv = cv.copy()
        if n_jobs:
            self._params.n_jobs = n_jobs
        if gram:
            self._params.gram = gram.copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return self.n_features_in_ > 0

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        validate_xy(X, y)
        if y.ndim == 2 and y.shape[1] != 1:
            raise Error("ValueError: LARS CV requires a vector or one-column target")
        check_finite(X, "X", Self._name)
        check_finite(y, "y", Self._name)
        ref config = self._params
        var method = "lasso" if Self.lasso else "lar"
        _validate_path_options[Self.dtype](
            config.max_iter, 0, method, config.eps, config.positive, allow_zero_eps=True,
        )
        if config.max_n_alphas <= 0 or config.verbose < 0:
            raise Error("ValueError: max_n_alphas must be positive and verbose nonnegative")
        var jobs = config.n_jobs.or_else(1)
        if jobs == 0:
            raise Error("ValueError: n_jobs must be nonzero")
        if jobs < 0:
            jobs = max(1, num_logical_cores() + 1 + jobs)
        var splits = (
            config.cv.value()._splits(X.shape[0])
            if config.cv
            else LinearCV(KFold())._splits(X.shape[0])
        )
        if len(splits) == 0:
            raise Error("ValueError: LARS CV requires at least one split")

        var fold_paths = self._paths(X, y, splits, method, min(jobs, len(splits)))
        var all_knots = List[Scalar[Self.dtype]]()
        var diagnostics = List[FitWarning]()
        if config.gram:
            diagnostics.append(FitWarning(
                "UserWarning",
                String(
                    "Parameter \"precompute\" cannot be an array in ", Self._name,
                    ". Automatically switch to \"auto\" instead.",
                ),
            ))
        for i in range(len(fold_paths)):
            ref fold = fold_paths[i]
            for knot in range(fold.alphas.shape[0]):
                var alpha = fold.alphas.unsafe_get(knot)
                if isfinite(alpha):
                    all_knots.append(alpha)
            for warning in fold.warnings:
                diagnostics.append(warning.copy())

        sort(Span(all_knots))
        var unique_knots = List[Scalar[Self.dtype]]()
        for alpha in all_knots:
            if len(unique_knots) == 0 or alpha != unique_knots[len(unique_knots) - 1]:
                unique_knots.append(alpha)
        var stride = max(1, len(unique_knots) // config.max_n_alphas)
        var valid_alphas = List[Scalar[Self.dtype]]()
        var errors = List[Float64]()
        if len(unique_knots) == 0:
            raise Error("ValueError: LARS CV could not compute a finite alpha grid")

        var grid_max = unique_knots[((len(unique_knots) - 1) // stride) * stride]
        var knots = List[List[_Knot[Self.dtype]]](capacity=len(fold_paths))
        for i in range(len(fold_paths)):
            knots.append(fold_paths[i]._interpolation_knots(grid_max))
        var upper = List[Int](length=len(fold_paths), fill=1)
        var best = 0
        var row_errors = List[Float64](length=len(fold_paths), fill=0.0)
        var best_error = inf[DType.float64]()
        for index in range(0, len(unique_knots), stride):
            var alpha = unique_knots[index]
            var mean_error = Float64(0)
            for fold in range(len(fold_paths)):
                ref path = fold_paths[fold]
                var mse = path._mse(alpha, knots[fold], upper[fold])
                row_errors[fold] = mse
                mean_error += mse
            if not isfinite(mean_error):
                continue
            if mean_error < best_error:
                best = len(valid_alphas)
                best_error = mean_error
            valid_alphas.append(alpha)
            for mse in row_errors:
                errors.append(mse)
        if len(valid_alphas) == 0:
            raise Error("ValueError: LARS CV could not compute finite held-out error")

        var selected = valid_alphas[best]
        var model = _LeastAngle[Self.lasso, Self.dtype](LeastAngleParams[Self.dtype](
            config.fit_intercept, config.verbose, config.precompute, config.gram.copy(),
            config.copy_X, True, config.eps, None, None, 500, Float64(selected),
            config.max_iter, config.positive,
        ))
        model._fit_at(X, y, None, config.max_iter, Float64(selected))
        for warning in model.fit_warnings:
            diagnostics.append(warning.copy())

        var grid = zeros[Self.dtype](Shape(len(valid_alphas)))
        var mse_path = zeros[DType.float64](Shape(len(valid_alphas), len(splits)))
        for i in range(len(valid_alphas)):
            grid.unsafe_set(i, valid_alphas[i])
        for i in range(len(errors)):
            mse_path.unsafe_set(i, errors[i])

        self.alpha_ = selected
        self.cv_alphas_ = grid^
        self.mse_path_ = mse_path^
        self.coef_ = model.coef_.view()
        self.intercept_ = model.intercept_.view()
        self.alphas_ = model.alphas_[0].view()
        self.active_ = model.active_[0].copy()
        self.coef_path_ = model.coef_path_[0].view()
        self.n_iter_ = model.n_iter_[0]
        self.n_features_in_ = model.n_features_in_
        self.fit_warnings = diagnostics^
        return self

    def _paths(
        self, X: Self.Input, y: Self.Target, splits: List[IndexSplit],
        method: String, workers: Int,
    ) raises -> List[_FoldPath[Self.dtype]]:
        var results = List[_FoldPath[Self.dtype]](capacity=len(splits))
        if workers == 1:
            for i in range(len(splits)):
                results.append(_fold_path(X, y, splits[i], self._params, method))
            return results^

        var slots = List[_FoldSlot[Self.dtype]](capacity=len(splits))
        for _ in range(len(splits)):
            slots.append(_FoldSlot[Self.dtype](None, None))
        var output = slots.unsafe_ptr()
        ref config = self._params

        # Each worker writes a separate slot. Grid reduction follows split order.
        def work(fold: Int) {X, y, splits, config, method, output}:
            try:
                output[unsafe_offset=fold].path = _fold_path(X, y, splits[fold], config, method)
            except error:
                output[unsafe_offset=fold].error = String(error)

        parallelize(work, len(splits), workers)
        for i in range(len(slots)):
            if slots[i].error:
                raise Error(slots[i].error.value())
            results.append(slots[i].path.take())
        return results^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, Self._name)
        return public_prediction(
            linear_decision(X, canonical_coef(self.coef_), self.intercept_), True,
        )

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)


comptime LarsCV[dtype: DType = DType.float64] = _LeastAngleCV[False, dtype]
comptime LassoLarsCV[dtype: DType = DType.float64] = _LeastAngleCV[True, dtype]
