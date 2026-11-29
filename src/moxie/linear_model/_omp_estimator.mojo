# Adapted from sklearn/linear_model/_omp.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense orthogonal matching pursuit regression."""

from numojo import NDArray, Shape, zeros

from moxie.utils.validation import check_is_fitted

from ._base import LinearRegressor
from ._linear_base import (
    canonical_coef,
    check_predict_input,
    linear_decision,
    preprocess_data,
    public_prediction,
    r2_score,
    set_intercept,
)
from ._omp import orthogonal_mp


@fieldwise_init
struct OrthogonalMatchingPursuitParams(Copyable, Movable):
    """Dense OMP constructor configuration."""

    var n_nonzero_coefs: Optional[Int]
    var tol: Optional[Float64]
    var fit_intercept: Bool
    var precompute: Optional[Bool]


struct OrthogonalMatchingPursuit[dtype: DType = DType.float64](
    Copyable, LinearRegressor
):
    """Regress on an active set selected by orthogonal matching pursuit.

    A squared residual tolerance takes precedence over a coefficient count.
    In automatic mode the fit uses a Gram matrix when the design is tall.
    """

    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = OrthogonalMatchingPursuitParams

    var n_nonzero_coefs: Optional[Int]
    var tol: Optional[Float64]
    var fit_intercept: Bool
    var precompute: Optional[Bool]

    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var n_iter_: List[Int]
    var premature_: List[Bool]
    var n_nonzero_coefs_: Optional[Int]
    var n_features_in_: Int
    var _fitted: Bool

    def __init__(
        out self,
        *,
        n_nonzero_coefs: Optional[Int] = None,
        tol: Optional[Float64] = None,
        fit_intercept: Bool = True,
        precompute: Optional[Bool] = None,
    ) raises:
        comptime assert Self.dtype in (
            DType.float32, DType.float64
        ), "OrthogonalMatchingPursuit supports Float32 and Float64"
        self.n_nonzero_coefs = n_nonzero_coefs
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.n_iter_ = []
        self.premature_ = []
        self.n_nonzero_coefs_ = None
        self.n_features_in_ = 0
        self._fitted = False

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.n_nonzero_coefs, self.tol, self.fit_intercept, self.precompute
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params
    ) raises -> ref[self] Self:
        self.n_nonzero_coefs = params.n_nonzero_coefs
        self.tol = params.tol
        self.fit_intercept = params.fit_intercept
        self.precompute = params.precompute
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        n_nonzero_coefs: Optional[Int] = None,
        tol: Optional[Float64] = None,
        fit_intercept: Optional[Bool] = None,
        precompute: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        """Update supplied values. Use the record to reset an optional setting."""
        if n_nonzero_coefs:
            self.n_nonzero_coefs = n_nonzero_coefs
        if tol:
            self.tol = tol
        self.fit_intercept = fit_intercept.or_else(self.fit_intercept)
        if precompute:
            self.precompute = precompute
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            n_nonzero_coefs=self.n_nonzero_coefs,
            tol=self.tol,
            fit_intercept=self.fit_intercept,
            precompute=self.precompute,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target
    ) raises -> ref[self] Self:
        var data = preprocess_data(
            X, y, None, self.fit_intercept, owner="OrthogonalMatchingPursuit"
        )
        var result = orthogonal_mp(
            data.X,
            data.y,
            n_nonzero_coefs=self.n_nonzero_coefs,
            tol=self.tol,
            precompute=self.precompute,
        )
        var single_target = data.y.shape[1] == 1
        var coef = canonical_coef(result.coef) if single_target else result.coef.T()
        var intercept = set_intercept(
            coef, data.X_offset, data.y_offset, data.X_scale, self.fit_intercept
        )
        self.coef_ = coef.reshape(Shape(X.shape[1])) if single_target else coef^
        self.intercept_ = intercept^
        self.n_iter_ = result.n_iters.copy()
        self.premature_ = result.premature.copy()
        self.n_nonzero_coefs_ = None if self.tol else self.n_nonzero_coefs.or_else(
            max(X.shape[1] // 10, 1)
        )
        self.n_features_in_ = X.shape[1]
        self._fitted = True
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, "OrthogonalMatchingPursuit")
        var decision = linear_decision(X, canonical_coef(self.coef_), self.intercept_)
        return public_prediction(decision, self.coef_.ndim == 1)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        """Return uniform-average R², with optional scoring weights."""
        return r2_score(y, self.predict(X), sample_weight)
