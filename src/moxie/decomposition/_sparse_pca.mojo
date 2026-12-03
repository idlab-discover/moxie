# Adapted from sklearn/decomposition/_sparse_pca.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Sparse principal components for dense Float32 and Float64 matrices."""

from moxie._linalg import cholesky, least_squares, svd
from numojo import NDArray, Shape, zeros
from std.math import isfinite, sqrt
from moxie.utils.extmath import row_squared_norms
from moxie.utils.validation import FeatureNamesOut, FittedState, InputFeatureCount
from ._base import InvertibleDecomposition
from ._contracts import validate_input, validate_matrix
from ._dictionary import dict_learning
from ._matrix import feature_names, get1, get2, machine_epsilon, set2, subtract_row
from ._online_dictionary import MiniBatchDictionaryLearning, _OnlineDictionaryCallback
from ._svd_engine import center_matrix, svd_flip


def _normalize_rows[dtype: DType](mut components: NDArray[dtype]) raises:
    var norms = row_squared_norms(components)
    for i in range(components.shape[0]):
        var length = sqrt(get1(norms, i))
        if length != 0:
            for j in range(components.shape[1]):
                set2(components, i, j, get2(components, i, j) / length)


def _check_ridge_alpha(alpha: Float64) raises:
    if not isfinite(alpha) or alpha < 0:
        raise Error("ValueError: ridge_alpha must be finite and nonnegative")


def _ridge_projection[dtype: DType](
    X: NDArray[dtype], components: NDArray[dtype], mean: NDArray[dtype], alpha: Float64,
) raises -> NDArray[dtype]:
    validate_matrix(X)
    if X.shape[1] != mean.shape[0]:
        raise Error("ValueError: input feature count differs from fit")
    _check_ridge_alpha(alpha)
    var centered = subtract_row(X, mean)
    var design = components.T()
    if alpha == 0:
        var rtol = machine_epsilon[dtype]() * Float64(max(design.shape[0], design.shape[1]))
        var result = least_squares(design, centered.T(), rtol=rtol, atol=0)
        return result.solution.T()

    # Factor the smaller primal or dual system once for all projected rows.
    var dual = components.shape[0] > components.shape[1]
    var gram = design @ components if dual else components @ design
    for i in range(gram.shape[0]):
        set2(gram, i, i, get2(gram, i, i) + alpha)
    var targets = centered.T()
    try:
        var factor = cholesky(gram)
        if dual:
            return factor.solve(targets).T() @ design
        return factor.solve(components @ targets).T()
    except error:
        if error.kind != "not_positive_definite":
            raise error

    # A penalty below Gram rounding can still be represented in SVD space.
    var factors = svd(design)
    var values = factors.singular_values()
    var projected = factors.u().T() @ targets
    for i in range(values.shape[0]):
        var s = get1(values, i)
        var weight = s / (s * s + alpha)
        for j in range(projected.shape[1]):
            set2(projected, i, j, get2(projected, i, j) * weight)
    return projected.T() @ factors.vt()


def _reconstruct[dtype: DType](
    X: NDArray[dtype], components: NDArray[dtype], mean: NDArray[dtype],
) raises -> NDArray[dtype]:
    validate_matrix(X)
    if X.shape[1] != components.shape[0]:
        raise Error("ValueError: input component count differs from fit")
    return (X @ components) + mean


@fieldwise_init
struct SparsePCAParams[dtype: DType](Copyable, Movable):
    var n_components: Optional[Int]
    var alpha: Float64
    var ridge_alpha: Float64
    var max_iter: Int
    var tol: Float64
    var method: String
    var n_jobs: Optional[Int]
    var U_init: Optional[NDArray[Self.dtype]]
    var V_init: Optional[NDArray[Self.dtype]]
    var verbose: Int
    var random_state: Optional[Int]


struct SparsePCA[dtype: DType = DType.float64](
    InvertibleDecomposition, FeatureNamesOut, InputFeatureCount,
):
    """Fit sparse loadings by batch dictionary learning."""
    comptime Params = SparsePCAParams[Self.dtype]
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Transformed = Self.Input

    var n_components: Optional[Int]
    var alpha: Float64
    var ridge_alpha: Float64
    var max_iter: Int
    var tol: Float64
    var method: String
    var n_jobs: Optional[Int]
    var U_init: Optional[NDArray[Self.dtype]]
    var V_init: Optional[NDArray[Self.dtype]]
    var verbose: Int
    var random_state: Optional[Int]

    var components_: Self.Input
    var mean_: Self.Input
    var n_components_: Int
    var n_features_in_: Int
    var _state: FittedState
    var n_iter_: Int
    var error_: List[Float64]

    def __init__(out self, n_components: Optional[Int] = None, *,
        alpha: Float64 = 1,
        ridge_alpha: Float64 = 0.01,
        max_iter: Int = 1000,
        tol: Float64 = 1e-8,
        method: String = "lars",
        n_jobs: Optional[Int] = None,
        U_init: Optional[NDArray[Self.dtype]] = None,
        V_init: Optional[NDArray[Self.dtype]] = None,
        verbose: Int = 0,
        random_state: Optional[Int] = None,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.n_components = n_components
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.max_iter = max_iter
        self.tol = tol
        self.method = method.copy()
        self.n_jobs = n_jobs
        self.U_init = U_init.copy()
        self.V_init = V_init.copy()
        self.verbose = verbose
        self.random_state = random_state
        self.components_ = zeros[Self.dtype](Shape(0, 0))
        self.mean_ = zeros[Self.dtype](Shape(0))
        self.n_components_ = 0
        self.n_features_in_ = 0
        self._state = FittedState()
        self.n_iter_ = 0
        self.error_ = List[Float64]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.n_components,
            self.alpha,
            self.ridge_alpha,
            self.max_iter,
            self.tol,
            self.method.copy(),
            self.n_jobs,
            self.U_init.copy(),
            self.V_init.copy(),
            self.verbose,
            self.random_state,
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.n_components = params.n_components
        self.alpha = params.alpha
        self.ridge_alpha = params.ridge_alpha
        self.max_iter = params.max_iter
        self.tol = params.tol
        self.method = params.method.copy()
        self.n_jobs = params.n_jobs
        self.U_init = params.U_init.copy()
        self.V_init = params.V_init.copy()
        self.verbose = params.verbose
        self.random_state = params.random_state
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *,
        n_components: Optional[Optional[Int]] = None,
        alpha: Optional[Float64] = None,
        ridge_alpha: Optional[Float64] = None,
        max_iter: Optional[Int] = None,
        tol: Optional[Float64] = None,
        method: Optional[String] = None,
        n_jobs: Optional[Optional[Int]] = None,
        U_init: Optional[Optional[NDArray[Self.dtype]]] = None,
        V_init: Optional[Optional[NDArray[Self.dtype]]] = None,
        verbose: Optional[Int] = None,
        random_state: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if n_components:
            self.n_components = n_components.value()
        if alpha:
            self.alpha = alpha.value()
        if ridge_alpha:
            self.ridge_alpha = ridge_alpha.value()
        if max_iter:
            self.max_iter = max_iter.value()
        if tol:
            self.tol = tol.value()
        if method:
            self.method = method.value().copy()
        if n_jobs:
            self.n_jobs = n_jobs.value()
        if U_init:
            self.U_init = U_init.value().copy()
        if V_init:
            self.V_init = V_init.value().copy()
        if verbose:
            self.verbose = verbose.value()
        if random_state:
            self.random_state = random_state.value()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self.n_components,
            alpha=self.alpha,
            ridge_alpha=self.ridge_alpha,
            max_iter=self.max_iter,
            tol=self.tol,
            method=self.method,
            n_jobs=self.n_jobs,
            U_init=self.U_init,
            V_init=self.V_init,
            verbose=self.verbose,
            random_state=self.random_state,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        _check_ridge_alpha(self.ridge_alpha)
        validate_input[Self](X)
        var centered_and_mean = center_matrix(X)
        var count = self.n_components.or_else(X.shape[1])
        var transposed = centered_and_mean[0].T()
        var code_init: Optional[Self.Input] = None
        var dict_init: Optional[Self.Input] = None
        if Bool(self.U_init) and Bool(self.V_init):
            validate_matrix(self.U_init.value())
            validate_matrix(self.V_init.value())
            code_init = self.V_init.value().T()
            dict_init = self.U_init.value().T()
        var result = dict_learning(
            transposed, count, alpha=self.alpha, max_iter=self.max_iter, tol=self.tol,
            method=self.method, n_jobs=self.n_jobs, dict_init=dict_init, code_init=code_init,
            verbose=self.verbose, random_state=self.random_state,
        )
        svd_flip(result.code, result.dictionary)
        var components = result.code.T()
        _normalize_rows(components)
        swap(self.error_, result.errors)
        self.n_iter_ = result.n_iter
        self.components_ = components^
        self.mean_ = centered_and_mean[1].copy()
        self.n_components_ = count
        self.n_features_in_ = X.shape[1]
        self._state.record_fit(X.shape[1])
        return self

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._state.check_fitted[Self]()
        validate_input[Self](X)
        self._state.check_n_features[Self](X.shape[1])
        return _ridge_projection(X, self.components_, self.mean_, self.ridge_alpha)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        _ = self.get_n_features_in()
        return _reconstruct(X, self.components_, self.mean_)

    def get_n_features_in(self) raises -> Int:
        self._state.check_fitted[Self]()
        return self.n_features_in_

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        var features = self.get_n_features_in()
        return feature_names("sparsepca", self.n_components_, input_features, features)

    def set_output(mut self, *, transform: Optional[String] = None) raises:
        if transform and transform.value() != "default":
            raise Error("NotImplementedError: native array output only")


@fieldwise_init
struct MiniBatchSparsePCAParams[dtype: DType](Copyable, Movable):
    var n_components: Optional[Int]
    var alpha: Float64
    var ridge_alpha: Float64
    var max_iter: Int
    var callback: Optional[_OnlineDictionaryCallback[Self.dtype]]
    var batch_size: Int
    var verbose: Int
    var shuffle: Bool
    var n_jobs: Optional[Int]
    var method: String
    var random_state: Optional[Int]
    var tol: Float64
    var max_no_improvement: Optional[Int]


struct MiniBatchSparsePCA[dtype: DType = DType.float64](
    InvertibleDecomposition, FeatureNamesOut, InputFeatureCount,
):
    """Fit sparse loadings by online dictionary learning."""
    comptime Params = MiniBatchSparsePCAParams[Self.dtype]
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Transformed = Self.Input

    var n_components: Optional[Int]
    var alpha: Float64
    var ridge_alpha: Float64
    var max_iter: Int
    var callback: Optional[_OnlineDictionaryCallback[Self.dtype]]
    var batch_size: Int
    var verbose: Int
    var shuffle: Bool
    var n_jobs: Optional[Int]
    var method: String
    var random_state: Optional[Int]
    var tol: Float64
    var max_no_improvement: Optional[Int]

    var components_: Self.Input
    var mean_: Self.Input
    var n_components_: Int
    var n_features_in_: Int
    var _state: FittedState
    var n_iter_: Int

    def __init__(out self, n_components: Optional[Int] = None, *,
        alpha: Float64 = 1,
        ridge_alpha: Float64 = 0.01,
        max_iter: Int = 1000,
        callback: Optional[_OnlineDictionaryCallback[Self.dtype]] = None,
        batch_size: Int = 3,
        verbose: Int = 0,
        shuffle: Bool = True,
        n_jobs: Optional[Int] = None,
        method: String = "lars",
        random_state: Optional[Int] = None,
        tol: Float64 = 1e-3,
        max_no_improvement: Optional[Int] = 10,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.n_components = n_components
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.max_iter = max_iter
        self.callback = callback
        self.batch_size = batch_size
        self.verbose = verbose
        self.shuffle = shuffle
        self.n_jobs = n_jobs
        self.method = method.copy()
        self.random_state = random_state
        self.tol = tol
        self.max_no_improvement = max_no_improvement
        self.components_ = zeros[Self.dtype](Shape(0, 0))
        self.mean_ = zeros[Self.dtype](Shape(0))
        self.n_components_ = 0
        self.n_features_in_ = 0
        self._state = FittedState()
        self.n_iter_ = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.n_components,
            self.alpha,
            self.ridge_alpha,
            self.max_iter,
            self.callback,
            self.batch_size,
            self.verbose,
            self.shuffle,
            self.n_jobs,
            self.method.copy(),
            self.random_state,
            self.tol,
            self.max_no_improvement,
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.n_components = params.n_components
        self.alpha = params.alpha
        self.ridge_alpha = params.ridge_alpha
        self.max_iter = params.max_iter
        self.callback = params.callback
        self.batch_size = params.batch_size
        self.verbose = params.verbose
        self.shuffle = params.shuffle
        self.n_jobs = params.n_jobs
        self.method = params.method.copy()
        self.random_state = params.random_state
        self.tol = params.tol
        self.max_no_improvement = params.max_no_improvement
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *,
        n_components: Optional[Optional[Int]] = None,
        alpha: Optional[Float64] = None,
        ridge_alpha: Optional[Float64] = None,
        max_iter: Optional[Int] = None,
        callback: Optional[Optional[_OnlineDictionaryCallback[Self.dtype]]] = None,
        batch_size: Optional[Int] = None,
        verbose: Optional[Int] = None,
        shuffle: Optional[Bool] = None,
        n_jobs: Optional[Optional[Int]] = None,
        method: Optional[String] = None,
        random_state: Optional[Optional[Int]] = None,
        tol: Optional[Float64] = None,
        max_no_improvement: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if n_components:
            self.n_components = n_components.value()
        if alpha:
            self.alpha = alpha.value()
        if ridge_alpha:
            self.ridge_alpha = ridge_alpha.value()
        if max_iter:
            self.max_iter = max_iter.value()
        if callback:
            self.callback = callback.value()
        if batch_size:
            self.batch_size = batch_size.value()
        if verbose:
            self.verbose = verbose.value()
        if shuffle:
            self.shuffle = shuffle.value()
        if n_jobs:
            self.n_jobs = n_jobs.value()
        if method:
            self.method = method.value().copy()
        if random_state:
            self.random_state = random_state.value()
        if tol:
            self.tol = tol.value()
        if max_no_improvement:
            self.max_no_improvement = max_no_improvement.value()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self.n_components,
            alpha=self.alpha,
            ridge_alpha=self.ridge_alpha,
            max_iter=self.max_iter,
            callback=self.callback,
            batch_size=self.batch_size,
            verbose=self.verbose,
            shuffle=self.shuffle,
            n_jobs=self.n_jobs,
            method=self.method,
            random_state=self.random_state,
            tol=self.tol,
            max_no_improvement=self.max_no_improvement,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        _check_ridge_alpha(self.ridge_alpha)
        validate_input[Self](X)
        var centered_and_mean = center_matrix(X)
        var count = self.n_components.or_else(X.shape[1])
        var transposed = centered_and_mean[0].T()
        var model = MiniBatchDictionaryLearning[Self.dtype](
            count, alpha=self.alpha, max_iter=self.max_iter, tol=self.tol,
            batch_size=self.batch_size, shuffle=self.shuffle,
            max_no_improvement=self.max_no_improvement, fit_algorithm=self.method,
            transform_algorithm="lasso_" + self.method, transform_alpha=self.alpha,
            n_jobs=self.n_jobs, callback=self.callback, verbose=self.verbose,
            random_state=self.random_state,
        )
        var components = model.fit_transform(transposed).T()
        _normalize_rows(components)
        self.n_iter_ = model.n_iter_
        self.components_ = components^
        self.mean_ = centered_and_mean[1].copy()
        self.n_components_ = count
        self.n_features_in_ = X.shape[1]
        self._state.record_fit(X.shape[1])
        return self

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._state.check_fitted[Self]()
        validate_input[Self](X)
        self._state.check_n_features[Self](X.shape[1])
        return _ridge_projection(X, self.components_, self.mean_, self.ridge_alpha)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        _ = self.get_n_features_in()
        return _reconstruct(X, self.components_, self.mean_)

    def get_n_features_in(self) raises -> Int:
        self._state.check_fitted[Self]()
        return self.n_features_in_

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        var features = self.get_n_features_in()
        return feature_names("minibatchsparsepca", self.n_components_, input_features, features)

    def set_output(mut self, *, transform: Optional[String] = None) raises:
        if transform and transform.value() != "default":
            raise Error("NotImplementedError: native array output only")
