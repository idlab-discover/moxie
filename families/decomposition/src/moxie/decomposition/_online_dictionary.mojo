# Adapted from sklearn/decomposition/_dict_learning.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Online dictionary factorization over dense NuMojo arrays."""

from numojo import NDArray, Shape, zeros
from std.math import ceildiv, isfinite, sqrt
from moxie._feature_metadata import FeatureNamesOut, InputFeatureCount
from moxie._random import RandomState
from ._base import IncrementalDecomposition, InvertibleDecomposition
from ._contracts import validate_matrix
from ._dictionary import _objective, _update_atoms
from ._matrix import contiguous, feature_names, get1, get2, seeded_state, set2
from ._sparse_coding import (
    reconstruct_code, sparse_encode, split_signed_code, validate_coding_options,
)
from ._svd_engine import randomized_svd


comptime _OnlineDictionaryCallback[dtype: DType] = def(Int, NDArray[dtype], Float64) thin raises -> None


@fieldwise_init
struct OnlineDictionaryLearningResult[dtype: DType](Movable):
    var code: Optional[NDArray[Self.dtype]]
    var dictionary: NDArray[Self.dtype]


def _initialize_online[dtype: DType](
    X: NDArray[dtype], count: Int, dict_init: Optional[NDArray[dtype]],
    mut rng: RandomState,
) raises -> NDArray[dtype]:
    var dictionary = zeros[dtype](Shape(count, X.shape[1]))
    if dict_init:
        ref initial = dict_init.value()
        if initial.ndim != 2:
            raise Error("ValueError: dict_init must be a rank-2 matrix")
        if initial.shape[1] != X.shape[1]:
            raise Error("ValueError: dict_init and X have different feature counts")
        for k in range(min(count, initial.shape[0])):
            for j in range(X.shape[1]):
                set2(dictionary, k, j, get2(initial, k, j))
        validate_matrix(dictionary)
    else:
        var factors = randomized_svd(X, count, rng)
        for k in range(factors.singular_values.shape[0]):
            for j in range(X.shape[1]):
                set2(dictionary, k, j, get1(factors.singular_values, k) * get2(factors.Vt, k, j))
    return dictionary^


def _accumulate[dtype: DType](
    mut stats: NDArray[dtype], step_stats: NDArray[dtype], beta: Scalar[dtype], rows: Scalar[dtype],
):
    # Both statistics are owned compact arrays produced by zeros and rank-2 matmul.
    for i in range(stats.size):
        var discounted = stats.unsafe_get(i) * beta
        stats.unsafe_set(i, discounted + step_stats.unsafe_get(i) / rows)


def _encode[dtype: DType](
    X: NDArray[dtype], dictionary: NDArray[dtype], algorithm: String, alpha: Float64,
    n_jobs: Optional[Int], max_iter: Int, positive: Bool, n_nonzero_coefs: Optional[Int] = None,
) raises -> NDArray[dtype]:
    if algorithm == "lasso_cd" and max_iter == 0:
        # Online CD starts each batch or transform with a zero code.
        validate_coding_options(algorithm, alpha, n_nonzero_coefs, max_iter, n_jobs)
        validate_matrix(X)
        validate_matrix(dictionary)
        if X.shape[1] != dictionary.shape[1]:
            raise Error("ValueError: dictionary and X have different feature counts")
        return zeros[dtype](Shape(X.shape[0], dictionary.shape[0]))
    return sparse_encode(
        X, dictionary, algorithm=algorithm, alpha=alpha, n_jobs=n_jobs,
        max_iter=max_iter, positive=positive, n_nonzero_coefs=n_nonzero_coefs,
    )


struct _OnlineDictionaryStats[dtype: DType](Movable):
    var gram: NDArray[Self.dtype]
    # Code.T @ X stores the transpose of sklearn's B, one row per atom.
    var cross: NDArray[Self.dtype]
    var rng: RandomState
    var algorithm: String

    def __init__(out self, count: Int, features: Int, var rng: RandomState, var algorithm: String) raises:
        self.gram = zeros[Self.dtype](Shape(count, count))
        self.cross = zeros[Self.dtype](Shape(count, features))
        self.rng = rng^
        self.algorithm = algorithm^

    def update(
        mut self, X: NDArray[Self.dtype], mut dictionary: NDArray[Self.dtype],
        step: Int, alpha: Float64, max_iter: Int, n_jobs: Optional[Int],
        positive_code: Bool, positive_dict: Bool, verbose: Int,
    ) raises -> Float64:
        if dictionary.shape != self.cross.shape:
            raise Error("ValueError: dictionary shape does not match the online statistics")
        var rows = X.shape[0]
        var code = _encode(X, dictionary, self.algorithm, alpha, n_jobs, max_iter, positive_code)
        var cost = _objective(X, code, dictionary, alpha) / Float64(rows)
        var samples = Float64(rows)
        var theta = Float64(step + 1)
        if step < rows - 1:
            theta *= samples
        else:
            theta += samples * (samples - 1)
        var beta = Scalar[Self.dtype]((theta + 1 - samples) / (theta + 1))
        var transposed = code.T()
        var gram = transposed @ code
        var cross = transposed @ X
        _accumulate(self.gram, gram, beta, Scalar[Self.dtype](rows))
        _accumulate(self.cross, cross, beta, Scalar[Self.dtype](rows))
        _update_atoms(X, dictionary, code, self.gram, self.cross, self.rng, positive_dict, verbose)
        return cost


struct _OnlineConvergence(Movable):
    var average: Optional[Float64]
    var minimum: Optional[Float64]
    var no_improvement: Int

    def __init__(out self):
        self.average = None
        self.minimum = None
        self.no_improvement = 0

    def check[dtype: DType](
        mut self, step: Int, rows: Int, total_rows: Int, cost: Float64,
        dictionary: NDArray[dtype], previous: NDArray[dtype],
        tol: Float64, max_no_improvement: Optional[Int],
    ) raises -> Bool:
        if Float64(step) <= min(100.0, Float64(total_rows) / Float64(rows)):
            return False
        var weight = Float64(rows) / (Float64(total_rows) + 1)
        var average = cost
        if self.average:
            average = self.average.value() * (1 - weight) + cost * weight
        self.average = average
        if tol > 0:
            var squared_difference: Float64 = 0
            for k in range(dictionary.shape[0]):
                for j in range(dictionary.shape[1]):
                    var change = get2(dictionary, k, j) - get2(previous, k, j)
                    squared_difference += change * change
            if sqrt(squared_difference) / Float64(dictionary.shape[0]) <= tol:
                return True
        if not self.minimum or average < self.minimum.value():
            self.minimum = average
            self.no_improvement = 0
        else:
            self.no_improvement += 1
        return max_no_improvement and self.no_improvement >= max_no_improvement.value()


@fieldwise_init
struct MiniBatchDictionaryLearningParams[dtype: DType](Copyable, Movable):
    var n_components: Optional[Int]
    var alpha: Float64
    var max_iter: Int
    var tol: Float64
    var batch_size: Int
    var shuffle: Bool
    var max_no_improvement: Optional[Int]
    var fit_algorithm: String
    var transform_algorithm: String
    var transform_n_nonzero_coefs: Optional[Int]
    var transform_alpha: Optional[Float64]
    var n_jobs: Optional[Int]
    var dict_init: Optional[NDArray[Self.dtype]]
    var callback: Optional[_OnlineDictionaryCallback[Self.dtype]]
    var verbose: Int
    var split_sign: Bool
    var random_state: Optional[Int]
    var positive_code: Bool
    var positive_dict: Bool
    var transform_max_iter: Int


struct MiniBatchDictionaryLearning[dtype: DType = DType.float64](
    InvertibleDecomposition, IncrementalDecomposition, FeatureNamesOut, InputFeatureCount,
):
    """Learn a dense dictionary from a sequence of mini-batches."""
    comptime Params = MiniBatchDictionaryLearningParams[Self.dtype]
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Transformed = NDArray[Self.dtype]

    var n_components: Optional[Int]
    var alpha: Float64
    var max_iter: Int
    var tol: Float64
    var batch_size: Int
    var shuffle: Bool
    var max_no_improvement: Optional[Int]
    var fit_algorithm: String
    var transform_algorithm: String
    var transform_n_nonzero_coefs: Optional[Int]
    var transform_alpha: Optional[Float64]
    var n_jobs: Optional[Int]
    var dict_init: Optional[NDArray[Self.dtype]]
    var callback: Optional[_OnlineDictionaryCallback[Self.dtype]]
    var verbose: Int
    var split_sign: Bool
    var random_state: Optional[Int]
    var positive_code: Bool
    var positive_dict: Bool
    var transform_max_iter: Int

    var components_: NDArray[Self.dtype]
    var n_steps_: Int
    var _stats: _OnlineDictionaryStats[Self.dtype]
    var n_iter_: Int
    var n_features_in_: Int

    def __init__(
        out self, n_components: Optional[Int] = None, *,
        alpha: Float64 = 1,
        max_iter: Int = 1000,
        tol: Float64 = 1e-3,
        batch_size: Int = 256,
        shuffle: Bool = True,
        max_no_improvement: Optional[Int] = 10,
        fit_algorithm: String = "lars",
        transform_algorithm: String = "omp",
        transform_n_nonzero_coefs: Optional[Int] = None,
        transform_alpha: Optional[Float64] = None,
        n_jobs: Optional[Int] = None,
        dict_init: Optional[NDArray[Self.dtype]] = None,
        callback: Optional[_OnlineDictionaryCallback[Self.dtype]] = None,
        verbose: Int = 0,
        split_sign: Bool = False,
        random_state: Optional[Int] = None,
        positive_code: Bool = False,
        positive_dict: Bool = False,
        transform_max_iter: Int = 1000,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.n_components = n_components
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_no_improvement = max_no_improvement
        self.fit_algorithm = fit_algorithm.copy()
        self.transform_algorithm = transform_algorithm.copy()
        self.transform_n_nonzero_coefs = transform_n_nonzero_coefs
        self.transform_alpha = transform_alpha
        self.n_jobs = n_jobs
        self.dict_init = dict_init.copy()
        self.callback = callback
        self.verbose = verbose
        self.split_sign = split_sign
        self.random_state = random_state
        self.positive_code = positive_code
        self.positive_dict = positive_dict
        self.transform_max_iter = transform_max_iter
        self.components_ = zeros[Self.dtype](Shape(0, 0))
        self.n_steps_ = 0
        self._stats = _OnlineDictionaryStats[Self.dtype](0, 0, RandomState(0), "")
        self.n_iter_ = 0
        self.n_features_in_ = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.n_components,
            self.alpha,
            self.max_iter,
            self.tol,
            self.batch_size,
            self.shuffle,
            self.max_no_improvement,
            self.fit_algorithm.copy(),
            self.transform_algorithm.copy(),
            self.transform_n_nonzero_coefs,
            self.transform_alpha,
            self.n_jobs,
            self.dict_init.copy(),
            self.callback,
            self.verbose,
            self.split_sign,
            self.random_state,
            self.positive_code,
            self.positive_dict,
            self.transform_max_iter,
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.n_components = params.n_components
        self.alpha = params.alpha
        self.max_iter = params.max_iter
        self.tol = params.tol
        self.batch_size = params.batch_size
        self.shuffle = params.shuffle
        self.max_no_improvement = params.max_no_improvement
        self.fit_algorithm = params.fit_algorithm.copy()
        self.transform_algorithm = params.transform_algorithm.copy()
        self.transform_n_nonzero_coefs = params.transform_n_nonzero_coefs
        self.transform_alpha = params.transform_alpha
        self.n_jobs = params.n_jobs
        self.dict_init = params.dict_init.copy()
        self.callback = params.callback
        self.verbose = params.verbose
        self.split_sign = params.split_sign
        self.random_state = params.random_state
        self.positive_code = params.positive_code
        self.positive_dict = params.positive_dict
        self.transform_max_iter = params.transform_max_iter
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *,
        n_components: Optional[Optional[Int]] = None,
        alpha: Optional[Float64] = None,
        max_iter: Optional[Int] = None,
        tol: Optional[Float64] = None,
        batch_size: Optional[Int] = None,
        shuffle: Optional[Bool] = None,
        max_no_improvement: Optional[Optional[Int]] = None,
        fit_algorithm: Optional[String] = None,
        transform_algorithm: Optional[String] = None,
        transform_n_nonzero_coefs: Optional[Optional[Int]] = None,
        transform_alpha: Optional[Optional[Float64]] = None,
        n_jobs: Optional[Optional[Int]] = None,
        dict_init: Optional[Optional[NDArray[Self.dtype]]] = None,
        callback: Optional[Optional[_OnlineDictionaryCallback[Self.dtype]]] = None,
        verbose: Optional[Int] = None,
        split_sign: Optional[Bool] = None,
        random_state: Optional[Optional[Int]] = None,
        positive_code: Optional[Bool] = None,
        positive_dict: Optional[Bool] = None,
        transform_max_iter: Optional[Int] = None,
    ) raises -> ref[self] Self:
        if n_components:
            self.n_components = n_components.value()
        if alpha:
            self.alpha = alpha.value()
        if max_iter:
            self.max_iter = max_iter.value()
        if tol:
            self.tol = tol.value()
        if batch_size:
            self.batch_size = batch_size.value()
        if shuffle:
            self.shuffle = shuffle.value()
        if max_no_improvement:
            self.max_no_improvement = max_no_improvement.value()
        if fit_algorithm:
            self.fit_algorithm = fit_algorithm.value().copy()
        if transform_algorithm:
            self.transform_algorithm = transform_algorithm.value().copy()
        if transform_n_nonzero_coefs:
            self.transform_n_nonzero_coefs = transform_n_nonzero_coefs.value()
        if transform_alpha:
            self.transform_alpha = transform_alpha.value()
        if n_jobs:
            self.n_jobs = n_jobs.value()
        if dict_init:
            self.dict_init = dict_init.value().copy()
        if callback:
            self.callback = callback.value()
        if verbose:
            self.verbose = verbose.value()
        if split_sign:
            self.split_sign = split_sign.value()
        if random_state:
            self.random_state = random_state.value()
        if positive_code:
            self.positive_code = positive_code.value()
        if positive_dict:
            self.positive_dict = positive_dict.value()
        if transform_max_iter:
            self.transform_max_iter = transform_max_iter.value()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self.n_components, alpha=self.alpha, max_iter=self.max_iter, tol=self.tol,
            fit_algorithm=self.fit_algorithm, transform_algorithm=self.transform_algorithm,
            transform_n_nonzero_coefs=self.transform_n_nonzero_coefs,
            transform_alpha=self.transform_alpha, n_jobs=self.n_jobs,
            batch_size=self.batch_size, shuffle=self.shuffle,
            max_no_improvement=self.max_no_improvement, dict_init=self.dict_init,
            callback=self.callback, verbose=self.verbose,
            split_sign=self.split_sign, random_state=self.random_state,
            positive_code=self.positive_code, positive_dict=self.positive_dict,
            transform_max_iter=self.transform_max_iter,
        )

    def _validate_params(self) raises:
        if self.n_components.or_else(1) < 1 or self.batch_size < 1:
            raise Error("ValueError: component count and batch_size must be positive")
        if self.max_iter < 0 or self.verbose < 0 or self.max_no_improvement.or_else(0) < 0:
            raise Error("ValueError: iteration, no-improvement and verbosity counts must be nonnegative")
        if not (self.alpha >= 0 and isfinite(self.alpha) and self.tol >= 0 and isfinite(self.tol)):
            raise Error("ValueError: alpha and tol must be finite and nonnegative")
        if self.fit_algorithm != "lars" and self.fit_algorithm != "cd":
            raise Error("ValueError: fit_algorithm must be 'lars' or 'cd'")
        validate_coding_options(
            self.transform_algorithm, self.transform_alpha, self.transform_n_nonzero_coefs,
            self.transform_max_iter, self.n_jobs,
        )

    def _new_stats(self, features: Int) raises -> _OnlineDictionaryStats[Self.dtype]:
        if self.positive_code and self.fit_algorithm == "lars":
            raise Error("ValueError: Positive constraint not supported for 'lars' coding method.")
        var count = self.n_components.or_else(features)
        if count > Int.MAX // 8 // count or count > Int.MAX // 8 // features:
            raise Error("ValueError: dictionary workspace size overflow")
        return _OnlineDictionaryStats[Self.dtype](
            count, features, seeded_state(self.random_state, "MiniBatchDictionaryLearning"),
            "lasso_lars" if self.fit_algorithm == "lars" else "lasso_cd",
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self.n_features_in_ > 0

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        validate_matrix(X)
        self._validate_params()
        var rows = X.shape[0]
        var features = X.shape[1]
        var batch_size = min(self.batch_size, rows)
        var batches = ceildiv(rows, batch_size)
        if self.max_iter > Int.MAX // batches:
            raise Error("ValueError: total mini-batch count overflow")
        var total_steps = self.max_iter * batches
        var stats = self._new_stats(features)
        var dictionary = _initialize_online(X, stats.gram.shape[0], self.dict_init, stats.rng)
        var previous = dictionary.copy() if self.tol > 0 else zeros[Self.dtype](Shape(0, 0))
        var train = (
            contiguous(X) if self.shuffle else X.view_with_layout(X.shape, X.strides, X.offset)
        )
        if self.shuffle:
            stats.rng.shuffle(train)
        var convergence = _OnlineConvergence()
        var completed = 0
        for step in range(total_steps):
            var start = (step % batches) * batch_size
            var size = min(batch_size, rows - start)
            var batch = train.view_with_layout(
                Shape(size, features), train.strides, train.offset + start * Int(train.strides[0]),
            )
            var cost = stats.update(
                batch, dictionary, step, self.alpha, self.transform_max_iter, self.n_jobs,
                self.positive_code, self.positive_dict, self.verbose,
            )
            completed = step + 1
            if self.verbose > 0:
                print("Mini-batch step", completed, "of", total_steps, "mean batch cost", cost)
            if convergence.check(
                completed, size, rows, cost, dictionary, previous, self.tol, self.max_no_improvement,
            ):
                break
            if self.callback:
                self.callback.value()(step, dictionary, cost)
            if self.tol > 0 and completed < total_steps:
                for i in range(dictionary.size):
                    previous.unsafe_set(i, dictionary.unsafe_get(i))
        self.components_ = dictionary^
        self._stats = stats^
        self.n_steps_ = completed
        self.n_iter_ = ceildiv(completed, batches)
        self.n_features_in_ = features
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        """Learn from the entire supplied mini-batch in input order."""
        validate_matrix(X)
        self._validate_params()
        if not self.__sklearn_is_fitted__():
            var stats = self._new_stats(X.shape[1])
            var dictionary = _initialize_online(X, stats.gram.shape[0], self.dict_init, stats.rng)
            _ = stats.update(
                X, dictionary, 0, self.alpha, self.transform_max_iter, self.n_jobs,
                self.positive_code, self.positive_dict, self.verbose,
            )
            self.components_ = dictionary^
            self._stats = stats^
            self.n_features_in_ = X.shape[1]
        else:
            if X.shape[1] != self.n_features_in_:
                raise Error("ValueError: mini-batch has a different feature count")
            if self.n_steps_ == Int.MAX:
                raise Error("ValueError: total mini-batch count overflow")
            _ = self._stats.update(
                X, self.components_, self.n_steps_, self.alpha, self.transform_max_iter, self.n_jobs,
                self.positive_code, self.positive_dict, self.verbose,
            )
        self.n_steps_ += 1
        return self

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        _ = self.get_n_features_in()
        var code = _encode(
            X, self.components_, self.transform_algorithm, self.transform_alpha.or_else(self.alpha),
            self.n_jobs, self.transform_max_iter, self.positive_code, self.transform_n_nonzero_coefs,
        )
        return split_signed_code(code) if self.split_sign else code^

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        _ = self.get_n_features_in()
        return reconstruct_code(X, self.components_, self.split_sign)

    def get_n_features_in(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: MiniBatchDictionaryLearning must be fitted first")
        return self.n_features_in_

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        var n_features = self.get_n_features_in()
        return feature_names("minibatchdictionarylearning", self.components_.shape[0], input_features, n_features)

    def set_output(mut self, *, transform: Optional[String] = None) raises:
        if transform and transform.value() != "default":
            raise Error("NotImplementedError: native array output only")

    def get_metadata_routing(self) raises:
        raise Error("NotImplementedError: metadata routing is not available")

    def _take_dictionary(deinit self) -> NDArray[Self.dtype]:
        return self.components_^


def dict_learning_online[dtype: DType](
    X: NDArray[dtype], n_components: Optional[Int] = 2, *, alpha: Float64 = 1,
    max_iter: Int = 100, return_code: Bool = True, dict_init: Optional[NDArray[dtype]] = None,
    callback: Optional[_OnlineDictionaryCallback[dtype]] = None, batch_size: Int = 256,
    verbose: Int = 0, shuffle: Bool = True, n_jobs: Optional[Int] = None, method: String = "lars",
    random_state: Optional[Int] = None, positive_dict: Bool = False, positive_code: Bool = False,
    method_max_iter: Int = 1000, tol: Float64 = 1e-3, max_no_improvement: Optional[Int] = 10,
) raises -> OnlineDictionaryLearningResult[dtype]:
    """Learn dictionary atoms online and optionally recode the original data."""
    var model = MiniBatchDictionaryLearning[dtype](
        n_components, alpha=alpha, max_iter=max_iter, dict_init=dict_init, callback=callback,
        batch_size=batch_size, verbose=verbose, shuffle=shuffle, n_jobs=n_jobs, fit_algorithm=method,
        transform_algorithm="lasso_cd" if method == "cd" else "lasso_lars", random_state=random_state,
        positive_dict=positive_dict, positive_code=positive_code, transform_max_iter=method_max_iter,
        tol=tol, max_no_improvement=max_no_improvement,
    )
    _ = model.fit(X)
    var code: Optional[NDArray[dtype]] = None
    if return_code:
        code = model.transform(X)
    return OnlineDictionaryLearningResult[dtype](code^, model^._take_dictionary())
