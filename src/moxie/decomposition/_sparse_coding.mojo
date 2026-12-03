# Adapted from sklearn/decomposition/_dict_learning.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense fixed-dictionary sparse coding."""
from numojo import NDArray, NDArrayStrides, Shape, zeros
from std.math import abs, isfinite
from moxie.base import UnsupervisedEstimator
from moxie.utils.extmath import row_squared_norms
from moxie.linear_model._cd_fast import coordinate_descent_gram
from moxie.linear_model._least_angle import least_angle_gram_codes
from moxie.linear_model._omp import omp_gram_codes
from moxie.utils.validation import FeatureNamesOut, FittedState, InputFeatureCount, not_fitted_error
from ._base import InvertibleDecomposition
from ._contracts import validate_input, validate_matrix
from ._matrix import get1, get2, set2, contiguous, feature_names


def _lasso_cd_code[dtype: DType](
    X: NDArray[dtype], dictionary: NDArray[dtype],
    gram: Optional[NDArray[dtype]], init: Optional[NDArray[dtype]],
    alpha: Float64, max_iter: Int, positive: Bool,
) raises -> NDArray[dtype]:
    var n_samples = X.shape[0]
    var n_atoms = dictionary.shape[0]
    var code_shape = Shape(n_samples, n_atoms)
    if init:
        ref initial = init.value()
        var single_vector = n_samples == 1 and initial.shape == Shape(n_atoms)
        if initial.shape != code_shape and not single_vector:
            raise Error("ValueError: init must have shape (samples, atoms)")
    if gram:
        ref supplied = gram.value()
        if supplied.shape != Shape(n_atoms, n_atoms):
            raise Error("ValueError: gram must have shape (atoms, atoms)")

    if max_iter == 0 and not init:
        if gram:
            validate_matrix(gram.value())
        return zeros[dtype](code_shape)

    # A warm start still goes through the initial gap check and screening at zero sweeps.
    var transposed = dictionary.T()
    var system = contiguous(gram.value()) if gram else dictionary @ transposed
    validate_matrix(system)

    # Each row starts as X @ dictionary.T and is replaced by its solved code.
    var code = X @ transposed
    validate_matrix(code)
    var target_norms = row_squared_norms(X)
    for i in range(n_samples):
        var target_norm = Float64(target_norms.unsafe_get(i))
        if not isfinite(target_norm):
            raise Error("ValueError: lasso_cd target norm must be finite")
        var cross = zeros[dtype](Shape(n_atoms))
        var start = zeros[dtype](Shape(n_atoms))
        for j in range(n_atoms):
            cross.unsafe_set(j, code.unsafe_get(i * n_atoms + j))
            if init:
                ref initial = init.value()
                var value = get1(initial, j) if initial.ndim == 1 else get2(initial, i, j)
                if not isfinite(value):
                    raise Error("ValueError: init must be finite")
                start.unsafe_set(j, Scalar[dtype](value))
        var result = coordinate_descent_gram(
            system, cross, start^, target_norm, alpha, 0, max_iter, 1e-8,
            positive=positive, early_stopping=True,
        )
        for j in range(n_atoms):
            code.unsafe_set(i * n_atoms + j, result.coef.unsafe_get(j))
    return code^


def _covariance_view[dtype: DType](
    cov: NDArray[dtype], atoms: Int, samples: Int, algorithm: String,
) raises -> NDArray[dtype]:
    if cov.shape == Shape(atoms, samples):
        return cov.view_with_layout(cov.shape, cov.strides, cov.offset)
    if samples == 1 and cov.shape == Shape(atoms) and (algorithm == "threshold" or algorithm == "omp"):
        return cov.view_with_layout(
            Shape(atoms, 1), NDArrayStrides(cov.strides[0], 1), cov.offset,
        )
    raise Error("ValueError: cov must have shape (atoms, samples)")


def sparse_encode[dtype: DType](
    X: NDArray[dtype], dictionary: NDArray[dtype], *, gram: Optional[NDArray[dtype]] = None,
    cov: Optional[NDArray[dtype]] = None, algorithm: String = "lasso_lars",
    n_nonzero_coefs: Optional[Int] = None, alpha: Optional[Float64] = None,
    copy_cov: Bool = True, init: Optional[NDArray[dtype]] = None, max_iter: Int = 1000,
    n_jobs: Optional[Int] = None, check_input: Bool = True, verbose: Int = 0,
    positive: Bool = False,
) raises -> NDArray[dtype]:
    """Return dense (samples, atoms) codes for a fixed dictionary."""
    if algorithm not in [String("lasso_lars"), "lasso_cd", "lars", "omp", "threshold"]:
        raise Error("ValueError: invalid sparse coding algorithm")
    if positive and (algorithm == "omp" or algorithm == "lars"):
        raise Error(String("ValueError: Positive constraint not supported for '", algorithm, "' coding method."))
    if alpha and not (alpha.value() >= 0 and isfinite(alpha.value())):
        raise Error("ValueError: alpha must be finite and nonnegative")
    if max_iter < 0 or verbose < 0 or (n_nonzero_coefs and n_nonzero_coefs.value() < 1):
        raise Error("ValueError: invalid sparse coding iteration/count parameter")
    if n_jobs and n_jobs.value() == 0: raise Error("ValueError: n_jobs must not be zero")
    # Memory-safe shape/finite checks remain enabled for native borrowed inputs.
    validate_matrix(X)
    validate_matrix(dictionary)
    if dictionary.shape[1] != X.shape[1]: raise Error("ValueError: dictionary and X have different feature counts")
    var penalty = alpha.or_else(1.0)
    if algorithm == "lasso_cd":
        return _lasso_cd_code(X, dictionary, gram, init, penalty, max_iter, positive)
    if algorithm != "threshold":
        var solver = "OMP" if algorithm == "omp" else "LARS"
        var atoms = dictionary.shape[0]
        var count = n_nonzero_coefs.or_else(min(max(X.shape[1] // 10, 1), atoms))
        if algorithm == "omp" and count > atoms:
            raise Error("ValueError: OMP n_nonzero_coefs cannot exceed the number of atoms")
        var system: NDArray[dtype]
        if gram:
            ref supplied = gram.value()
            if supplied.shape != Shape(atoms, atoms):
                raise Error(String("ValueError: ", solver, " gram must have shape (atoms, atoms)"))
            system = supplied.view_with_layout(supplied.shape, supplied.strides, supplied.offset)
        else:
            system = dictionary @ dictionary.T()
        var correlations: NDArray[dtype]
        if cov:
            correlations = _covariance_view(cov.value(), atoms, X.shape[0], algorithm)
        else:
            correlations = dictionary @ X.T()
        if algorithm == "omp":
            return omp_gram_codes(system, correlations, count)
        var lasso = algorithm == "lasso_lars"
        return least_angle_gram_codes(
            system, correlations, X.shape[1], penalty if lasso else 0,
            max_iter if lasso else count, lasso=lasso, positive=positive,
        )
    var covariance: NDArray[dtype]
    if cov:
        covariance = _covariance_view(cov.value(), dictionary.shape[0], X.shape[0], algorithm)
        validate_matrix(covariance)
    else:
        covariance = dictionary @ X.T()
    var threshold = Scalar[dtype](penalty)
    var code = zeros[dtype](Shape(X.shape[0], dictionary.shape[0]))
    for i in range(code.shape[0]):
        for j in range(code.shape[1]):
            var value = Scalar[dtype](get2(covariance, j, i))
            var magnitude = max(abs(value) - threshold, Scalar[dtype](0))
            if value < 0: magnitude = -magnitude
            if positive: magnitude = max(magnitude, Scalar[dtype](0))
            set2(code, i, j, Float64(magnitude))
    return code^


def validate_coding_options(
    transform_algorithm: String, transform_alpha: Optional[Float64],
    transform_n_nonzero_coefs: Optional[Int], transform_max_iter: Int, n_jobs: Optional[Int],
) raises:
    if transform_algorithm not in [String("lasso_lars"), "lasso_cd", "lars", "omp", "threshold"]:
        raise Error("ValueError: invalid transform_algorithm")
    if transform_alpha and not (transform_alpha.value() >= 0 and isfinite(transform_alpha.value())):
        raise Error("ValueError: invalid transform_alpha")
    if transform_max_iter < 0 or (transform_n_nonzero_coefs and transform_n_nonzero_coefs.value() < 1):
        raise Error("ValueError: invalid iteration/count parameter")
    if n_jobs and n_jobs.value() == 0: raise Error("ValueError: n_jobs must not be zero")


def split_signed_code[dtype: DType](code: NDArray[dtype]) raises -> NDArray[dtype]:
    var atoms = code.shape[1]
    var result = zeros[dtype](Shape(code.shape[0], 2 * atoms))
    for i in range(code.shape[0]):
        for j in range(atoms):
            var value = get2(code, i, j)
            set2(result, i, j, max(value, Float64(0)))
            set2(result, i, j + atoms, max(-value, Float64(0)))
    return result^


def reconstruct_code[dtype: DType](
    X: NDArray[dtype], dictionary: NDArray[dtype], split_sign: Bool,
) raises -> NDArray[dtype]:
    validate_matrix(X)
    var atoms = dictionary.shape[0]
    if X.shape[1] != atoms * (2 if split_sign else 1):
        raise Error("ValueError: wrong code component count")
    if not split_sign:
        return X @ dictionary
    var code = zeros[dtype](Shape(X.shape[0], atoms))
    for i in range(X.shape[0]):
        for j in range(atoms):
            set2(code, i, j, get2(X, i, j) - get2(X, i, j + atoms))
    return code @ dictionary


@fieldwise_init
struct SparseCoderParams[dtype: DType](Copyable, Movable):
    var dictionary: NDArray[Self.dtype]
    var transform_algorithm: String
    var transform_n_nonzero_coefs: Optional[Int]
    var transform_alpha: Optional[Float64]
    var split_sign: Bool
    var n_jobs: Optional[Int]
    var positive_code: Bool
    var transform_max_iter: Int


struct SparseCoder[dtype: DType = DType.float64](
    Copyable,
    InvertibleDecomposition,
    UnsupervisedEstimator,
    FeatureNamesOut,
    InputFeatureCount,
):
    """Stateless coding with an owned fixed dictionary."""
    comptime Params = SparseCoderParams[Self.dtype]
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Transformed = NDArray[Self.dtype]
    var dictionary: NDArray[Self.dtype]
    var transform_algorithm: String
    var transform_n_nonzero_coefs: Optional[Int]
    var transform_alpha: Optional[Float64]
    var split_sign: Bool
    var n_jobs: Optional[Int]
    var positive_code: Bool
    var transform_max_iter: Int
    var n_components_: Int
    var n_features_in_: Int
    var _state: FittedState

    def __init__(out self, dictionary: NDArray[Self.dtype], *,
        transform_algorithm: String = "omp",
        transform_n_nonzero_coefs: Optional[Int] = None,
        transform_alpha: Optional[Float64] = None,
        split_sign: Bool = False,
        n_jobs: Optional[Int] = None,
        positive_code: Bool = False,
        transform_max_iter: Int = 1000):
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.dictionary = dictionary.copy()
        self.transform_algorithm = transform_algorithm.copy()
        self.transform_n_nonzero_coefs = transform_n_nonzero_coefs.copy()
        self.transform_alpha = transform_alpha.copy()
        self.split_sign = split_sign.copy()
        self.n_jobs = n_jobs.copy()
        self.positive_code = positive_code.copy()
        self.transform_max_iter = transform_max_iter.copy()
        self.n_components_ = 0
        self.n_features_in_ = 0
        self._state = FittedState()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.dictionary.copy(), self.transform_algorithm.copy(), self.transform_n_nonzero_coefs.copy(), self.transform_alpha.copy(), self.split_sign.copy(), self.n_jobs.copy(), self.positive_code.copy(), self.transform_max_iter.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.dictionary = params.dictionary.copy()
        self.transform_algorithm = params.transform_algorithm.copy()
        self.transform_n_nonzero_coefs = params.transform_n_nonzero_coefs.copy()
        self.transform_alpha = params.transform_alpha.copy()
        self.split_sign = params.split_sign.copy()
        self.n_jobs = params.n_jobs.copy()
        self.positive_code = params.positive_code.copy()
        self.transform_max_iter = params.transform_max_iter.copy()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *,
        dictionary: Optional[NDArray[Self.dtype]] = None,
        transform_algorithm: Optional[String] = None,
        transform_n_nonzero_coefs: Optional[Optional[Int]] = None,
        transform_alpha: Optional[Optional[Float64]] = None,
        split_sign: Optional[Bool] = None,
        n_jobs: Optional[Optional[Int]] = None,
        positive_code: Optional[Bool] = None,
        transform_max_iter: Optional[Int] = None) raises -> ref[self] Self:
        if dictionary: self.dictionary = dictionary.value().copy()
        if transform_algorithm: self.transform_algorithm = transform_algorithm.value().copy()
        if transform_n_nonzero_coefs: self.transform_n_nonzero_coefs = transform_n_nonzero_coefs.value().copy()
        if transform_alpha: self.transform_alpha = transform_alpha.value().copy()
        if split_sign: self.split_sign = split_sign.value().copy()
        if n_jobs: self.n_jobs = n_jobs.value().copy()
        if positive_code: self.positive_code = positive_code.value().copy()
        if transform_max_iter: self.transform_max_iter = transform_max_iter.value().copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        var result = Self(self.dictionary)
        result.set_params(self.get_params())
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def _validate(self) raises:
        validate_matrix(self.dictionary)
        validate_coding_options(
            self.transform_algorithm, self.transform_alpha, self.transform_n_nonzero_coefs,
            self.transform_max_iter, self.n_jobs,
        )

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        self._validate()
        validate_input[Self](X)
        if X.shape[1] != self.dictionary.shape[1]:
            raise Error(
                "ValueError: Dictionary and X have different numbers of features:"
                + "dictionary.shape: (" + String(self.dictionary.shape[0]) + ", "
                + String(self.dictionary.shape[1]) + ") X.shape: (" + String(X.shape[0])
                + ", " + String(X.shape[1]) + ")"
            )
        self.n_features_in_ = X.shape[1]
        self._state.record_fit(X.shape[1])
        self.n_components_ = self.dictionary.shape[0]
        return self

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._validate()
        # Let sparse_encode validate the rank before accessing any missing axis.
        if X.ndim == 2 and self._state.is_fitted():
            self._state.check_n_features[Self](X.shape[1])
        var code = sparse_encode(X, self.dictionary, algorithm=self.transform_algorithm,
            alpha=self.transform_alpha, n_nonzero_coefs=self.transform_n_nonzero_coefs,
            max_iter=self.transform_max_iter, n_jobs=self.n_jobs, positive=self.positive_code)
        return split_signed_code(code) if self.split_sign else code^

    def transform(self, X: Self.Input, y: Optional[Self.Target]) raises -> Self.Transformed:
        return self.transform(X)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        self.fit(X, y)
        return self.transform(X)

    def inverse_transform(self, X: Self.Transformed) raises -> Self.Input:
        self._validate()
        return reconstruct_code(X, self.dictionary, self.split_sign)

    def get_n_features_in(self) raises -> Int:
        """sklearn's `n_features_in_` attribute, which exists only after fit."""
        if not self.__sklearn_is_fitted__():
            raise Error("AttributeError: SparseCoder has no n_features_in_ before fit")
        return self.n_features_in_

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        if self.n_components_ == 0: raise not_fitted_error[Self]()
        return feature_names("sparsecoder", self.n_components_, input_features, self.n_features_in_)

    def set_output(mut self, *, transform: Optional[String] = None) raises:
        if transform and transform.value() != "default": raise Error("NotImplementedError: native array output only")

    def get_metadata_routing(self) raises:
        raise Error("NotImplementedError: Python metadata routing is not available")
