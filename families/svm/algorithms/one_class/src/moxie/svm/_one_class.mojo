# Adapted from scikit-learn; BSD-3-Clause, see algorithms/c_svm/SCIKIT_LEARN_LICENSE.
"""Dense kernel estimators using the family LIBSVM engine."""
import numojo as nm
from moxie.compose._table import ColumnTable
from moxie.base import WeightedUnsupervisedEstimator
from moxie.utils.validation import InputFeatureCount
from moxie.utils.validation import not_fitted_error
from moxie.svm._contracts import Dense, Indices, KernelModel, KernelSpec, KernelOptions, KernelProvider, TrainingSnapshot, validate_matrix, validate_vector
from moxie.svm._contracts import (
    _check_feature_names, _check_feature_names_width, _kernel_float64,
)
from moxie.svm._libsvm import LibSVM
from moxie.svm._classification import Gamma, Probability, class_scores, support_counts, linear_coefficients, public_support, checked_int32, _KernelFitDiagnostics
from moxie.svm._linear import ClassWeight, _labels, _codes, _weights, _class_weights
from moxie.svm._base import ProbabilisticSVC, SupportVectorRegressor, OneClassSupportVector
from moxie.utils._random import RandomState, entropy_state
from moxie.warnings import FitWarning
from moxie.metadata_routing import (
    FitPredictWeightRequestProvider, SampleWeightRequest, SampleWeightUpdate,
)

@fieldwise_init
struct OneClassSVMParams(Copyable, Movable):
    var nu: Float64
    var kernel: String
    var degree: Int
    var gamma: Gamma
    var coef0: Float64
    var tol: Float64
    var shrinking: Bool
    var cache_size: Float64
    var verbose: Bool
    var max_iter: Int


struct OneClassSVM(
    OneClassSupportVector, WeightedUnsupervisedEstimator,
    FitPredictWeightRequestProvider, InputFeatureCount,
):
    comptime Params = OneClassSVMParams
    comptime Input = Dense
    comptime SampleWeight = Dense
    comptime FitWeight = Dense
    comptime FitPredictWeight = Dense
    comptime Target = Dense
    comptime Prediction = Indices
    comptime Labels = Self.Prediction
    comptime Decision = Dense
    comptime Probabilities = Dense
    comptime SampleScores = Dense
    var nu: Float64
    var kernel: String
    var degree: Int
    var gamma: Gamma
    var coef0: Float64
    var tol: Float64
    var shrinking: Bool
    var cache_size: Float64
    var verbose: Bool
    var max_iter: Int
    var support_: nm.NDArray[DType.int32]
    var support_vectors_: Dense
    var n_support_: nm.NDArray[DType.int32]
    var dual_coef_: Dense
    var intercept_: Dense
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var n_iter_: Int
    var fit_status_: Int
    var _fit_request: SampleWeightRequest
    var fit_warnings: List[FitWarning]
    var _fit_diagnostics: Optional[_KernelFitDiagnostics]
    var shape_fit_: nm.Shape
    var _gamma: Float64
    var _kernel: KernelSpec
    var _model: Optional[KernelModel]
    var _snapshot: Optional[TrainingSnapshot]
    var _rng: RandomState
    var offset_: Dense

    def __init__(out self, *, nu: Float64 = 0.5, kernel: String = "rbf", degree: Int = 3, gamma: Gamma = "scale", coef0: Float64 = 0.0, tol: Float64 = 1e-3, shrinking: Bool = True, cache_size: Float64 = 200.0, verbose: Bool = False, max_iter: Int = -1) raises:
        self.nu = nu.copy()
        self.kernel = kernel.copy()
        self.degree = degree.copy()
        self.gamma = gamma.copy()
        self.coef0 = coef0.copy()
        self.tol = tol.copy()
        self.shrinking = shrinking.copy()
        self.cache_size = cache_size.copy()
        self.verbose = verbose.copy()
        self.max_iter = max_iter.copy()
        self.support_ = nm.zeros[DType.int32](nm.Shape(0))
        self.support_vectors_ = nm.zeros[DType.float64](nm.Shape(0))
        self.n_support_ = nm.zeros[DType.int32](nm.Shape(0))
        self.dual_coef_ = nm.zeros[DType.float64](nm.Shape(0))
        self.intercept_ = nm.zeros[DType.float64](nm.Shape(0))
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.n_iter_ = 0
        self.fit_status_ = 0
        self._fit_request = SampleWeightRequest()
        self.fit_warnings = []
        self._fit_diagnostics = None
        self.shape_fit_ = nm.Shape(0, 0)
        self._gamma = 0
        self._kernel = KernelSpec("rbf", 0.0, 3, 0.0)
        self._model = None
        self._snapshot = None
        self._rng = entropy_state()
        self.offset_ = nm.zeros[DType.float64](nm.Shape(0))

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.nu.copy(), self.kernel.copy(), self.degree.copy(), self.gamma.copy(), self.coef0.copy(), self.tol.copy(), self.shrinking.copy(), self.cache_size.copy(), self.verbose.copy(), self.max_iter.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.nu = params.nu.copy()
        self.kernel = params.kernel.copy()
        self.degree = params.degree.copy()
        self.gamma = params.gamma.copy()
        self.coef0 = params.coef0.copy()
        self.tol = params.tol.copy()
        self.shrinking = params.shrinking.copy()
        self.cache_size = params.cache_size.copy()
        self.verbose = params.verbose.copy()
        self.max_iter = params.max_iter.copy()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, nu: Optional[Float64] = None, kernel: Optional[String] = None, degree: Optional[Int] = None, gamma: Optional[Gamma] = None, coef0: Optional[Float64] = None, tol: Optional[Float64] = None, shrinking: Optional[Bool] = None, cache_size: Optional[Float64] = None, verbose: Optional[Bool] = None, max_iter: Optional[Int] = None) raises -> ref[self] Self:
        if nu:
            self.nu = nu.value().copy()
        if kernel:
            self.kernel = kernel.value().copy()
        if degree:
            self.degree = degree.value().copy()
        if gamma:
            self.gamma = gamma.value().copy()
        if coef0:
            self.coef0 = coef0.value().copy()
        if tol:
            self.tol = tol.value().copy()
        if shrinking:
            self.shrinking = shrinking.value().copy()
        if cache_size:
            self.cache_size = cache_size.value().copy()
        if verbose:
            self.verbose = verbose.value().copy()
        if max_iter:
            self.max_iter = max_iter.value().copy()
        return self

    def set_fit_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        """Configure the sample-weight request for fit and fit_predict."""
        self._fit_request.set(sample_weight)
        return self

    def get_metadata_routing(self) -> SampleWeightRequest:
        """Return an independent copy of the fit request."""
        return self._fit_request.copy()

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(nu=self.nu.copy(), kernel=self.kernel.copy(), degree=self.degree.copy(), gamma=self.gamma.copy(), coef0=self.coef0.copy(), tol=self.tol.copy(), shrinking=self.shrinking.copy(), cache_size=self.cache_size.copy(), verbose=self.verbose.copy(), max_iter=self.max_iter.copy())
        cloned._fit_request = self._fit_request.copy()
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._model)

    def get_n_features_in(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise Error("AttributeError: OneClassSVM has no n_features_in_ before fit")
        return self.n_features_in_

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Dense, y: Optional[Dense] = None) raises -> ref[self] Self:
        _ = self.fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Dense, y: Optional[Dense], sample_weight: Optional[Dense]) raises -> ref[self] Self:
        var rng = self._rng.copy()
        _ = self.fit_with_random_state(X, rng, y, sample_weight)
        self._rng = rng^
        return self

    def fit[
        dtype: DType, origin: MutOrigin, x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: nm.NDArray[dtype],
        y: Optional[Dense] = None,
        *,
        feature_names: List[String],
        sample_weight: Optional[Dense] = None,
    ) raises -> ref[self] Self:
        _check_feature_names_width(X, feature_names)
        var names = feature_names.copy()
        comptime if dtype == DType.float64:
            _ = self.fit(rebind[Dense](X), y, sample_weight)
        else:
            comptime assert dtype == DType.float32, "SVM requires Float32 or Float64 features"
            _ = self.fit(rebind[nm.NDArray[DType.float32]](X), y, sample_weight)
        self.feature_names_in_ = names^
        return self

    def fit_with_random_state[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Dense, mut rng: RandomState, y: Optional[Dense] = None, sample_weight: Optional[Dense] = None) raises -> ref[self] Self:
        if self.kernel == "callable":
            raise Error("ValueError: callable kernel requires fit_with_kernel")
        var snapshot = TrainingSnapshot(X, self.kernel == "precomputed")
        var gamma = self.gamma.resolve(X, self.kernel)
        var spec = KernelSpec(self.kernel.copy(), gamma, self.degree, self.coef0)
        spec.validate()
        var weights = _weights(X.shape[0], sample_weight)
        var target = nm.ones[DType.float64](nm.Shape(X.shape[0]))
        var costs = nm.zeros[DType.float64](nm.Shape(0))
        var options = KernelOptions("one_class", spec.copy(), 0.0, self.nu, 0.0, self.tol, self.cache_size, self.shrinking, False, self.max_iter, rng.randint(2147483647))
        var engine = LibSVM()
        var model = engine.solve(X, target, weights, costs, options)
        self.support_ = public_support(model, weights)
        self.support_vectors_ = model.support_vectors.copy()
        self.n_support_ = support_counts(model)
        self.dual_coef_ = model.dual_coef.copy()
        self.intercept_ = model.rho * Float64(-1)
        self.n_iter_ = Int(model.iterations.unsafe_get(0))
        self.offset_ = model.rho.copy()
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = None
        self.shape_fit_ = nm.Shape(X.shape[0], X.shape[1])
        self.fit_status_ = model.fit_status
        self._gamma = gamma
        self._kernel = spec^
        self._model = model^
        self._snapshot = snapshot^
        var diagnostics = _KernelFitDiagnostics(self.max_iter, False)
        self.fit_warnings = diagnostics.warnings(self.fit_status_)
        self._fit_diagnostics = diagnostics^
        if self.verbose:
            print("[LibSVM] support vectors:", self.support_.shape[0])
        return self

    def _raw_decisions(self, X: Dense) raises -> Dense:
        if not self._model:
            raise not_fitted_error[Self]()
        if self.kernel == "callable":
            raise Error("ValueError: callable inference requires a KernelProvider")
        self._snapshot.value().validate_query[Self](X)
        var engine = LibSVM()
        return engine.decision_values(X, self._model.value(), self._kernel)

    def coef_(self) raises -> Dense:
        # sklearn's property checks the current kernel parameter before fitted state.
        if self.kernel != "linear":
            raise Error("AttributeError: coef_ is only available when using a linear kernel")
        if not self._model:
            raise not_fitted_error[Self]()
        return linear_coefficients(self._model.value(), self._kernel, 0)

    def fit[
        dtype: DType,
        origin: MutOrigin, x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[dtype],
        y: Optional[Dense] = None,
        *,
        sample_weight: Optional[Dense] = None,
    ) raises -> ref[self] Self:
        return self.fit(
            X._numeric_input(), y, feature_names=X.schema().names, sample_weight=sample_weight
        )

    def predict[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Prediction:
        return self.predict(X._numeric_input(), feature_names=X.schema().names)

    def decision_function[dtype: DType](self, X: ColumnTable[dtype]) raises -> Dense:
        return self.decision_function(X._numeric_input(), feature_names=X.schema().names)

    def score_samples[dtype: DType](self, X: ColumnTable[dtype]) raises -> Dense:
        return self.score_samples(X._numeric_input(), feature_names=X.schema().names)

    def fit_predict[dtype: DType](
        mut self,
        X: ColumnTable[dtype],
        y: Optional[Dense] = None,
        *,
        sample_weight: Optional[Dense] = None,
    ) raises -> Self.Labels:
        return self.fit_predict(
            X._numeric_input(), y, feature_names=X.schema().names, sample_weight=sample_weight
        )

    def predict[dtype: DType](
        self, X: nm.NDArray[dtype], *, feature_names: List[String],
    ) raises -> Self.Prediction:
        _check_feature_names[Self](
            X, feature_names, self.feature_names_in_, self.__sklearn_is_fitted__()
        )
        comptime if dtype == DType.float64:
            return self.predict(rebind[Dense](X))
        else:
            comptime assert dtype == DType.float32, "SVM requires Float32 or Float64 features"
            return self.predict(_kernel_float64(X))

    def decision_function[dtype: DType](
        self, X: nm.NDArray[dtype], *, feature_names: List[String],
    ) raises -> Dense:
        _check_feature_names[Self](
            X, feature_names, self.feature_names_in_, self.__sklearn_is_fitted__()
        )
        comptime if dtype == DType.float64:
            return self.decision_function(rebind[Dense](X))
        else:
            comptime assert dtype == DType.float32, "SVM requires Float32 or Float64 features"
            return self.decision_function(_kernel_float64(X))

    def score_samples[dtype: DType](
        self, X: nm.NDArray[dtype], *, feature_names: List[String],
    ) raises -> Dense:
        _check_feature_names[Self](
            X, feature_names, self.feature_names_in_, self.__sklearn_is_fitted__()
        )
        comptime if dtype == DType.float64:
            return self.score_samples(rebind[Dense](X))
        else:
            comptime assert dtype == DType.float32, "SVM requires Float32 or Float64 features"
            return self.score_samples(_kernel_float64(X))

    def decision_function(self, X: Dense) raises -> Dense:
        var result = self._raw_decisions(X)
        return result.reshape(nm.Shape(X.shape[0]))

    def predict(self, X: Dense) raises -> Self.Prediction:
        var scores = self.decision_function(X)
        var result = nm.zeros[DType.int64](nm.Shape(X.shape[0]))
        for i in range(result.size):
            result.unsafe_set(i, Int64(1) if scores.unsafe_get(i) > 0 else Int64(-1))
        return result^

    def score_samples(self, X: Dense) raises -> Dense:
        return self.decision_function(X) + self.offset_.unsafe_get(0)

    def fit_predict[dtype: DType](
        mut self,
        X: nm.NDArray[dtype],
        y: Optional[Dense] = None,
        *,
        feature_names: List[String],
        sample_weight: Optional[Dense] = None,
    ) raises -> Self.Labels:
        _ = self.fit(X, y, feature_names=feature_names, sample_weight=sample_weight)
        return self.predict(X, feature_names=feature_names)

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Labels:
        return self.fit_predict(X, y, None)

    def fit_predict(
        mut self, X: Self.Input, *, sample_weight: Optional[Self.SampleWeight],
    ) raises -> Self.Labels:
        return self.fit_predict(X, None, sample_weight)

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, sample_weight: Self.FitPredictWeight,
    ) raises -> Self.Labels:
        var weights = sample_weight.view_with_layout(
            sample_weight.shape, sample_weight.strides, sample_weight.offset,
        )
        return self.fit_predict(X, y, Optional[Dense](weights^))

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.SampleWeight],
    ) raises -> Self.Labels:
        _ = self.fit(X, y, sample_weight)
        return self.predict(X)

    def fit_with_kernel[Provider: KernelProvider, origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Dense, provider: Provider, y: Optional[Dense] = None, sample_weight: Optional[Dense] = None) raises -> ref[self] Self:
        if self.kernel != "callable":
            raise Error("ValueError: fit_with_kernel requires kernel=callable")
        var snapshot = TrainingSnapshot(X)
        var gram = provider.evaluate(X, snapshot.x)
        validate_matrix(gram, X.shape[0])
        if gram.shape[0] != X.shape[0]:
            raise Error("ValueError: callable training kernel has wrong row count")
        var candidate = self.__sklearn_clone__()
        candidate._rng = self._rng.copy()
        candidate.kernel = "precomputed"
        _ = candidate.fit(gram, y, sample_weight)
        candidate.kernel = "callable"
        candidate._snapshot = snapshot^
        candidate.n_features_in_ = X.shape[1]
        candidate.shape_fit_ = nm.Shape(X.shape[0], X.shape[1])
        self = candidate^
        return self

    def _cross_kernel[Provider: KernelProvider](self, X: Dense, provider: Provider) raises -> Dense:
        if not self._model:
            raise not_fitted_error[Self]()
        if self.kernel != "callable":
            raise Error("ValueError: provider requires fitted callable kernel")
        self._snapshot.value().validate_query[Self](X)
        var result = provider.evaluate(X, self._snapshot.value().x)
        validate_matrix(result, self._snapshot.value().n_train)
        if result.shape[0] != X.shape[0]:
            raise Error("ValueError: callable query kernel has wrong row count")
        return result^

    def _raw_with_kernel[Provider: KernelProvider](self, X: Dense, provider: Provider) raises -> Dense:
        var gram = self._cross_kernel(X, provider)
        var engine = LibSVM()
        return engine.decision_values(gram, self._model.value(), self._kernel)

    def decision_function[Provider: KernelProvider](self, X: Dense, provider: Provider) raises -> Dense:
        var result = self._raw_with_kernel(X, provider)
        return result.reshape(nm.Shape(X.shape[0]))


    def predict[Provider: KernelProvider](self, X: Dense, provider: Provider) raises -> Self.Prediction:
        var scores = self.decision_function(X, provider)
        var result = nm.zeros[DType.int64](nm.Shape(X.shape[0]))
        for i in range(result.size):
            result.unsafe_set(i, Int64(1) if scores.unsafe_get(i) > 0 else Int64(-1))
        return result^


    def score_samples[Provider: KernelProvider](self, X: Dense, provider: Provider) raises -> Dense:
        return self.decision_function(X, provider) + self.offset_.unsafe_get(0)


    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: nm.NDArray[DType.float32], y: Optional[Dense] = None, sample_weight: Optional[Dense] = None) raises -> ref[self] Self:
        _ = self.fit(_kernel_float64(X), y, sample_weight)
        return self

    def predict(self, X: nm.NDArray[DType.float32]) raises -> Self.Prediction:
        return self.predict(_kernel_float64(X))

    def decision_function(self, X: nm.NDArray[DType.float32]) raises -> Dense:
        return self.decision_function(_kernel_float64(X))

    def score_samples(self, X: nm.NDArray[DType.float32]) raises -> Dense:
        return self.score_samples(_kernel_float64(X))

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Dense, *, sample_weight: Optional[Dense]) raises -> ref[self] Self:
        _ = self.fit(X, None, sample_weight)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input,
        *, ref[sample_weight_origin] sample_weight: Self.FitWeight,
    ) raises -> ref[self] Self:
        var weights = sample_weight.view_with_layout(
            sample_weight.shape, sample_weight.strides, sample_weight.offset,
        )
        return self.fit(X, None, Optional[Dense](weights^))

    def fit_predict(mut self, X: nm.NDArray[DType.float32], y: Optional[Dense] = None, sample_weight: Optional[Dense] = None) raises -> Indices:
        _ = self.fit(X, y, sample_weight)
        return self.predict(X)

    def fit_predict[Provider: KernelProvider](mut self, X: Dense, provider: Provider, y: Optional[Dense] = None, sample_weight: Optional[Dense] = None) raises -> Indices:
        _ = self.fit_with_kernel(X, provider, y, sample_weight)
        return self.predict(X, provider)

    def fit_with_kernel[Provider: KernelProvider, origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: nm.NDArray[DType.float32], provider: Provider, y: Optional[Dense] = None, sample_weight: Optional[Dense] = None) raises -> ref[self] Self:
        _ = self.fit_with_kernel(_kernel_float64(X), provider, y, sample_weight)
        return self

    def predict[Provider: KernelProvider](self, X: nm.NDArray[DType.float32], provider: Provider) raises -> Self.Prediction:
        return self.predict(_kernel_float64(X), provider)

    def decision_function[Provider: KernelProvider](self, X: nm.NDArray[DType.float32], provider: Provider) raises -> Dense:
        return self.decision_function(_kernel_float64(X), provider)

    def score_samples[Provider: KernelProvider](self, X: nm.NDArray[DType.float32], provider: Provider) raises -> Dense:
        return self.score_samples(_kernel_float64(X), provider)

    def fit_predict[Provider: KernelProvider](mut self, X: nm.NDArray[DType.float32], provider: Provider, y: Optional[Dense] = None, sample_weight: Optional[Dense] = None) raises -> Indices:
        _ = self.fit_with_kernel(X, provider, y, sample_weight)
        return self.predict(X, provider)
