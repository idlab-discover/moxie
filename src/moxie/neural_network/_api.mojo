# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense public multilayer perceptron estimators."""

from numojo import NDArray, Shape, zeros
from moxie.utils.validation import (
    InputFeatureCount, check_array_shape, check_consistent_length, check_n_features,
    not_fitted_error,
)
from moxie.utils.multiclass import NumericEncoding, check_classification_targets, encode_column
from moxie.utils._random import RandomState
from moxie.base import (
    ClassifierClasses, WeightedIncrementalClassifier, WeightedIncrementalRegressor,
    WeightedSupervisedEstimator,
)
from moxie.metadata_routing import (
    ClassesRequest, ClassesUpdate,
    FitScoreMetadataRequest, FitScoreMetadataRequestProvider,
    PartialFitClassesRequestProvider, PartialFitMetadataRequestProvider,
    SampleWeightRequest, SampleWeightUpdate,
)
from moxie.warnings import FitWarning
from ._base import MLPClassifierAPI, MLPRegressorAPI
from ._mlp_engine import _log, _weight_sum
from ._mlp_model import (
    MLPParams, _MLPState, _class_code, _classification_validation_score, _indicator_value,
    _multilabel_score, _regression_output, _regression_score, _regression_validation_score,
    _sample_weight, _target_matrix,
)
from ._plumbing import validate_incremental


def _validate_labels[dtype: DType](y: NDArray[dtype]) raises:
    if y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1):
        raise Error("ValueError: expected a vector or one column of class labels")
    comptime if dtype.is_floating_point():
        check_classification_targets(y)


def _integer_label_values[dtype: DType](y: NDArray[dtype]) raises -> NDArray[DType.int64]:
    var result = zeros[DType.int64](Shape(y.shape[0]))
    for row in range(result.size):
        var value = y.unsafe_get(row * Int(y.strides[0]))
        comptime if dtype == DType.uint64:
            if value > Scalar[dtype](9223372036854775807):
                raise Error("ValueError: labels must fit in Int64")
        result.unsafe_set(row, value.cast[DType.int64]())
    return result^


def _probability_output[dtype: DType, //, output_dtype: DType, logarithmic: Bool](
    var activation: NDArray[dtype],
) raises -> NDArray[output_dtype]:
    if activation.shape[1] == 1:
        var rows = activation.shape[0]
        var binary = zeros[dtype](Shape(rows, 2))
        for row in range(rows):
            var positive = activation.unsafe_get(row)
            binary.unsafe_set(2 * row, 1 - positive)
            binary.unsafe_set(2 * row + 1, positive)
        activation = binary^
    comptime if logarithmic:
        for i in range(activation.size):
            activation.unsafe_set(i, _log(activation.unsafe_get(i)))
    comptime if output_dtype == dtype:
        return rebind_var[NDArray[output_dtype]](activation^)
    else:
        return activation.astype[output_dtype]()


def _same_classes[dtype: DType](left: NDArray[dtype], right: NDArray[dtype]) -> Bool:
    if left.size != right.size:
        return False
    for index in range(left.size):
        if left.unsafe_get(index) != right.unsafe_get(index):
            return False
    return True


struct MLPClassifier[dtype: DType = DType.float64, label_dtype: DType = DType.int64](
    MLPClassifierAPI, ClassifierClasses, WeightedSupervisedEstimator,
    WeightedIncrementalClassifier, FitScoreMetadataRequestProvider,
    PartialFitClassesRequestProvider, PartialFitMetadataRequestProvider,
    InputFeatureCount, Copyable, Movable,
):
    """Multilayer perceptron for dense single-label and multilabel classification."""

    comptime Params = MLPParams
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.label_dtype]
    comptime Classes = Self.Target
    comptime Prediction = Self.Target
    comptime SampleWeight = Self.Input
    comptime PartialFitWeight = Self.SampleWeight
    comptime Probabilities = Self.Input
    comptime _FloatingLabels = Self.label_dtype in (DType.float32, DType.float64)
    comptime _EncodingDType = Self.label_dtype if Self._FloatingLabels else DType.int64
    comptime _Encoding = NumericEncoding[Self._EncodingDType]

    var _params: Self.Params
    var _metadata: FitScoreMetadataRequest
    var _partial_fit_request: SampleWeightRequest
    var _partial_fit_classes_request: ClassesRequest
    var _state: Optional[_MLPState[Self.dtype]]
    var fit_warnings: List[FitWarning]
    var _classes: Optional[Self.Target]

    def __init__(
        out self,
        hidden_layer_sizes: List[Int] = [100],
        activation: String = "relu",
        *,
        solver: String = "adam",
        alpha: Float64 = 0.0001,
        batch_size: Optional[Int] = None,
        learning_rate: String = "constant",
        learning_rate_init: Float64 = 0.001,
        power_t: Float64 = 0.5,
        max_iter: Int = 200,
        shuffle: Bool = True,
        random_state: Optional[Int] = None,
        tol: Float64 = 0.0001,
        verbose: Bool = False,
        warm_start: Bool = False,
        momentum: Float64 = 0.9,
        nesterovs_momentum: Bool = True,
        early_stopping: Bool = False,
        validation_fraction: Float64 = 0.1,
        beta_1: Float64 = 0.9,
        beta_2: Float64 = 0.999,
        epsilon: Float64 = 1e-8,
        n_iter_no_change: Optional[Int] = 10,
        max_fun: Int = 15000,
    ) raises:
        self = Self(MLPParams(
            hidden_layer_sizes=hidden_layer_sizes.copy(),
            activation=activation.copy(),
            solver=solver.copy(),
            alpha=alpha,
            batch_size=batch_size,
            learning_rate=learning_rate.copy(),
            learning_rate_init=learning_rate_init,
            power_t=power_t,
            max_iter=max_iter,
            shuffle=shuffle,
            random_state=random_state,
            tol=tol,
            verbose=verbose,
            warm_start=warm_start,
            momentum=momentum,
            nesterovs_momentum=nesterovs_momentum,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            beta_1=beta_1,
            beta_2=beta_2,
            epsilon=epsilon,
            n_iter_no_change=n_iter_no_change,
            max_fun=max_fun,
            loss="log_loss",
        ))

    def __init__(out self, params: Self.Params) raises:
        comptime assert Self.dtype in (DType.float32, DType.float64)
        comptime assert Self.label_dtype.is_integral() or Self.label_dtype == DType.bool or Self._FloatingLabels, (
            "MLPClassifier requires Boolean, integer, Float32 or Float64 labels"
        )
        self._params = params.copy()
        self._metadata = FitScoreMetadataRequest(SampleWeightRequest(), SampleWeightRequest())
        self._partial_fit_request = SampleWeightRequest()
        self._partial_fit_classes_request = ClassesRequest()
        self._state = None
        self.fit_warnings = []
        self._classes = None

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        hidden_layer_sizes: Optional[List[Int]] = None,
        activation: Optional[String] = None,
        solver: Optional[String] = None,
        alpha: Optional[Float64] = None,
        batch_size: Optional[Optional[Int]] = None,
        learning_rate: Optional[String] = None,
        learning_rate_init: Optional[Float64] = None,
        power_t: Optional[Float64] = None,
        max_iter: Optional[Int] = None,
        shuffle: Optional[Bool] = None,
        random_state: Optional[Optional[Int]] = None,
        tol: Optional[Float64] = None,
        verbose: Optional[Bool] = None,
        warm_start: Optional[Bool] = None,
        momentum: Optional[Float64] = None,
        nesterovs_momentum: Optional[Bool] = None,
        early_stopping: Optional[Bool] = None,
        validation_fraction: Optional[Float64] = None,
        beta_1: Optional[Float64] = None,
        beta_2: Optional[Float64] = None,
        epsilon: Optional[Float64] = None,
        n_iter_no_change: Optional[Optional[Int]] = None,
        max_fun: Optional[Int] = None,
    ) raises -> ref[self] Self:
        """Update the supplied constructor settings and return this estimator."""
        if hidden_layer_sizes:
            self._params.hidden_layer_sizes = hidden_layer_sizes.value().copy()
        if activation:
            self._params.activation = activation.value().copy()
        if solver:
            self._params.solver = solver.value().copy()
        self._params.alpha = alpha.or_else(self._params.alpha)
        self._params.batch_size = batch_size.or_else(self._params.batch_size)
        if learning_rate:
            self._params.learning_rate = learning_rate.value().copy()
        self._params.learning_rate_init = learning_rate_init.or_else(self._params.learning_rate_init)
        self._params.power_t = power_t.or_else(self._params.power_t)
        self._params.max_iter = max_iter.or_else(self._params.max_iter)
        self._params.shuffle = shuffle.or_else(self._params.shuffle)
        self._params.random_state = random_state.or_else(self._params.random_state)
        self._params.tol = tol.or_else(self._params.tol)
        self._params.verbose = verbose.or_else(self._params.verbose)
        self._params.warm_start = warm_start.or_else(self._params.warm_start)
        self._params.momentum = momentum.or_else(self._params.momentum)
        self._params.nesterovs_momentum = nesterovs_momentum.or_else(self._params.nesterovs_momentum)
        self._params.early_stopping = early_stopping.or_else(self._params.early_stopping)
        self._params.validation_fraction = validation_fraction.or_else(self._params.validation_fraction)
        self._params.beta_1 = beta_1.or_else(self._params.beta_1)
        self._params.beta_2 = beta_2.or_else(self._params.beta_2)
        self._params.epsilon = epsilon.or_else(self._params.epsilon)
        self._params.n_iter_no_change = n_iter_no_change.or_else(self._params.n_iter_no_change)
        self._params.max_fun = max_fun.or_else(self._params.max_fun)
        return self

    def set_fit_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        self._metadata.fit.set(sample_weight)
        return self

    def set_score_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        self._metadata.score.set(sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        return self._metadata.copy()

    def set_partial_fit_request[origin: MutOrigin](
        ref[origin] self,
        *,
        classes: ClassesUpdate = ClassesUpdate(),
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        var class_request = self._partial_fit_classes_request.copy()
        class_request.set(classes)
        self._partial_fit_request.set(sample_weight)
        self._partial_fit_classes_request = class_request^
        return self

    def get_partial_fit_request(self) -> SampleWeightRequest:
        return self._partial_fit_request.copy()

    def get_partial_fit_classes_request(self) -> ClassesRequest:
        return self._partial_fit_classes_request.copy()

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self._params)
        cloned._metadata = self._metadata.copy()
        cloned._partial_fit_request = self._partial_fit_request.copy()
        cloned._partial_fit_classes_request = self._partial_fit_classes_request.copy()
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._state)

    def _fitted(ref self) raises -> ref[self._state._value] _MLPState[Self.dtype]:
        if not self._state:
            raise not_fitted_error[Self]()
        return self._state.value()

    def _fitted_for(ref self, X: Self.Input) raises -> ref[self._state._value] _MLPState[Self.dtype]:
        """`check_is_fitted` then `validate_data(reset=False)` for inference."""
        ref state = self._fitted()
        if X.ndim == 2:
            check_array_shape[Self](X.shape[0], X.shape[1])
            check_n_features[Self](X.shape[1], state.n_features)
        return state

    def n_features_in_(self) raises -> Int:
        return self._fitted().n_features

    def get_n_features_in(self) raises -> Int:
        return self.n_features_in_()

    def parameter_dtype(self) raises -> DType:
        return self._fitted().parameter_dtype()

    def coefs_[parameter_dtype: DType = Self.dtype](self) raises -> List[NDArray[parameter_dtype]]:
        return self._fitted().coefs[parameter_dtype]()

    def intercepts_[parameter_dtype: DType = Self.dtype](self) raises -> List[NDArray[parameter_dtype]]:
        return self._fitted().intercepts[parameter_dtype]()

    def loss_(self) raises -> Float64:
        return self._fitted().loss

    def n_iter_(self) raises -> Int:
        return self._fitted().n_iter

    def t_(self) raises -> Int:
        return self._fitted().t

    def n_outputs_(self) raises -> Int:
        return self._fitted().n_outputs

    def n_layers_(self) raises -> Int:
        return self._fitted().n_layers

    def out_activation_(self) raises -> String:
        return self._fitted().out_activation.copy()

    def loss_curve_(self) raises -> Optional[List[Float64]]:
        return self._fitted().loss_curve()

    def best_loss_(self) raises -> Optional[Float64]:
        return self._fitted().best_loss()

    def validation_scores_(self) raises -> Optional[List[Float64]]:
        return self._fitted().validation_scores()

    def best_validation_score_(self) raises -> Optional[Float64]:
        return self._fitted().best_validation_score()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var rng = RandomState(self._params._seed())
        return self.fit(X, y, rng)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var rng = RandomState(self._params._seed())
        return self.fit(X, y, rng, sample_weight=sample_weight)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, ImmStaticOrigin]] = None
        self._fit(X, y, rng, weights, incremental=False)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, sample_weight_origin]] = Pointer(to=sample_weight)
        self._fit(X, y, rng, weights, incremental=False)
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self:
        """Train for one epoch, declaring the full class domain when unfitted."""
        var rng = RandomState(self._params._seed())
        return self.partial_fit(X, y, rng, classes=classes)

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var rng = RandomState(self._params._seed())
        return self.partial_fit(X, y, rng, classes=classes, sample_weight=sample_weight)

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, ImmStaticOrigin]] = None
        self._fit(X, y, rng, weights, incremental=True, classes=classes)
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState,
        classes: Optional[Self.Classes] = None,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, sample_weight_origin]] = Pointer(to=sample_weight)
        self._fit(X, y, rng, weights, incremental=True, classes=classes)
        return self

    def _fit[weight_origin: ImmOrigin](
        mut self, X: Self.Input, y: Self.Target, mut rng: RandomState,
        weights: Optional[ImmPointer[Self.SampleWeight, weight_origin]],
        incremental: Bool,
        classes: Optional[Self.Classes] = None,
    ) raises:
        if incremental:
            validate_incremental(self._params.solver, self._params.early_stopping)
        if X.ndim != 2:
            raise Error("ValueError: expected a dense rank-2 matrix")
        check_array_shape[Self](X.shape[0], X.shape[1])
        if incremental and self._state:
            check_n_features[Self](X.shape[1], self._state.value().n_features)
        if y.ndim > 0:
            check_consistent_length(X.shape[0], y.shape[0])
        if self._params.loss != "log_loss":
            raise Error("ValueError: MLPClassifier requires log_loss")
        var multilabel = y.ndim == 2 and y.shape[1] > 1
        if self._state and (incremental or self._params.warm_start):
            if multilabel != self._is_multilabel(self._state.value()):
                raise Error("ValueError: target kind differs from the fitted classifier")
        if multilabel:
            self._fit_multilabel(X, y, rng, weights, incremental, classes)
            return
        _validate_labels(y)
        var values = self._label_values(y)
        var encoding: Self._Encoding
        var codes: NDArray[DType.int64]
        if incremental:
            encoding = self._incremental_encoding(values, classes)
            codes = encoding.encode(values)
        else:
            encoding = encode_column(values, classification=False)
            if self._params.warm_start and self._classes:
                if not _same_classes(self._label_values(self._classes.value()), encoding.classes):
                    raise Error("ValueError: warm_start requires y to contain the same classes")
            codes = encoding.index.inverse.copy()
        var count = encoding.classes.size
        var width = count if count > 2 else 1
        var encoded = zeros[Self.dtype](Shape(X.shape[0], width))
        for row in range(X.shape[0]):
            var code = Int(codes.unsafe_get(row))
            if count > 2:
                encoded.unsafe_set(row * width + code, 1)
            else:
                encoded.unsafe_set(row, code.cast[Self.dtype]())
        var stratify: Optional[NDArray[DType.int64]] = None
        if self._params.early_stopping and self._params.solver != "lbfgs" and width == 1:
            stratify = codes^
        var state = _MLPState(
            X, encoded, self._params, "softmax" if count > 2 else "logistic",
            "log_loss" if count > 2 else "boolean_binary_log_loss", rng, weights,
            previous=self._state, incremental=incremental,
            validation_score=_classification_validation_score[Self.dtype, True] if count == 1
                else _classification_validation_score[Self.dtype, False],
            stratify=stratify^,
        )
        var labels = encoding.classes.astype[Self.label_dtype]()
        self.fit_warnings = state.warnings.copy()
        self._state = state^
        self._classes = labels^

    def _is_multilabel(self, state: _MLPState[Self.dtype]) -> Bool:
        return state.n_outputs > 1 and state.out_activation == "logistic"

    def _fit_multilabel[weight_origin: ImmOrigin](
        mut self, X: Self.Input, y: Self.Target, mut rng: RandomState,
        weights: Optional[ImmPointer[Self.SampleWeight, weight_origin]],
        incremental: Bool, classes: Optional[Self.Classes],
    ) raises:
        var rows = X.shape[0]
        var width = y.shape[1]
        comptime if Self._FloatingLabels:
            comptime last_exact_index = 1 << (24 if Self.label_dtype == DType.float32 else 53)
            if width - 1 > last_exact_index:
                raise Error("ValueError: multilabel column indices must fit in the label dtype")
        else:
            if Int(Scalar[Self.label_dtype](width - 1)) != width - 1:
                raise Error("ValueError: multilabel column indices must fit in the label dtype")
        if incremental and not self._classes and not classes:
            raise Error("ValueError: classes must be provided on the first partial_fit")
        if incremental and classes:
            ref supplied = classes.value()
            if supplied.ndim != 1 or supplied.size == 0:
                raise Error("ValueError: classes must be a nonempty vector")
            var encoding = encode_column(self._label_values(supplied), classification=False)
            if encoding.classes.size != width:
                raise Error("ValueError: multilabel classes must match the indicator columns")
            for column in range(width):
                if encoding.classes.unsafe_get(column) != Scalar[Self._EncodingDType](column):
                    raise Error("ValueError: multilabel classes must match the indicator columns")

        var encoded = zeros[Self.dtype](Shape(rows, width))
        for row in range(rows):
            for column in range(width):
                var value = _indicator_value(y, row, column)
                encoded.unsafe_set(row * width + column, value.cast[Self.dtype]())
        var labels = zeros[Self.label_dtype](Shape(width))
        for column in range(width):
            labels.unsafe_set(column, Scalar[Self.label_dtype](column))
        var state = _MLPState(
            X, encoded, self._params, "logistic", "boolean_binary_log_loss", rng, weights,
            previous=self._state, incremental=incremental,
            validation_score=_multilabel_score[Self.dtype, Self.dtype, Self.dtype],
        )
        self.fit_warnings = state.warnings.copy()
        self._state = state^
        self._classes = labels^

    def _label_values(self, y: Self.Target) raises -> NDArray[Self._EncodingDType]:
        comptime if Self._FloatingLabels:
            return rebind_var[NDArray[Self._EncodingDType]](
                y.view_with_layout(y.shape, y.strides, y.offset),
            )
        else:
            return rebind_var[NDArray[Self._EncodingDType]](_integer_label_values(y))

    def _incremental_encoding(
        self, values: NDArray[Self._EncodingDType], classes: Optional[Self.Classes],
    ) raises -> Self._Encoding:
        var supplied: Optional[Self._Encoding] = None
        if classes:
            ref labels = classes.value()
            if labels.ndim != 1 or labels.size == 0:
                raise Error("ValueError: classes must be a nonempty vector")
            supplied = encode_column(self._label_values(labels), classification=Self._FloatingLabels)
        var encoding: Self._Encoding
        if self._classes:
            encoding = encode_column(self._label_values(self._classes.value()), classification=False)
            if supplied and not _same_classes(encoding.classes, supplied.value().classes):
                raise Error("ValueError: classes differ from the previous fit")
        elif supplied:
            encoding = supplied.value().copy()
        else:
            raise Error("ValueError: classes must be provided on the first partial_fit")
        if self._params.warm_start:
            var present = encode_column(values, classification=False)
            if not _same_classes(encoding.classes, present.classes):
                raise Error("ValueError: warm_start requires y to contain the same classes")
        return encoding^

    def classes_(self) raises -> Self.Target:
        return self.get_classes()

    def get_classes(self) raises -> Self.Target:
        """Return an owned copy of fitted class labels in probability-column order."""
        _ = self._fitted()
        return self._classes.value().copy()

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        ref state = self._fitted_for(X)
        var activation = state.predict_matrix(X, self._params.activation)
        if self._is_multilabel(state):
            var indicators = zeros[Self.label_dtype](activation.shape)
            for index in range(activation.size):
                var positive = activation.unsafe_get(index) > 0.5
                indicators.unsafe_set(index, Scalar[Self.label_dtype](Int(positive)))
            return indicators^
        ref classes = self._classes.value()
        var result = zeros[Self.label_dtype](Shape(activation.shape[0]))
        for row in range(result.size):
            var code = _class_code(activation, row, classes.size == 1)
            result.unsafe_set(row, classes.unsafe_get(code))
        return result^

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return self.predict_proba[Self.dtype](X)

    def predict_proba[output_dtype: DType](
        self, X: Self.Input,
    ) raises -> NDArray[output_dtype]:
        return self._predict_probabilities[output_dtype, False](X)

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return self.predict_log_proba[Self.dtype](X)

    def predict_log_proba[output_dtype: DType](
        self, X: Self.Input,
    ) raises -> NDArray[output_dtype]:
        return self._predict_probabilities[output_dtype, True](X)

    def _predict_probabilities[output_dtype: DType, logarithmic: Bool](
        self, X: Self.Input,
    ) raises -> NDArray[output_dtype]:
        comptime assert output_dtype in (DType.float32, DType.float64)
        ref state = self._fitted_for(X)
        # Form the binary complement and take logs in the fitted dtype.
        comptime if Self.dtype == DType.float32:
            if state.parameter_dtype() == DType.float32:
                return _probability_output[output_dtype, logarithmic](
                    state.predict_feature_matrix(X, self._params.activation),
                )
        return _probability_output[output_dtype, logarithmic](
            state.predict_matrix(X, self._params.activation),
        )

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        ref state = self._fitted_for(X)
        if self._is_multilabel(state):
            return _multilabel_score(y, state.predict_matrix(X, self._params.activation), sample_weight)
        var prediction = self.predict(X)
        _validate_labels(y)
        check_consistent_length(y.shape[0], prediction.size)
        var weights: Optional[ImmPointer[Self.SampleWeight, origin_of(sample_weight._value)]] = None
        if sample_weight:
            weights = Pointer(to=sample_weight.value())
        var mass = _weight_sum(weights, prediction.size)
        var correct: Float64 = 0
        for row in range(prediction.size):
            if prediction.unsafe_get(row) == y.unsafe_get(row * Int(y.strides[0])):
                correct += _sample_weight(sample_weight, row)
        return correct / mass


struct MLPRegressor[dtype: DType = DType.float64](
    MLPRegressorAPI, WeightedSupervisedEstimator, WeightedIncrementalRegressor,
    FitScoreMetadataRequestProvider, PartialFitMetadataRequestProvider,
    InputFeatureCount, Copyable, Movable,
):
    """Multilayer perceptron for dense single- and multi-output regression."""

    comptime Params = MLPParams
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Prediction = Self.Target
    comptime SampleWeight = Self.Input
    comptime PartialFitWeight = Self.SampleWeight

    var _params: Self.Params
    var _metadata: FitScoreMetadataRequest
    var _partial_fit_request: SampleWeightRequest
    var _state: Optional[_MLPState[Self.dtype]]
    var fit_warnings: List[FitWarning]

    def __init__(
        out self,
        loss: String = "squared_error",
        hidden_layer_sizes: List[Int] = [100],
        activation: String = "relu",
        *,
        solver: String = "adam",
        alpha: Float64 = 0.0001,
        batch_size: Optional[Int] = None,
        learning_rate: String = "constant",
        learning_rate_init: Float64 = 0.001,
        power_t: Float64 = 0.5,
        max_iter: Int = 200,
        shuffle: Bool = True,
        random_state: Optional[Int] = None,
        tol: Float64 = 0.0001,
        verbose: Bool = False,
        warm_start: Bool = False,
        momentum: Float64 = 0.9,
        nesterovs_momentum: Bool = True,
        early_stopping: Bool = False,
        validation_fraction: Float64 = 0.1,
        beta_1: Float64 = 0.9,
        beta_2: Float64 = 0.999,
        epsilon: Float64 = 1e-8,
        n_iter_no_change: Optional[Int] = 10,
        max_fun: Int = 15000,
    ) raises:
        self = Self(MLPParams(
            hidden_layer_sizes=hidden_layer_sizes.copy(),
            activation=activation.copy(),
            solver=solver.copy(),
            alpha=alpha,
            batch_size=batch_size,
            learning_rate=learning_rate.copy(),
            learning_rate_init=learning_rate_init,
            power_t=power_t,
            max_iter=max_iter,
            shuffle=shuffle,
            random_state=random_state,
            tol=tol,
            verbose=verbose,
            warm_start=warm_start,
            momentum=momentum,
            nesterovs_momentum=nesterovs_momentum,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            beta_1=beta_1,
            beta_2=beta_2,
            epsilon=epsilon,
            n_iter_no_change=n_iter_no_change,
            max_fun=max_fun,
            loss=loss.copy(),
        ))

    def __init__(out self, params: Self.Params) raises:
        comptime assert Self.dtype in (DType.float32, DType.float64)
        self._params = params.copy()
        self._metadata = FitScoreMetadataRequest(SampleWeightRequest(), SampleWeightRequest())
        self._partial_fit_request = SampleWeightRequest()
        self._state = None
        self.fit_warnings = []

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        hidden_layer_sizes: Optional[List[Int]] = None,
        activation: Optional[String] = None,
        solver: Optional[String] = None,
        alpha: Optional[Float64] = None,
        batch_size: Optional[Optional[Int]] = None,
        learning_rate: Optional[String] = None,
        learning_rate_init: Optional[Float64] = None,
        power_t: Optional[Float64] = None,
        max_iter: Optional[Int] = None,
        shuffle: Optional[Bool] = None,
        random_state: Optional[Optional[Int]] = None,
        tol: Optional[Float64] = None,
        verbose: Optional[Bool] = None,
        warm_start: Optional[Bool] = None,
        momentum: Optional[Float64] = None,
        nesterovs_momentum: Optional[Bool] = None,
        early_stopping: Optional[Bool] = None,
        validation_fraction: Optional[Float64] = None,
        beta_1: Optional[Float64] = None,
        beta_2: Optional[Float64] = None,
        epsilon: Optional[Float64] = None,
        n_iter_no_change: Optional[Optional[Int]] = None,
        max_fun: Optional[Int] = None,
        loss: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Update the supplied constructor settings and return this estimator."""
        if hidden_layer_sizes:
            self._params.hidden_layer_sizes = hidden_layer_sizes.value().copy()
        if activation:
            self._params.activation = activation.value().copy()
        if solver:
            self._params.solver = solver.value().copy()
        self._params.alpha = alpha.or_else(self._params.alpha)
        self._params.batch_size = batch_size.or_else(self._params.batch_size)
        if learning_rate:
            self._params.learning_rate = learning_rate.value().copy()
        self._params.learning_rate_init = learning_rate_init.or_else(self._params.learning_rate_init)
        self._params.power_t = power_t.or_else(self._params.power_t)
        self._params.max_iter = max_iter.or_else(self._params.max_iter)
        self._params.shuffle = shuffle.or_else(self._params.shuffle)
        self._params.random_state = random_state.or_else(self._params.random_state)
        self._params.tol = tol.or_else(self._params.tol)
        self._params.verbose = verbose.or_else(self._params.verbose)
        self._params.warm_start = warm_start.or_else(self._params.warm_start)
        self._params.momentum = momentum.or_else(self._params.momentum)
        self._params.nesterovs_momentum = nesterovs_momentum.or_else(self._params.nesterovs_momentum)
        self._params.early_stopping = early_stopping.or_else(self._params.early_stopping)
        self._params.validation_fraction = validation_fraction.or_else(self._params.validation_fraction)
        self._params.beta_1 = beta_1.or_else(self._params.beta_1)
        self._params.beta_2 = beta_2.or_else(self._params.beta_2)
        self._params.epsilon = epsilon.or_else(self._params.epsilon)
        self._params.n_iter_no_change = n_iter_no_change.or_else(self._params.n_iter_no_change)
        self._params.max_fun = max_fun.or_else(self._params.max_fun)
        if loss:
            self._params.loss = loss.value().copy()
        return self

    def set_fit_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        self._metadata.fit.set(sample_weight)
        return self

    def set_score_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        self._metadata.score.set(sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        return self._metadata.copy()

    def set_partial_fit_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        """Configure the sample-weight request read by a parent estimator."""
        self._partial_fit_request.set(sample_weight)
        return self

    def get_partial_fit_request(self) -> SampleWeightRequest:
        return self._partial_fit_request.copy()

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self._params)
        cloned._metadata = self._metadata.copy()
        cloned._partial_fit_request = self._partial_fit_request.copy()
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._state)

    def _fitted(ref self) raises -> ref[self._state._value] _MLPState[Self.dtype]:
        if not self._state:
            raise not_fitted_error[Self]()
        return self._state.value()

    def _fitted_for(ref self, X: Self.Input) raises -> ref[self._state._value] _MLPState[Self.dtype]:
        """`check_is_fitted` then `validate_data(reset=False)` for inference."""
        ref state = self._fitted()
        if X.ndim == 2:
            check_array_shape[Self](X.shape[0], X.shape[1])
            check_n_features[Self](X.shape[1], state.n_features)
        return state

    def n_features_in_(self) raises -> Int:
        return self._fitted().n_features

    def get_n_features_in(self) raises -> Int:
        return self.n_features_in_()

    def parameter_dtype(self) raises -> DType:
        return self._fitted().parameter_dtype()

    def coefs_[parameter_dtype: DType = Self.dtype](self) raises -> List[NDArray[parameter_dtype]]:
        return self._fitted().coefs[parameter_dtype]()

    def intercepts_[parameter_dtype: DType = Self.dtype](self) raises -> List[NDArray[parameter_dtype]]:
        return self._fitted().intercepts[parameter_dtype]()

    def loss_(self) raises -> Float64:
        return self._fitted().loss

    def n_iter_(self) raises -> Int:
        return self._fitted().n_iter

    def t_(self) raises -> Int:
        return self._fitted().t

    def n_outputs_(self) raises -> Int:
        return self._fitted().n_outputs

    def n_layers_(self) raises -> Int:
        return self._fitted().n_layers

    def out_activation_(self) raises -> String:
        return self._fitted().out_activation.copy()

    def loss_curve_(self) raises -> Optional[List[Float64]]:
        return self._fitted().loss_curve()

    def best_loss_(self) raises -> Optional[Float64]:
        return self._fitted().best_loss()

    def validation_scores_(self) raises -> Optional[List[Float64]]:
        return self._fitted().validation_scores()

    def best_validation_score_(self) raises -> Optional[Float64]:
        return self._fitted().best_validation_score()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var rng = RandomState(self._params._seed())
        return self.fit(X, y, rng)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var rng = RandomState(self._params._seed())
        return self.fit(X, y, rng, sample_weight=sample_weight)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, ImmStaticOrigin]] = None
        self._fit(X, y, rng, weights, incremental=False)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, sample_weight_origin]] = Pointer(to=sample_weight)
        self._fit(X, y, rng, weights, incremental=False)
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        """Train for one epoch using the retained stochastic optimizer."""
        var rng = RandomState(self._params._seed())
        return self.partial_fit(X, y, rng)

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var rng = RandomState(self._params._seed())
        return self.partial_fit(X, y, rng, sample_weight=sample_weight)

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, ImmStaticOrigin]] = None
        self._fit(X, y, rng, weights, incremental=True)
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var weights: Optional[ImmPointer[Self.SampleWeight, sample_weight_origin]] = Pointer(to=sample_weight)
        self._fit(X, y, rng, weights, incremental=True)
        return self

    def _fit[weight_origin: ImmOrigin](
        mut self, X: Self.Input, y: Self.Target, mut rng: RandomState,
        weights: Optional[ImmPointer[Self.SampleWeight, weight_origin]],
        incremental: Bool,
    ) raises:
        if incremental:
            validate_incremental(self._params.solver, self._params.early_stopping)
        if X.ndim != 2:
            raise Error("ValueError: expected a dense rank-2 matrix")
        check_array_shape[Self](X.shape[0], X.shape[1])
        if incremental and self._state:
            check_n_features[Self](X.shape[1], self._state.value().n_features)
        if y.ndim > 0:
            check_consistent_length(X.shape[0], y.shape[0])
        var target = _target_matrix(y, X.shape[0])
        var activation = "identity"
        if self._params.loss == "poisson":
            activation = "exp"
            for row in range(target.shape[0]):
                for column in range(target.shape[1]):
                    var value = target.unsafe_get(row * Int(target.strides[0]) + column * Int(target.strides[1]))
                    if value < 0:
                        raise Error("ValueError: Poisson targets must be nonnegative")
        elif self._params.loss != "squared_error":
            raise Error("ValueError: loss must be squared_error or poisson")
        var state = _MLPState(
            X, target, self._params, activation, self._params.loss, rng, weights,
            previous=self._state, incremental=incremental,
            validation_score=_regression_validation_score[Self.dtype],
        )
        self.fit_warnings = state.warnings.copy()
        self._state = state^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var prediction = self._fitted_for(X).predict_feature_matrix(X, self._params.activation)
        return _regression_output(prediction^)

    def predict[output_dtype: DType](self, X: Self.Input) raises -> NDArray[output_dtype]:
        comptime assert output_dtype in (DType.float32, DType.float64)
        var prediction = self._fitted_for(X).predict_matrix(X, self._params.activation)
        return _regression_output(prediction.astype[output_dtype]())

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        var prediction = self._fitted_for(X).predict_matrix(X, self._params.activation)
        var weights: Optional[ImmPointer[Self.SampleWeight, origin_of(sample_weight._value)]] = None
        if sample_weight:
            weights = Pointer(to=sample_weight.value())
        return _regression_score(y, prediction, sample_weight, weights)
