# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Private estimator validation, solver dispatch and dense inference."""

from numojo import NDArray, Shape, zeros
from std.math import isfinite, nan
from moxie.utils._random import RandomState
from moxie.warnings import FitWarning
from moxie.model_selection import (
    IndexArray, IndexSplit, ShuffleSplit, SplitSize, StratifiedShuffleSplit, select_rows,
)
from ._mlp_engine import _validate_hidden_activation, _weight_sum, allocate, forward, initialize, pack, unpack
from ._mlp_lbfgs import LBFGSOptions, LBFGSResult, _fit_lbfgs, fit_lbfgs
from ._mlp_stochastic import (
    OptimizerOptions, StochasticOptions, StochasticReport, StochasticTrainer, ValidationSet,
)
from ._plumbing import LayerLayout, LayerTensors, validate_matrix


@fieldwise_init
struct MLPParams(Copyable, Movable):
    """Constructor configuration shared by the dense MLP estimators."""

    var hidden_layer_sizes: List[Int]
    var activation: String
    var solver: String
    var alpha: Float64
    var batch_size: Optional[Int]
    var learning_rate: String
    var learning_rate_init: Float64
    var power_t: Float64
    var max_iter: Int
    var shuffle: Bool
    var random_state: Optional[Int]
    var tol: Float64
    var verbose: Bool
    var warm_start: Bool
    var momentum: Float64
    var nesterovs_momentum: Bool
    var early_stopping: Bool
    var validation_fraction: Float64
    var beta_1: Float64
    var beta_2: Float64
    var epsilon: Float64
    var n_iter_no_change: Optional[Int]
    var max_fun: Int
    var loss: String

    def _optimizer(self) -> OptimizerOptions:
        return OptimizerOptions(
            solver="adam" if self.solver == "lbfgs" else self.solver,
            learning_rate_init=self.learning_rate_init,
            learning_rate=self.learning_rate,
            power_t=self.power_t,
            momentum=self.momentum,
            nesterovs_momentum=self.nesterovs_momentum,
            beta_1=self.beta_1,
            beta_2=self.beta_2,
            epsilon=self.epsilon,
        )

    def _validate(self) raises:
        _validate_hidden_activation(self.activation)
        if self.solver not in ("lbfgs", "sgd", "adam"):
            raise Error("ValueError: solver must be lbfgs, sgd or adam")
        self._optimizer().validate()
        if not isfinite(self.alpha) or self.alpha < 0:
            raise Error("ValueError: alpha must be finite and nonnegative")
        if not isfinite(self.tol) or self.tol < 0:
            raise Error("ValueError: tol must be finite and nonnegative")
        if self.max_iter <= 0 or self.max_fun <= 0:
            raise Error("ValueError: max_iter and max_fun must be positive")
        if self.batch_size.or_else(1) <= 0 or self.n_iter_no_change.or_else(1) <= 0:
            raise Error("ValueError: batch_size and n_iter_no_change must be positive")
        if not (self.validation_fraction >= 0 and self.validation_fraction < 1):
            raise Error("ValueError: validation_fraction must be in [0, 1)")

    def _seed(self) raises -> Int:
        if not self.random_state:
            raise Error("ValueError: random_state=None requires an explicit mutable RNG context")
        return self.random_state.value()


struct _MLPState[dtype: DType](Copyable, Movable):
    var _layout: LayerLayout
    var _stochastic: Optional[StochasticTrainer[Self.dtype]]
    var _lbfgs: Optional[LBFGSResult]
    var out_activation: String
    var n_features: Int
    var n_outputs: Int
    var n_layers: Int
    var n_iter: Int
    var t: Int
    var loss: Float64
    var warnings: List[FitWarning]

    def __init__[weight_origin: ImmOrigin](
        out self, X: NDArray[Self.dtype], y: NDArray[Self.dtype], params: MLPParams,
        output_activation: String, loss: String, mut rng: RandomState,
        weights: Optional[ImmPointer[NDArray[Self.dtype], weight_origin]],
        previous: Optional[Self], incremental: Bool,
        validation_score: ValidationSet[Self.dtype].Score,
        stratify: Optional[IndexArray] = None,
    ) raises:
        params._validate()
        validate_matrix(X)
        validate_matrix(y)
        if X.shape[0] != y.shape[0]:
            raise Error("ValueError: X and y must have the same number of rows")
        var training_weight_sum = _weight_sum[batch_objective=True](weights, X.shape[0])

        var units = List[Int](capacity=len(params.hidden_layer_sizes) + 2)
        units.append(X.shape[1])
        for width in params.hidden_layer_sizes:
            units.append(width)
        units.append(y.shape[1])
        self._layout = LayerLayout(units)
        self.out_activation = output_activation
        self.n_features = X.shape[1]
        self.n_outputs = y.shape[1]
        self.n_layers = len(units)
        self.warnings = []
        var continuing = Bool(previous) and (incremental or params.warm_start)
        if continuing:
            ref fitted = previous.value()
            if incremental and fitted._lbfgs:
                raise Error("ValueError: partial_fit requires stochastic fitted state")
            if self.n_features != fitted.n_features:
                raise Error("ValueError: input width differs from the fitted network")
            if self.n_outputs != fitted.n_outputs or output_activation != fitted.out_activation:
                raise Error("ValueError: output shape or activation differs from the fitted network")
            if fitted._layout.units != units:
                raise Error("ValueError: hidden layer sizes differ from the fitted network")

        if params.solver == "lbfgs":
            var options = LBFGSOptions(params.max_iter, params.max_fun, params.tol)
            var result: LBFGSResult
            self._stochastic = None
            self.t = 0
            if continuing:
                ref fitted = previous.value()
                if fitted._lbfgs:
                    result = _resume_lbfgs(
                        X, y, fitted._lbfgs.value().params, params,
                        output_activation, loss, options, weights, training_weight_sum,
                    )
                else:
                    result = _fit_lbfgs(
                        X, y, fitted._stochastic.value().parameters(),
                        params.activation, output_activation, loss, params.alpha,
                        options, weights,
                    )
                self._stochastic = fitted._stochastic.copy()
                self.t = fitted.t
            else:
                var initial = allocate[Self.dtype](self._layout)
                initialize(initial, rng, params.activation)
                result = _fit_lbfgs(
                    X, y, initial, params.activation, output_activation, loss,
                    params.alpha, options, weights,
                )
            self.n_iter = result.n_iter
            self.loss = result.loss
            if result.warning:
                self.warnings.append(FitWarning("ConvergenceWarning", result.warning.copy()))
            self._lbfgs = result^
            return

        self._lbfgs = None
        var trainer: StochasticTrainer[Self.dtype]
        if continuing:
            ref fitted = previous.value()
            if fitted._stochastic:
                trainer = fitted._stochastic.value().copy()
                if fitted._lbfgs:
                    unpack(pack(fitted._lbfgs.value().params), trainer._params)
                if not incremental:
                    trainer.reset_optimizer(params._optimizer())
            else:
                var initial = allocate[Self.dtype](self._layout)
                unpack(pack(fitted._lbfgs.value().params), initial)
                trainer = StochasticTrainer(initial, params._optimizer())
        else:
            var initial = allocate[Self.dtype](self._layout)
            initialize(initial, rng, params.activation)
            trainer = StochasticTrainer(initial, params._optimizer())

        var options = StochasticOptions(
            batch_size=params.batch_size, max_iter=params.max_iter, shuffle=params.shuffle,
            tol=params.tol, n_iter_no_change=params.n_iter_no_change, verbose=params.verbose,
            incremental=incremental,
        )
        var report: StochasticReport
        if params.early_stopping:
            var split = _validation_split(X.shape[0], params.validation_fraction, rng, stratify)
            var train_X = select_rows(X, split.train)
            var train_y = select_rows(y, split.train)
            var train_weights: Optional[NDArray[Self.dtype]] = None
            var validation_weights: Optional[NDArray[Self.dtype]] = None
            if weights:
                ref supplied = weights.value()[]
                train_weights = select_rows(supplied, split.train)
                validation_weights = select_rows(supplied, split.test)
            var train_ptr: Optional[ImmPointer[NDArray[Self.dtype], origin_of(train_weights._value)]] = None
            if train_weights:
                train_ptr = Pointer(to=train_weights.value()).as_imm()
            var validation = ValidationSet(
                select_rows(X, split.test), select_rows(y, split.test),
                validation_weights^, validation_score,
            )
            report = trainer._train(
                train_X, train_y, rng, params.activation, output_activation, loss,
                params.alpha, options, train_ptr, validation^,
            )
        else:
            report = trainer._train(
                X, y, rng, params.activation, output_activation, loss, params.alpha,
                options, weights,
            )
        self.n_iter = trainer.n_iter
        self.t = trainer.t
        self.loss = trainer.loss
        self._stochastic = trainer^
        if report.batch_size_clipped:
            self.warnings.append(FitWarning(
                "UserWarning",
                "Got `batch_size` less than 1 or larger than sample size. It is going to be clipped",
            ))
        if report.iteration_limit:
            self.warnings.append(FitWarning(
                "ConvergenceWarning",
                String("Stochastic Optimizer: Maximum iterations (", params.max_iter,
                       ") reached and the optimization hasn't converged yet."),
            ))

    def best_loss(self) -> Optional[Float64]:
        if self._stochastic and not self._stochastic.value().validation_scores:
            return self._stochastic.value().best_loss
        return None

    def validation_scores(self) -> Optional[List[Float64]]:
        if self._stochastic:
            return self._stochastic.value().validation_scores.copy()
        return None

    def best_validation_score(self) -> Optional[Float64]:
        if self._stochastic:
            return self._stochastic.value().best_validation_score
        return None

    def loss_curve(self) -> Optional[List[Float64]]:
        if self._stochastic:
            return self._stochastic.value().loss_curve.copy()
        return None

    def parameter_dtype(self) -> DType:
        return DType.float64 if self._lbfgs else Self.dtype

    def coefs[parameter_dtype: DType](self) raises -> List[NDArray[parameter_dtype]]:
        self._check_parameter_dtype[parameter_dtype]()
        if self._lbfgs:
            return _copy_layers[parameter_dtype](self._lbfgs.value().params.coefs)
        return _copy_layers[parameter_dtype](self._stochastic.value().parameters().coefs)

    def intercepts[parameter_dtype: DType](self) raises -> List[NDArray[parameter_dtype]]:
        self._check_parameter_dtype[parameter_dtype]()
        if self._lbfgs:
            return _copy_layers[parameter_dtype](self._lbfgs.value().params.intercepts)
        return _copy_layers[parameter_dtype](self._stochastic.value().parameters().intercepts)

    def _check_parameter_dtype[parameter_dtype: DType](self) raises:
        if parameter_dtype != self.parameter_dtype():
            raise Error("ValueError: requested dtype differs from fitted MLP parameters")

    def _predict_lbfgs(
        self, X: NDArray[Self.dtype], activation: String,
    ) raises -> NDArray[DType.float64]:
        validate_matrix(X)
        return forward(
            _as_float64(X), self._lbfgs.value().params, activation, self.out_activation,
        )

    def predict_matrix(
        self, X: NDArray[Self.dtype], activation: String,
    ) raises -> NDArray[DType.float64]:
        if self._lbfgs:
            return self._predict_lbfgs(X, activation)
        var prediction = forward(X, self._stochastic.value().parameters(), activation, self.out_activation)
        return prediction.astype[DType.float64]()

    def predict_feature_matrix(
        self, X: NDArray[Self.dtype], activation: String,
    ) raises -> NDArray[Self.dtype]:
        if self._lbfgs:
            return self._predict_lbfgs(X, activation).astype[Self.dtype]()
        return forward(X, self._stochastic.value().parameters(), activation, self.out_activation)


def _validation_split(
    rows: Int, fraction: Float64, mut rng: RandomState, stratify: Optional[IndexArray],
) raises -> IndexSplit:
    var size = SplitSize(fraction)
    var result: IndexSplit
    if stratify:
        var cursor = StratifiedShuffleSplit(1, test_size=size).split(rows, rng, y=stratify)
        result = cursor.next().value().copy()
    else:
        var cursor = ShuffleSplit(1, test_size=size).split(rows, rng)
        result = cursor.next().value().copy()
    if result.test.size < 2:
        raise Error("ValueError: validation set is too small; increase validation_fraction or dataset size")
    return result^


def _class_code[dtype: DType](activation: NDArray[dtype], row: Int, singleton: Bool) raises -> Int:
    var width = activation.shape[1]
    if width == 1:
        return Int(not singleton and activation.unsafe_get(row) > 0.5)
    var start = row * width
    var code = 0
    for column in range(1, width):
        if activation.unsafe_get(start + column) > activation.unsafe_get(start + code):
            code = column
    return code


def _classification_validation_score[dtype: DType, singleton: Bool](
    y: NDArray[dtype], prediction: NDArray[dtype], weights: Optional[NDArray[dtype]],
) raises -> Float64:
    var weight_ptr: Optional[ImmPointer[NDArray[dtype], origin_of(weights._value)]] = None
    if weights:
        weight_ptr = Pointer(to=weights.value())
    var rows = y.shape[0]
    var width = y.shape[1]
    var mass = _weight_sum(weight_ptr, rows)
    var correct: Float64 = 0
    for row in range(rows):
        var code = _class_code(prediction, row, singleton)
        var matches = code == Int(y.unsafe_get(row)) if width == 1 else y.unsafe_get(row * width + code) == 1
        if matches:
            correct += _sample_weight(weights, row)
    return correct / mass


def _regression_validation_score[dtype: DType](
    y: NDArray[dtype], prediction: NDArray[dtype], weights: Optional[NDArray[dtype]],
) raises -> Float64:
    var weight_ptr: Optional[ImmPointer[NDArray[dtype], origin_of(weights._value)]] = None
    if weights:
        weight_ptr = Pointer(to=weights.value())
    return _regression_score(
        y, _as_float64(prediction), weights, weight_ptr, validation=True,
    )


def _indicator_value[dtype: DType](y: NDArray[dtype], row: Int, column: Int) raises -> Scalar[dtype]:
    var value = y.unsafe_get(row * Int(y.strides[0]) + column * Int(y.strides[1]))
    if value != 0 and value != 1:
        raise Error("ValueError: multilabel indicators must be zero or one")
    return value


def _multilabel_score[target_dtype: DType, prediction_dtype: DType, weight_dtype: DType](
    y: NDArray[target_dtype], prediction: NDArray[prediction_dtype],
    weights: Optional[NDArray[weight_dtype]],
) raises -> Float64:
    if y.ndim != 2 or y.shape != prediction.shape:
        raise Error("ValueError: expected a multilabel indicator matrix matching the prediction shape")
    var weight_ptr: Optional[ImmPointer[NDArray[weight_dtype], origin_of(weights._value)]] = None
    if weights:
        weight_ptr = Pointer(to=weights.value())
    var rows = y.shape[0]
    var width = y.shape[1]
    var mass = _weight_sum(weight_ptr, rows)
    var correct: Float64 = 0
    for row in range(rows):
        var matches = True
        for column in range(width):
            var expected = _indicator_value(y, row, column) == 1
            var predicted = prediction.unsafe_get(row * width + column) > 0.5
            if expected != predicted:
                matches = False
        if matches:
            correct += _sample_weight(weights, row)
    return correct / mass


def _as_float64[dtype: DType](data: NDArray[dtype]) raises -> NDArray[DType.float64]:
    # NuMojo astype walks contiguous storage. Compact strided arrays first.
    if data.is_c_contiguous():
        return data.astype[DType.float64]()
    return data.contiguous().astype[DType.float64]()


def _resume_lbfgs[dtype: DType, weight_origin: ImmOrigin](
    X: NDArray[dtype], y: NDArray[dtype], initial: LayerTensors[DType.float64],
    params: MLPParams, output_activation: String, loss: String, options: LBFGSOptions,
    weights: Optional[ImmPointer[NDArray[dtype], weight_origin]],
    training_weight_sum: Float64,
) raises -> LBFGSResult:
    comptime if dtype == DType.float64:
        return _fit_lbfgs(
            X, y, rebind[LayerTensors[dtype]](initial.copy()),
            params.activation, output_activation, loss, params.alpha, options, weights,
        )
    else:
        # The packed initial dtype governs the SciPy objective precision.
        # The gradients and penalty still divide by the original weight sum.
        var inputs = _as_float64(X)
        var targets = _as_float64(y)
        if weights:
            return fit_lbfgs(
                inputs, targets, initial, params.activation, output_activation,
                loss, params.alpha, _as_float64(weights.value()[]), options,
                training_weight_sum=training_weight_sum,
            )
        return fit_lbfgs(
            inputs, targets, initial, params.activation, output_activation, loss,
            params.alpha, options,
        )


def _copy_layers[target: DType, dtype: DType](layers: List[NDArray[dtype]]) raises -> List[NDArray[target]]:
    var result = List[NDArray[target]](capacity=len(layers))
    for layer in layers:
        result.append(layer.astype[target]())
    return result^


def _target_matrix[dtype: DType](y: NDArray[dtype], rows: Int) raises -> NDArray[dtype]:
    if y.ndim not in (1, 2) or y.shape[0] != rows:
        raise Error("ValueError: y must be a vector or matrix with one entry per sample")
    if y.ndim == 2:
        validate_matrix(y)
        return y.copy()
    var result = zeros[dtype](Shape(rows, 1))
    for row in range(rows):
        var value = y.unsafe_get(row * Int(y.strides[0]))
        if not isfinite(value):
            raise Error("ValueError: expected finite target values")
        result.unsafe_set(row, value)
    return result^


def _regression_output[dtype: DType](var prediction: NDArray[dtype]) raises -> NDArray[dtype]:
    if prediction.shape[1] == 1:
        return prediction.reshape(Shape(prediction.shape[0]))
    return prediction^


def _sample_weight[dtype: DType](weights: Optional[NDArray[dtype]], row: Int) raises -> Float64:
    if weights:
        ref array = weights.value()
        return Float64(array.unsafe_get(row * Int(array.strides[0])))
    return 1.0


def _regression_score[dtype: DType, weight_origin: ImmOrigin](
    y: NDArray[dtype], prediction: NDArray[DType.float64],
    weights: Optional[NDArray[dtype]],
    weight_ptr: Optional[ImmPointer[NDArray[dtype], weight_origin]],
    *, validation: Bool = False,
) raises -> Float64:
    var rows = prediction.shape[0]
    var outputs = prediction.shape[1]
    var target = _target_matrix(y, rows)
    if target.shape[1] != outputs:
        raise Error("ValueError: y and predictions must have the same output width")
    var mass = _weight_sum(weight_ptr, rows)
    # A fitted Poisson model can overflow at inference even for finite inputs.
    for i in range(prediction.size):
        if not isfinite(prediction.unsafe_get(i)):
            if validation:
                return nan[DType.float64]()
            raise Error("ValueError: expected finite predictions for R2 scoring")
    if rows < 2:
        return nan[DType.float64]()
    var score: Float64 = 0
    for output in range(outputs):
        var mean: Float64 = 0
        for row in range(rows):
            var offset = row * Int(target.strides[0]) + output * Int(target.strides[1])
            mean += _sample_weight(weights, row) * Float64(target.unsafe_get(offset))
        mean /= mass
        var residual: Float64 = 0
        var total: Float64 = 0
        for row in range(rows):
            var offset = row * Int(target.strides[0]) + output * Int(target.strides[1])
            var value = Float64(target.unsafe_get(offset))
            var error = value - prediction.unsafe_get(row * outputs + output)
            var deviation = value - mean
            var weight = _sample_weight(weights, row)
            residual += weight * error * error
            total += weight * deviation * deviation
        if total != 0:
            score += 1 - residual / total
        elif residual == 0:
            score += 1
    return score / Float64(outputs)
