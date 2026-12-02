# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""AdaBoost.R2 for single-output dense regression."""

from std.builtin.sort import sort
from std.math import isfinite

import numojo as nm
from numojo import Item, NDArray, Shape
from moxie.utils._libm import exp
from std.math import log

from moxie.utils._libm import pow_float64
from moxie.utils._random import RandomState, check_random_state
from moxie.base import FeatureImportancesProvider, RegressorMixin, WeightedSupervisedEstimator, clone
from moxie.compose import ColumnTable
from moxie.metrics import r2_score
from moxie.model_selection import IndexArray, select_rows
from moxie.tree import DecisionTreeRegressor, ExtraTreeRegressor
from moxie.utils.validation import (
    check_2d,
    FittedState, check_array_shape, check_consistent_length, check_is_fitted,
)
from moxie.warnings import FitWarning

from ._base import StagedPredictor
from ._engine_api import SeededEstimator
from ._gb import _boosting_weights_view, _named_boosting_input
from ._hist_gradient_boosting.binning import _Observation
from ._plumbing import next_estimator_seed
from ._sampling import _at, check_sample_weight, numpy_sum


comptime _Values = NDArray[DType.float64]


@fieldwise_init
struct AdaBoostRegressorParams[E: Copyable & Deinitable](Copyable, Movable):
    var estimator: Self.E
    var n_estimators: Int
    var learning_rate: Float64
    var loss: String
    var random_state: Optional[Int]


struct AdaBoostRegressor[
    feature_dtype: DType = DType.float64,
    E: RegressorMixin & Copyable & Deinitable = DecisionTreeRegressor[feature_dtype],
](
    RegressorMixin,
    Copyable,
    FeatureImportancesProvider where conforms_to(E, FeatureImportancesProvider),
    Sized,
    StagedPredictor,
    WeightedSupervisedEstimator,
):
    """Fit weak regressors on weighted bootstrap samples using AdaBoost.R2."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = _Values
    comptime Prediction = _Values
    comptime SampleWeight = _Values
    comptime FeatureImportances = _Values
    comptime Stages = List[_Values]
    comptime Params = AdaBoostRegressorParams[Self.E]
    comptime _Tree = DecisionTreeRegressor[Self.feature_dtype]
    comptime _ExtraTree = ExtraTreeRegressor[Self.feature_dtype]

    var _params: Self.Params
    var _state: FittedState
    var estimator_: Optional[Self.E]
    var estimators_: List[Self.E]
    var estimator_weights_: _Values
    var estimator_errors_: _Values
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var fit_warnings_: List[FitWarning]

    def __init__(
        out self,
        estimator: Self.E,
        *,
        n_estimators: Int = 50,
        learning_rate: Float64 = 1.0,
        loss: String = "linear",
        random_state: Optional[Int] = None,
    ) raises:
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), (
            "expected Float32 or Float64 features"
        )
        comptime assert Self.E.Input == Self.Input, (
            "weak regressor input type must match AdaBoostRegressor"
        )
        comptime assert Self.E.Target == Self.Target and Self.E.Prediction == Self.Target, (
            "weak regressor target and prediction type must match AdaBoostRegressor"
        )
        self._params = Self.Params(clone(estimator), n_estimators, learning_rate, loss.copy(), random_state)
        self._state = FittedState()
        self.estimator_ = None
        self.estimators_ = []
        self.estimator_weights_ = nm.zeros[DType.float64](Shape(0))
        self.estimator_errors_ = nm.zeros[DType.float64](Shape(0))
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.fit_warnings_ = []

    def __init__(
        out self,
        estimator: NoneType = None,
        *,
        n_estimators: Int = 50,
        learning_rate: Float64 = 1.0,
        loss: String = "linear",
        random_state: Optional[Int] = None,
    ) raises where Self.E == Self._Tree:
        self = Self(
            rebind_var[Self.E](Self._Tree(max_depth=3)),
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            loss=loss,
            random_state=random_state,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var params = self._params.copy()
        if deep:
            var member_params = params.estimator.get_params(deep=True)
            _ = params.estimator.set_params(member_params)
        return params^

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = Self.Params(
            clone(params.estimator), params.n_estimators, params.learning_rate, params.loss.copy(), params.random_state,
        )
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        estimator: Optional[Self.E] = None,
        n_estimators: Optional[Int] = None,
        learning_rate: Optional[Float64] = None,
        loss: Optional[String] = None,
        random_state: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if estimator:
            self._params.estimator = clone(estimator.value())
        if loss:
            self._params.loss = loss.value().copy()
        self._params.n_estimators = n_estimators.or_else(self._params.n_estimators)
        self._params.learning_rate = learning_rate.or_else(self._params.learning_rate)
        self._params.random_state = random_state.or_else(self._params.random_state)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self._params.estimator,
            n_estimators=self._params.n_estimators,
            learning_rate=self._params.learning_rate,
            loss=self._params.loss,
            random_state=self._params.random_state,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def __len__(self) -> Int:
        return len(self.estimators_)

    def __getitem__(ref self, index: Int) raises -> ref[self.estimators_[0]] Self.E:
        var at = index + len(self) if index < 0 else index
        if at < 0 or at >= len(self):
            raise Error("IndexError: ensemble member index out of range")
        return self.estimators_[at]

    @staticmethod
    def _seed_member(mut member: Self.E, mut rng: RandomState) raises:
        comptime if Self.E == Self._Tree or Self.E == Self._ExtraTree:
            var params = member.get_params(deep=False)
            rebind[Self._Tree.Params](params).random_state = next_estimator_seed(rng)
            _ = member.set_params(params)
        elif conforms_to(Self.E, SeededEstimator):
            member.set_random_states(rng)

    @staticmethod
    def _shape(X: Self.Input) raises -> Tuple[Int, Int]:
        check_2d[Self](X.ndim)
        check_array_shape[Self](X.shape[0], X.shape[1])
        for row in range(X.shape[0]):
            for column in range(X.shape[1]):
                if not isfinite(X[Item(row, column)]):
                    raise Error("ValueError: X must contain only finite values")
        return (X.shape[0], X.shape[1])

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        if not y:
            raise Error("ValueError: AdaBoostRegressor requires a target")
        return self.fit(X, y.value())

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        return self.fit(X, y, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        sample_weight: Optional[Self.SampleWeight],
    ) raises -> ref[self] Self:
        self._fit(X, y, sample_weight)
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        self._fit(X._numeric_input(), y, sample_weight, names=X.schema().names.copy())
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        *, sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight))

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target, mut rng: RandomState,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        self._train(X, y, sample_weight, stream=Pointer(to=rng))
        return self

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target, mut rng: RandomState,
        *, sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        return self.fit_with_random_state(X, y, rng, _boosting_weights_view(sample_weight))

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        mut rng: RandomState, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        self._train(
            X._numeric_input(), y, sample_weight, stream=Pointer(to=rng),
            names=X.schema().names.copy(),
        )
        return self

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        mut rng: RandomState, *, sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        return self.fit_with_random_state(X, y, rng, _boosting_weights_view(sample_weight))

    def _fit(
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        var names: Optional[List[String]] = None,
    ) raises:
        if self._params.random_state:
            var rng = RandomState(self._params.random_state.value())
            self._train(X, y, sample_weight, stream=Pointer(to=rng), names=names^)
        else:
            self._train[MutUntrackedOrigin](X, y, sample_weight, stream=None, names=names^)

    @staticmethod
    def _bootstrap(mut member: Self.E, weights: _Values, mut rng: RandomState) raises -> IndexArray:
        Self._seed_member(member, rng)
        return rng.choice(weights.size, weights, size=weights.size, replace=True)

    @staticmethod
    def _member_prediction(member: Self.E, X: Self.Input, rows: Int) raises -> _Values:
        var prediction = rebind_var[_Values](member.predict(rebind[Self.E.Input](X)))
        if prediction.ndim != 1 or prediction.size != rows:
            raise Error("ValueError: weak regressor must predict one value per row")
        for row in range(rows):
            if not isfinite(_at(prediction, row)):
                raise Error("ValueError: weak regressor predictions must be finite")
        return prediction^

    def _train[rng_origin: MutOrigin](
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        *, stream: Optional[Pointer[RandomState, rng_origin]],
        var names: Optional[List[String]] = None,
    ) raises:
        var (rows, columns) = Self._shape(X)
        if y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1):
            raise Error("ValueError: AdaBoostRegressor requires a single target")
        check_consistent_length(rows, y.shape[0])
        var state = FittedState()
        state.record_fit(columns, names.copy())

        var target = _Values(Shape(rows))
        for row in range(rows):
            var value = _at(y, row) if y.ndim == 1 else y.item(row, 0)
            if not isfinite(value):
                raise Error("ValueError: y must contain only finite values")
            target.unsafe_set(row, value)

        var limit = self._params.n_estimators
        var rate = self._params.learning_rate
        ref loss = self._params.loss
        if limit <= 0 or not isfinite(rate) or rate <= 0:
            raise Error("ValueError: n_estimators and learning_rate must be positive and finite")
        if loss not in ("linear", "square", "exponential"):
            raise Error("ValueError: loss must be linear, square, or exponential")

        var weights = nm.ones[DType.float64](Shape(rows))
        if sample_weight:
            ref source = sample_weight.value()
            check_sample_weight(source, rows)
            for row in range(rows):
                var weight = _at(source, row)
                if weight < 0:
                    raise Error("ValueError: sample weights must be nonnegative")
                weights.unsafe_set(row, weight)
        var total = numpy_sum(weights)
        if not isfinite(total) or total <= 0:
            raise Error("ValueError: sample weights must have a finite positive sum")

        var active = List[Int](capacity=rows)
        for row in range(rows):
            var weight = weights.unsafe_get(row) / total
            weights.unsafe_set(row, weight)
            if weight > 0:
                active.append(row)

        var members = List[Self.E]()
        var estimator_weights = nm.zeros[DType.float64](Shape(limit))
        var estimator_errors = nm.ones[DType.float64](Shape(limit))
        var warnings = List[FitWarning]()
        var errors = _Values(Shape(len(active)))
        var weighted_errors = _Values(Shape(len(active)))
        var template = clone(self._params.estimator)
        for stage in range(limit):
            for row in active:
                weights.unsafe_set(row, max(weights.unsafe_get(row), 2.220446049250313e-16))

            var member = clone(template)
            var indices: IndexArray
            if stream:
                indices = Self._bootstrap(member, weights, stream.value()[])
            else:
                # Release the lease before fitting a member that may use the default stream.
                with check_random_state() as rng:
                    indices = Self._bootstrap(member, weights, rng[])
            var X_bootstrap = select_rows(X, indices)
            var y_bootstrap = select_rows(target, indices)
            _ = member.fit(rebind[Self.E.Input](X_bootstrap), rebind[Self.E.Target](y_bootstrap))

            var prediction = Self._member_prediction(member, X, rows)
            var max_error: Float64 = 0.0
            for i in range(len(active)):
                var row = active[i]
                var error = abs(_at(prediction, row) - target.unsafe_get(row))
                max_error = max(max_error, error)
                errors.unsafe_set(i, error)
            if not isfinite(max_error):
                raise Error("ValueError: weak regressor residuals exceed the Float64 range")
            for i in range(len(active)):
                var error = errors.unsafe_get(i)
                if max_error != 0:
                    error /= max_error
                if loss == "square":
                    error *= error
                elif loss == "exponential":
                    error = 1.0 - exp(-error)
                errors.unsafe_set(i, error)
                weighted_errors.unsafe_set(i, weights.unsafe_get(active[i]) * error)

            var error = numpy_sum(weighted_errors)
            if error >= 0.5:
                # Keep the first member as a fallback, with the initialized zero confidence.
                if not members:
                    members.append(member^)
                break
            members.append(member^)
            estimator_errors.unsafe_set(stage, error)
            if error == 0:
                estimator_weights.unsafe_set(stage, 1.0)
                break

            var beta = error / (1.0 - error)
            estimator_weights.unsafe_set(stage, rate * log(1.0 / beta))
            if stage + 1 == limit:
                break
            for i in range(len(active)):
                var row = active[i]
                var exponent = (1.0 - errors.unsafe_get(i)) * rate
                weights.unsafe_set(row, weights.unsafe_get(row) * pow_float64(beta, exponent))
            total = numpy_sum(weights)
            if not isfinite(total):
                warnings.append(FitWarning("UserWarning", String(
                    t"Sample weights have reached infinite values, at iteration {stage}, causing overflow. Iterations stopped. Try lowering the learning rate."
                )))
                break
            if total <= 0:
                break
            for row in active:
                weights.unsafe_set(row, weights.unsafe_get(row) / total)

        self.estimator_ = template^
        self.estimators_ = members^
        self.estimator_weights_ = estimator_weights^
        self.estimator_errors_ = estimator_errors^
        self.n_features_in_ = columns
        self.feature_names_in_ = names^
        self.fit_warnings_ = warnings^
        self._state = state^

    def _member_predictions(self, X: Self.Input) raises -> List[_Values]:
        check_is_fitted(self)
        var (rows, columns) = Self._shape(X)
        self._state.check_n_features[Self](columns)
        var predictions = List[_Values](capacity=len(self))
        for member in self.estimators_:
            predictions.append(Self._member_prediction(member, X, rows))
        return predictions^

    def _median(self, predictions: List[_Values], limit: Int) raises -> _Values:
        var result = _Values(Shape(predictions[0].size))
        if limit == 1:
            for row in range(result.size):
                result.unsafe_set(row, _at(predictions[0], row))
            return result^
        var ordered = List[_Observation](capacity=limit)
        for row in range(result.size):
            ordered.clear()
            for i in range(limit):
                ordered.append(_Observation(_at(predictions[i], row), self.estimator_weights_.unsafe_get(i)))
            sort(Span(ordered))
            var total: Float64 = 0.0
            for observation in ordered:
                total += observation.weight
            var cumulative: Float64 = 0.0
            # The first order statistic also represents the reference argmax fallback.
            result.unsafe_set(row, ordered[0].value)
            for observation in ordered:
                cumulative += observation.weight
                if cumulative >= 0.5 * total:
                    result.unsafe_set(row, observation.value)
                    break
        return result^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self._median(self._member_predictions(X), len(self))

    def staged_predict(self, X: Self.Input) raises -> Self.Stages:
        var predictions = self._member_predictions(X)
        var result = Self.Stages(capacity=len(predictions))
        for stage in range(len(predictions)):
            result.append(self._median(predictions, stage + 1))
        return result^

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight=sample_weight)

    def staged_score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> List[Float64]:
        var scores = List[Float64](capacity=len(self))
        for prediction in self.staged_predict(X):
            scores.append(r2_score(y, prediction, sample_weight=sample_weight))
        return scores^

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Prediction:
        check_is_fitted(self)
        return self.predict(_named_boosting_input(X, self.feature_names_in_))

    def staged_predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Stages:
        check_is_fitted(self)
        return self.staged_predict(_named_boosting_input(X, self.feature_names_in_))

    def score(self, X: ColumnTable[Self.feature_dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight=sample_weight)

    def staged_score(self, X: ColumnTable[Self.feature_dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> List[Float64]:
        check_is_fitted(self)
        return self.staged_score(_named_boosting_input(X, self.feature_names_in_), y, sample_weight)

    def feature_importances_(self) raises -> Self.FeatureImportances:
        check_is_fitted(self)
        comptime if conforms_to(Self.E, FeatureImportancesProvider):
            comptime if Self.E.FeatureImportances == _Values:
                var result = nm.zeros[DType.float64](Shape(self.n_features_in_))
                var total = numpy_sum(self.estimator_weights_)
                for i in range(len(self)):
                    var importances = rebind_var[_Values](self.estimators_[i].get_feature_importances())
                    if importances.ndim != 1 or importances.size != result.size:
                        raise Error("ValueError: weak regressor returned incompatible feature importances")
                    var weight = self.estimator_weights_.unsafe_get(i)
                    for column in range(result.size):
                        result.unsafe_set(column, result.unsafe_get(column) + weight * _at(importances, column))
                for column in range(result.size):
                    result.unsafe_set(column, result.unsafe_get(column) / total)
                return result^
        raise Error("AttributeError: weak regressor does not provide Float64 feature importances")

    def get_feature_importances(self) raises -> Self.FeatureImportances:
        return self.feature_importances_()
