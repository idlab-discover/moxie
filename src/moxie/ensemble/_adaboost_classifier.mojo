# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Discrete SAMME boosting for dense classification."""

from std.math import isfinite

import numojo as nm
from numojo import Item, NDArray, Shape
from moxie.utils._libm import exp
from std.math import log

from moxie.utils.multiclass import NumericEncoding, StringEncoding, StringTarget, encode_column
from moxie.utils._random import RandomState, check_random_state
from moxie.base import (
    ClassifierClasses,
    ClassifierMixin,
    FeatureImportancesProvider,
    LogProbabilityPredictor,
    NumericClassifierClasses,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.compose import ColumnTable
from moxie.ensemble._base import DecisionEnsemble, ProbabilisticEnsemble, StagedPredictor
from moxie.ensemble._engine_api import SeededEstimator
from moxie.ensemble._gb import _named_boosting_input
from moxie.ensemble._plumbing import next_estimator_seed
from moxie.ensemble._sampling import check_sample_weight, numpy_sum
from moxie.metrics import accuracy_score
from moxie.tree import DecisionTreeClassifier, ExtraTreeClassifier
from moxie.utils.validation import (
    check_2d,
    FittedState, check_array_shape, check_consistent_length, check_is_fitted,
)
from moxie.warnings import FitWarning


comptime _Values = NDArray[DType.float64]
comptime _Codes = NDArray[DType.int64]


@fieldwise_init
struct AdaBoostClassifierParams[E: Copyable & Deinitable](Copyable, Movable):
    var estimator: Self.E
    var n_estimators: Int
    var learning_rate: Float64
    var random_state: Optional[Int]


struct AdaBoostClassifier[
    feature_dtype: DType = DType.float64,
    label_dtype: DType = DType.float64,
    string_labels: Bool = False,
    E: ClassifierMixin & WeightedSupervisedEstimator & Copyable & Deinitable =
        DecisionTreeClassifier[label_dtype, string_labels, feature_dtype],
](
    ClassifierClasses,
    NumericClassifierClasses where not string_labels,
    Copyable,
    DecisionEnsemble,
    FeatureImportancesProvider where conforms_to(E, FeatureImportancesProvider),
    LogProbabilityPredictor,
    ProbabilisticEnsemble,
    Sized,
    StagedPredictor,
    WeightedSupervisedEstimator,
):
    """Fit a sequence of weak classifiers using SAMME sample reweighting."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = StringTarget if Self.string_labels else NDArray[Self.label_dtype]
    comptime Prediction = Self.Target
    comptime ClassLabelDType = Self.label_dtype
    comptime SampleWeight = _Values
    comptime Probabilities = _Values
    comptime Decision = _Values
    comptime FeatureImportances = _Values
    comptime Stages = List[Self.Prediction]
    comptime Params = AdaBoostClassifierParams[Self.E]
    comptime _Tree = DecisionTreeClassifier[Self.label_dtype, Self.string_labels, Self.feature_dtype]
    comptime _ExtraTree = ExtraTreeClassifier[Self.label_dtype, Self.string_labels, Self.feature_dtype]
    comptime _Encoding = StringEncoding if Self.string_labels else NumericEncoding[Self.label_dtype]

    var _params: Self.Params
    var _state: FittedState
    var _encoding: Optional[Self._Encoding]
    var estimator_: Optional[Self.E]
    var estimators_: List[Self.E]
    var estimator_weights_: _Values
    var estimator_errors_: _Values
    var n_classes_: Int
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var fit_warnings_: List[FitWarning]

    def __init__(
        out self,
        estimator: Self.E,
        *,
        n_estimators: Int = 50,
        learning_rate: Float64 = 1.0,
        random_state: Optional[Int] = None,
    ) raises:
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), (
            "expected Float32 or Float64 features"
        )
        comptime assert Self.E.Input == Self.Input, (
            "weak classifier input type must match AdaBoostClassifier"
        )
        comptime assert Self.E.Target == Self.Target and Self.E.Prediction == Self.Target, (
            "weak classifier label type must match AdaBoostClassifier"
        )
        comptime assert Self.E.SampleWeight == Self.SampleWeight, (
            "weak classifier must accept Float64 sample weights"
        )
        self._params = Self.Params(clone(estimator), n_estimators, learning_rate, random_state)
        self._state = FittedState()
        self._encoding = None
        self.estimator_ = None
        self.estimators_ = []
        self.estimator_weights_ = nm.zeros[DType.float64](Shape(0))
        self.estimator_errors_ = nm.zeros[DType.float64](Shape(0))
        self.n_classes_ = 0
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.fit_warnings_ = []

    def __init__(
        out self,
        estimator: NoneType = None,
        *,
        n_estimators: Int = 50,
        learning_rate: Float64 = 1.0,
        random_state: Optional[Int] = None,
    ) raises where Self.E == Self._Tree:
        self = Self(
            rebind_var[Self.E](Self._Tree(max_depth=1)),
            n_estimators=n_estimators,
            learning_rate=learning_rate,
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
            clone(params.estimator), params.n_estimators, params.learning_rate, params.random_state,
        )
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        estimator: Optional[Self.E] = None,
        n_estimators: Optional[Int] = None,
        learning_rate: Optional[Float64] = None,
        random_state: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if estimator:
            self._params.estimator = clone(estimator.value())
        self._params.n_estimators = n_estimators.or_else(self._params.n_estimators)
        self._params.learning_rate = learning_rate.or_else(self._params.learning_rate)
        self._params.random_state = random_state.or_else(self._params.random_state)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self._params.estimator,
            n_estimators=self._params.n_estimators,
            learning_rate=self._params.learning_rate,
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

    def classes_(self) raises -> Self.Target:
        check_is_fitted(self)
        ref encoding = self._encoding.value()
        comptime if Self.string_labels:
            return rebind_var[Self.Target](StringTarget(rebind[StringEncoding](encoding).classes))
        else:
            return rebind_var[Self.Target](rebind[NumericEncoding[Self.label_dtype]](encoding).classes.copy())

    def get_classes(self) raises -> Self.Target:
        return self.classes_()

    @staticmethod
    def _encode(y: Self.Target) raises -> Self._Encoding:
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            if labels.columns() != 1:
                raise Error("ValueError: AdaBoostClassifier requires a single target")
            return rebind_var[Self._Encoding](encode_column(labels))
        else:
            ref labels = rebind[NDArray[Self.label_dtype]](y)
            if labels.ndim != 1 and (labels.ndim != 2 or labels.shape[1] != 1):
                raise Error("ValueError: AdaBoostClassifier requires a single target")
            return rebind_var[Self._Encoding](encode_column(labels))

    @staticmethod
    def _member_codes(
        member: Self.E, X: Self.Input, encoding: Self._Encoding, rows: Int,
    ) raises -> _Codes:
        var predictions = member.predict(rebind[Self.E.Input](X))
        comptime if Self.string_labels:
            var labels = rebind_var[StringTarget](predictions^)
            if labels.columns() != 1 or labels.rows() != rows:
                raise Error("ValueError: weak classifier must predict one label per row")
            return rebind[StringEncoding](encoding).encode(labels)
        else:
            var labels = rebind_var[NDArray[Self.label_dtype]](predictions^)
            if labels.ndim != 1 or labels.size != rows:
                raise Error("ValueError: weak classifier must predict one label per row")
            return rebind[NumericEncoding[Self.label_dtype]](encoding).encode(labels)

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
            raise Error("ValueError: AdaBoostClassifier requires a target")
        return self.fit(X, y.value())

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit[ImmStaticOrigin](X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, Pointer(to=sample_weight))
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit[ImmStaticOrigin](X._numeric_input(), y, None, names=X.schema().names.copy())
        return self

    def fit[origin: MutOrigin, weight_origin: ImmOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(
            X._numeric_input(), y, Pointer(to=sample_weight), names=X.schema().names.copy(),
        )
        return self

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target, mut rng: RandomState,
    ) raises -> ref[self] Self:
        self._fit[ImmStaticOrigin](X, y, None, stream=Pointer(to=rng))
        return self

    def fit_with_random_state[origin: MutOrigin, weight_origin: ImmOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target, mut rng: RandomState,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, Pointer(to=sample_weight), stream=Pointer(to=rng))
        return self

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        mut rng: RandomState,
    ) raises -> ref[self] Self:
        self._fit[ImmStaticOrigin](
            X._numeric_input(), y, None, stream=Pointer(to=rng),
            names=X.schema().names.copy(),
        )
        return self

    def fit_with_random_state[origin: MutOrigin, weight_origin: ImmOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        mut rng: RandomState, *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(
            X._numeric_input(), y, Pointer(to=sample_weight), stream=Pointer(to=rng),
            names=X.schema().names.copy(),
        )
        return self

    def _fit[weight_origin: ImmOrigin, rng_origin: MutOrigin = MutUntrackedOrigin](
        mut self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Pointer[Self.SampleWeight, weight_origin]],
        *, stream: Optional[Pointer[RandomState, rng_origin]] = (
            Optional[Pointer[RandomState, rng_origin]]()
        ),
        var names: Optional[List[String]] = None,
    ) raises:
        if not stream and self._params.random_state:
            var seeded = RandomState(self._params.random_state.value())
            self._train(X, y, sample_weight, stream=Pointer(to=seeded), names=names^)
        else:
            self._train(X, y, sample_weight, stream=stream, names=names^)

    def _train[weight_origin: ImmOrigin, rng_origin: MutOrigin](
        mut self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Pointer[Self.SampleWeight, weight_origin]],
        *, stream: Optional[Pointer[RandomState, rng_origin]],
        var names: Optional[List[String]],
    ) raises:
        var (rows, columns) = Self._shape(X)
        var encoding = Self._encode(y)
        var target: _Codes
        var count: Int
        comptime if Self.string_labels:
            ref labels = rebind[StringEncoding](encoding)
            target = labels.index.inverse.view()
            count = len(labels.classes)
        else:
            ref labels = rebind[NumericEncoding[Self.label_dtype]](encoding)
            target = labels.index.inverse.view()
            count = labels.classes.size
        check_consistent_length(rows, target.size)
        var state = FittedState()
        state.record_fit(columns, names.copy())

        var limit = self._params.n_estimators
        var rate = self._params.learning_rate
        if limit <= 0 or not isfinite(rate) or rate <= 0:
            raise Error("ValueError: n_estimators and learning_rate must be positive and finite")

        var weights = nm.ones[DType.float64](Shape(rows))
        if sample_weight:
            var source = sample_weight.value()
            check_sample_weight(source[], rows)
            for row in range(rows):
                var weight = source[].item(row)
                if weight < 0:
                    raise Error("ValueError: sample weights must be nonnegative")
                weights.unsafe_set(row, weight)
        var total = numpy_sum(weights)
        if not isfinite(total) or total <= 0:
            raise Error("ValueError: sample weights must have a finite positive sum")

        var original_zero = List[Bool](capacity=rows)
        for row in range(rows):
            var weight = weights.unsafe_get(row) / total
            original_zero.append(weight == 0)
            weights.unsafe_set(row, weight)

        var members = List[Self.E]()
        var estimator_weights = nm.zeros[DType.float64](Shape(limit))
        var estimator_errors = nm.ones[DType.float64](Shape(limit))
        var warnings = List[FitWarning]()
        var incorrect_weights = nm.zeros[DType.float64](Shape(rows))
        var template = clone(self._params.estimator)
        for stage in range(limit):
            for row in range(rows):
                var weight = 0.0 if original_zero[row] else max(weights.unsafe_get(row), 2.220446049250313e-16)
                weights.unsafe_set(row, weight)

            var member = clone(template)
            if stream:
                Self._seed_member(member, stream.value()[])
            else:
                # Weak learners can draw from the default stream during fit.
                with check_random_state() as rng:
                    Self._seed_member(member, rng[])
            _ = member.fit(
                rebind[Self.E.Input](X), rebind[Self.E.Target](y),
                sample_weight=rebind[Self.E.SampleWeight](weights),
            )
            var prediction = Self._member_codes(member, X, encoding, rows)
            for row in range(rows):
                var wrong = prediction.unsafe_get(row) != target.unsafe_get(row)
                incorrect_weights.unsafe_set(row, weights.unsafe_get(row) if wrong else 0.0)
            var error = numpy_sum(incorrect_weights) / numpy_sum(weights)
            if error >= 1.0 - 1.0 / Float64(count) and error > 0:
                if len(members) == 0:
                    raise Error(
                        "ValueError: BaseClassifier in AdaBoostClassifier ensemble "
                        "is worse than random, ensemble can not be fit."
                    )
                break

            var confidence = 1.0
            if error > 0:
                confidence = rate * (log((1.0 - error) / error) + log(Float64(count - 1)))
            estimator_weights.unsafe_set(stage, confidence)
            estimator_errors.unsafe_set(stage, error)
            members.append(member^)
            if error == 0 or stage + 1 == limit:
                break

            for row in range(rows):
                var weight = weights.unsafe_get(row)
                if weight > 0:
                    var increment = confidence if prediction.unsafe_get(row) != target.unsafe_get(row) else 0.0
                    weight = exp(log(weight) + increment)
                    weights.unsafe_set(row, weight)
            total = numpy_sum(weights)
            if not isfinite(total):
                warnings.append(FitWarning("UserWarning", String(
                    t"Sample weights have reached infinite values, at iteration {stage}, causing overflow. Iterations stopped. Try lowering the learning rate."
                )))
                break
            if total <= 0:
                break
            for row in range(rows):
                weights.unsafe_set(row, weights.unsafe_get(row) / total)

        self._state = state^
        self._encoding = encoding^
        self.estimator_ = template^
        self.estimators_ = members^
        self.estimator_weights_ = estimator_weights^
        self.estimator_errors_ = estimator_errors^
        self.n_classes_ = count
        self.n_features_in_ = columns
        self.feature_names_in_ = names^
        self.fit_warnings_ = warnings^

    def _decisions[staged: Bool](self, X: Self.Input) raises -> List[_Values]:
        check_is_fitted(self)
        var (rows, features) = Self._shape(X)
        self._state.check_n_features[Self](features)
        var count = self.n_classes_
        var result = List[_Values]()
        ref encoding = self._encoding.value()
        var votes = nm.zeros[DType.float64](Shape(rows, count))
        var total: Float64 = 0
        for stage in range(len(self)):
            var prediction = Self._member_codes(self.estimators_[stage], X, encoding, rows)
            var weight = self.estimator_weights_.unsafe_get(stage)
            total += weight
            if count > 1:
                var penalty = -1.0 / Float64(count - 1) * weight
                for row in range(rows):
                    var label = Int(prediction.unsafe_get(row))
                    for column in range(count):
                        var index = row * count + column
                        var vote = weight if column == label else penalty
                        votes.unsafe_set(index, votes.unsafe_get(index) + vote)
            if staged or stage + 1 == len(self):
                var decision: _Values
                if count == 2:
                    decision = nm.zeros[DType.float64](Shape(rows))
                    for row in range(rows):
                        var negative = votes.unsafe_get(row * 2) / total
                        var positive = votes.unsafe_get(row * 2 + 1) / total
                        decision.unsafe_set(row, positive - negative)
                else:
                    decision = nm.zeros[DType.float64](Shape(rows, count))
                    for index in range(votes.size):
                        decision.unsafe_set(index, votes.unsafe_get(index) / total)
                result.append(decision^)
        return result^

    def decision_function(self, X: Self.Input) raises -> Self.Decision:
        var results = self._decisions[False](X)
        return results.pop()

    def staged_decision_function(self, X: Self.Input) raises -> List[Self.Decision]:
        return self._decisions[True](X)

    def _predict(self, decision: _Values) raises -> Self.Prediction:
        var rows = decision.shape[0]
        var codes = nm.zeros[DType.int64](Shape(rows))
        for row in range(rows):
            var best = 0
            if self.n_classes_ == 2:
                best = Int(decision.unsafe_get(row) > 0)
            else:
                var start = row * self.n_classes_
                for column in range(1, self.n_classes_):
                    if decision.unsafe_get(start + column) > decision.unsafe_get(start + best):
                        best = column
            codes.unsafe_set(row, Int64(best))
        ref encoding = self._encoding.value()
        comptime if Self.string_labels:
            return rebind_var[Self.Prediction](rebind[StringEncoding](encoding).decode(codes))
        else:
            return rebind_var[Self.Prediction](rebind[NumericEncoding[Self.label_dtype]](encoding).decode(codes))

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self._predict(self.decision_function(X))

    def staged_predict(self, X: Self.Input) raises -> Self.Stages:
        var result = Self.Stages()
        for decision in self.staged_decision_function(X):
            result.append(self._predict(decision))
        return result^

    @staticmethod
    def _probabilities(decision: _Values, count: Int) raises -> _Values:
        var rows = decision.shape[0]
        var result = nm.ones[DType.float64](Shape(rows, count))
        if count == 1:
            return result^
        var scale = 1.0 / Float64(count - 1)
        for row in range(rows):
            var start = row * count
            if count == 2:
                var margin = decision.unsafe_get(row) / 2.0
                result.unsafe_set(start, exp(-margin))
                result.unsafe_set(start + 1, exp(margin))
            else:
                for column in range(count):
                    var index = start + column
                    result.unsafe_set(index, exp(decision.unsafe_get(index) * scale))
            # Normalized SAMME votes keep the logits bounded by one.
            var total: Float64 = 0
            for column in range(count):
                total += result.unsafe_get(start + column)
            for column in range(count):
                var index = start + column
                result.unsafe_set(index, result.unsafe_get(index) / total)
        return result^

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return Self._probabilities(self.decision_function(X), self.n_classes_)

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities:
        var result = self.predict_proba(X)
        for i in range(result.size):
            result.unsafe_set(i, log(result.unsafe_get(i)))
        return result^

    def staged_predict_proba(self, X: Self.Input) raises -> List[Self.Probabilities]:
        var result = List[Self.Probabilities]()
        for decision in self.staged_decision_function(X):
            result.append(Self._probabilities(decision, self.n_classes_))
        return result^

    @staticmethod
    def _accuracy(
        y: Self.Target, prediction: Self.Prediction, sample_weight: Optional[Self.SampleWeight],
    ) raises -> Float64:
        comptime if Self.string_labels:
            return accuracy_score(rebind[StringTarget](y), rebind[StringTarget](prediction), sample_weight=sample_weight)
        else:
            return accuracy_score(rebind[NDArray[Self.label_dtype]](y), rebind[NDArray[Self.label_dtype]](prediction), sample_weight=sample_weight)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return Self._accuracy(y, self.predict(X), sample_weight)

    def staged_score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> List[Float64]:
        var scores = List[Float64]()
        for prediction in self.staged_predict(X):
            scores.append(Self._accuracy(y, prediction, sample_weight))
        return scores^

    def _named_input(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Input:
        check_is_fitted(self)
        return _named_boosting_input(X, self.feature_names_in_)

    def decision_function(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Decision:
        return self.decision_function(self._named_input(X))

    def staged_decision_function(self, X: ColumnTable[Self.feature_dtype]) raises -> List[Self.Decision]:
        return self.staged_decision_function(self._named_input(X))

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Prediction:
        return self.predict(self._named_input(X))

    def staged_predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Stages:
        return self.staged_predict(self._named_input(X))

    def predict_proba(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Probabilities:
        return self.predict_proba(self._named_input(X))

    def predict_log_proba(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Probabilities:
        return self.predict_log_proba(self._named_input(X))

    def staged_predict_proba(self, X: ColumnTable[Self.feature_dtype]) raises -> List[Self.Probabilities]:
        return self.staged_predict_proba(self._named_input(X))

    def score(self, X: ColumnTable[Self.feature_dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return self.score(self._named_input(X), y, sample_weight)

    def staged_score(self, X: ColumnTable[Self.feature_dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> List[Float64]:
        return self.staged_score(self._named_input(X), y, sample_weight)

    def feature_importances_(self) raises -> Self.FeatureImportances:
        check_is_fitted(self)
        comptime if conforms_to(Self.E, FeatureImportancesProvider):
            comptime if Self.E.FeatureImportances == _Values:
                var result = nm.zeros[DType.float64](Shape(self.n_features_in_))
                var total: Float64 = 0
                for i in range(len(self)):
                    var importances = rebind_var[_Values](self.estimators_[i].get_feature_importances())
                    if importances.ndim != 1 or importances.size != result.size:
                        raise Error("ValueError: weak classifier returned incompatible feature importances")
                    var weight = self.estimator_weights_.unsafe_get(i)
                    total += weight
                    for column in range(result.size):
                        result.unsafe_set(column, result.unsafe_get(column) + weight * importances.item(column))
                for column in range(result.size):
                    result.unsafe_set(column, result.unsafe_get(column) / total)
                return result^
        raise Error("AttributeError: weak classifier does not provide Float64 feature importances")

    def get_feature_importances(self) raises -> Self.FeatureImportances:
        return self.feature_importances_()
