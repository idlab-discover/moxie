# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Self-training over a native probabilistic estimator adapter."""
from std.math import isfinite
from numojo import NDArray, Shape, zeros
from moxie.base import (
    SampleWeightEstimator,
    ClassifierClasses,
    ClassifierMixin,
    DecisionFunction,
    LogProbabilityPredictor,
    Predictor,
    ProbabilityAvailability,
    ProbabilityPredictor,
    SupervisedEstimator,
    SupervisedScorer,
)
from moxie.metadata_routing import (
    FitScoreMetadataRequest, FitScoreMetadataRequestProvider, SampleWeightRequest,
)
from moxie.utils.validation import (
    check_array_shape, check_consistent_length, check_feature_names, check_n_features,
    not_fitted_error,
)
from moxie.warnings import FitWarning
from moxie.compose._table import ColumnTable
from ._label_propagation import GraphClassifier
from ._affinity import RBFAffinity
from ._contracts import (
    ClassEncoding,
    DenseAffinity,
    DirectScoreWeightEstimatorAdapter,
    ProbabilisticEstimatorAdapter,
    ScoreWeightEstimatorAdapter,
    ScoringEstimatorAdapter,
    integer_targets,
    score_weight_list,
    validate_features,
    validate_probability_shape,
)

trait PredictingEstimatorAdapter(ProbabilisticEstimatorAdapter):
    def predict(self, X: Self.Input) raises -> List[Self.Label]:
        ...

trait LogProbabilityEstimatorAdapter(ProbabilisticEstimatorAdapter):
    def has_predict_log_proba(self) raises -> Bool:
        """Report whether the adapter exposes log probabilities."""
        return True

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        ...

trait _SelfTrainingLogProbability(SupervisedEstimator):
    """Provide log probabilities to a nesting adapter even without prediction."""

    def has_predict_log_proba(self) raises -> Bool:
        ...

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        ...

trait _SelfTrainingProbability(SupervisedEstimator):
    """Provide ordered classes and probabilities to a nesting adapter."""

    def get_classes(self) raises -> Self.Target:
        ...

    def has_predict_proba(self) raises -> Bool:
        ...

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        ...

    def _probability_threshold(self, threshold: Float64) -> Float64:
        ...

trait DecisionEstimatorAdapter(ProbabilisticEstimatorAdapter):
    def decision_function(self, X: Self.Input) raises -> NDArray[DType.float64]:
        ...

struct GraphClassifierAdapter[
    spreading: Bool = False,
    dtype: DType = DType.float64,
    L: Copyable & Comparable & Deinitable = Int,
    K: DenseAffinity & Copyable & Deinitable = RBFAffinity[dtype],
](ScoreWeightEstimatorAdapter, PredictingEstimatorAdapter):
    """Use a graph classifier as the supervised estimator in self-training."""
    comptime Input = NDArray[Self.dtype]
    comptime Label = Self.L
    comptime Estimator = GraphClassifier[Self.spreading, Self.dtype, Self.K, Self.L]
    var estimator: Self.Estimator
    def __init__(out self, var estimator: Self.Estimator):
        self.estimator = estimator^
    def clone_unfitted(self) raises -> Self:
        return Self(self.estimator.__sklearn_clone__())
    def fit(mut self, X: Self.Input, y: List[Self.L]) raises:
        self.estimator.fit(X, y)
    def classes(self) raises -> List[Self.L]:
        return self.estimator.classes_.copy()
    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        return self.estimator.predict_proba(X)
    def predict(self, X: Self.Input) raises -> List[Self.L]:
        return self.estimator.predict(X)
    def score(self, X: Self.Input, y: List[Self.L]) raises -> Float64:
        return self.estimator.score(X, y)

    def score_weight_request(self) -> SampleWeightRequest:
        return self.estimator.get_metadata_routing().score.copy()

    def score_with_weights(
        self, X: Self.Input, y: List[Self.L], sample_weight: Optional[Self.Input],
    ) raises -> Float64:
        if sample_weight:
            return self.estimator.score(X, y, score_weight_list(sample_weight.value()))
        return self.score(X, y)

@fieldwise_init
struct MissingEstimator(ProbabilisticEstimatorAdapter):
    comptime Input = NDArray[DType.float64]
    comptime Label = Int
    def clone_unfitted(self) raises -> Self:
        raise Error("ValueError: an explicit probabilistic estimator is required")
    def fit(mut self, X: Self.Input, y: List[Int]) raises:
        raise Error("ValueError: an explicit probabilistic estimator is required")
    def classes(self) raises -> List[Int]:
        raise Error("NotFittedError: no estimator")
    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        raise Error("NotFittedError: no estimator")

@fieldwise_init
struct SelfTrainingParams[E: ProbabilisticEstimatorAdapter & Deinitable](Copyable, Movable):
    var estimator: Optional[Self.E]
    var threshold: Float64
    var criterion: String
    var k_best: Int
    var max_iter: Optional[Int]
    var verbose: Bool

struct SelfTrainingClassifier[
    E: ProbabilisticEstimatorAdapter & Deinitable = MissingEstimator,
    dtype: DType = (
        DType.float32 if E.Input == NDArray[DType.float32] else DType.float64
    ),
    integer_sentinel: Bool = E.uses_integer_sentinel,
](
    Copyable, Movable, _SelfTrainingProbability,
    Predictor where conforms_to(E, PredictingEstimatorAdapter),
    SampleWeightEstimator where conforms_to(E, ScoringEstimatorAdapter),
    SupervisedScorer where conforms_to(E, ScoringEstimatorAdapter),
    FitScoreMetadataRequestProvider where conforms_to(E, ScoreWeightEstimatorAdapter),
    ClassifierMixin where conforms_to(E, PredictingEstimatorAdapter & ScoringEstimatorAdapter),
    ClassifierClasses where conforms_to(E, PredictingEstimatorAdapter & ScoringEstimatorAdapter),
    ProbabilityPredictor where conforms_to(E, PredictingEstimatorAdapter),
    ProbabilityAvailability where conforms_to(E, PredictingEstimatorAdapter),
    LogProbabilityPredictor where conforms_to(E, PredictingEstimatorAdapter & LogProbabilityEstimatorAdapter),
    _SelfTrainingLogProbability where conforms_to(E, LogProbabilityEstimatorAdapter),
    DecisionFunction where conforms_to(E, DecisionEstimatorAdapter),
):
    comptime Input = Self.E.Input
    comptime _DenseInput = NDArray[Self.dtype]
    comptime Label = Self.E.Label
    comptime Target = List[Int] if Self.integer_sentinel else List[Optional[Self.Label]]
    comptime Prediction = List[Self.Label]
    comptime Probabilities = NDArray[DType.float64]
    comptime Decision = NDArray[DType.float64]
    comptime SampleWeight = Self.Input
    comptime Params = SelfTrainingParams[Self.E]
    var estimator: Optional[Self.E]
    var threshold: Float64
    var criterion: String
    var k_best: Int
    var max_iter: Optional[Int]
    var verbose: Bool
    var estimator_: Optional[Self.E]
    var classes_: List[Self.Label]
    var transduction_: List[Optional[Self.Label]]
    var labeled_iter_: List[Int]
    var n_iter_: Int
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var termination_condition_: String
    var fit_warnings: List[FitWarning]
    var _fitted: Bool

    def __init__(out self, var estimator: Optional[Self.E] = None, threshold: Float64 = 0.75, criterion: String = "threshold", k_best: Int = 10, max_iter: Optional[Int] = Optional(10), verbose: Bool = False):
        comptime assert not Self.integer_sentinel or Self.Label == Int, (
            "integer_sentinel=True requires Int labels"
        )
        comptime assert Self.Input == Self._DenseInput, "adapter input must match the selected dense dtype"
        self.estimator = estimator^
        self.threshold = threshold
        self.criterion = criterion
        self.k_best = k_best
        self.max_iter = max_iter
        self.verbose = verbose
        self.estimator_ = None
        self.classes_ = List[Self.Label]()
        self.transduction_ = List[Optional[Self.Label]]()
        self.labeled_iter_ = List[Int]()
        self.n_iter_ = 0
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.termination_condition_ = ""
        self.fit_warnings = []
        self._fitted = False

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var estimator: Optional[Self.E] = None
        if self.estimator:
            estimator = self.estimator.value().clone_unfitted()
        return Self.Params(estimator^, self.threshold, self.criterion, self.k_best, self.max_iter, self.verbose)

    def set_params[origin: MutOrigin, p_origin: ImmOrigin](ref[origin] self, ref[p_origin] params: Self.Params) raises -> ref[self] Self:
        self.estimator = params.estimator.copy()
        self.threshold = params.threshold
        self.criterion = params.criterion
        self.k_best = params.k_best
        self.max_iter = params.max_iter
        self.verbose = params.verbose
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, estimator: Optional[Optional[Self.E]] = None, threshold: Optional[Float64] = None, criterion: Optional[String] = None, k_best: Optional[Int] = None, max_iter: Optional[Optional[Int]] = None, verbose: Optional[Bool] = None) raises -> ref[self] Self:
        if estimator:
            self.estimator = estimator.value().copy()
        if threshold:
            self.threshold = threshold.value()
        if criterion:
            self.criterion = criterion.value()
        if k_best:
            self.k_best = k_best.value()
        if max_iter:
            self.max_iter = max_iter.value()
        if verbose:
            self.verbose = verbose.value()
        return self

    def __sklearn_clone__(self) raises -> Self:
        var params = self.get_params()
        return Self(params.estimator.copy(), self.threshold, self.criterion, self.k_best, self.max_iter, self.verbose)

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def get_classes(self) raises -> Self.Target:
        """Return owned fitted classes in probability-column order."""
        self._require_fitted()
        comptime if Self.integer_sentinel:
            return rebind_var[Self.Target](self.classes_.copy())
        else:
            var classes = List[Optional[Self.Label]](capacity=len(self.classes_))
            for label in self.classes_:
                classes.append(Optional(label.copy()))
            return rebind_var[Self.Target](classes^)

    def _rows(self, X: Self.Input, indices: List[Int]) raises -> Self._DenseInput:
        ref features = rebind[Self._DenseInput](X)
        var result = zeros[Self.dtype](Shape(len(indices), features.shape[1]))
        for i in range(len(indices)):
            for j in range(features.shape[1]):
                result.unsafe_set(i * features.shape[1] + j, features.unsafe_get(indices[i] * Int(features.strides[0]) + j * Int(features.strides[1])))
        return result^

    def _fit_labeled(mut self, X: Self.Input) raises:
        var indices = List[Int]()
        var labels = List[Self.Label]()
        for i in range(len(self.transduction_)):
            if self.transduction_[i]:
                indices.append(i)
                labels.append(self.transduction_[i].value().copy())
        var selected = self._rows(X, indices)
        self.estimator_.value().fit(rebind[Self.Input](selected), labels)
        self.classes_ = self.estimator_.value().classes()
        var encoding = ClassEncoding(self.classes_)
        _ = encoding.encode(self.transduction_)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        comptime if Self.integer_sentinel:
            self._fit(X, rebind[List[Optional[Self.Label]]](integer_targets(rebind[List[Int]](y))))
        else:
            self._fit(X, rebind[List[Optional[Self.Label]]](y))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: List[Optional[Self.Label]],
    ) raises -> ref[self] Self where Self.integer_sentinel:
        self._fit(X, y)
        return self

    def fit[input_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[input_dtype], ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        comptime assert input_dtype == Self.dtype, "table dtype must match the adapter input"
        var values = X._numeric_input()
        var names = X.schema().names.copy()
        _ = self.fit(rebind[Self.Input](values), y)
        self.feature_names_in_ = names^
        return self

    def fit[input_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[input_dtype], ref[y_origin] y: List[Optional[Self.Label]],
    ) raises -> ref[self] Self where Self.integer_sentinel:
        comptime assert input_dtype == Self.dtype, "table dtype must match the adapter input"
        var values = X._numeric_input()
        var names = X.schema().names.copy()
        _ = self.fit(rebind[Self.Input](values), y)
        self.feature_names_in_ = names^
        return self

    def _fit(mut self, X: Self.Input, y: List[Optional[Self.Label]]) raises:
        self._fitted = False
        ref features = rebind[Self._DenseInput](X)
        if features.ndim == 2:
            check_array_shape[Self](features.shape[0], features.shape[1])
            check_consistent_length(features.shape[0], len(y))
        validate_features(features, len(y))
        if not self.estimator:
            raise Error("ValueError: an explicit probabilistic estimator is required")
        if not isfinite(self.threshold) or self.threshold < 0 or self.threshold >= 1 or self.k_best < 1:
            raise Error("ValueError: invalid threshold or k_best")
        if self.criterion != "threshold" and self.criterion != "k_best":
            raise Error("ValueError: criterion must be threshold or k_best")
        if self.max_iter and self.max_iter.value() < 0:
            raise Error("ValueError: max_iter must be nonnegative or None")
        self.estimator_ = self.estimator.value().clone_unfitted()
        self.transduction_ = y.copy()
        self.labeled_iter_ = List[Int]()
        self.n_iter_ = 0
        self.n_features_in_ = features.shape[1]
        self.termination_condition_ = ""
        var remaining = 0
        for label in y:
            comptime if Self.integer_sentinel:
                if label:
                    if rebind[Int](label.value()) == -1:
                        raise Error("ValueError: use None for an unlabeled tagged integer target")
            self.labeled_iter_.append(0 if label else -1)
            if not label:
                remaining += 1
        if remaining == len(y):
            raise Error("ValueError: at least one labeled sample is required")
        var fit_warnings = List[FitWarning]()
        if remaining == 0:
            fit_warnings.append(FitWarning("UserWarning", "y contains no unlabeled samples"))
        if self.criterion == "k_best" and self.k_best > remaining:
            fit_warnings.append(FitWarning(
                "UserWarning",
                "k_best is larger than the amount of unlabeled samples. All unlabeled samples will be labeled in the first iteration",
            ))
        while remaining > 0 and (not self.max_iter or self.n_iter_ < self.max_iter.value()):
            self.n_iter_ += 1
            self._fit_labeled(X)
            var indices = List[Int]()
            for i in range(len(y)):
                if not self.transduction_[i]:
                    indices.append(i)
            var query = self._rows(X, indices)
            var probabilities = self._base_probabilities(rebind[Self.Input](query))
            validate_probability_shape(probabilities, remaining, len(self.classes_))
            var confidence = List[Float64]()
            var predicted = List[Int]()
            var order = List[Int]()
            for i in range(remaining):
                var best = 0
                for j in range(len(self.classes_)):
                    var value = probabilities.unsafe_get(i * Int(probabilities.strides[0]) + j * Int(probabilities.strides[1]))
                    if not isfinite(value) or value < 0 or value > 1:
                        raise Error("ValueError: estimator probabilities must be finite and in [0, 1]")
                    if value > probabilities.unsafe_get(i * Int(probabilities.strides[0]) + best * Int(probabilities.strides[1])):
                        best = j
                predicted.append(best)
                confidence.append(probabilities.unsafe_get(i * Int(probabilities.strides[0]) + best * Int(probabilities.strides[1])))
                order.append(i)
            if self.criterion == "k_best" and self.k_best < remaining:
                for i in range(self.k_best):
                    for j in range(i + 1, remaining):
                        if confidence[order[j]] > confidence[order[i]] or (confidence[order[j]] == confidence[order[i]] and order[j] < order[i]):
                            var temp = order[i]
                            order[i] = order[j]
                            order[j] = temp
            var added = 0
            var threshold = (
                self._probability_threshold(self.threshold)
                if self.criterion == "threshold" else self.threshold
            )
            for rank in range(remaining):
                var index = order[rank]
                var selected = confidence[index] > threshold if self.criterion == "threshold" else rank < self.k_best
                if selected:
                    self.transduction_[indices[index]] = self.classes_[predicted[index]].copy()
                    self.labeled_iter_[indices[index]] = self.n_iter_
                    added += 1
            remaining -= added
            if added == 0:
                self.termination_condition_ = "no_change"
                break
            if self.verbose:
                print(String("End of iteration {}, added {} new labels.").format(self.n_iter_, added))
        if self.max_iter and self.n_iter_ == self.max_iter.value():
            self.termination_condition_ = "max_iter"
        if remaining == 0:
            self.termination_condition_ = "all_labeled"
        self._fit_labeled(X)
        self.fit_warnings = fit_warnings^
        self.feature_names_in_ = None
        self._fitted = True

    def _require_fitted(self) raises:
        if not self._fitted:
            raise not_fitted_error[Self]()

    def _check(self, X: Self.Input) raises:
        self._require_fitted()
        ref features = rebind[Self._DenseInput](X)
        if features.ndim == 2:
            check_array_shape[Self](features.shape[0], features.shape[1])
        validate_features(features, features.shape[0] if features.ndim == 2 else 0)
        check_n_features[Self](features.shape[1], self.n_features_in_)

    def has_predict_proba(self) raises -> Bool:
        """Use the fitted adapter's capabilities once fitted."""
        if self._fitted:
            return self.estimator_.value().has_predict_proba()
        if self.estimator:
            return self.estimator.value().has_predict_proba()
        return False

    def _base_probabilities(self, X: Self.Input) raises -> NDArray[DType.float64]:
        ref estimator = self.estimator_.value()
        if not estimator.has_predict_proba():
            raise Error("ValueError: fitted estimator does not expose predict_proba")
        return estimator.predict_proba(X)

    def _probability_threshold(self, threshold: Float64) -> Float64:
        return self.estimator_.value().probability_threshold(threshold)

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        self._check(X)
        var probabilities = self._base_probabilities(X)
        validate_probability_shape(probabilities, rebind[Self._DenseInput](X).shape[0], len(self.classes_))
        return probabilities^

    def predict(self, X: Self.Input) raises -> List[Self.Label] where conforms_to(Self.E, PredictingEstimatorAdapter):
        self._check(X)
        return self.estimator_.value().predict(X)

    def get_metadata_routing(self) -> FitScoreMetadataRequest where conforms_to(
        Self.E, ScoreWeightEstimatorAdapter
    ):
        var request = (
            self.estimator.value().score_weight_request()
            if self.estimator else SampleWeightRequest()
        )
        return FitScoreMetadataRequest(fit=SampleWeightRequest(), score=request^)

    def _score(
        self, X: Self.Input, y: List[Self.Label], sample_weight: Optional[Self._DenseInput],
    ) raises -> Float64 where conforms_to(Self.E, ScoringEstimatorAdapter):
        ref fitted = self.estimator_.value()
        comptime if conforms_to(Self.E, DirectScoreWeightEstimatorAdapter):
            return fitted.score_with_weights(
                X, y, rebind[Optional[Self.Input]](sample_weight)
            )
        else:
            if sample_weight:
                raise Error("ValueError: self-training score does not support sample_weight")
            return fitted.score(X, y)

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where conforms_to(Self.E, ScoringEstimatorAdapter):
        return self._score_target(
            X, y, rebind[Optional[Self._DenseInput]](sample_weight)
        )

    def _score_target(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self._DenseInput],
    ) raises -> Float64 where conforms_to(Self.E, ScoringEstimatorAdapter):
        self._check(X)
        comptime if Self.integer_sentinel:
            return self._score(X, rebind[List[Self.Label]](y), sample_weight)
        else:
            var labels = List[Self.Label](capacity=len(y))
            for label in rebind[List[Optional[Self.Label]]](y):
                if not label:
                    raise Error("ValueError: self-training score requires a label for every row")
                labels.append(label.value().copy())
            return self._score(X, labels, sample_weight)

    def score(
        self, X: Self.Input, y: Self.Target, *, metadata: Dict[String, Self.SampleWeight],
    ) raises -> Float64 where conforms_to(Self.E, ScoreWeightEstimatorAdapter):
        if len(metadata) == 0:
            return self._score_target(X, y, None)
        self._require_fitted()
        if len(metadata) == 1:
            var weights = self.get_metadata_routing().score.route(
                rebind[Dict[String, Self._DenseInput]](metadata)
            )
            if weights:
                return self._score_target(X, y, weights)
        raise Error("TypeError: SelfTrainingClassifier.score got unexpected metadata keys")

    def score(
        self, X: Self.Input, y: List[Self.Label], sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where not Self.integer_sentinel and conforms_to(Self.E, ScoringEstimatorAdapter):
        self._check(X)
        return self._score(X, y, rebind[Optional[Self._DenseInput]](sample_weight))

    def has_predict_log_proba(self) raises -> Bool where conforms_to(Self.E, LogProbabilityEstimatorAdapter):
        """Use the fitted adapter's log-probability capability once fitted."""
        if self._fitted:
            return self.estimator_.value().has_predict_log_proba()
        if self.estimator:
            return self.estimator.value().has_predict_log_proba()
        return False

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64] where conforms_to(Self.E, LogProbabilityEstimatorAdapter):
        self._check(X)
        ref estimator = self.estimator_.value()
        if not estimator.has_predict_log_proba():
            raise Error("ValueError: fitted estimator does not expose predict_log_proba")
        return estimator.predict_log_proba(X)

    def decision_function(self, X: Self.Input) raises -> NDArray[DType.float64] where conforms_to(Self.E, DecisionEstimatorAdapter):
        self._check(X)
        return self.estimator_.value().decision_function(X)

    def _named_input[input_dtype: DType](self, X: ColumnTable[input_dtype]) raises -> NDArray[input_dtype]:
        comptime assert input_dtype == Self.dtype, "table dtype must match the adapter input"
        self._require_fitted()
        check_feature_names(X.schema().names.copy(), self.feature_names_in_)
        return X._numeric_input()

    def predict_proba[input_dtype: DType](self, X: ColumnTable[input_dtype]) raises -> Self.Probabilities:
        return self.predict_proba(rebind[Self.Input](self._named_input(X)))

    def predict[input_dtype: DType](self, X: ColumnTable[input_dtype]) raises -> Self.Prediction where conforms_to(Self.E, PredictingEstimatorAdapter):
        return self.predict(rebind[Self.Input](self._named_input(X)))

    def score[input_dtype: DType](
        self, X: ColumnTable[input_dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where conforms_to(Self.E, ScoringEstimatorAdapter):
        return self.score(rebind[Self.Input](self._named_input(X)), y, sample_weight)

    def score[input_dtype: DType](
        self, X: ColumnTable[input_dtype], y: Self.Target, *, metadata: Dict[String, Self.SampleWeight],
    ) raises -> Float64 where conforms_to(Self.E, ScoreWeightEstimatorAdapter):
        return self.score(rebind[Self.Input](self._named_input(X)), y, metadata=metadata)

    def score[input_dtype: DType](
        self, X: ColumnTable[input_dtype], y: List[Self.Label], sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where not Self.integer_sentinel and conforms_to(Self.E, ScoringEstimatorAdapter):
        return self.score(rebind[Self.Input](self._named_input(X)), y, sample_weight)

    def predict_log_proba[input_dtype: DType](self, X: ColumnTable[input_dtype]) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityEstimatorAdapter):
        return self.predict_log_proba(rebind[Self.Input](self._named_input(X)))

    def decision_function[input_dtype: DType](self, X: ColumnTable[input_dtype]) raises -> Self.Decision where conforms_to(Self.E, DecisionEstimatorAdapter):
        return self.decision_function(rebind[Self.Input](self._named_input(X)))
