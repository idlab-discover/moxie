# Adapted from scikit-learn; SPDX-License-Identifier: BSD-3-Clause
"""Serial typed grid/random search, shared candidate evaluation and refitting."""
from moxie.utils.validation import InputFeatureCount, check_consistent_length, not_fitted_error
from moxie.base import (
    SampleWeightEstimator,
    TargetEstimator,
    TransformEstimator,
    BaseEstimator, ClassifierClasses, ClassifierMixin, DecisionFunction, InputEstimator,
    InverseTransformer, LogProbabilityPredictor, NumericClassifierClasses,
    Predictor, ProbabilityAvailability, ProbabilityPredictor, RegressorMixin, SampleScorer,
    SupervisedEstimator, SupervisedScorer, TransformerMixin, TransformOutputProvider, UnsupervisedScorer,
    WeightedSupervisedEstimator, clone,
)
from moxie.model_selection._base import CrossValidator, SearchEstimator
from moxie.model_selection._evaluation import EstimatorScore, ParameterAdapter, TypedScorer, _NamedScorer
from moxie.model_selection._validation import (
    DefaultCVAdapter, DenseUnsupervisedAdapter, PredictionAdapter, RoutedScoringAdapter,
    _NativePredictionAdapter,
    _RoutedMultimetricScoringAdapter, _TargetlessCallableScorer, _TargetlessScorerFunction,
    _collect_splits, _cross_validate, _resolve_cv_scorers, _scatter_prediction,
    _splitter_folds,
)
from moxie.model_selection._indices import IndexArray, IndexSplit, SplitCursor
from moxie.model_selection._split import KFold, SplitLabels, check_cv, select_rows
from moxie.model_selection._results import ScoreTable, FitStatus, ErrorPolicy, RefitSelector, validate_refit_index, require_refit
from moxie.model_selection._search_parameters import ParameterGrid, ParameterSampler, ParameterDomain, DiscreteDistribution
from moxie.model_selection._candidates import ParameterDistribution
from moxie.utils.extmath import sum_axis2d
from moxie.utils._random import RandomState
from numojo import NDArray, Shape, Item, array
from std.iter import downcast
from std.math import sqrt, isnan
from std.memory import bitcast
from std.time import perf_counter_ns
from std.utils import Variant


trait SearchScorer(TypedScorer, Copyable):
    pass


trait SearchAdapter(DefaultCVAdapter, ParameterAdapter, Copyable, Deinitable):
    """Extend CV with typed partial parameter application."""
    pass


trait _SearchTransformAdapter(SearchAdapter):
    """Transform adapter-native inputs using the refitted estimator."""

    comptime TransformResult: Movable
    comptime SelectedTransformResult: Movable

    def transform(
        self, estimator: Self.Scorer.Estimator, X: Self.Scorer.Input,
    ) raises -> Self.TransformResult:
        ...

    def transform_output(
        self, estimator: Self.Scorer.Estimator, X: Self.Scorer.Input,
    ) raises -> Self.SelectedTransformResult:
        ...


trait RoutedSearchScoringAdapter(SearchAdapter, RoutedScoringAdapter):
    """Resolve named metadata for post-fit scoring independently of fitting."""

    def route_score_metadata(
        self,
        estimator: Self.Scorer.Estimator,
        metadata: Dict[String, Self.ScoringMetadataValue],
        scoring: Optional[Self.Scorer],
    ) raises -> Self.Scorer.Metadata:
        ...


comptime _ParameterApplier[E: BaseEstimator, V: Copyable & Deinitable] = def(
    mut E, Dict[String, V]
) thin raises


struct DenseUnsupervisedSearchAdapter[
    E: UnsupervisedScorer & Deinitable,
    dtype: DType = DType.float64,
    V: Copyable & Deinitable = Float64,
](SearchAdapter):
    """Search ordinary dense sample rows with an estimator-specific parameter applier."""

    comptime _CV = DenseUnsupervisedAdapter[Self.E, Self.dtype]
    comptime Scorer = Self._CV.Scorer
    comptime Value = Self.V
    comptime X = NDArray[Self.dtype]

    var _cv: Self._CV
    var _apply_params: _ParameterApplier[Self.E, Self.V]

    def __init__(
        out self, apply_params: _ParameterApplier[Self.E, Self.V], *, n_splits: Int = 5,
    ):
        self._cv = Self._CV(n_splits)
        self._apply_params = apply_params

    def configure(self, mut estimator: Self.E, params: Dict[String, Self.V]) raises:
        self._apply_params(estimator, params)

    def n_samples(self, X: Self.X, y: NoneType) raises -> Int:
        return self._cv.n_samples(X, y)

    def input_rows(self, X: Self.X, rows: IndexArray, train: IndexArray) raises -> Self.X:
        return self._cv.input_rows(X, rows, train)

    def target_rows(self, y: NoneType, rows: IndexArray) raises -> NoneType:
        return self._cv.target_rows(y, rows)

    def metadata_rows(self, metadata: NoneType, rows: IndexArray) raises -> NoneType:
        return self._cv.metadata_rows(metadata, rows)

    def fit(self, mut estimator: Self.E, X: Self.X, y: NoneType, metadata: NoneType) raises:
        self._cv.fit(estimator, X, y, metadata)

    def default_scorer(self) raises -> Self.Scorer:
        return self._cv.default_scorer()

    def default_cv(self, X: Self.X, y: NoneType) raises -> List[IndexSplit]:
        return self._cv.default_cv(X, y)


comptime _IsDenseArray[P: AnyType] = (
    P == NDArray[DType.float32] or P == NDArray[DType.float64] or P == IndexArray
    or P == NDArray[DType.bool] or P == NDArray[DType.int32]
)
comptime _DenseArrayDType[P: AnyType] = (
    DType.float32 if P == NDArray[DType.float32] else
    DType.int32 if P == NDArray[DType.int32] else
    DType.int64 if P == IndexArray else
    DType.bool if P == NDArray[DType.bool] else DType.float64
)
comptime _DenseListLabel[P: AnyType] = (
    Scalar[DType.bool] if P == List[Scalar[DType.bool]] else
    Int if P == List[Int] else
    Int32 if P == List[Int32] else
    Int64 if P == List[Int64] else
    Float32 if P == List[Float32] else
    Float64 if P == List[Float64] else
    String if P == List[String] else NoneType
)


@fieldwise_init
struct _InputRows[X: Movable](ImplicitlyCopyable):
    var count: def(Self.X) thin raises -> Int
    var take: def(Self.X, IndexArray) thin raises -> Self.X


struct DenseSupervisedAdapter[
    E: SupervisedScorer & Deinitable,
    Y: Copyable & Deinitable = NDArray[DType.float64],
    dtype: DType = DType.float64,
    V: Copyable & Deinitable = Float64,
    weight_dtype: DType = dtype,
    S: TypedScorer & Copyable = EstimatorScore[
        E, downcast[E.Input, Movable & Deinitable], Y, NDArray[weight_dtype],
    ],
](
    SearchAdapter,
    _NativePredictionAdapter where conforms_to(E, Predictor),
):
    """Dense samples with array or list targets and optional weights."""

    comptime X = Self.S.Input
    comptime InputRows = _InputRows[Self.X]
    comptime Weight = NDArray[Self.weight_dtype]
    comptime Scorer = Self.S
    comptime Value = Self.V
    comptime Prediction = Self.E.Prediction if conforms_to(Self.E, Predictor) else NoneType
    comptime _IsArray = _IsDenseArray[Self.Y]
    comptime _ArrayDType = _DenseArrayDType[Self.Y]
    comptime _Label = _DenseListLabel[Self.Y]

    var _apply_params: Optional[_ParameterApplier[Self.E, Self.V]]
    var _classifier: Bool
    var _n_splits: Int
    var _scoring: Self.Scorer
    var _input_rows: Optional[Self.InputRows]

    def __init__(
        out self,
        apply_params: Optional[_ParameterApplier[Self.E, Self.V]] = None,
        *,
        classifier: Bool = conforms_to(Self.E, ClassifierMixin),
        n_splits: Int = 5,
        input_rows: Optional[Self.InputRows] = None,
    ) where conforms_to(Self.Scorer, Defaultable):
        self = Self(
            apply_params, classifier=classifier, n_splits=n_splits,
            input_rows=input_rows, scoring=Self.Scorer(),
        )

    def __init__(
        out self,
        apply_params: Optional[_ParameterApplier[Self.E, Self.V]] = None,
        *,
        classifier: Bool = conforms_to(Self.E, ClassifierMixin),
        n_splits: Int = 5,
        input_rows: Optional[Self.InputRows] = None,
        var scoring: Self.Scorer,
    ):
        comptime assert Self.Scorer.Estimator == Self.E, "Scorer must match the estimator"
        comptime assert Self.Scorer.Input == Self.E.Input, "Scorer must match the estimator input"
        comptime assert Self.Scorer.Target == Self.Y, "Scorer must match the target"
        comptime assert Self.Scorer.Metadata == Optional[Self.Weight], (
            "Scorer metadata must be an optional sample weight array"
        )
        comptime assert Self.Y == Self.E.Target, "Target must match the estimator"
        comptime assert Self.Weight == Self.E.SampleWeight, "Weight must match the estimator"
        comptime assert Self._IsArray or Self._Label != NoneType, (
            "Expected Boolean, Float32, Float64, Int32 or Int64 arrays, or Boolean,"
            " String, Int, Int32, Int64, Float32 or Float64 lists"
        )
        self._apply_params = apply_params
        self._classifier = classifier
        self._n_splits = n_splits
        self._scoring = scoring^
        self._input_rows = input_rows

    def n_samples(self, X: Self.Scorer.Input, y: Self.Scorer.Target) raises -> Int:
        var feature_rows: Int
        if self._input_rows:
            feature_rows = self._input_rows.value().count(X)
        else:
            comptime if Self.X != NDArray[Self.dtype]:
                raise Error("TypeError: non-array inputs require input_rows")
            else:
                ref features = rebind[NDArray[Self.dtype]](X)
                if features.ndim != 2:
                    raise Error("ValueError: dense CV expects a rank-two feature matrix")
                feature_rows = features.shape[0]
        var n: Int
        comptime if Self._IsArray:
            ref target = rebind[NDArray[Self._ArrayDType]](y)
            if target.ndim != 1 and target.ndim != 2:
                raise Error("ValueError: dense CV expects rank-one or rank-two targets")
            n = target.shape[0]
        else:
            n = len(rebind[List[Self._Label]](y))
        check_consistent_length(feature_rows, n)
        return n

    def input_rows(self, X: Self.Scorer.Input, rows: IndexArray, train: IndexArray) raises -> Self.Scorer.Input:
        if self._input_rows:
            return self._input_rows.value().take(X, rows)
        comptime if Self.X == NDArray[Self.dtype]:
            return rebind_var[Self.Scorer.Input](select_rows(rebind[NDArray[Self.dtype]](X), rows))
        else:
            raise Error("TypeError: non-array inputs require input_rows")

    def target_rows(self, y: Self.Scorer.Target, rows: IndexArray) raises -> Self.Scorer.Target:
        comptime if Self._IsArray:
            return rebind_var[Self.Scorer.Target](select_rows(rebind[NDArray[Self._ArrayDType]](y), rows))
        else:
            return rebind_var[Self.Scorer.Target](select_rows(rebind[List[Self._Label]](y), rows))

    def validate_metadata(self, metadata: Self.Scorer.Metadata, n_samples: Int) raises:
        ref sample_weight = rebind[Optional[Self.Weight]](metadata)
        if sample_weight:
            ref weights = sample_weight.value()
            if weights.ndim != 1 or weights.shape[0] != n_samples:
                raise Error("ValueError: sample weights require one value per sample")

    def metadata_rows(self, metadata: Self.Scorer.Metadata, rows: IndexArray) raises -> Self.Scorer.Metadata:
        var selected: Optional[Self.Weight] = None
        ref sample_weight = rebind[Optional[Self.Weight]](metadata)
        if sample_weight:
            selected = select_rows(sample_weight.value(), rows)
        return rebind_var[Self.Scorer.Metadata](selected^)

    def fit(
        self, mut estimator: Self.Scorer.Estimator, X: Self.Scorer.Input,
        y: Self.Scorer.Target, metadata: Self.Scorer.Metadata,
    ) raises:
        ref model = rebind[Self.E](estimator)
        ref sample_weight = rebind[Optional[Self.Weight]](metadata)
        if sample_weight:
            self.validate_metadata(metadata, self.n_samples(X, y))
            comptime if conforms_to(Self.E, WeightedSupervisedEstimator):
                comptime assert Self.Weight == Self.E.SampleWeight
                _ = model.fit(
                    rebind[Self.E.Input](X), rebind[Self.E.Target](y),
                    sample_weight=rebind[Self.E.SampleWeight](sample_weight.value()),
                )
            else:
                raise Error("ValueError: estimator does not support weighted fit")
        else:
            _ = model.fit(rebind[Self.E.Input](X), rebind[Self.E.Target](y))

    def configure(self, mut estimator: Self.Scorer.Estimator, params: Dict[String, Self.V]) raises:
        if self._apply_params:
            self._apply_params.value()(rebind[Self.E](estimator), params)
        elif len(params) != 0:
            raise Error("ValueError: nonempty parameters require an apply_params function")

    def predict(
        self, estimator: Self.Scorer.Estimator, X: Self.Scorer.Input,
    ) raises -> Self.Prediction where conforms_to(Self.E, Predictor):
        return rebind_var[Self.Prediction](
            rebind[Self.E](estimator).predict(rebind[Self.E.Input](X))
        )

    def scatter_prediction(
        self, mut output: Optional[Self.Prediction], predicted: Self.Prediction,
        rows: IndexArray, n: Int,
    ) raises where conforms_to(Self.E, Predictor):
        comptime if _IsDenseArray[Self.Prediction]:
            comptime Array = NDArray[_DenseArrayDType[Self.Prediction]]
            _scatter_prediction(
                rebind[Optional[Array]](output), rebind[Array](predicted), rows, n,
            )
        else:
            comptime Label = _DenseListLabel[Self.Prediction]
            comptime assert Label != NoneType, "Expected Boolean or numeric NDArray, or label List predictions"
            comptime Labels = List[Label]
            _scatter_prediction(
                rebind[Optional[Labels]](output), rebind[Labels](predicted), rows, n,
            )

    def default_scorer(self) -> Self.Scorer:
        return self._scoring.copy()

    def default_cv(self, X: Self.Scorer.Input, y: Self.Scorer.Target) raises -> List[IndexSplit]:
        var n = self.n_samples(X, y)
        if not self._classifier:
            return _collect_splits(KFold(self._n_splits).split(n))
        var labels = self._split_labels(rebind[Self.Y](y))
        return _collect_splits(
            check_cv(self._n_splits, labels, classifier=True).split(n, labels)
        )

    @staticmethod
    def _split_labels(y: Self.Y) raises -> SplitLabels:
        comptime if Self._IsArray:
            return SplitLabels._numeric(rebind[NDArray[Self._ArrayDType]](y))
        elif Self._Label == String:
            return SplitLabels(rebind[List[String]](y))
        elif Self._Label == Int:
            ref target = rebind[List[Int]](y)
            var labels = IndexArray(Shape(len(target)))
            for i in range(len(target)):
                labels[Item(i)] = Int64(target[i])
            return SplitLabels(labels)
        else:
            comptime dtype = (
                DType.bool if Self._Label == Scalar[DType.bool] else
                DType.float32 if Self._Label == Float32 else
                DType.int32 if Self._Label == Int32 else
                DType.int64 if Self._Label == Int64 else DType.float64
            )
            ref target = rebind[List[Scalar[dtype]]](y)
            return SplitLabels._numeric(array[dtype](target, [len(target)]))


@fieldwise_init
struct SearchResults[V: Copyable & Deinitable](Copyable, Movable):
    var params: List[Dict[String, Self.V]]
    var scores: ScoreTable
    var status: List[FitStatus]
    var mean_test_score: NDArray[DType.float64]
    var std_test_score: NDArray[DType.float64]
    var rank_test_score: NDArray[DType.int64]
    var mean_train_score: Optional[NDArray[DType.float64]]
    var std_train_score: Optional[NDArray[DType.float64]]
    var mean_fit_time: NDArray[DType.float64]
    var std_fit_time: NDArray[DType.float64]
    var mean_score_time: NDArray[DType.float64]
    var std_score_time: NDArray[DType.float64]

    def parameter(self, name: String) raises -> List[Optional[Self.V]]:
        """Missing conditional-grid parameters are None, never fabricated values."""
        var values = List[Optional[Self.V]]()
        for i in range(len(self.params)):
            if name in self.params[i]:
                values.append(self.params[i][name].copy())
            else:
                values.append(None)
        return values^

    def copy(self) -> Self:
        return Self(self.params.copy(), ScoreTable(self.scores.test_scores.copy(), self.scores.train_scores.copy(), self.scores.metric_names.copy()), self.status.copy(), self.mean_test_score.copy(), self.std_test_score.copy(), self.rank_test_score.copy(), self.mean_train_score.copy(), self.std_train_score.copy(), self.mean_fit_time.copy(), self.std_fit_time.copy(), self.mean_score_time.copy(), self.std_score_time.copy())


def _moments(values: NDArray[DType.float64]) raises -> Tuple[NDArray[DType.float64], NDArray[DType.float64]]:
    var means = sum_axis2d(values, 1)
    var residuals = NDArray[DType.float64](values.shape.copy())
    for i in range(values.shape[0]):
        means[Item(i)] = means[Item(i)] / Float64(values.shape[1])
        for j in range(values.shape[1]):
            var delta = values[Item(i, j)] - means[Item(i)]
            residuals[Item(i, j)] = delta * delta
    var deviations = sum_axis2d(residuals, 1)
    for i in range(values.shape[0]):
        deviations[Item(i)] = sqrt(deviations[Item(i)] / Float64(values.shape[1]))
    return (means^, deviations^)


def _summarize(scores: NDArray[DType.float64]) raises -> Tuple[NDArray[DType.float64], NDArray[DType.float64]]:
    var means = NDArray[DType.float64](Shape(scores.shape[0], scores.shape[2]))
    var deviations = NDArray[DType.float64](Shape(scores.shape[0], scores.shape[2]))
    var column = NDArray[DType.float64](Shape(scores.shape[0], scores.shape[1]))
    for m in range(scores.shape[2]):
        for c in range(scores.shape[0]):
            for f in range(scores.shape[1]):
                column[Item(c, f)] = scores[Item(c, f, m)]
        var moments = _moments(column)
        for c in range(scores.shape[0]):
            means[Item(c, m)] = moments[0][Item(c)]
            deviations[Item(c, m)] = moments[1][Item(c)]
    return (means^, deviations^)


def _rank_value(value: Float64, replacement: Float64) -> Float64:
    if isnan(value):
        return replacement
    # xpx.nan_to_num clips original infinities, but not the NaN fill value.
    var largest = bitcast[DType.float64](UInt64(0x7fefffffffffffff))
    return max(-largest, min(largest, value))


def _ranks(means: NDArray[DType.float64]) raises -> NDArray[DType.int64]:
    var ranks = NDArray[DType.int64](means.shape.copy())
    for m in range(means.shape[1]):
        var minimum = bitcast[DType.float64](UInt64(0x7ff0000000000000))
        var all_nan = True
        for c in range(means.shape[0]):
            var value = means[Item(c, m)]
            if not isnan(value):
                all_nan = False
                minimum = min(minimum, value)
        # Match sklearn's actual nanmin - 1 substitution, including +/- infinity.
        var replacement = minimum - 1
        for c in range(means.shape[0]):
            var value = _rank_value(means[Item(c, m)], replacement)
            var rank = 1
            if not all_nan:
                for j in range(means.shape[0]):
                    var other = _rank_value(means[Item(j, m)], replacement)
                    if other > value:
                        rank += 1
            ranks[Item(c, m)] = Int64(rank)
    return ranks^


trait SearchRefitPolicy(RefitSelector, Copyable, Deinitable):
    comptime Value: Copyable & Deinitable
    def __init__(out self):
        ...
    def enabled(self) -> Bool:
        return True
    def is_custom(self) -> Bool:
        return True
    def metric(self, names: List[String], multimetric: Bool) raises -> Int:
        return -1


struct SearchRefit[V: Copyable & Deinitable](SearchRefitPolicy):
    comptime Value = Self.V
    comptime Results = SearchResults[Self.V]
    """Native refit=True/False/name; custom policies implement SearchRefitPolicy."""
    var active: Bool
    var name: String
    def __init__(out self):
        self.active = True
        self.name = String()
    @implicit
    def __init__(out self, enabled: Bool):
        self.active = enabled
        self.name = String()
    @implicit
    def __init__(out self, name: String):
        self.active = True
        self.name = name.copy()
    def enabled(self) -> Bool:
        return self.active
    def is_custom(self) -> Bool:
        return False
    def metric(self, names: List[String], multimetric: Bool) raises -> Int:
        if not multimetric:
            return 0
        if not self.active:
            return -1
        for m in range(len(names)):
            if names[m] == self.name:
                return m
        raise Error("ValueError: multimetric refit requires a metric name, False, or a custom policy")
    def select(self, results: Self.Results) raises -> Int:
        var m = 0
        if self.name.byte_length() > 0:
            for i in range(len(results.scores.metric_names)):
                if results.scores.metric_names[i] == self.name:
                    m = i
        var best = 0
        for c in range(1, len(results.params)):
            if results.rank_test_score[Item(c, m)] < results.rank_test_score[Item(best, m)]:
                best = c
        return best


def _copy_splits(cv: Optional[List[IndexSplit]]) -> Optional[List[IndexSplit]]:
    if not cv:
        return None
    var result = List[IndexSplit]()
    for i in range(len(cv.value())):
        result.append(IndexSplit(cv.value()[i].train.copy(), cv.value()[i].test.copy()))
    return result^


def _copy_cv[CV: Movable & Deinitable](cv: Optional[CV]) -> Optional[CV]:
    comptime if CV == List[IndexSplit]:
        var copied = _copy_splits(rebind[Optional[List[IndexSplit]]](cv))
        return rebind_var[Optional[CV]](copied^)
    else:
        comptime assert conforms_to(CV, CrossValidator & Copyable), "cv must be a fold list or a copyable CrossValidator"
        return cv.copy()


def _split_without_metadata[C: CrossValidator, Y: Movable](
    cv: C, n_samples: Int, y: Y,
) raises -> List[IndexSplit] where C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Groups, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
    return _splitter_folds(cv, n_samples, y, None, None)


def _copy_scorers[S: TypedScorer](scorers: List[S]) -> List[S]:
    comptime if conforms_to(S, Copyable):
        return scorers.copy()
    else:
        comptime assert False, "SearchAdapter.Scorer must be copyable"


@fieldwise_init
struct SearchOptions[A: SearchAdapter, R: SearchRefitPolicy, CV: Movable & Deinitable = List[IndexSplit]](Copyable, Movable):
    var adapter: Self.A
    var scoring: List[Self.A.Scorer]
    var metric_names: List[String]
    var multimetric: Bool
    var explicit_scoring: Bool
    var cv: Optional[Self.CV]
    var refit: Self.R
    var return_train_score: Bool
    var error_score: ErrorPolicy

    def __init__(out self, *, copy: Self):
        self.adapter = copy.adapter.copy()
        self.scoring = _copy_scorers(copy.scoring)
        self.metric_names = copy.metric_names.copy()
        self.multimetric = copy.multimetric
        self.explicit_scoring = copy.explicit_scoring
        self.cv = _copy_cv(copy.cv)
        self.refit = copy.refit.copy()
        self.return_train_score = copy.return_train_score
        self.error_score = copy.error_score.copy()


def _options[A: SearchAdapter, R: SearchRefitPolicy, CV: Movable & Deinitable](adapter: A, scoring: Optional[List[A.Scorer]], metric_names: Optional[List[String]], cv: Optional[CV], refit: R, return_train_score: Bool, error_score: ErrorPolicy) raises -> SearchOptions[A, R, CV]:
    comptime assert conforms_to(A.Scorer, Copyable), "SearchAdapter.Scorer must be copyable"
    var scorers = List[A.Scorer]()
    if scoring:
        scorers = _copy_scorers(scoring.value())
    else:
        scorers.append(adapter.default_scorer())
    var names: List[String] = ["score"]
    if metric_names:
        names = metric_names.value().copy()
    return SearchOptions[A, R, CV](
        adapter.copy(), scorers^, names^, Bool(metric_names), Bool(scoring),
        _copy_cv(cv), refit.copy(), return_train_score, error_score.copy(),
    )


@fieldwise_init
struct SearchParams[A: SearchAdapter, S: Copyable & Deinitable, R: SearchRefitPolicy, CV: Movable & Deinitable = List[IndexSplit]](Copyable, Movable):
    var estimator: Self.A.Scorer.Estimator.Params
    var space: Self.S
    var options: SearchOptions[Self.A, Self.R, Self.CV]


struct _Search[A: SearchAdapter, R: SearchRefitPolicy, CV: Movable & Deinitable](Movable, Copyable where conforms_to(A.Scorer.Estimator, Copyable)):
    comptime E = Self.A.Scorer.Estimator
    comptime Prediction where conforms_to(Self.E, Predictor) = Self.E.Prediction
    comptime Transformed where conforms_to(Self.E, TransformerMixin) = Self.E.Transformed
    comptime TransformOutput where conforms_to(
        Self.E, TransformOutputProvider
    ) = Self.E.TransformOutput
    comptime SplitTarget = Self.CV.Target if conforms_to(Self.CV, CrossValidator) else NoneType
    comptime Groups = Self.CV.Groups if conforms_to(Self.CV, CrossValidator) else NoneType

    var estimator: Self.A.Scorer.Estimator
    var options: SearchOptions[Self.A, Self.R, Self.CV]
    var results: Optional[SearchResults[Self.A.Value]]
    var best_estimator: Optional[Self.A.Scorer.Estimator]
    var best_index: Optional[Int]
    var best_score: Optional[Float64]
    var best_params: Optional[Dict[String, Self.A.Value]]
    var refit_time: Optional[Float64]
    var n_splits: Int

    def __init__(out self, estimator: Self.A.Scorer.Estimator, options: SearchOptions[Self.A, Self.R, Self.CV]) raises:
        comptime assert Self.R.Results == SearchResults[Self.A.Value], "refit policy must consume this search result type"
        self.estimator = clone(estimator)
        self.options = options.copy()
        self.results = None
        self.best_estimator = None
        self.best_index = None
        self.best_score = None
        self.best_params = None
        self.refit_time = None
        self.n_splits = 0

    def reset(mut self):
        self.results = None
        self.best_estimator = None
        self.best_index = None
        self.best_score = None
        self.best_params = None
        self.refit_time = None
        self.n_splits = 0

    def check[Owner: AnyType](self) raises:
        """`check_is_fitted(search)` with the public search class as `Owner`."""
        if not self.results:
            raise not_fitted_error[Owner]()

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.A.Scorer.Estimator, ProbabilityPredictor):
        if not self.options.refit.enabled():
            return False
        comptime if conforms_to(Self.A.Scorer.Estimator, ProbabilityAvailability):
            if self.best_estimator:
                return self.best_estimator.value().has_predict_proba()
            return self.estimator.has_predict_proba()
        else:
            return True

    def check_refit[Owner: AnyType](self) raises:
        require_refit[Owner](self.options.refit.enabled(), Bool(self.best_estimator))

    def predict[Owner: AnyType](
        self, X: Self.A.Scorer.Input,
    ) raises -> Self.Prediction where conforms_to(Self.E, Predictor):
        self.check_refit[Owner]()
        ref estimator = self.best_estimator.value()
        comptime if Self.A.Scorer.Input != Self.E.Input and conforms_to(Self.A, PredictionAdapter):
            comptime assert Self.E.Prediction == NDArray[Self.A.PredictionDType], (
                "adapter prediction must match the estimator's prediction type"
            )
            return rebind_var[Self.E.Prediction](self.options.adapter.predict(estimator, X))
        else:
            comptime assert Self.A.Scorer.Input == Self.E.Input, (
                "search prediction requires matching input types or a PredictionAdapter"
            )
            return estimator.predict(rebind[Self.E.Input](X))

    def transform[Owner: AnyType](
        self, X: Self.A.Scorer.Input,
    ) raises -> Self.Transformed where conforms_to(Self.E, TransformerMixin):
        self.check_refit[Owner]()
        ref estimator = self.best_estimator.value()
        comptime if Self.A.Scorer.Input == Self.E.Input:
            return estimator.transform(rebind[Self.E.Input](X))
        elif conforms_to(Self.A, _SearchTransformAdapter):
            return rebind_var[Self.Transformed](self.options.adapter.transform(estimator, X))
        else:
            comptime assert False, "search transformation requires matching input types or a transform adapter"

    def transform_output[Owner: AnyType](
        self, X: Self.A.Scorer.Input,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, TransformOutputProvider):
        self.check_refit[Owner]()
        ref estimator = self.best_estimator.value()
        comptime if Self.A.Scorer.Input == Self.E.Input:
            return estimator.transform_output(rebind[Self.E.Input](X))
        elif conforms_to(Self.A, _SearchTransformAdapter):
            return rebind_var[Self.TransformOutput](
                self.options.adapter.transform_output(estimator, X)
            )
        else:
            comptime assert False, "selected search output requires matching input types or a transform adapter"

    def check_refit_attribute(self, name: String) raises:
        if not self.best_estimator:
            raise Error("AttributeError: " + name + " requires a successfully refitted estimator")

    comptime ScoringMetadataValue = (
        Self.A.ScoringMetadataValue if conforms_to(Self.A, RoutedScoringAdapter) else NoneType
    )

    def _routing_scorer(self, metric: Int) -> Optional[Self.A.Scorer]:
        comptime if conforms_to(Self.A.Scorer, Copyable):
            if self.options.explicit_scoring:
                return self.options.scoring[metric].copy()
        return None

    comptime SharedScoreMetadata = Tuple[Self.A.Scorer.Metadata, Self.A.Scorer.Metadata]
    comptime PerMetricMetadata = Tuple[Self.A.Scorer.Metadata, List[Self.A.Scorer.Metadata]]
    comptime RoutedFitMetadata = Variant[Self.SharedScoreMetadata, Self.PerMetricMetadata]

    def route_fit_metadata(
        self, metadata: Dict[String, Self.ScoringMetadataValue],
    ) raises -> Self.RoutedFitMetadata where conforms_to(Self.A, RoutedScoringAdapter):
        ref named = rebind[Dict[String, Self.A.ScoringMetadataValue]](metadata)
        comptime if (
            conforms_to(Self.A, _RoutedMultimetricScoringAdapter)
            and conforms_to(Self.A.Scorer.Metadata, Defaultable)
        ):
            if self.options.multimetric:
                return Self.RoutedFitMetadata(
                    self.options.adapter.route_multimetric_metadata(
                        self.estimator, named, self.options.scoring,
                    )
                )
        if self.options.multimetric or len(self.options.scoring) != 1:
            raise Error("ValueError: named search metadata requires a single scorer")
        var scorer = self._routing_scorer(0)
        return Self.RoutedFitMetadata(
            self.options.adapter.route_scoring_metadata(self.estimator, named, scorer),
        )

    def _score_metric_index[Owner: AnyType](self) raises -> Int:
        self.check_refit[Owner]()
        var metric = self.options.refit.metric(self.options.metric_names, self.options.multimetric)
        if not self.options.multimetric:
            return 0
        if metric < 0:
            raise Error("ValueError: custom multimetric refit has no selected scoring metric; use score_metric")
        return metric

    def score[Owner: AnyType](
        self, X: Self.A.Scorer.Input, y: Self.A.Scorer.Target,
        metadata: Self.A.Scorer.Metadata,
    ) raises -> Float64:
        var metric = self._score_metric_index[Owner]()
        return self.options.scoring[metric].score(self.best_estimator.value(), X, y, metadata)

    def score_with_routed_metadata[Owner: AnyType](
        self, X: Self.A.Scorer.Input, y: Self.A.Scorer.Target,
        metadata: Dict[String, Self.ScoringMetadataValue],
    ) raises -> Float64 where conforms_to(Self.A, RoutedSearchScoringAdapter):
        var metric = self._score_metric_index[Owner]()
        var scorer = self._routing_scorer(metric)
        ref named = rebind[Dict[String, Self.A.ScoringMetadataValue]](metadata)
        ref estimator = self.best_estimator.value()
        var weights = self.options.adapter.route_score_metadata(self.estimator, named, scorer)
        self.options.adapter.validate_metadata(weights, self.options.adapter.n_samples(X, y))
        return self.options.scoring[metric].score(estimator, X, y, weights)

    def _configured_folds(
        self, X: Self.A.Scorer.Input, y: Self.A.Scorer.Target,
    ) raises -> List[IndexSplit]:
        if self.options.cv:
            comptime if Self.CV == List[IndexSplit]:
                var stored = _copy_splits(rebind[Optional[List[IndexSplit]]](self.options.cv))
                return stored.take()
            elif conforms_to(Self.CV, CrossValidator):
                comptime if (
                    Self.CV.Input == Int and conforms_to(Self.CV.Input, Deinitable)
                    and conforms_to(Self.CV.Target, Deinitable)
                    and conforms_to(Self.CV.Groups, Deinitable)
                    and conforms_to(Self.CV.Splits, SplitCursor & Deinitable)
                ):
                    return _split_without_metadata(
                        self.options.cv.value(), self.options.adapter.n_samples(X, y), y,
                    )
                else:
                    comptime assert False, "cv must split an Int sample count into a SplitCursor"
        return self.options.adapter.default_cv(X, y)

    def splitter_folds(
        self, X: Self.A.Scorer.Input, y: Self.A.Scorer.Target,
        var split_target: Optional[Self.SplitTarget], groups: Optional[Self.Groups],
    ) raises -> List[IndexSplit] where conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        if not self.options.cv:
            raise Error("ValueError: groups and split_target require a configured splitter")
        comptime if (
            Self.CV.Input == Int and conforms_to(Self.CV.Input, Deinitable)
            and conforms_to(Self.CV.Target, Deinitable)
            and conforms_to(Self.CV.Splits, SplitCursor & Deinitable)
        ):
            return _splitter_folds(
                self.options.cv.value(), self.options.adapter.n_samples(X, y),
                y, rebind_var[Optional[Self.CV.Target]](split_target^),
                rebind[Optional[Self.CV.Groups]](groups),
            )
        else:
            comptime assert False, "cv must split an Int sample count into a SplitCursor"

    def fit(
        mut self, candidates: List[Dict[String, Self.A.Value]],
        X: Self.A.Scorer.Input, y: Self.A.Scorer.Target,
        fit_metadata: Self.A.Scorer.Metadata, score_metadata: Self.A.Scorer.Metadata,
        var cv: Optional[List[IndexSplit]],
        *, score_metadata_by_metric: List[Self.A.Scorer.Metadata] = [],
    ) raises:
        self.reset()
        var metric = self.options.refit.metric(self.options.metric_names, self.options.multimetric)
        if len(candidates) == 0:
            raise Error("ValueError: no search candidates")
        var splits: List[IndexSplit]
        if cv:
            splits = cv.take()
        else:
            splits = self._configured_folds(X, y)
        var nc = len(candidates)
        var nf = len(splits)
        var nm = len(self.options.scoring)
        if nf == 0 or nm == 0 or (not self.options.multimetric and nm != 1):
            raise Error("ValueError: nonempty CV and aligned named scorers required")
        var table = ScoreTable(NDArray[DType.float64](Shape(nc, nf, nm)), None, self.options.metric_names.copy())
        if self.options.return_train_score:
            table.train_scores = NDArray[DType.float64](Shape(nc, nf, nm))
        table.validate()
        var status = List[FitStatus]()
        var fit_times = NDArray[DType.float64](Shape(nc, nf))
        var score_times = NDArray[DType.float64](Shape(nc, nf))
        var failures = 0
        for c in range(nc):
            var configured = clone(self.estimator)
            self.options.adapter.configure(configured, candidates[c])
            var result = _cross_validate[Self.A](
                configured, X, y, self.options.adapter, self.options.scoring,
                self.options.metric_names, splits, fit_metadata, score_metadata,
                return_train_score=self.options.return_train_score,
                error_score=self.options.error_score, allow_all_failed=True,
                score_metadata_by_metric=score_metadata_by_metric,
            )
            for f in range(nf):
                failures += Int(result.status[f].failed)
                fit_times[Item(c, f)] = result.status[f].fit_time
                score_times[Item(c, f)] = result.status[f].score_time
                status.append(result.status[f].copy())
                for m in range(nm):
                    table.test_scores[Item(c, f, m)] = result.scores.test_scores[Item(0, f, m)]
                    if self.options.return_train_score:
                        table.train_scores.value()[Item(c, f, m)] = result.scores.train_scores.value()[Item(0, f, m)]
        if failures == nc * nf:
            raise Error("ValueError: all search fits failed")
        var test = _summarize(table.test_scores)
        var ranks = _ranks(test[0])
        var train_mean: Optional[NDArray[DType.float64]] = None
        var train_std: Optional[NDArray[DType.float64]] = None
        if table.train_scores:
            var train = _summarize(table.train_scores.value())
            train_mean = train[0].copy()
            train_std = train[1].copy()
        var ft = _moments(fit_times)
        var st = _moments(score_times)
        var result = SearchResults[Self.A.Value](candidates.copy(), table^, status^, test[0].copy(), test[1].copy(), ranks^, train_mean^, train_std^, ft[0].copy(), ft[1].copy(), st[0].copy(), st[1].copy())
        var best: Optional[Int] = None
        var score: Optional[Float64] = None
        var params: Optional[Dict[String, Self.A.Value]] = None
        var fitted: Optional[Self.A.Scorer.Estimator] = None
        var elapsed: Optional[Float64] = None
        if self.options.refit.enabled() or not self.options.multimetric:
            best = self.options.refit.select(rebind[Self.R.Results](result))
            validate_refit_index(best.value(), nc)
            params = candidates[best.value()].copy()
            if not self.options.refit.is_custom():
                score = result.mean_test_score[Item(best.value(), metric)]
        if self.options.refit.enabled():
            var model = clone(self.estimator)
            self.options.adapter.configure(model, params.value())
            var start = perf_counter_ns()
            # Deliberately outside numeric error handling: final refit always raises.
            self.options.adapter.fit(model, X, y, fit_metadata)
            elapsed = Float64(perf_counter_ns() - start) / 1.0e9
            fitted = model^
        # Commit only after successful refit; failed/repeated fits expose no stale state.
        self.results = result^
        self.best_index = best
        self.best_score = score
        self.best_params = params^
        self.best_estimator = fitted^
        self.refit_time = elapsed
        self.n_splits = nf


@fieldwise_init
struct RandomSearchSpace[D: ParameterDistribution & Copyable & Deinitable](Copyable, Movable):
    var domains: List[List[ParameterDomain[Self.D]]]
    var n_iter: Int
    var random_state: Optional[Int]


def _domains[D: ParameterDistribution & Copyable & Deinitable](grid: ParameterGrid[D.Value]) raises -> List[List[ParameterDomain[D]]]:
    var spaces = List[List[ParameterDomain[D]]]()
    for i in range(len(grid.param_grid)):
        var axes = List[ParameterDomain[D]]()
        for key in grid.param_grid[i].keys():
            axes.append(ParameterDomain[D](key.copy(), grid.param_grid[i][key]))
        spaces.append(axes^)
    return spaces^


comptime _ClassTarget[E: BaseEstimator] = (
    E.Target if conforms_to(E, ClassifierClasses) else NoneType
)


struct GridSearchCV[A: SearchAdapter, R: SearchRefitPolicy = SearchRefit[A.Value], CV: Movable & Deinitable = List[IndexSplit]](
    SearchEstimator, InputEstimator,
    Copyable where conforms_to(A.Scorer.Estimator, Copyable),
    TargetEstimator where conforms_to(A.Scorer.Metadata, Defaultable),
    SupervisedEstimator where conforms_to(A.Scorer.Metadata, Defaultable),
    SampleWeightEstimator where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, SampleWeightEstimator),
    SupervisedScorer where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, SupervisedScorer),
    ClassifierMixin where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, ClassifierMixin),
    ClassifierClasses where conforms_to(A.Scorer.Metadata, Defaultable)
        and conforms_to(A.Scorer.Estimator, ClassifierClasses)
        and A.Scorer.Target == _ClassTarget[A.Scorer.Estimator],
    NumericClassifierClasses where conforms_to(A.Scorer.Metadata, Defaultable)
        and conforms_to(A.Scorer.Estimator, NumericClassifierClasses)
        and A.Scorer.Target == _ClassTarget[A.Scorer.Estimator],
    InputFeatureCount where conforms_to(A.Scorer.Estimator, InputFeatureCount),
    RegressorMixin where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, RegressorMixin),
    Predictor where conforms_to(A.Scorer.Estimator, Predictor),
    ProbabilityPredictor where conforms_to(A.Scorer.Estimator, ProbabilityPredictor),
    ProbabilityAvailability where conforms_to(A.Scorer.Estimator, ProbabilityPredictor),
    LogProbabilityPredictor where conforms_to(A.Scorer.Estimator, LogProbabilityPredictor),
    DecisionFunction where conforms_to(A.Scorer.Estimator, DecisionFunction),
    TransformerMixin where conforms_to(A.Scorer.Estimator, TransformerMixin),
    SampleScorer where conforms_to(A.Scorer.Estimator, SampleScorer),
):
    comptime E = Self.A.Scorer.Estimator
    comptime Input = Self.A.Scorer.Input
    comptime Target = Self.A.Scorer.Target
    comptime Metadata = Self.A.Scorer.Metadata
    comptime ClassLabelDType where conforms_to(
        Self.E, NumericClassifierClasses
    ) = Self.E.ClassLabelDType
    comptime SplitTarget = Self._Core.SplitTarget
    comptime Groups = Self._Core.Groups
    comptime SampleWeight = Self.E.SampleWeight if conforms_to(Self.E, SupervisedScorer) else Int
    comptime Params = SearchParams[Self.A, ParameterGrid[Self.A.Value], Self.R, Self.CV]
    comptime Prediction where conforms_to(Self.E, Predictor) = Self.E.Prediction
    comptime Probabilities where conforms_to(Self.E, ProbabilityPredictor) = Self.E.Probabilities
    comptime Decision where conforms_to(Self.E, DecisionFunction) = Self.E.Decision
    comptime Transformed where conforms_to(Self.E, TransformerMixin) = Self.E.Transformed
    comptime TransformOutput where conforms_to(
        Self.E, TransformOutputProvider
    ) = Self.E.TransformOutput
    comptime InverseTransformed where conforms_to(Self.E, InverseTransformer) = Self.E.Input
    comptime SampleScores where conforms_to(Self.E, SampleScorer) = Self.E.SampleScores
    comptime ScoringMetadataValue = (
        Self.A.ScoringMetadataValue if conforms_to(Self.A, RoutedScoringAdapter) else NoneType
    )

    comptime _Core = _Search[Self.A, Self.R, Self.CV]
    var _core: Self._Core
    var _space: ParameterGrid[Self.A.Value]

    def __init__(out self, estimator: Self.E, param_grid: ParameterGrid[Self.A.Value], adapter: Self.A, *, scoring: Optional[List[Self.A.Scorer]] = None, metric_names: Optional[List[String]] = None, cv: Optional[Self.CV] = None, refit: Self.R = Self.R(), return_train_score: Bool = False, error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000)))) raises:
        self._core = _Search[Self.A, Self.R, Self.CV](estimator, _options[Self.A, Self.R, Self.CV](adapter, scoring, metric_names, cv, refit, return_train_score, error_score))
        self._space = param_grid.copy()

    def __init__(out self, estimator: Self.E, param_grid: Dict[String, List[Self.A.Value]], adapter: Self.A, *, scoring: Optional[List[Self.A.Scorer]] = None, metric_names: Optional[List[String]] = None, cv: Optional[Self.CV] = None, refit: Self.R = Self.R(), return_train_score: Bool = False, error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000)))) raises:
        self._core = _Search[Self.A, Self.R, Self.CV](estimator, _options[Self.A, Self.R, Self.CV](adapter, scoring, metric_names, cv, refit, return_train_score, error_score))
        self._space = ParameterGrid[Self.A.Value](param_grid)

    def __init__(out self, estimator: Self.E, param_grid: List[Dict[String, List[Self.A.Value]]], adapter: Self.A, *, scoring: Optional[List[Self.A.Scorer]] = None, metric_names: Optional[List[String]] = None, cv: Optional[Self.CV] = None, refit: Self.R = Self.R(), return_train_score: Bool = False, error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000)))) raises:
        self._core = _Search[Self.A, Self.R, Self.CV](estimator, _options[Self.A, Self.R, Self.CV](adapter, scoring, metric_names, cv, refit, return_train_score, error_score))
        self._space = ParameterGrid[Self.A.Value](param_grid)

    def __init__(
        out self, estimator: Self.E, param_grid: ParameterGrid[Self.A.Value], adapter: Self.A,
        *, scoring: String, var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(scoring)]
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: ParameterGrid[Self.A.Value], adapter: Self.A,
        *, scoring: _TargetlessScorerFunction[Self.E, Self.Input], var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _TargetlessCallableScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(Optional(scoring))]
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: ParameterGrid[Self.A.Value], adapter: Self.A,
        *, scoring: List[String], var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers = _resolve_cv_scorers[Self.A](scoring)
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^, metric_names=scoring.copy(),
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: Dict[String, List[Self.A.Value]], adapter: Self.A,
        *, scoring: String, var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(scoring)]
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: Dict[String, List[Self.A.Value]], adapter: Self.A,
        *, scoring: _TargetlessScorerFunction[Self.E, Self.Input], var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _TargetlessCallableScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(Optional(scoring))]
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: Dict[String, List[Self.A.Value]], adapter: Self.A,
        *, scoring: List[String], var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers = _resolve_cv_scorers[Self.A](scoring)
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^, metric_names=scoring.copy(),
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: List[Dict[String, List[Self.A.Value]]], adapter: Self.A,
        *, scoring: String, var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(scoring)]
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: List[Dict[String, List[Self.A.Value]]], adapter: Self.A,
        *, scoring: _TargetlessScorerFunction[Self.E, Self.Input], var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _TargetlessCallableScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(Optional(scoring))]
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_grid: List[Dict[String, List[Self.A.Value]]], adapter: Self.A,
        *, scoring: List[String], var cv: Optional[Self.CV] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers = _resolve_cv_scorers[Self.A](scoring)
        self = Self(
            estimator, param_grid, adapter, scoring=scorers^, metric_names=scoring.copy(),
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self._core.estimator.get_params(deep), self._space.copy(), self._core.options.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var estimator = clone(self._core.estimator)
        _ = estimator.set_params(params.estimator)
        self._core = _Search[Self.A, Self.R, Self.CV](estimator, params.options)
        self._space = params.space.copy()
        return self

    def set_params(mut self, *, param_grid: ParameterGrid[Self.A.Value]):
        self._core.reset()
        self._space = param_grid.copy()

    def __sklearn_clone__(self) raises -> Self:
        var copied = Self(self._core.estimator, self._space, self._core.options.adapter)
        copied._core.options = self._core.options.copy()
        return copied^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._core.results)

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input,
    ) raises -> ref[self] Self where Self.Target == NoneType and conforms_to(Self.Metadata, Defaultable):
        return self.fit(X, rebind_var[Self.Target](None))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self where conforms_to(Self.Metadata, Defaultable):
        return self.fit(X, y, Self.Metadata(), Self.Metadata())

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
    ) raises -> ref[self] Self where conforms_to(Self.Metadata, Defaultable) and conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        return self.fit(X, y, Self.Metadata(), Self.Metadata(), groups=groups, split_target=split_target^)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
    ) raises -> ref[self] Self:
        return self._fit(X, y, fit_metadata, score_metadata, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
        *, groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
    ) raises -> ref[self] Self where conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        self._core.reset()
        var splits = self._core.splitter_folds(X, y, split_target^, groups)
        return self._fit(X, y, fit_metadata, score_metadata, Optional(splits^))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue],
    ) raises -> ref[self] Self where conforms_to(Self.A, RoutedScoringAdapter):
        """Route named metadata to the estimator and its configured scorers."""
        self._core.reset()
        var routed = self._core.route_fit_metadata(metadata)
        return self._fit_routed(X, y, routed, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue],
        groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
    ) raises -> ref[self] Self where conforms_to(Self.A, RoutedScoringAdapter) and conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        self._core.reset()
        var routed = self._core.route_fit_metadata(metadata)
        var splits = self._core.splitter_folds(X, y, split_target^, groups)
        return self._fit_routed(X, y, routed, Optional(splits^))

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue], cv: C,
        var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where conforms_to(Self.A, RoutedScoringAdapter) and C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        self._core.reset()
        var routed = self._core.route_fit_metadata(metadata)
        var splits = _splitter_folds(
            cv, self._core.options.adapter.n_samples(X, y), y, split_target^, groups,
        )
        return self._fit_routed(X, y, routed, Optional(splits^))

    def _fit_routed[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        metadata: Self._Core.RoutedFitMetadata, var cv: Optional[List[IndexSplit]],
    ) raises -> ref[self] Self:
        comptime if conforms_to(Self.Metadata, Defaultable):
            if metadata.isa[Self._Core.PerMetricMetadata]():
                ref routed = metadata[Self._Core.PerMetricMetadata]
                return self._fit(
                    X, y, routed[0], Self.Metadata(), cv^, score_metadata_by_metric=routed[1],
                )
        ref routed = metadata[Self._Core.SharedScoreMetadata]
        return self._fit(X, y, routed[0], routed[1], cv^)

    def _fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
        var cv: Optional[List[IndexSplit]],
        *, score_metadata_by_metric: List[Self.Metadata] = [],
    ) raises -> ref[self] Self:
        self._core.reset()
        var cursor = ParameterGrid[Self.A.Value](self._space.param_grid)
        var candidates = List[Dict[String, Self.A.Value]]()
        while True:
            var candidate = cursor.next()
            if not candidate:
                break
            candidates.append(candidate.value().copy())
        self._core.fit(
            candidates, X, y, fit_metadata, score_metadata, cv^,
            score_metadata_by_metric=score_metadata_by_metric,
        )
        return self

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input,
        *, cv: C, var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where Self.Target == NoneType and conforms_to(Self.Metadata, Defaultable) and C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        return self.fit(X, rebind_var[Self.Target](None), cv=cv, split_target=split_target^, groups=groups)

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, cv: C, var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where conforms_to(Self.Metadata, Defaultable) and C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        return self.fit(
            X, y, Self.Metadata(), Self.Metadata(), cv=cv, split_target=split_target^, groups=groups,
        )

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
        *, cv: C, var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        self._core.reset()
        var splits = _splitter_folds(
            cv, self._core.options.adapter.n_samples(X, y), y, split_target^, groups,
        )
        return self._fit(X, y, fit_metadata, score_metadata, Optional(splits^))

    def cv_results_(self) raises -> SearchResults[Self.A.Value]:
        self._core.check[Self]()
        return self._core.results.value().copy()

    def best_index_(self) raises -> Int:
        self._core.check[Self]()
        if not self._core.best_index:
            raise Error("AttributeError: multimetric refit=False has no best index")
        return self._core.best_index.value()

    def best_params_(self) raises -> Dict[String, Self.A.Value]:
        _ = self.best_index_()
        return self._core.best_params.value().copy()

    def best_score_(self) raises -> Float64:
        self._core.check[Self]()
        if not self._core.best_score:
            raise Error("AttributeError: best_score_ unavailable for custom refit or multimetric refit=False")
        return self._core.best_score.value()

    def best_estimator_(ref self) raises -> ref[origin_of(self._core.best_estimator.value())] Self.E:
        self._core.check_refit[Self]()
        return self._core.best_estimator.value()

    def classes_(self) raises -> _ClassTarget[Self.E] where conforms_to(
        Self.E, ClassifierClasses
    ):
        """Return the refitted classifier's owned class labels in column order."""
        self._core.check_refit_attribute("classes_")
        return rebind_var[_ClassTarget[Self.E]](
            self._core.best_estimator.value().get_classes()
        )

    def get_classes(self) raises -> Self.Target where conforms_to(
        Self.E, ClassifierClasses
    ) and Self.Target == _ClassTarget[Self.E]:
        return rebind_var[Self.Target](self.classes_())

    def n_features_in_(self) raises -> Int where conforms_to(Self.E, InputFeatureCount):
        """Return the refitted estimator's learned input width."""
        self._core.check_refit_attribute("n_features_in_")
        return self._core.best_estimator.value().get_n_features_in()

    def get_n_features_in(self) raises -> Int where conforms_to(Self.E, InputFeatureCount):
        return self.n_features_in_()

    def n_splits_(self) raises -> Int:
        self._core.check[Self]()
        return self._core.n_splits

    def multimetric_(self) raises -> Bool:
        self._core.check[Self]()
        return self._core.options.multimetric

    def scorer_(self) raises -> List[Self.A.Scorer]:
        self._core.check[Self]()
        return _copy_scorers(self._core.options.scoring)

    def refit_time_(self) raises -> Float64:
        self._core.check_refit[Self]()
        return self._core.refit_time.value()

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64 where conforms_to(Self.Metadata, Defaultable) and conforms_to(Self.E, SupervisedScorer):
        if sample_weight:
            raise Error("ValueError: search sample weights must be supplied through score(X, y, metadata=...)")
        return self._core.score[Self](X, y, Self.Metadata())

    def score(
        self, X: Self.Input, y: Self.Target, *, metadata: Self.Metadata,
    ) raises -> Float64 where (
        not conforms_to(Self.A, RoutedSearchScoringAdapter)
        or Self.Metadata != Dict[String, Self.ScoringMetadataValue]
    ):
        return self._core.score[Self](X, y, metadata)

    def score(
        self, X: Self.Input, y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue],
    ) raises -> Float64 where conforms_to(Self.A, RoutedSearchScoringAdapter):
        return self._core.score_with_routed_metadata[Self](X, y, metadata)

    def score_metric(self, name: String, X: Self.Input, y: Self.Target, metadata: Self.Metadata) raises -> Float64:
        self._core.check_refit[Self]()
        for m in range(len(self._core.options.metric_names)):
            if self._core.options.metric_names[m] == name:
                return self._core.options.scoring[m].score(self._core.best_estimator.value(), X, y, metadata)
        raise Error("ValueError: unknown metric name")

    def predict(self, X: Self.Input) raises -> Self.Prediction where conforms_to(Self.E, Predictor):
        return self._core.predict[Self](X)

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityPredictor):
        return self._core.has_predict_proba()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().predict_proba(rebind[Self.E.Input](X))

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityPredictor):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().predict_log_proba(rebind[Self.E.Input](X))

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().decision_function(rebind[Self.E.Input](X))

    def transform(self, X: Self.Input) raises -> Self.Transformed where conforms_to(Self.E, TransformerMixin):
        return self._core.transform[Self](X)

    def transform_output(
        self, X: Self.Input,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, TransformOutputProvider):
        """Return the refitted estimator's selected transform container."""
        return self._core.transform_output[Self](X)

    def score_samples(self, X: Self.Input) raises -> Self.SampleScores where conforms_to(Self.E, SampleScorer):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().score_samples(rebind[Self.E.Input](X))

    def inverse_transform(self, X: Self.Transformed) raises -> Self.InverseTransformed where conforms_to(Self.E, InverseTransformer):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().inverse_transform(X)


struct RandomizedSearchCV[A: SearchAdapter, D: ParameterDistribution & Copyable & Deinitable = DiscreteDistribution[A.Value], R: SearchRefitPolicy = SearchRefit[A.Value], CV: Movable & Deinitable = List[IndexSplit]](
    SearchEstimator, InputEstimator,
    Copyable where conforms_to(A.Scorer.Estimator, Copyable),
    TargetEstimator where conforms_to(A.Scorer.Metadata, Defaultable),
    SupervisedEstimator where conforms_to(A.Scorer.Metadata, Defaultable),
    SampleWeightEstimator where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, SampleWeightEstimator),
    SupervisedScorer where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, SupervisedScorer),
    ClassifierMixin where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, ClassifierMixin),
    ClassifierClasses where conforms_to(A.Scorer.Metadata, Defaultable)
        and conforms_to(A.Scorer.Estimator, ClassifierClasses)
        and A.Scorer.Target == _ClassTarget[A.Scorer.Estimator],
    NumericClassifierClasses where conforms_to(A.Scorer.Metadata, Defaultable)
        and conforms_to(A.Scorer.Estimator, NumericClassifierClasses)
        and A.Scorer.Target == _ClassTarget[A.Scorer.Estimator],
    InputFeatureCount where conforms_to(A.Scorer.Estimator, InputFeatureCount),
    RegressorMixin where conforms_to(A.Scorer.Metadata, Defaultable) and conforms_to(A.Scorer.Estimator, RegressorMixin),
    Predictor where conforms_to(A.Scorer.Estimator, Predictor),
    ProbabilityPredictor where conforms_to(A.Scorer.Estimator, ProbabilityPredictor),
    ProbabilityAvailability where conforms_to(A.Scorer.Estimator, ProbabilityPredictor),
    LogProbabilityPredictor where conforms_to(A.Scorer.Estimator, LogProbabilityPredictor),
    DecisionFunction where conforms_to(A.Scorer.Estimator, DecisionFunction),
    TransformerMixin where conforms_to(A.Scorer.Estimator, TransformerMixin),
    SampleScorer where conforms_to(A.Scorer.Estimator, SampleScorer),
):
    comptime E = Self.A.Scorer.Estimator
    comptime Input = Self.A.Scorer.Input
    comptime Target = Self.A.Scorer.Target
    comptime Metadata = Self.A.Scorer.Metadata
    comptime ClassLabelDType where conforms_to(
        Self.E, NumericClassifierClasses
    ) = Self.E.ClassLabelDType
    comptime SplitTarget = Self._Core.SplitTarget
    comptime Groups = Self._Core.Groups
    comptime SampleWeight = Self.E.SampleWeight if conforms_to(Self.E, SupervisedScorer) else Int
    comptime Params = SearchParams[Self.A, RandomSearchSpace[Self.D], Self.R, Self.CV]
    comptime Prediction where conforms_to(Self.E, Predictor) = Self.E.Prediction
    comptime Probabilities where conforms_to(Self.E, ProbabilityPredictor) = Self.E.Probabilities
    comptime Decision where conforms_to(Self.E, DecisionFunction) = Self.E.Decision
    comptime Transformed where conforms_to(Self.E, TransformerMixin) = Self.E.Transformed
    comptime TransformOutput where conforms_to(
        Self.E, TransformOutputProvider
    ) = Self.E.TransformOutput
    comptime InverseTransformed where conforms_to(Self.E, InverseTransformer) = Self.E.Input
    comptime SampleScores where conforms_to(Self.E, SampleScorer) = Self.E.SampleScores
    comptime ScoringMetadataValue = (
        Self.A.ScoringMetadataValue if conforms_to(Self.A, RoutedScoringAdapter) else NoneType
    )

    comptime _Core = _Search[Self.A, Self.R, Self.CV]
    var _core: Self._Core
    var _space: RandomSearchSpace[Self.D]

    def __init__(out self, estimator: Self.E, param_distributions: List[List[ParameterDomain[Self.D]]], adapter: Self.A, *, n_iter: Int = 10, random_state: Optional[Int] = None, scoring: Optional[List[Self.A.Scorer]] = None, metric_names: Optional[List[String]] = None, cv: Optional[Self.CV] = None, refit: Self.R = Self.R(), return_train_score: Bool = False, error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000)))) raises:
        comptime assert Self.D.Value == Self.A.Value, "distribution and adapter values must match"
        self._core = _Search[Self.A, Self.R, Self.CV](estimator, _options[Self.A, Self.R, Self.CV](adapter, scoring, metric_names, cv, refit, return_train_score, error_score))
        self._space = RandomSearchSpace[Self.D](param_distributions.copy(), n_iter, random_state)

    def __init__(out self, estimator: Self.E, param_distributions: ParameterGrid[Self.A.Value], adapter: Self.A, *, n_iter: Int = 10, random_state: Optional[Int] = None, scoring: Optional[List[Self.A.Scorer]] = None, metric_names: Optional[List[String]] = None, cv: Optional[Self.CV] = None, refit: Self.R = Self.R(), return_train_score: Bool = False, error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000)))) raises:
        comptime assert Self.D.Value == Self.A.Value, "distribution and adapter values must match"
        self._core = _Search[Self.A, Self.R, Self.CV](estimator, _options[Self.A, Self.R, Self.CV](adapter, scoring, metric_names, cv, refit, return_train_score, error_score))
        self._space = RandomSearchSpace[Self.D](_domains[Self.D](rebind[ParameterGrid[Self.D.Value]](param_distributions)), n_iter, random_state)

    def __init__(
        out self, estimator: Self.E, param_distributions: List[List[ParameterDomain[Self.D]]], adapter: Self.A,
        *, scoring: String, var cv: Optional[Self.CV] = None,
        n_iter: Int = 10, random_state: Optional[Int] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(scoring)]
        self = Self(
            estimator, param_distributions, adapter, scoring=scorers^,
            n_iter=n_iter, random_state=random_state,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_distributions: List[List[ParameterDomain[Self.D]]], adapter: Self.A,
        *, scoring: _TargetlessScorerFunction[Self.E, Self.Input], var cv: Optional[Self.CV] = None,
        n_iter: Int = 10, random_state: Optional[Int] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _TargetlessCallableScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(Optional(scoring))]
        self = Self(
            estimator, param_distributions, adapter, scoring=scorers^,
            n_iter=n_iter, random_state=random_state,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_distributions: List[List[ParameterDomain[Self.D]]], adapter: Self.A,
        *, scoring: List[String], var cv: Optional[Self.CV] = None,
        n_iter: Int = 10, random_state: Optional[Int] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers = _resolve_cv_scorers[Self.A](scoring)
        self = Self(
            estimator, param_distributions, adapter, scoring=scorers^, metric_names=scoring.copy(),
            n_iter=n_iter, random_state=random_state,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_distributions: ParameterGrid[Self.A.Value], adapter: Self.A,
        *, scoring: String, var cv: Optional[Self.CV] = None,
        n_iter: Int = 10, random_state: Optional[Int] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(scoring)]
        self = Self(
            estimator, param_distributions, adapter, scoring=scorers^,
            n_iter=n_iter, random_state=random_state,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_distributions: ParameterGrid[Self.A.Value], adapter: Self.A,
        *, scoring: _TargetlessScorerFunction[Self.E, Self.Input], var cv: Optional[Self.CV] = None,
        n_iter: Int = 10, random_state: Optional[Int] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _TargetlessCallableScorer):
        var scorers: List[Self.A.Scorer] = [Self.A.Scorer(Optional(scoring))]
        self = Self(
            estimator, param_distributions, adapter, scoring=scorers^,
            n_iter=n_iter, random_state=random_state,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def __init__(
        out self, estimator: Self.E, param_distributions: ParameterGrid[Self.A.Value], adapter: Self.A,
        *, scoring: List[String], var cv: Optional[Self.CV] = None,
        n_iter: Int = 10, random_state: Optional[Int] = None,
        refit: Self.R = Self.R(), return_train_score: Bool = False,
        error_score: ErrorPolicy = ErrorPolicy(False, bitcast[DType.float64](UInt64(0x7ff8000000000000))),
    ) raises where conforms_to(Self.A.Scorer, _NamedScorer):
        var scorers = _resolve_cv_scorers[Self.A](scoring)
        self = Self(
            estimator, param_distributions, adapter, scoring=scorers^, metric_names=scoring.copy(),
            n_iter=n_iter, random_state=random_state,
            cv=cv^, refit=refit, return_train_score=return_train_score, error_score=error_score,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self._core.estimator.get_params(deep), self._space.copy(), self._core.options.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var estimator = clone(self._core.estimator)
        _ = estimator.set_params(params.estimator)
        comptime assert Self.D.Value == Self.A.Value, "distribution and adapter values must match"
        self._core = _Search[Self.A, Self.R, Self.CV](estimator, params.options)
        self._space = params.space.copy()
        return self

    def set_params(mut self, *, n_iter: Int):
        self._core.reset()
        self._space.n_iter = n_iter

    def set_params(mut self, *, random_state: Optional[Int]):
        self._core.reset()
        self._space.random_state = random_state

    def set_params(mut self, *, param_distributions: List[List[ParameterDomain[Self.D]]]):
        self._core.reset()
        self._space.domains = param_distributions.copy()

    def __sklearn_clone__(self) raises -> Self:
        var copied = Self(self._core.estimator, self._space.domains, self._core.options.adapter, n_iter=self._space.n_iter, random_state=self._space.random_state)
        copied._core.options = self._core.options.copy()
        return copied^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._core.results)

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input,
    ) raises -> ref[self] Self where Self.Target == NoneType and conforms_to(Self.Metadata, Defaultable):
        return self.fit(X, rebind_var[Self.Target](None))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self where conforms_to(Self.Metadata, Defaultable):
        return self.fit(X, y, Self.Metadata(), Self.Metadata())

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
    ) raises -> ref[self] Self where conforms_to(Self.Metadata, Defaultable) and conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        return self.fit(X, y, Self.Metadata(), Self.Metadata(), groups=groups, split_target=split_target^)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
    ) raises -> ref[self] Self:
        return self._fit(X, y, fit_metadata, score_metadata, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
        *, groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
    ) raises -> ref[self] Self where conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        self._core.reset()
        var splits = self._core.splitter_folds(X, y, split_target^, groups)
        return self._fit(X, y, fit_metadata, score_metadata, Optional(splits^))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue],
    ) raises -> ref[self] Self where conforms_to(Self.A, RoutedScoringAdapter):
        """Route named metadata to the estimator and its configured scorers."""
        self._core.reset()
        var routed = self._core.route_fit_metadata(metadata)
        return self._fit_routed(X, y, routed, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue],
        groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
    ) raises -> ref[self] Self where conforms_to(Self.A, RoutedScoringAdapter) and conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        self._core.reset()
        var routed = self._core.route_fit_metadata(metadata)
        var splits = self._core.splitter_folds(X, y, split_target^, groups)
        return self._fit_routed(X, y, routed, Optional(splits^))

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue], cv: C,
        var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where conforms_to(Self.A, RoutedScoringAdapter) and C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        self._core.reset()
        var routed = self._core.route_fit_metadata(metadata)
        var splits = _splitter_folds(
            cv, self._core.options.adapter.n_samples(X, y), y, split_target^, groups,
        )
        return self._fit_routed(X, y, routed, Optional(splits^))

    def _fit_routed[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        metadata: Self._Core.RoutedFitMetadata, var cv: Optional[List[IndexSplit]],
    ) raises -> ref[self] Self:
        comptime if conforms_to(Self.Metadata, Defaultable):
            if metadata.isa[Self._Core.PerMetricMetadata]():
                ref routed = metadata[Self._Core.PerMetricMetadata]
                return self._fit(
                    X, y, routed[0], Self.Metadata(), cv^, score_metadata_by_metric=routed[1],
                )
        ref routed = metadata[Self._Core.SharedScoreMetadata]
        return self._fit(X, y, routed[0], routed[1], cv^)

    def _fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
        var cv: Optional[List[IndexSplit]],
        *, score_metadata_by_metric: List[Self.Metadata] = [],
    ) raises -> ref[self] Self:
        self._core.reset()
        var cursor = ParameterSampler[Self.D](self._space.domains, self._space.n_iter, random_state=self._space.random_state)
        var candidates = List[Dict[String, Self.A.Value]]()
        while True:
            var candidate = cursor.next()
            if not candidate:
                break
            candidates.append(rebind[Dict[String, Self.A.Value]](candidate.value()).copy())
        self._core.fit(
            candidates, X, y, fit_metadata, score_metadata, cv^,
            score_metadata_by_metric=score_metadata_by_metric,
        )
        return self

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input,
        *, cv: C, var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where Self.Target == NoneType and conforms_to(Self.Metadata, Defaultable) and C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        return self.fit(X, rebind_var[Self.Target](None), cv=cv, split_target=split_target^, groups=groups)

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, cv: C, var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where conforms_to(Self.Metadata, Defaultable) and C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        return self.fit(
            X, y, Self.Metadata(), Self.Metadata(), cv=cv, split_target=split_target^, groups=groups,
        )

    def fit[C: CrossValidator, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata,
        *, cv: C, var split_target: Optional[C.Target] = None, groups: Optional[C.Groups] = None,
    ) raises -> ref[self] Self where C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        self._core.reset()
        var splits = _splitter_folds(
            cv, self._core.options.adapter.n_samples(X, y), y, split_target^, groups,
        )
        return self._fit(X, y, fit_metadata, score_metadata, Optional(splits^))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata, mut rng: RandomState,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(X, y, fit_metadata, score_metadata, rng, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata, mut rng: RandomState,
        *, groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
    ) raises -> ref[self] Self where conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable):
        self._core.reset()
        var splits = self._core.splitter_folds(X, y, split_target^, groups)
        return self._fit_with_rng(X, y, fit_metadata, score_metadata, rng, Optional(splits^))

    def _fit_with_rng[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        fit_metadata: Self.Metadata, score_metadata: Self.Metadata, mut rng: RandomState,
        var cv: Optional[List[IndexSplit]],
    ) raises -> ref[self] Self:
        self._core.reset()
        if self._space.random_state:
            raise Error("ValueError: use either the configured seed or an application-owned RNG")
        var cursor = ParameterSampler[Self.D](self._space.domains, self._space.n_iter, rng)
        var candidates = List[Dict[String, Self.A.Value]]()
        while True:
            var candidate = cursor.next()
            if not candidate:
                break
            candidates.append(rebind[Dict[String, Self.A.Value]](candidate.value()).copy())
        self._core.fit(candidates, X, y, fit_metadata, score_metadata, cv^)
        return self

    def cv_results_(self) raises -> SearchResults[Self.A.Value]:
        self._core.check[Self]()
        return self._core.results.value().copy()

    def best_index_(self) raises -> Int:
        self._core.check[Self]()
        if not self._core.best_index:
            raise Error("AttributeError: multimetric refit=False has no best index")
        return self._core.best_index.value()

    def best_params_(self) raises -> Dict[String, Self.A.Value]:
        _ = self.best_index_()
        return self._core.best_params.value().copy()

    def best_score_(self) raises -> Float64:
        self._core.check[Self]()
        if not self._core.best_score:
            raise Error("AttributeError: best_score_ unavailable for custom refit or multimetric refit=False")
        return self._core.best_score.value()

    def best_estimator_(ref self) raises -> ref[origin_of(self._core.best_estimator.value())] Self.E:
        self._core.check_refit[Self]()
        return self._core.best_estimator.value()

    def classes_(self) raises -> _ClassTarget[Self.E] where conforms_to(
        Self.E, ClassifierClasses
    ):
        """Return the refitted classifier's owned class labels in column order."""
        self._core.check_refit_attribute("classes_")
        return rebind_var[_ClassTarget[Self.E]](
            self._core.best_estimator.value().get_classes()
        )

    def get_classes(self) raises -> Self.Target where conforms_to(
        Self.E, ClassifierClasses
    ) and Self.Target == _ClassTarget[Self.E]:
        return rebind_var[Self.Target](self.classes_())

    def n_features_in_(self) raises -> Int where conforms_to(Self.E, InputFeatureCount):
        """Return the refitted estimator's learned input width."""
        self._core.check_refit_attribute("n_features_in_")
        return self._core.best_estimator.value().get_n_features_in()

    def get_n_features_in(self) raises -> Int where conforms_to(Self.E, InputFeatureCount):
        return self.n_features_in_()

    def n_splits_(self) raises -> Int:
        self._core.check[Self]()
        return self._core.n_splits

    def multimetric_(self) raises -> Bool:
        self._core.check[Self]()
        return self._core.options.multimetric

    def scorer_(self) raises -> List[Self.A.Scorer]:
        self._core.check[Self]()
        return _copy_scorers(self._core.options.scoring)

    def refit_time_(self) raises -> Float64:
        self._core.check_refit[Self]()
        return self._core.refit_time.value()

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64 where conforms_to(Self.Metadata, Defaultable) and conforms_to(Self.E, SupervisedScorer):
        if sample_weight:
            raise Error("ValueError: search sample weights must be supplied through score(X, y, metadata=...)")
        return self._core.score[Self](X, y, Self.Metadata())

    def score(
        self, X: Self.Input, y: Self.Target, *, metadata: Self.Metadata,
    ) raises -> Float64 where (
        not conforms_to(Self.A, RoutedSearchScoringAdapter)
        or Self.Metadata != Dict[String, Self.ScoringMetadataValue]
    ):
        return self._core.score[Self](X, y, metadata)

    def score(
        self, X: Self.Input, y: Self.Target,
        *, metadata: Dict[String, Self.ScoringMetadataValue],
    ) raises -> Float64 where conforms_to(Self.A, RoutedSearchScoringAdapter):
        return self._core.score_with_routed_metadata[Self](X, y, metadata)

    def score_metric(self, name: String, X: Self.Input, y: Self.Target, metadata: Self.Metadata) raises -> Float64:
        self._core.check_refit[Self]()
        for m in range(len(self._core.options.metric_names)):
            if self._core.options.metric_names[m] == name:
                return self._core.options.scoring[m].score(self._core.best_estimator.value(), X, y, metadata)
        raise Error("ValueError: unknown metric name")

    def predict(self, X: Self.Input) raises -> Self.Prediction where conforms_to(Self.E, Predictor):
        return self._core.predict[Self](X)

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityPredictor):
        return self._core.has_predict_proba()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().predict_proba(rebind[Self.E.Input](X))

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityPredictor):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().predict_log_proba(rebind[Self.E.Input](X))

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().decision_function(rebind[Self.E.Input](X))

    def transform(self, X: Self.Input) raises -> Self.Transformed where conforms_to(Self.E, TransformerMixin):
        return self._core.transform[Self](X)

    def transform_output(
        self, X: Self.Input,
    ) raises -> Self.TransformOutput where conforms_to(Self.E, TransformOutputProvider):
        """Return the refitted estimator's selected transform container."""
        return self._core.transform_output[Self](X)

    def score_samples(self, X: Self.Input) raises -> Self.SampleScores where conforms_to(Self.E, SampleScorer):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().score_samples(rebind[Self.E.Input](X))

    def inverse_transform(self, X: Self.Transformed) raises -> Self.InverseTransformed where conforms_to(Self.E, InverseTransformer):
        self._core.check_refit[Self]()
        comptime assert Self.Input == Self.E.Input
        return self._core.best_estimator.value().inverse_transform(X)
