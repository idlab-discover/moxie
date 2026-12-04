# SPDX-License-Identifier: BSD-3-Clause
"""Dense calibration support for model selection."""

from std.collections import Set
from std.utils import Variant
from numojo import Item, NDArray
from moxie.utils.multiclass import StringTarget, encode_column
from moxie.naive_bayes._dense import NumericDomain
from moxie.base import ClassifierClasses, SupervisedScorer
from moxie.metadata_routing import (
    FitGroupsWeightRouter,
    FitScoreMetadataRequestProvider,
    SampleWeightRequest,
    SampleWeightUpdate,
)
from moxie.calibration._algorithms import Array
from moxie.calibration._cv import (
    CalibratedClassifierParams,
    CalibratedClassifierCV,
    CalibratedNumericClassifierCV,
    CalibratedStringClassifierCV,
    _widen_features,
)
from moxie.calibration._estimator import CalibrationEstimator
from moxie.model_selection import (
    IndexArray,
    IndexSplit,
    PredictionAdapter,
    RoutedPredictionAdapter,
    RoutedSearchScoringAdapter,
    RoutedStringPredictionAdapter,
    SearchAdapter,
    SplitLabels,
    StringPredictionAdapter,
    StratifiedKFold,
    TypedScorer,
    select_rows,
)
from moxie.model_selection._validation import _RoutedMultimetricScoringAdapter


comptime _Weights = Dict[String, Array]
comptime CalibrationSearchValue = Variant[String, Bool, Int, type_of(None)]


def _configure[E: CalibrationEstimator](
    mut configuration: CalibratedClassifierParams[E],
    params: Dict[String, CalibrationSearchValue],
) raises:
    for key in params:
        ref value = params[key]
        if key == "method" and value.isa[String]():
            configuration.method = value[String].copy()
        elif key == "ensemble" and value.isa[Bool]():
            configuration.ensemble = value[Bool]
        elif key == "ensemble" and value.isa[String]():
            configuration.ensemble = value[String].copy()
        elif key == "cv" and value.isa[Int]():
            configuration.cv = value[Int]
        elif key == "cv" and value.isa[type_of(None)]():
            configuration.cv = None
        elif key == "n_jobs" and value.isa[Int]():
            configuration.n_jobs = value[Int]
        elif key == "n_jobs" and value.isa[type_of(None)]():
            configuration.n_jobs = None
        else:
            raise Error("ValueError: unsupported calibration search parameter or value type: " + key)


struct _CalibratedAccuracy[
    E: SupervisedScorer & FitScoreMetadataRequestProvider & Deinitable,
    Y: Movable & Deinitable,
    feature_dtype: DType,
](TypedScorer, Copyable, Defaultable):
    comptime Estimator = Self.E
    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = Self.Y
    comptime Metadata = _Weights

    var _score_request: Optional[SampleWeightRequest]

    def set_score_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate,
    ) raises -> ref[self] Self:
        """Give this scorer a request independent of the calibrator's score."""
        var request = SampleWeightRequest()
        if self._score_request:
            request = self._score_request.value().copy()
        request.set(sample_weight)
        self._score_request = request^
        return self

    def _request(self, estimator: Self.Estimator) -> SampleWeightRequest:
        if self._score_request:
            return self._score_request.value().copy()
        var requests = estimator.get_metadata_routing()
        return requests.score.copy()

    def score(
        self, estimator: Self.Estimator, X: Self.Input, y: Self.Target, metadata: Self.Metadata,
    ) raises -> Float64:
        var weight = self._request(estimator).route(metadata)
        if len(metadata) != Int(Bool(weight)):
            raise Error("TypeError: unexpected cross-validation score metadata")
        comptime assert Self.Estimator.Input == Array and Self.Estimator.SampleWeight == Array
        comptime assert Self.Estimator.Target == Self.Y
        ref target = rebind[Self.Estimator.Target](y)
        ref sample_weight = rebind[Optional[Self.Estimator.SampleWeight]](weight)
        comptime if Self.feature_dtype == DType.float32:
            var wide = _widen_features(rebind[NDArray[DType.float32]](X))
            return estimator.score(rebind[Self.Estimator.Input](wide), target, sample_weight)
        else:
            comptime assert Self.feature_dtype == DType.float64
            return estimator.score(rebind[Self.Estimator.Input](X), target, sample_weight)


def _select_weights(metadata: _Weights, rows: IndexArray) raises -> _Weights:
    var selected = _Weights()
    for key in metadata:
        selected[key] = select_rows(metadata[key], rows)
    return selected^


def _validate_weights(metadata: _Weights, n_samples: Int) raises:
    for key in metadata:
        ref weight = metadata[key]
        if weight.ndim != 1 or weight.size != n_samples:
            raise Error("ValueError: inconsistent cross-validation sample weights for " + key)


def _check_requests(
    requests: List[SampleWeightRequest], metadata: _Weights,
) raises:
    var accepted = Set[String]()
    var unset = False
    for request in requests:
        var name = request.requested_name()
        if name:
            accepted.add(name.take())
        elif "sample_weight" in metadata and request.value().isa[NoneType]():
            unset = True
    for key in metadata:
        if key not in accepted and not (unset and key == "sample_weight"):
            raise Error("TypeError: cross-validation got unexpected metadata: " + key)
    if unset:
        raise Error("UnsetMetadataPassedError: sample_weight was not requested")


def _score_request[
    E: SupervisedScorer & FitScoreMetadataRequestProvider & Deinitable,
    Y: Movable & Deinitable,
    feature_dtype: DType,
](
    estimator: E, scoring: Optional[_CalibratedAccuracy[E, Y, feature_dtype]],
) -> SampleWeightRequest:
    if scoring:
        return scoring.value()._request(estimator)
    return _CalibratedAccuracy[E, Y, feature_dtype]()._request(estimator)


def _select_requested_weights(
    requests: List[SampleWeightRequest], metadata: _Weights,
) raises -> _Weights:
    var selected = _Weights()
    for request in requests:
        var name = request.requested_name()
        if name and name.value() in metadata and name.value() not in selected:
            selected[name.value()] = metadata[name.value()].copy()
    return selected^


def _route_multimetric[
    E: SupervisedScorer & FitScoreMetadataRequestProvider & Deinitable,
    Y: Movable & Deinitable,
    feature_dtype: DType,
](
    estimator: E, fit_requests: List[SampleWeightRequest],
    scorers: List[_CalibratedAccuracy[E, Y, feature_dtype]], metadata: _Weights,
) raises -> Tuple[_Weights, List[_Weights]]:
    var all_requests = fit_requests.copy()
    for scorer in scorers:
        all_requests.append(scorer._request(estimator))
    _check_requests(all_requests, metadata)

    var fit = _select_requested_weights(fit_requests, metadata)
    var scores = List[_Weights](capacity=len(scorers))
    for index in range(len(fit_requests), len(all_requests)):
        scores.append(_select_requested_weights([all_requests[index].copy()], metadata))
    return (fit^, scores^)


def _route_scoring(
    fit_requests: List[SampleWeightRequest], score_request: SampleWeightRequest, metadata: _Weights,
) raises -> Tuple[_Weights, _Weights]:
    var all_requests = fit_requests.copy()
    all_requests.append(score_request.copy())
    _check_requests(all_requests, metadata)
    return (
        _select_requested_weights(fit_requests, metadata),
        _select_requested_weights([score_request.copy()], metadata),
    )


def _stratified_folds(n: Int, var labels: IndexArray) raises -> List[IndexSplit]:
    var cv = StratifiedKFold()
    var cursor = cv.split(n, labels^)
    var folds = List[IndexSplit](capacity=cv.n_splits)
    for _ in range(cv.n_splits):
        var split = cursor.next()
        folds.append(split.take())
    return folds^


def _label_rows[dtype: DType](y: NDArray[dtype]) raises -> Int:
    if y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1):
        raise Error("ValueError: expected a feature matrix and one label per row")
    return y.shape[0]


struct CalibratedCVAdapter[E: CalibrationEstimator, feature_dtype: DType = DType.float64](
    RoutedSearchScoringAdapter, RoutedPredictionAdapter, _RoutedMultimetricScoringAdapter,
):
    """Route named fit and score weights for Float64 labels."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Scorer = _CalibratedAccuracy[
        CalibratedClassifierCV[Self.E], Array, Self.feature_dtype,
    ]
    comptime Value = CalibrationSearchValue
    comptime PredictionDType = DType.float64
    comptime FitMetadataValue = Array
    comptime ScoringMetadataValue = Array

    def __init__(out self):
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), (
            "Calibration CV requires Float32 or Float64 features"
        )

    def __init__(out self, estimator: Self.Scorer.Estimator):
        """Infer the calibration adapter type from the estimator."""
        self = Self()

    def __init__(out self, estimator: Self.Scorer.Estimator, X: NDArray[Self.feature_dtype]):
        """Infer the adapter type and feature dtype without storing the array."""
        self = Self()

    def configure(
        self, mut estimator: Self.Scorer.Estimator, params: Dict[String, Self.Value],
    ) raises:
        if len(params):
            var configuration = estimator.get_params()
            _configure(configuration, params)
            _ = estimator.set_params(configuration)

    def n_samples(self, X: Self.Input, y: Array) raises -> Int:
        var count = _label_rows(y)
        if X.ndim != 2 or X.shape[0] != count:
            raise Error("ValueError: expected a feature matrix and one label per row")
        return count

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        return select_rows(X, rows)

    def target_rows(self, y: Array, rows: IndexArray) raises -> Array:
        _ = _label_rows(y)
        return select_rows(y, rows)

    def metadata_rows(
        self, metadata: Self.Scorer.Metadata, rows: IndexArray,
    ) raises -> Self.Scorer.Metadata:
        return _select_weights(metadata, rows)

    def validate_metadata(self, metadata: _Weights, n_samples: Int) raises:
        _validate_weights(metadata, n_samples)

    def route_fit_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights,
    ) raises -> _Weights:
        _check_requests(estimator.get_fit_weight_requests(), metadata)
        return metadata.copy()

    def route_score_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights,
        scoring: Optional[Self.Scorer],
    ) raises -> _Weights:
        _check_requests([_score_request(estimator, scoring)], metadata)
        return metadata.copy()

    def route_scoring_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights,
        scoring: Optional[Self.Scorer],
    ) raises -> Tuple[_Weights, _Weights]:
        return _route_scoring(
            estimator.get_fit_weight_requests(), _score_request(estimator, scoring), metadata,
        )

    def route_multimetric_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights, scorers: List[Self.Scorer],
    ) raises -> Tuple[_Weights, List[_Weights]]:
        return _route_multimetric(estimator, estimator.get_fit_weight_requests(), scorers, metadata)

    def fit(
        self, mut estimator: Self.Scorer.Estimator, X: Self.Input, y: Array,
        metadata: Self.Scorer.Metadata,
    ) raises:
        _check_requests(estimator.get_fit_weight_requests(), metadata)
        comptime if Self.feature_dtype == DType.float32:
            estimator.fit_with_routed_weights(
                _widen_features(rebind[NDArray[DType.float32]](X)), y, metadata,
            )
        else:
            estimator.fit_with_routed_weights(rebind[Array](X), y, metadata)

    def predict(self, estimator: Self.Scorer.Estimator, X: Self.Input) raises -> Array:
        comptime if Self.feature_dtype == DType.float32:
            return estimator.predict(rebind[NDArray[DType.float32]](X))
        else:
            return estimator.predict(rebind[Array](X))

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def split_target(self, y: Array) raises -> IndexArray:
        """Encode vector or single-column labels for an explicit stratified splitter."""
        _ = _label_rows(y)
        return encode_column(y).index.inverse.copy()

    def default_cv(self, X: Self.Input, y: Array) raises -> List[IndexSplit]:
        return _stratified_folds(self.n_samples(X, y), self.split_target(y))


struct GroupedCalibrationMetadata(Copyable, Movable, Defaultable):
    """Row metadata for outer CV with a grouped inner calibrator."""

    var groups: Optional[SplitLabels]
    var weights: _Weights

    def __init__(out self):
        self = Self(groups=None)

    def __init__(out self, *, var groups: Optional[SplitLabels], var weights: _Weights = {}):
        self.groups = groups^
        self.weights = weights^

    def _validate(self, n_samples: Int) raises:
        _validate_weights(self.weights, n_samples)
        if self.groups:
            ref groups = self.groups.value()
            if len(groups) != n_samples:
                raise Error("ValueError: inconsistent cross-validation groups")
            _ = groups.group_codes()

    def _select_rows(self, rows: IndexArray) raises -> Self:
        var selected: Optional[SplitLabels] = None
        if self.groups:
            selected = SplitLabels(select_rows(self.groups.value().group_codes(), rows))
        return Self(groups=selected^, weights=_select_weights(self.weights, rows))


def _fit_grouped[E: FitGroupsWeightRouter, feature_dtype: DType](
    mut estimator: E, X: NDArray[feature_dtype], y: E.Target,
    metadata: GroupedCalibrationMetadata,
) raises:
    comptime assert E.Input == Array and E.FitMetadataWeight == Array and E.FitGroups == SplitLabels
    _check_requests(estimator.get_fit_weight_requests(), metadata.weights)
    ref weights = rebind[Dict[String, E.FitMetadataWeight]](metadata.weights)
    var groups = rebind_var[Optional[E.FitGroups]](metadata.groups.copy())
    comptime if feature_dtype == DType.float32:
        var wide = _widen_features(rebind[NDArray[DType.float32]](X))
        estimator.fit_with_routed_groups_and_weights(rebind[E.Input](wide), y, weights, groups=groups^)
    else:
        comptime assert feature_dtype == DType.float64
        estimator.fit_with_routed_groups_and_weights(rebind[E.Input](X), y, weights, groups=groups^)


struct _GroupedCalibrationAccuracy[
    E: SupervisedScorer & FitScoreMetadataRequestProvider & Deinitable,
    Y: Movable & Deinitable,
    feature_dtype: DType,
](TypedScorer, Copyable):
    comptime Estimator = Self.E
    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = Self.Y
    comptime Metadata = GroupedCalibrationMetadata

    def __init__(out self):
        pass

    def score(
        self, estimator: Self.Estimator, X: Self.Input, y: Self.Target, metadata: Self.Metadata,
    ) raises -> Float64:
        if metadata.groups:
            raise Error("TypeError: groups are fit metadata for calibration CV")
        return _CalibratedAccuracy[Self.Estimator, Self.Target, Self.feature_dtype]().score(
            estimator, X, y, metadata.weights,
        )


struct GroupedCalibratedCVAdapter[
    E: CalibrationEstimator, feature_dtype: DType = DType.float64,
](SearchAdapter, PredictionAdapter):
    """Slice inner calibration groups and fit weights on each outer training fold."""

    comptime _Dense = CalibratedCVAdapter[Self.E, Self.feature_dtype]
    comptime Input = Self._Dense.Input
    comptime Value = CalibrationSearchValue
    comptime Scorer = _GroupedCalibrationAccuracy[
        CalibratedClassifierCV[Self.E], Array, Self.feature_dtype,
    ]
    comptime PredictionDType = DType.float64

    def __init__(out self, estimator: Self.Scorer.Estimator):
        comptime assert Self.feature_dtype in (DType.float32, DType.float64)

    def __init__(out self, estimator: Self.Scorer.Estimator, X: Self.Input):
        self = Self(estimator)

    def configure(
        self, mut estimator: Self.Scorer.Estimator, params: Dict[String, Self.Value],
    ) raises:
        Self._Dense().configure(estimator, params)

    def n_samples(self, X: Self.Input, y: Array) raises -> Int:
        return Self._Dense().n_samples(X, y)

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        return Self._Dense().input_rows(X, rows, train)

    def target_rows(self, y: Array, rows: IndexArray) raises -> Array:
        return Self._Dense().target_rows(y, rows)

    def validate_metadata(self, metadata: GroupedCalibrationMetadata, n_samples: Int) raises:
        metadata._validate(n_samples)

    def metadata_rows(
        self, metadata: GroupedCalibrationMetadata, rows: IndexArray,
    ) raises -> GroupedCalibrationMetadata:
        return metadata._select_rows(rows)

    def fit(
        self, mut estimator: Self.Scorer.Estimator, X: Self.Input, y: Array,
        metadata: GroupedCalibrationMetadata,
    ) raises:
        _fit_grouped(estimator, X, y, metadata)

    def predict(self, estimator: Self.Scorer.Estimator, X: Self.Input) raises -> Array:
        return Self._Dense().predict(estimator, X)

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def split_target(self, y: Array) raises -> IndexArray:
        """Encode vector or single-column labels for an explicit splitter."""
        return Self._Dense().split_target(y)

    def default_cv(self, X: Self.Input, y: Array) raises -> List[IndexSplit]:
        return Self._Dense().default_cv(X, y)


struct CalibratedNumericCVAdapter[
    E: ClassifierClasses & Deinitable, label_dtype: DType = DType.int64,
    feature_dtype: DType = DType.float64,
](
    RoutedSearchScoringAdapter, RoutedPredictionAdapter, _RoutedMultimetricScoringAdapter,
):
    """Route CV weights for numeric array and list targets.

    Out-of-fold predictions use a rank-one array of the native label dtype.
    """

    comptime _Model = CalibratedNumericClassifierCV[Self.E, Self.label_dtype]
    comptime _BaseAdapter = Self._Model._Adapter
    comptime _Domain = Self._BaseAdapter._domain
    comptime Target = Self._Model.Target
    comptime Input = NDArray[Self.feature_dtype]
    comptime Scorer = _CalibratedAccuracy[Self._Model, Self.Target, Self.feature_dtype]
    comptime Value = CalibrationSearchValue
    comptime PredictionDType = Self.label_dtype
    comptime FitMetadataValue = Array
    comptime ScoringMetadataValue = Array
    comptime _LabelArray = NDArray[Self.label_dtype]

    def __init__(out self):
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), (
            "Calibration CV requires Float32 or Float64 features"
        )

    def __init__(out self, estimator: CalibratedNumericClassifierCV[Self.E, Self.label_dtype]):
        """Infer the classifier and label dtype from the calibrator."""
        self = Self()

    def __init__(out self, estimator: Self.Scorer.Estimator, X: NDArray[Self.feature_dtype]):
        """Infer the adapter type and feature dtype without storing the array."""
        self = Self()

    def configure(
        self, mut estimator: Self._Model, params: Dict[String, Self.Value],
    ) raises:
        if len(params):
            var configuration = estimator.get_params()
            _configure(configuration, params)
            _ = estimator.set_params(configuration)

    def n_samples(self, X: Self.Input, y: Self.Target) raises -> Int:
        var count = self._target_count(y)
        if X.ndim != 2 or X.shape[0] != count:
            raise Error("ValueError: expected a feature matrix and one label per row")
        return count

    def _target_count(self, y: Self.Target) raises -> Int:
        comptime if Self._Domain.supported:
            return len(rebind[List[Self._Domain.Label]](y))
        else:
            return _label_rows(rebind[Self._LabelArray](y))

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        return select_rows(X, rows)

    def target_rows(self, y: Self.Target, rows: IndexArray) raises -> Self.Target:
        comptime if Self._Domain.supported:
            return rebind_var[Self.Target](select_rows(rebind[List[Self._Domain.Label]](y), rows))
        else:
            ref labels = rebind[Self._LabelArray](y)
            _ = _label_rows(labels)
            return rebind_var[Self.Target](select_rows(labels, rows))

    def metadata_rows(self, metadata: _Weights, rows: IndexArray) raises -> _Weights:
        return _select_weights(metadata, rows)

    def validate_metadata(self, metadata: _Weights, n_samples: Int) raises:
        _validate_weights(metadata, n_samples)

    def route_fit_metadata(self, estimator: Self._Model, metadata: _Weights) raises -> _Weights:
        _check_requests(estimator.get_fit_weight_requests(), metadata)
        return metadata.copy()

    def route_score_metadata(
        self, estimator: Self._Model, metadata: _Weights,
        scoring: Optional[Self.Scorer],
    ) raises -> _Weights:
        _check_requests([_score_request(estimator, scoring)], metadata)
        return metadata.copy()

    def route_scoring_metadata(
        self, estimator: Self._Model, metadata: _Weights, scoring: Optional[Self.Scorer],
    ) raises -> Tuple[_Weights, _Weights]:
        return _route_scoring(
            estimator.get_fit_weight_requests(), _score_request(estimator, scoring), metadata,
        )

    def route_multimetric_metadata(
        self, estimator: Self._Model, metadata: _Weights, scorers: List[Self.Scorer],
    ) raises -> Tuple[_Weights, List[_Weights]]:
        return _route_multimetric(estimator, estimator.get_fit_weight_requests(), scorers, metadata)

    def fit(self, mut estimator: Self._Model, X: Self.Input, y: Self.Target, metadata: _Weights) raises:
        _check_requests(estimator.get_fit_weight_requests(), metadata)
        comptime if Self.feature_dtype == DType.float32:
            estimator.fit_with_routed_weights(
                _widen_features(rebind[NDArray[DType.float32]](X)), y, metadata,
            )
        else:
            estimator.fit_with_routed_weights(rebind[Array](X), y, metadata)

    def _list_array(self, labels: Self.Target) raises -> Self._LabelArray:
        return rebind_var[Self._LabelArray](
            Self._BaseAdapter._list_as_array(rebind[List[Self._Domain.Label]](labels))
        )

    def predict(self, estimator: Self._Model, X: Self.Input) raises -> Self._LabelArray:
        var labels: Self.Target
        comptime if Self.feature_dtype == DType.float32:
            labels = estimator.predict(rebind[NDArray[DType.float32]](X))
        else:
            labels = estimator.predict(rebind[Array](X))
        comptime if Self._Domain.supported:
            return self._list_array(labels)
        else:
            return rebind_var[Self._LabelArray](labels^)

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def split_target(self, y: Self.Target) raises -> IndexArray:
        """Encode list, vector or single-column labels for an explicit stratified splitter."""
        comptime if Self._Domain.supported:
            var labels = self._list_array(y)
            var domain = NumericDomain[Self.label_dtype].from_classes(labels)
            return domain.encoding.index.inverse.copy()
        else:
            ref labels = rebind[Self._LabelArray](y)
            var domain = NumericDomain[Self.label_dtype].from_classes(labels)
            return domain.encoding.index.inverse.copy()

    def default_cv(self, X: Self.Input, y: Self.Target) raises -> List[IndexSplit]:
        return _stratified_folds(self.n_samples(X, y), self.split_target(y))


struct CalibratedStringCVAdapter[
    E: ClassifierClasses & Deinitable, feature_dtype: DType = DType.float64,
](
    RoutedSearchScoringAdapter, RoutedStringPredictionAdapter, _RoutedMultimetricScoringAdapter,
):
    """Use native string labels throughout model selection."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Scorer = _CalibratedAccuracy[
        CalibratedStringClassifierCV[Self.E], StringTarget, Self.feature_dtype,
    ]
    comptime Value = CalibrationSearchValue
    comptime FitMetadataValue = Array
    comptime ScoringMetadataValue = Array

    def __init__(out self):
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), (
            "Calibration CV requires Float32 or Float64 features"
        )

    def __init__(out self, estimator: Self.Scorer.Estimator):
        """Infer the adapter type from the calibrator."""
        self = Self()

    def __init__(out self, estimator: Self.Scorer.Estimator, X: NDArray[Self.feature_dtype]):
        """Infer the adapter type and feature dtype without storing the array."""
        self = Self()

    def configure(
        self, mut estimator: Self.Scorer.Estimator, params: Dict[String, Self.Value],
    ) raises:
        if len(params):
            var configuration = estimator.get_params()
            _configure(configuration, params)
            _ = estimator.set_params(configuration)

    def n_samples(self, X: Self.Input, y: StringTarget) raises -> Int:
        if X.ndim != 2 or y.columns() != 1 or X.shape[0] != y.rows():
            raise Error("ValueError: expected a feature matrix and one label per row")
        return y.rows()

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        return select_rows(X, rows)

    def target_rows(self, y: StringTarget, rows: IndexArray) raises -> StringTarget:
        if y.columns() != 1:
            raise Error("ValueError: expected a feature matrix and one label per row")
        var selected = List[String](capacity=rows.size)
        for i in range(rows.size):
            selected.append(y.get(Int(rows[Item(i)])))
        return StringTarget(selected)

    def metadata_rows(self, metadata: _Weights, rows: IndexArray) raises -> _Weights:
        return _select_weights(metadata, rows)

    def validate_metadata(self, metadata: _Weights, n_samples: Int) raises:
        _validate_weights(metadata, n_samples)

    def route_fit_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights,
    ) raises -> _Weights:
        _check_requests(estimator.get_fit_weight_requests(), metadata)
        return metadata.copy()

    def route_score_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights,
        scoring: Optional[Self.Scorer],
    ) raises -> _Weights:
        _check_requests([_score_request(estimator, scoring)], metadata)
        return metadata.copy()

    def route_scoring_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights,
        scoring: Optional[Self.Scorer],
    ) raises -> Tuple[_Weights, _Weights]:
        return _route_scoring(
            estimator.get_fit_weight_requests(), _score_request(estimator, scoring), metadata,
        )

    def route_multimetric_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: _Weights, scorers: List[Self.Scorer],
    ) raises -> Tuple[_Weights, List[_Weights]]:
        return _route_multimetric(estimator, estimator.get_fit_weight_requests(), scorers, metadata)

    def fit(
        self, mut estimator: Self.Scorer.Estimator, X: Self.Input, y: StringTarget,
        metadata: _Weights,
    ) raises:
        _check_requests(estimator.get_fit_weight_requests(), metadata)
        comptime if Self.feature_dtype == DType.float32:
            estimator.fit_with_routed_weights(
                _widen_features(rebind[NDArray[DType.float32]](X)), y, metadata,
            )
        else:
            estimator.fit_with_routed_weights(rebind[Array](X), y, metadata)

    def predict(self, estimator: Self.Scorer.Estimator, X: Self.Input) raises -> StringTarget:
        comptime if Self.feature_dtype == DType.float32:
            return estimator.predict(rebind[NDArray[DType.float32]](X))
        else:
            return estimator.predict(rebind[Array](X))

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def split_target(self, y: StringTarget) raises -> IndexArray:
        """Encode vector or single-column labels for an explicit stratified splitter."""
        if y.columns() != 1:
            raise Error("ValueError: expected a feature matrix and one label per row")
        return encode_column(y).index.inverse.copy()

    def default_cv(self, X: Self.Input, y: StringTarget) raises -> List[IndexSplit]:
        return _stratified_folds(self.n_samples(X, y), self.split_target(y))


struct GroupedCalibratedNumericCVAdapter[
    E: ClassifierClasses & Deinitable, label_dtype: DType = DType.int64,
    feature_dtype: DType = DType.float64,
](SearchAdapter, PredictionAdapter):
    """Pass inner calibration groups and weights through CV with native numeric labels."""

    comptime _Dense = CalibratedNumericCVAdapter[Self.E, Self.label_dtype, Self.feature_dtype]
    comptime _Model = CalibratedNumericClassifierCV[Self.E, Self.label_dtype]
    comptime Input = Self._Dense.Input
    comptime Value = CalibrationSearchValue
    comptime Target = Self._Dense.Target
    comptime Scorer = _GroupedCalibrationAccuracy[
        Self._Model, Self.Target, Self.feature_dtype,
    ]
    comptime PredictionDType = Self.label_dtype

    def __init__(out self, estimator: CalibratedNumericClassifierCV[Self.E, Self.label_dtype]):
        comptime assert Self.feature_dtype in (DType.float32, DType.float64)

    def __init__(out self, estimator: CalibratedNumericClassifierCV[Self.E, Self.label_dtype], X: Self.Input):
        self = Self(estimator)

    def configure(
        self, mut estimator: Self.Scorer.Estimator, params: Dict[String, Self.Value],
    ) raises:
        Self._Dense().configure(estimator, params)

    def n_samples(self, X: Self.Input, y: Self.Target) raises -> Int:
        return Self._Dense().n_samples(X, y)

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        return Self._Dense().input_rows(X, rows, train)

    def target_rows(self, y: Self.Target, rows: IndexArray) raises -> Self.Target:
        return Self._Dense().target_rows(y, rows)

    def validate_metadata(self, metadata: GroupedCalibrationMetadata, n_samples: Int) raises:
        metadata._validate(n_samples)

    def metadata_rows(
        self, metadata: GroupedCalibrationMetadata, rows: IndexArray,
    ) raises -> GroupedCalibrationMetadata:
        return metadata._select_rows(rows)

    def fit(
        self, mut estimator: Self._Model, X: Self.Input, y: Self.Target,
        metadata: GroupedCalibrationMetadata,
    ) raises:
        _fit_grouped(estimator, X, y, metadata)

    def predict(self, estimator: Self._Model, X: Self.Input) raises -> NDArray[Self.PredictionDType]:
        return Self._Dense().predict(estimator, X)

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def split_target(self, y: Self.Target) raises -> IndexArray:
        """Encode native labels for an explicit stratified splitter."""
        return Self._Dense().split_target(y)

    def default_cv(self, X: Self.Input, y: Self.Target) raises -> List[IndexSplit]:
        return Self._Dense().default_cv(X, y)


struct GroupedCalibratedStringCVAdapter[
    E: ClassifierClasses & Deinitable, feature_dtype: DType = DType.float64,
](SearchAdapter, StringPredictionAdapter):
    """Pass inner calibration groups and weights through CV with native string labels."""

    comptime _Dense = CalibratedStringCVAdapter[Self.E, Self.feature_dtype]
    comptime _Model = CalibratedStringClassifierCV[Self.E]
    comptime Input = Self._Dense.Input
    comptime Value = CalibrationSearchValue
    comptime Target = StringTarget
    comptime Scorer = _GroupedCalibrationAccuracy[
        Self._Model, Self.Target, Self.feature_dtype,
    ]

    def __init__(out self, estimator: CalibratedStringClassifierCV[Self.E]):
        comptime assert Self.feature_dtype in (DType.float32, DType.float64)

    def __init__(out self, estimator: CalibratedStringClassifierCV[Self.E], X: Self.Input):
        self = Self(estimator)

    def configure(
        self, mut estimator: Self.Scorer.Estimator, params: Dict[String, Self.Value],
    ) raises:
        Self._Dense().configure(estimator, params)

    def n_samples(self, X: Self.Input, y: Self.Target) raises -> Int:
        return Self._Dense().n_samples(X, y)

    def input_rows(self, X: Self.Input, rows: IndexArray, train: IndexArray) raises -> Self.Input:
        return Self._Dense().input_rows(X, rows, train)

    def target_rows(self, y: Self.Target, rows: IndexArray) raises -> Self.Target:
        return Self._Dense().target_rows(y, rows)

    def validate_metadata(self, metadata: GroupedCalibrationMetadata, n_samples: Int) raises:
        metadata._validate(n_samples)

    def metadata_rows(
        self, metadata: GroupedCalibrationMetadata, rows: IndexArray,
    ) raises -> GroupedCalibrationMetadata:
        return metadata._select_rows(rows)

    def fit(
        self, mut estimator: Self._Model, X: Self.Input, y: Self.Target,
        metadata: GroupedCalibrationMetadata,
    ) raises:
        _fit_grouped(estimator, X, y, metadata)

    def predict(self, estimator: Self._Model, X: Self.Input) raises -> StringTarget:
        return Self._Dense().predict(estimator, X)

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def split_target(self, y: Self.Target) raises -> IndexArray:
        """Encode native labels for an explicit stratified splitter."""
        return Self._Dense().split_target(y)

    def default_cv(self, X: Self.Input, y: Self.Target) raises -> List[IndexSplit]:
        return Self._Dense().default_cv(X, y)
