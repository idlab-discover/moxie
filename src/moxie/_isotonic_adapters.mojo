"""Typed model-selection integration for isotonic regression."""

from std.collections import Set
from std.utils import Variant

from moxie.isotonic import Increasing, IsotonicRegression, _column
from moxie.metadata_routing import SampleWeightRequest, SampleWeightUpdate
from moxie.metrics import NamedScorer
from moxie.model_selection import (
    IndexArray,
    IndexSplit,
    KFold,
    RoutedPredictionAdapter,
    RoutedSearchScoringAdapter,
    SearchScorer,
    select_rows,
)
from moxie.model_selection._evaluation import _NamedScorer
from moxie.model_selection._search import _SearchTransformAdapter
from moxie.model_selection._validation import _RoutedMultimetricScoringAdapter
from numojo import NDArray, array


comptime IsotonicSearchValue = Variant[Float64, Bool, String, NoneType]


@fieldwise_init
struct IsotonicRoutedMetadata[Weight: Copyable & Deinitable](Movable):
    """Resolved weights for the model-selection fit and score arguments."""

    var fit: Optional[Self.Weight]
    var score: Optional[Self.Weight]

    def _into_arguments(deinit self) -> Tuple[Optional[Self.Weight], Optional[Self.Weight]]:
        var fit = self.fit^
        var score = self.score^
        return (fit^, score^)


struct IsotonicScorer[
    dtype: DType = DType.float64,
    list_inputs: Bool = False,
    column_inputs: Bool = False,
](
    SearchScorer, _NamedScorer
):
    """Use estimator R² by default, or an explicitly named scorer."""

    comptime Estimator = IsotonicRegression[Self.dtype]
    comptime Vector = List[Scalar[Self.dtype]]
    comptime Dense = NDArray[Self.dtype]
    comptime Column = List[Self.Vector]
    comptime Target = Self.Vector if Self.list_inputs or Self.column_inputs else Self.Dense
    comptime Input = Self.Column if Self.column_inputs else Self.Target
    comptime Metadata = Optional[Self.Target]
    comptime _RegisteredScorer = NamedScorer[Self.Estimator, Self.dtype]

    var _named: Optional[Self._RegisteredScorer]
    var _score_request: Optional[SampleWeightRequest]

    def __init__(out self):
        self._named = None
        self._score_request = None

    def __init__(out self, name: String) raises:
        self._named = None if name == "r2" else Self._RegisteredScorer(name)
        self._score_request = None

    def set_score_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate,
    ) raises -> ref[self] Self:
        """Set the request used when this scorer is passed explicitly."""
        var request = SampleWeightRequest()
        request.set(sample_weight)
        self._score_request = request^
        return self

    def get_metadata_routing(self) -> Optional[SampleWeightRequest]:
        """Return an independently owned score request."""
        return self._score_request.copy()

    def score(
        self,
        estimator: Self.Estimator,
        X: Self.Input,
        y: Self.Target,
        metadata: Self.Metadata,
    ) raises -> Float64:
        if self._named:
            ref scorer = self._named.value()
            comptime if Self.list_inputs or Self.column_inputs:
                var features: Self.Dense
                comptime if Self.column_inputs:
                    var values = _column(rebind[Self.Column](X))
                    features = array(values, [len(values), 1])
                else:
                    ref values = rebind[Self.Vector](X)
                    features = array(values, [len(values)])
                ref target = rebind[Self.Vector](y)
                var weights: Optional[Self.Dense] = None
                ref list_weights = rebind[Optional[Self.Vector]](metadata)
                if list_weights:
                    ref values = list_weights.value()
                    weights = array(values, [len(values)])
                return scorer.score(
                    estimator, features,
                    array(target, [len(target)]), weights,
                )
            else:
                return scorer.score(
                    estimator, rebind[Self.Dense](X), rebind[Self.Dense](y),
                    rebind[Optional[Self.Dense]](metadata),
                )
        # The compiler does not narrow conditional associated types inside comptime if.
        comptime if Self.column_inputs:
            return estimator.score(
                rebind[Self.Column](X), rebind[Self.Vector](y),
                sample_weight=rebind[Optional[Self.Vector]](metadata),
            )
        elif Self.list_inputs:
            return estimator.score(
                rebind[Self.Vector](X), rebind[Self.Vector](y),
                sample_weight=rebind[Optional[Self.Vector]](metadata),
            )
        else:
            return estimator.score(
                rebind[Self.Dense](X), rebind[Self.Dense](y),
                sample_weight=rebind[Optional[Self.Dense]](metadata),
            )


struct IsotonicCVAdapter[
    dtype: DType = DType.float64,
    list_inputs: Bool = False,
    column_inputs: Bool = False,
](
    RoutedSearchScoringAdapter, RoutedPredictionAdapter, _RoutedMultimetricScoringAdapter,
    _SearchTransformAdapter,
):
    """Adapt isotonic data for cross-validation and typed parameter search."""

    comptime Scorer = IsotonicScorer[Self.dtype, Self.list_inputs, Self.column_inputs]
    comptime Value = IsotonicSearchValue
    comptime PredictionDType = Self.dtype
    comptime TransformResult = NDArray[Self.dtype]
    comptime SelectedTransformResult = Self.Scorer.Estimator.TransformOutput
    comptime FitMetadataValue = Self.Scorer.Target
    comptime ScoringMetadataValue = Self.Scorer.Target
    comptime _Vector = Self.Scorer.Vector
    comptime _Dense = Self.Scorer.Dense

    def __init__(out self):
        pass

    def route_fit_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: Dict[String, Self.FitMetadataValue]
    ) raises -> Self.Scorer.Metadata:
        """Resolve the training weights for cross_val_predict."""
        var requests = estimator.get_metadata_routing()
        ref request = requests.fit
        self._validate_weight_keys(request.copy(), None, metadata)
        return request.route(metadata)

    def route_metadata(
        self, estimator: Self.Scorer.Estimator, metadata: Dict[String, Self.Scorer.Target]
    ) raises -> IsotonicRoutedMetadata[Self.Scorer.Target]:
        """Resolve named weights for fitting and the estimator's default score."""
        var requests = estimator.get_metadata_routing()
        return self._route_metadata(requests.fit, requests.score.copy(), metadata)

    def route_metadata(
        self,
        estimator: Self.Scorer.Estimator,
        metadata: Dict[String, Self.Scorer.Target],
        *,
        scoring: Self.Scorer,
    ) raises -> IsotonicRoutedMetadata[Self.Scorer.Target]:
        """Resolve fit weights and the explicit scorer's own score weights."""
        return self._route_metadata(
            estimator.get_metadata_routing().fit, scoring.get_metadata_routing(), metadata,
        )

    def route_scoring_metadata(
        self,
        estimator: Self.Scorer.Estimator,
        metadata: Dict[String, Self.ScoringMetadataValue],
        scoring: Optional[Self.Scorer],
    ) raises -> Tuple[Self.Scorer.Metadata, Self.Scorer.Metadata]:
        if scoring:
            return self.route_metadata(estimator, metadata, scoring=scoring.value())._into_arguments()
        return self.route_metadata(estimator, metadata)._into_arguments()

    def route_multimetric_metadata(
        self,
        estimator: Self.Scorer.Estimator,
        metadata: Dict[String, Self.ScoringMetadataValue],
        scorers: List[Self.Scorer],
    ) raises -> Tuple[Self.Scorer.Metadata, List[Self.Scorer.Metadata]]:
        var fit = estimator.get_metadata_routing().fit.copy()
        var requests = List[Optional[SampleWeightRequest]](capacity=len(scorers) + 1)
        requests.append(fit.copy())
        for scorer in scorers:
            requests.append(scorer.get_metadata_routing())
        self._validate_requests(requests, metadata)
        var fit_weights = fit.route(metadata)
        var score_weights = List[Self.Scorer.Metadata](capacity=len(scorers))
        for metric in range(len(scorers)):
            ref request = requests[metric + 1]
            if request:
                score_weights.append(request.value().route(metadata))
            else:
                score_weights.append(None)
        return (fit_weights^, score_weights^)

    def route_score_metadata(
        self,
        estimator: Self.Scorer.Estimator,
        metadata: Dict[String, Self.ScoringMetadataValue],
        scoring: Optional[Self.Scorer],
    ) raises -> Self.Scorer.Metadata:
        var score_request = (
            scoring.value().get_metadata_routing()
            if scoring
            else Optional(estimator.get_metadata_routing().score.copy())
        )
        self._validate_weight_keys(None, score_request, metadata)
        if score_request:
            return score_request.value().route(metadata)
        return None

    def _route_metadata(
        self,
        fit_request: SampleWeightRequest,
        score_request: Optional[SampleWeightRequest],
        metadata: Dict[String, Self.Scorer.Target],
    ) raises -> IsotonicRoutedMetadata[Self.Scorer.Target]:
        self._validate_weight_keys(fit_request.copy(), score_request, metadata)
        var fit_weights = fit_request.route(metadata)
        var score_weights: Self.Scorer.Metadata = None
        if score_request:
            score_weights = score_request.value().route(metadata)
        return IsotonicRoutedMetadata(fit_weights^, score_weights^)

    def _validate_weight_keys(
        self,
        fit_request: Optional[SampleWeightRequest],
        score_request: Optional[SampleWeightRequest],
        metadata: Dict[String, Self.Scorer.Target],
    ) raises:
        self._validate_requests([fit_request.copy(), score_request.copy()], metadata)

    def _validate_requests(
        self,
        requests: List[Optional[SampleWeightRequest]],
        metadata: Dict[String, Self.Scorer.Target],
    ) raises:
        var names = Set[String]()
        for maybe_request in requests:
            if maybe_request:
                ref request = maybe_request.value()
                var name = request.requested_name()
                if name:
                    names.add(name.take())
                elif request.value().isa[NoneType]():
                    names.add("sample_weight")
        for key in metadata.keys():
            if key not in names:
                raise Error("TypeError: unexpected metadata " + key)

    def n_samples(self, X: Self.Scorer.Input, y: Self.Scorer.Target) raises -> Int:
        var n: Int
        var targets: Int
        comptime if Self.column_inputs:
            ref features = rebind[Self.Scorer.Column](X)
            for row in features:
                if len(row) != 1:
                    raise Error("ValueError: X should be a 1d array or 2d array with 1 feature")
            n = len(features)
            targets = len(rebind[Self._Vector](y))
        elif Self.list_inputs:
            n = len(rebind[Self._Vector](X))
            targets = len(rebind[Self._Vector](y))
        else:
            ref features = rebind[Self._Dense](X)
            ref target = rebind[Self._Dense](y)
            if features.ndim != 1 and (features.ndim != 2 or features.shape[1] != 1):
                raise Error("ValueError: X should be a 1d array or 2d array with 1 feature")
            if target.ndim != 1:
                raise Error("ValueError: y should be a 1d array")
            n = features.shape[0]
            targets = target.shape[0]
        if n == 0 or n != targets:
            raise Error("ValueError: X and y must have the same positive sample count")
        return n

    def input_rows(
        self, X: Self.Scorer.Input, rows: IndexArray, train: IndexArray
    ) raises -> Self.Scorer.Input:
        comptime if Self.column_inputs:
            return rebind_var[Self.Scorer.Input](select_rows(rebind[Self.Scorer.Column](X), rows))
        else:
            return rebind_var[Self.Scorer.Input](
                self.target_rows(rebind[Self.Scorer.Target](X), rows),
            )

    def target_rows(
        self, y: Self.Scorer.Target, rows: IndexArray
    ) raises -> Self.Scorer.Target:
        comptime if Self.list_inputs or Self.column_inputs:
            return rebind_var[Self.Scorer.Target](select_rows(rebind[Self._Vector](y), rows))
        else:
            return rebind_var[Self.Scorer.Target](select_rows(rebind[Self._Dense](y), rows))

    def validate_metadata(self, metadata: Self.Scorer.Metadata, n_samples: Int) raises:
        if not metadata:
            return
        ref weights = metadata.value()
        var count: Int
        comptime if Self.list_inputs or Self.column_inputs:
            count = len(rebind[Self._Vector](weights))
        else:
            ref dense = rebind[Self._Dense](weights)
            if dense.ndim != 1:
                raise Error("ValueError: sample_weight should be a 1d array")
            count = dense.shape[0]
        if count != n_samples:
            raise Error("ValueError: sample weights require one value per sample")

    def metadata_rows(
        self, metadata: Self.Scorer.Metadata, rows: IndexArray
    ) raises -> Self.Scorer.Metadata:
        if not metadata:
            return None
        ref weights = metadata.value()
        comptime if not (Self.list_inputs or Self.column_inputs):
            if rebind[Self._Dense](weights).ndim != 1:
                raise Error("ValueError: sample_weight should be a 1d array")
        return self.target_rows(weights, rows)

    def fit(
        self,
        mut estimator: Self.Scorer.Estimator,
        X: Self.Scorer.Input,
        y: Self.Scorer.Target,
        metadata: Self.Scorer.Metadata,
    ) raises:
        comptime if Self.column_inputs:
            _ = estimator.fit(
                rebind[Self.Scorer.Column](X), rebind[Self._Vector](y),
                sample_weight=rebind[Optional[Self._Vector]](metadata),
            )
        elif Self.list_inputs:
            ref features = rebind[Self._Vector](X)
            ref target = rebind[Self._Vector](y)
            if metadata:
                _ = estimator.fit(
                    features, target, sample_weight=rebind[Self._Vector](metadata.value()),
                )
            else:
                _ = estimator.fit(features, target)
        else:
            ref features = rebind[Self._Dense](X)
            ref target = rebind[Self._Dense](y)
            if metadata:
                _ = estimator.fit(
                    features, target, sample_weight=rebind[Self._Dense](metadata.value()),
                )
            else:
                _ = estimator.fit(features, target)

    def predict(
        self, estimator: Self.Scorer.Estimator, X: Self.Scorer.Input,
    ) raises -> NDArray[Self.PredictionDType]:
        """Return rank-one predictions for the shared held-out row collector."""
        comptime if Self.column_inputs:
            var predicted = estimator.predict(rebind[Self.Scorer.Column](X))
            return array(predicted, [len(predicted)])
        elif Self.list_inputs:
            var predicted = estimator.predict(rebind[Self._Vector](X))
            return array(predicted, [len(predicted)])
        else:
            return estimator.predict(rebind[Self._Dense](X))

    def transform(
        self, estimator: Self.Scorer.Estimator, X: Self.Scorer.Input,
    ) raises -> Self.TransformResult:
        comptime if Self.column_inputs:
            var transformed = estimator.transform(rebind[Self.Scorer.Column](X))
            return array(transformed, [len(transformed)])
        elif Self.list_inputs:
            var transformed = estimator.transform(rebind[Self._Vector](X))
            return array(transformed, [len(transformed)])
        else:
            return estimator.transform(rebind[Self._Dense](X))

    def transform_output(
        self, estimator: Self.Scorer.Estimator, X: Self.Scorer.Input,
    ) raises -> Self.SelectedTransformResult:
        """Delegate the adapted query and preserve the estimator's output selection."""
        comptime if Self.column_inputs:
            var values = _column(rebind[Self.Scorer.Column](X))
            return estimator.transform_output(array(values, [len(values)]))
        elif Self.list_inputs:
            ref values = rebind[Self._Vector](X)
            return estimator.transform_output(array(values, [len(values)]))
        else:
            return estimator.transform_output(rebind[Self._Dense](X))

    def configure(
        self, mut estimator: Self.Scorer.Estimator, params: Dict[String, Self.Value]
    ) raises:
        var config = estimator.get_params()
        for entry in params.items():
            ref name = entry.key
            ref value = entry.value
            if name == "y_min" or name == "y_max":
                var bound: Optional[Float64] = None
                if value.isa[Float64]():
                    bound = value[Float64]
                elif not value.isa[NoneType]():
                    raise Error("ValueError: " + name + " requires Float64 or None")
                if name == "y_min":
                    config.y_min = bound
                else:
                    config.y_max = bound
            elif name == "increasing":
                if value.isa[Bool]():
                    config.increasing = Increasing(value[Bool])
                elif value.isa[String]():
                    config.increasing = Increasing(value[String].copy())
                else:
                    raise Error("ValueError: increasing requires Bool or String")
            elif name == "out_of_bounds":
                if not value.isa[String]():
                    raise Error("ValueError: out_of_bounds requires String")
                config.out_of_bounds = value[String].copy()
            else:
                raise Error("ValueError: invalid isotonic parameter " + name)
        _ = estimator.set_params(config)

    def default_scorer(self) -> Self.Scorer:
        return Self.Scorer()

    def default_cv(
        self, X: Self.Scorer.Input, y: Self.Scorer.Target
    ) raises -> List[IndexSplit]:
        var cv = KFold()
        var cursor = cv.split(self.n_samples(X, y))
        var folds = List[IndexSplit](capacity=cv.n_splits)
        for _ in range(cv.n_splits):
            var split = cursor.next()
            folds.append(split.take())
        return folds^
