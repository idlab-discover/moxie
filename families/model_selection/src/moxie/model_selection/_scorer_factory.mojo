"""Construct and validate scorers for the native evaluation contract."""

from std.collections import Set
from std.iter import downcast

from moxie.base import (
    BaseEstimator,
    InputEstimator,
    Predictor,
    SupervisedScorer,
)
from moxie.model_selection._classification_scoring import (
    ClassificationScorer,
    get_scorer,
)
from moxie.model_selection._evaluation import EstimatorScore, TypedScorer


@fieldwise_init
struct MetricScorer[
    E: BaseEstimator & Deinitable,
    XType: Movable & Deinitable,
    Y: Movable & Deinitable,
    Response: Movable & Deinitable,
    M: Movable & Deinitable,
](Copyable, TypedScorer):
    """Score a typed estimator response against the target."""

    comptime Estimator = Self.E
    comptime Input = Self.XType
    comptime Target = Self.Y
    comptime Metadata = Self.M

    var _metric: def(Self.Y, Self.Response, Self.M) thin raises -> Float64
    var _response: def(Self.E, Self.XType) thin raises -> Self.Response
    var _greater_is_better: Bool

    def score(
        self,
        estimator: Self.E,
        X: Self.XType,
        y: Self.Y,
        metadata: Self.M,
    ) raises -> Float64:
        var response = self._response(estimator, X)
        var value = self._metric(y, response, metadata)
        return value if self._greater_is_better else -value


def _predict[
    E: Predictor & Deinitable
](
    estimator: E,
    X: downcast[E.Input, Movable & Deinitable],
) raises -> downcast[
    E.Prediction, Movable & Deinitable
]:
    return rebind_var[downcast[E.Prediction, Movable & Deinitable]](
        estimator.predict(rebind[E.Input](X))
    )


def make_scorer[
    E: Predictor & Deinitable,
    Y: Movable & Deinitable,
    M: Movable & Deinitable,
](
    score_func: def(
        Y, downcast[E.Prediction, Movable & Deinitable], M
    ) thin raises -> Float64,
    *,
    greater_is_better: Bool = True,
) -> MetricScorer[
    E,
    downcast[E.Input, Movable & Deinitable],
    Y,
    downcast[E.Prediction, Movable & Deinitable],
    M,
]:
    """Make a scorer that calls predict and forwards fold metadata."""
    return MetricScorer(score_func, _predict[E], greater_is_better)


def make_scorer[
    E: InputEstimator & Deinitable,
    Y: Movable & Deinitable,
    Response: Movable & Deinitable,
    M: Movable & Deinitable,
](
    score_func: def(Y, Response, M) thin raises -> Float64,
    *,
    response_method: def(
        E, downcast[E.Input, Movable & Deinitable]
    ) thin raises -> Response,
    greater_is_better: Bool = True,
) -> MetricScorer[E, downcast[E.Input, Movable & Deinitable], Y, Response, M]:
    """Make a scorer with an explicit response function and fold metadata."""
    return MetricScorer(score_func, response_method, greater_is_better)


def check_scoring[
    E: SupervisedScorer & Deinitable
](
    estimator: E,
    scoring: NoneType = None,
) -> EstimatorScore[
    E,
    downcast[E.Input, Movable & Deinitable],
    downcast[E.Target, Movable & Deinitable],
    downcast[E.SampleWeight, Movable & Deinitable],
]:
    """Use the estimator's default score."""
    return EstimatorScore[
        E,
        downcast[E.Input, Movable & Deinitable],
        downcast[E.Target, Movable & Deinitable],
        downcast[E.SampleWeight, Movable & Deinitable],
    ]()


def check_scoring[
    E: Predictor & Deinitable, weight_dtype: DType = DType.float64
](
    estimator: E,
    scoring: String,
) raises -> ClassificationScorer[
    E, weight_dtype
]:
    """Resolve a registered classification scoring name."""
    return get_scorer[E, weight_dtype](scoring)


def check_scoring[
    E: BaseEstimator, S: TypedScorer
](estimator: E, var scoring: S,) -> S:
    """Return a supplied scorer with a matching estimator type."""
    comptime assert E == S.Estimator, "Scorer must match the estimator"
    return scoring^


struct MultiMetricScorer[S: TypedScorer & Copyable](Copyable):
    """An ordered group of scorers sharing one typed evaluation contract."""

    var _names: List[String]
    var _scorers: List[Self.S]

    def __init__(
        out self, var names: List[String], var scorers: List[Self.S]
    ) raises:
        if len(names) == 0 or len(names) != len(scorers):
            raise Error("ValueError: scorers and metric names must be nonempty and aligned")
        var seen = Set[String]()
        for name in names:
            if name.byte_length() == 0:
                raise Error("ValueError: metric names must be nonempty")
            if name in seen:
                raise Error("ValueError: duplicate metric name")
            seen.add(name.copy())
        self._names = names^
        self._scorers = scorers^

    def metric_names(self) -> List[String]:
        """Return the names in scorer order for cross-validation or search."""
        return self._names.copy()

    def scorers(self) -> List[Self.S]:
        """Return the typed scorers in metric-name order."""
        return self._scorers.copy()

    def score(
        self,
        estimator: Self.S.Estimator,
        X: Self.S.Input,
        y: Self.S.Target,
        metadata: Self.S.Metadata,
    ) raises -> Dict[String, Float64]:
        """Evaluate each scorer on the fitted estimator, raising on error."""
        var scores = Dict[String, Float64]()
        for index in range(len(self._scorers)):
            scores[self._names[index].copy()] = self._scorers[index].score(
                estimator, X, y, metadata
            )
        return scores^


def check_scoring[
    E: Predictor & Deinitable, weight_dtype: DType = DType.float64
](
    estimator: E,
    scoring: List[String],
) raises -> MultiMetricScorer[ClassificationScorer[E, weight_dtype]]:
    """Resolve a nonempty list of distinct registry names in order."""
    var scorers = List[ClassificationScorer[E, weight_dtype]]()
    for name in scoring:
        scorers.append(get_scorer[E, weight_dtype](name))
    return MultiMetricScorer(scoring.copy(), scorers^)


def check_scoring[
    E: Predictor & Deinitable, weight_dtype: DType = DType.float64
](
    estimator: E,
    scoring: Dict[String, String],
) raises -> MultiMetricScorer[ClassificationScorer[E, weight_dtype]]:
    """Resolve aliased registry names in mapping iteration order."""
    var names = List[String]()
    var scorers = List[ClassificationScorer[E, weight_dtype]]()
    for entry in scoring.items():
        names.append(entry.key.copy())
        scorers.append(get_scorer[E, weight_dtype](entry.value))
    return MultiMetricScorer(names^, scorers^)


def check_scoring[
    E: BaseEstimator, S: TypedScorer & Copyable
](
    estimator: E,
    scoring: Dict[String, S],
) raises -> MultiMetricScorer[S]:
    """Check a mapping of names to scorers of a single concrete Mojo type."""
    comptime assert E == S.Estimator, "Scorer must match the estimator"
    var names = List[String]()
    var scorers = List[S]()
    for entry in scoring.items():
        names.append(entry.key.copy())
        scorers.append(entry.value.copy())
    return MultiMetricScorer(names^, scorers^)
