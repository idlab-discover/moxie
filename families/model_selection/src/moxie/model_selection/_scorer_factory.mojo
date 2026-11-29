"""Construct single-metric scorers for the native evaluation contract."""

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
