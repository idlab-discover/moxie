"""Pure Mojo weighted isotonic regression and linear interpolation.

Float32/Float64 NDArray trait interface with retained List overloads; see docs/isotonic/api.md.
Behavior follows sklearn.isotonic (BSD-3-Clause; see docs/isotonic/THIRD_PARTY_NOTICES).
"""
from std.math import isfinite, isnan, sqrt
from std.sys import stderr
from std.utils import Variant
from moxie.base import (
    ConfigurableTransformOutput,
    EstimatorTags,
    EstimatorTagsProvider,
    FitTransformer,
    InputTags,
    LabeledTransformer,
    RegressorMixin,
    TargetTags,
    TransformerMixin,
    WeightedSupervisedEstimator,
)
from moxie.compose._table import ColumnTable
from moxie._isotonic_adapters import (
    IsotonicCVAdapter,
    IsotonicRoutedMetadata,
    IsotonicScorer,
    IsotonicSearchValue,
)
from moxie.metadata_routing import (
    FitScoreMetadataRequest,
    FitScoreMetadataRequestProvider,
    FitTransformWeightRouter,
    SampleWeightRequest,
    SampleWeightUpdate,
)
from moxie.utils.validation import check_consistent_length, check_is_fitted
from moxie.warnings import FitWarning
from std.math import log
from numojo import NDArray, array, empty


trait IsotonicRegressorAPI(FitTransformer, RegressorMixin, TransformerMixin):
    pass


comptime Increasing = Variant[Bool, String]


@fieldwise_init
struct IsotonicRegressionParams(Copyable, Movable):
    var y_min: Optional[Float64]
    var y_max: Optional[Float64]
    var increasing: Increasing
    var out_of_bounds: String


def _vector[dtype: DType](values: NDArray[dtype], name: String) raises -> List[Scalar[dtype]]:
    if values.ndim != 1:
        raise Error("ValueError: " + name + " should be a 1d array")
    return values.tolist()


def _single_column[dtype: DType](
    values: NDArray[dtype], name: String, column: String,
) raises -> List[Scalar[dtype]]:
    if values.ndim != 1 and (values.ndim != 2 or values.shape[1] != 1):
        raise Error("ValueError: " + name + " should be a 1d array or 2d array with 1 " + column)
    return values.tolist()


def _feature[dtype: DType](X: NDArray[dtype]) raises -> List[Scalar[dtype]]:
    return _single_column(X, "X", "feature")


def _validate[dtype: DType = DType.float64](values: List[Scalar[dtype]], name: String) raises:
    if len(values) == 0:
        raise Error("ValueError: " + name + " must contain at least one sample")
    for value in values:
        if not isfinite(value):
            raise Error(
                "ValueError: " + name + " must contain only finite values"
            )


def _weights[dtype: DType = DType.float64, require_finite: Bool = True](
    n: Int, weights: Optional[List[Scalar[dtype]]],
) raises -> List[Scalar[dtype]]:
    if weights:
        if len(weights.value()) != n:
            # `_check_sample_weight`; estimator paths run `check_consistent_length` first.
            raise Error(
                "ValueError: sample_weight.shape == (" + String(len(weights.value()))
                + ",), expected (" + String(n) + ",)!"
            )
        comptime if require_finite:
            _validate(weights.value(), "sample_weight")
        return weights.value().copy()
    var result = List[Scalar[dtype]]()
    for _ in range(n):
        result.append(1.0)
    return result^


def _score_sum[dtype: DType, F: def(Int) -> Scalar[dtype]](
    n: Int, term: F, start: Int = 0,
) -> Scalar[dtype]:
    # NumPy's single-output reduction uses eight lanes in blocks of up to
    # 128 terms. Evaluate the score terms on demand to avoid scratch arrays.
    if n > 128:
        var half = (n // 16) * 8
        return _score_sum[dtype](half, term, start) + _score_sum[dtype](
            n - half, term, start + half,
        )
    var i = 0
    var total = Scalar[dtype](-0.0)
    if n >= 8:
        var lanes = SIMD[dtype, 8](0)
        comptime for lane in range(8):
            lanes[lane] = term(start + lane)
        i = 8
        while i <= n - 8:
            comptime for lane in range(8):
                lanes[lane] += term(start + i + lane)
            i += 8
        var low = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
        var high = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7])
        total = low + high
    while i < n:
        total += term(start + i)
        i += 1
    return total


def _order[dtype: DType = DType.float64](X: List[Scalar[dtype]], y: List[Scalar[dtype]]) -> List[Int]:
    """Stable bottom-up merge sort of indices by (X, y), in O(n log n)."""
    var order = List[Int]()
    for i in range(len(X)):
        order.append(i)
    var scratch = order.copy()
    var width = 1
    while width < len(X):
        var start = 0
        while start < len(X):
            var middle = min(start + width, len(X))
            var end = min(start + 2 * width, len(X))
            var left = start
            var right = middle
            for out_index in range(start, end):
                var take_left = right == end
                if left < middle and right < end:
                    var a = order[left]
                    var b = order[right]
                    take_left = X[a] < X[b] or (X[a] == X[b] and y[a] <= y[b])
                if left < middle and take_left:
                    scratch[out_index] = order[left]
                    left += 1
                else:
                    scratch[out_index] = order[right]
                    right += 1
            start += 2 * width
        swap(order, scratch)
        width *= 2
    return order^


def _ranks[dtype: DType = DType.float64](values: List[Scalar[dtype]]) -> List[Float64]:
    var order = _order(values, values)
    var ranks = List[Float64]()
    for _ in range(len(values)):
        ranks.append(0.0)
    var start = 0
    while start < len(values):
        var end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        var rank = Float64(start + end - 1) / 2.0
        for i in range(start, end):
            ranks[order[i]] = rank
        start = end
    return ranks^


def _spearman_correlation[dtype: DType](
    x: List[Scalar[dtype]], y: List[Scalar[dtype]],
) raises -> Float64:
    check_consistent_length(len(x), len(y))
    if len(x) < 2:
        return Float64("nan")
    for i in range(len(x)):
        if isnan(x[i]) or isnan(y[i]):
            return Float64("nan")
    var rx = _ranks(x)
    var ry = _ranks(y)
    var center = Float64(len(x) - 1) / 2.0
    var covariance: Float64 = 0
    var variance_x: Float64 = 0
    var variance_y: Float64 = 0
    for i in range(len(x)):
        var dx = rx[i] - center
        var dy = ry[i] - center
        covariance += dx * dy
        variance_x += dx * dx
        variance_y += dy * dy
    if variance_x == 0 or variance_y == 0:
        return Float64("nan")
    return covariance / sqrt(variance_x * variance_y)


def check_increasing[dtype: DType = DType.float64](
    x: List[Scalar[dtype]], y: List[Scalar[dtype]],
) raises -> Bool:
    """Return the sign of Spearman's rank correlation, with average tied ranks.

    Infinities participate in ranking. NaNs, fewer than two samples,
    and constant inputs produce an undefined correlation and return False.
    Reference warnings are written to stderr as category and message.
    """
    var rho = _spearman_correlation(x, y)
    var constant_input = len(x) >= 2 and isnan(rho) and (
        _is_constant(x) or _is_constant(y)
    )
    for warning in _direction_warnings(rho, len(x), constant_input):
        print(warning.category + ": " + warning.message, file=stderr)
    return rho >= 0


def check_increasing[dtype: DType](
    x: NDArray[dtype], y: NDArray[dtype],
) raises -> Bool:
    """Check direction for two same-dtype dense vectors or single columns."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    return check_increasing(
        _single_column(x, "x", "variable"), _single_column(y, "y", "variable"),
    )


def _is_constant[dtype: DType](values: List[Scalar[dtype]]) -> Bool:
    for value in values:
        if value != values[0]:
            return False
    return True


def _direction_warnings(
    rho: Float64, samples: Int, constant_input: Bool,
) -> List[FitWarning]:
    var warnings = List[FitWarning]()
    if samples < 2:
        return warnings^
    if constant_input:
        warnings.append(FitWarning(
            "ConstantInputWarning",
            "An input array is constant; the correlation coefficient is not defined.",
        ))
    var magnitude = abs(rho)
    if samples > 3 and (isnan(rho) or magnitude < 1.0):
        # The inverse Fisher transform preserves sign. Test the interval before
        # transforming back, including an endpoint of zero.
        var radius = 1.96 / sqrt(Float64(samples - 3))
        var fisher = 0.5 * log((1.0 + magnitude) / (1.0 - magnitude))
        if isnan(rho) or fisher <= radius:
            warnings.append(FitWarning(
                "UserWarning",
                "Confidence interval of the Spearman correlation coefficient spans zero. "
                "Determination of ``increasing`` may be suspect.",
            ))
    return warnings^


def isotonic_regression(
    y: List[Float64],
    *,
    sample_weight: Optional[List[Float64]] = None,
    y_min: Optional[Float64] = None,
    y_max: Optional[Float64] = None,
    increasing: Bool = True,
) raises -> List[Float64]:
    """Weighted least-squares isotonic fit of already ordered observations.

    Weights less than or equal to zero are rejected. Inputs are never modified.
    PAVA uses O(n) time and storage. Bounds clip the solution after pooling.
    """
    _validate(y, "y")
    if (y_min and isnan(y_min.value())) or (y_max and isnan(y_max.value())):
        raise Error("ValueError: bounds must not be NaN")
    # SciPy checks weight sign without requiring finiteness. Estimator
    # fit and score validate caller weights separately.
    var weights = _weights[DType.float64, require_finite=False](len(y), sample_weight)
    for weight in weights:
        if weight <= 0:
            raise Error(
                "ValueError: isotonic_regression weights must be positive"
            )
    var n = len(y)
    var means: List[Float64] = [y[0 if increasing else n - 1]]
    var masses: List[Float64] = [weights[0 if increasing else n - 1]]
    var starts: List[Int] = [0]
    var i = 1
    # Busing's forward-then-backward PAVA as used by SciPy 1.18.1.
    while i < n:
        var j = i if increasing else n - 1 - i
        var mean = y[j]
        var mass = weights[j]
        var start = i
        var last = len(means) - 1
        if means[last] >= mean:
            var weighted_sum = masses[last] * means[last] + mass * mean
            mass += masses[last]
            mean = weighted_sum / mass
            start = starts[last]
            _ = means.pop()
            _ = masses.pop()
            _ = starts.pop()

            # Repair violations with unread observations before earlier blocks.
            # Retain the running sum through both steps to preserve rounding.
            while i + 1 < n:
                var next = i + 1 if increasing else n - 2 - i
                if not (mean >= y[next]):
                    break
                i += 1
                weighted_sum += weights[next] * y[next]
                mass += weights[next]
                mean = weighted_sum / mass
            while len(means) > 0:
                last = len(means) - 1
                if not (means[last] >= mean):
                    break
                weighted_sum += masses[last] * means[last]
                mass += masses[last]
                mean = weighted_sum / mass
                start = starts[last]
                _ = means.pop()
                _ = masses.pop()
                _ = starts.pop()
        means.append(mean)
        masses.append(mass)
        starts.append(start)
        i += 1
    var result = y.copy()
    for block in range(len(means)):
        var end = starts[block + 1] if block + 1 < len(means) else len(y)
        var value = means[block]
        # NumPy clip propagates NaN, while Mojo min/max select the bound.
        if not isnan(value):
            if y_min:
                value = max(value, y_min.value())
            if y_max:
                value = min(value, y_max.value())
        for i in range(starts[block], end):
            var j = i if increasing else len(y) - 1 - i
            result[j] = value
    return result^


def _column[dtype: DType = DType.float64](X: List[List[Scalar[dtype]]]) raises -> List[Scalar[dtype]]:
    var result = List[Scalar[dtype]]()
    for row in X:
        if len(row) != 1:
            raise Error(
                "ValueError: X should be a 1d array or 2d array with 1 feature"
            )
        result.append(row[0])
    return result^


def isotonic_regression[dtype: DType](
    y: List[Scalar[dtype]],
    *,
    sample_weight: Optional[List[Scalar[dtype]]] = None,
    y_min: Optional[Float64] = None,
    y_max: Optional[Float64] = None,
    increasing: Bool = True,
) raises -> List[Scalar[dtype]]:
    """Scalar[dtype] output with Float64 PAVA, matching the SciPy-backed reference."""
    comptime assert dtype == DType.float32 or dtype == DType.float64, (
        "isotonic_regression requires Float32 or Float64 targets"
    )
    var wide_y = List[Float64]()
    for value in y:
        wide_y.append(Float64(value))
    var wide_w: Optional[List[Float64]] = None
    if sample_weight:
        var weights = List[Float64]()
        for value in sample_weight.value():
            weights.append(Float64(value))
        wide_w = weights^
    var fitted = isotonic_regression(wide_y, sample_weight=wide_w, increasing=increasing)
    var result = List[Scalar[dtype]]()
    if (y_min and isnan(y_min.value())) or (y_max and isnan(y_max.value())):
        raise Error("ValueError: bounds must not be NaN")
    for value in fitted:
        var rounded = Scalar[dtype](value)
        if not isnan(rounded):
            if y_min:
                rounded = max(rounded, Scalar[dtype](y_min.value()))
            if y_max:
                rounded = min(rounded, Scalar[dtype](y_max.value()))
        result.append(rounded)
    return result^


def isotonic_regression[dtype: DType](
    y: List[Scalar[dtype]],
    *,
    sample_weight: List[Scalar[dtype]],
    y_min: Optional[Float64] = None,
    y_max: Optional[Float64] = None,
    increasing: Bool = True,
) raises -> List[Scalar[dtype]]:
    """Fit an ordered List with borrowed sample weights."""
    return isotonic_regression(
        y,
        sample_weight=Optional(sample_weight.copy()),
        y_min=y_min,
        y_max=y_max,
        increasing=increasing,
    )


def isotonic_regression[dtype: DType](
    y: NDArray[dtype],
    *,
    sample_weight: Optional[NDArray[dtype]] = None,
    y_min: Optional[Float64] = None,
    y_max: Optional[Float64] = None,
    increasing: Bool = True,
) raises -> NDArray[dtype]:
    """Fit an ordered dense vector and return a new same-dtype vector."""
    if sample_weight:
        return isotonic_regression(
            y, sample_weight=sample_weight.value(), y_min=y_min, y_max=y_max,
            increasing=increasing,
        )
    return _isotonic_regression_array(y, None, y_min, y_max, increasing)


def isotonic_regression[dtype: DType](
    y: NDArray[dtype],
    *,
    sample_weight: NDArray[dtype],
    y_min: Optional[Float64] = None,
    y_max: Optional[Float64] = None,
    increasing: Bool = True,
) raises -> NDArray[dtype]:
    """Fit an ordered dense vector with borrowed sample weights."""
    # SciPy promotes a rank-zero weight to a length-one vector.
    var weights = (
        List[Scalar[dtype]]([sample_weight.item()])
        if sample_weight.ndim == 0
        else _vector(sample_weight, "sample_weight")
    )
    return _isotonic_regression_array(y, weights^, y_min, y_max, increasing)


def _isotonic_regression_array[dtype: DType](
    y: NDArray[dtype],
    weights: Optional[List[Scalar[dtype]]],
    y_min: Optional[Float64],
    y_max: Optional[Float64],
    increasing: Bool,
) raises -> NDArray[dtype]:
    comptime assert dtype == DType.float32 or dtype == DType.float64
    var fitted = isotonic_regression(
        _vector(y, "y"), sample_weight=weights, y_min=y_min, y_max=y_max,
        increasing=increasing,
    )
    return array(fitted, [len(fitted)])


struct IsotonicRegression[dtype: DType = DType.float64](
    Copyable,
    IsotonicRegressorAPI,
    LabeledTransformer,
    ConfigurableTransformOutput,
    WeightedSupervisedEstimator,
    EstimatorTagsProvider,
    FitScoreMetadataRequestProvider,
    FitTransformWeightRouter,
):
    """Monotonic regression with weighted predictor ties and linear prediction.

    Constructor configuration is separate from learned thresholds. fit commits
    learned state only after validation and fitting both succeed.
    """

    comptime Params = IsotonicRegressionParams
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime Transformed = NDArray[Self.dtype]
    comptime LabeledOutput = ColumnTable[Self.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime FitMetadataWeight = Self.SampleWeight
    comptime Vector = List[Scalar[Self.dtype]]

    var y_min: Optional[Float64]
    var y_max: Optional[Float64]
    var increasing: Increasing
    var out_of_bounds: String
    var X_min_: Scalar[Self.dtype]
    var X_max_: Scalar[Self.dtype]
    var X_thresholds_: List[Scalar[Self.dtype]]
    var y_thresholds_: List[Scalar[Self.dtype]]
    var increasing_: Bool
    var fit_warnings: List[FitWarning]
    var _metadata: FitScoreMetadataRequest
    var _table_output: Bool
    var _fitted: Bool
    var _bounds_error: Bool

    def __init__(
        out self,
        *,
        y_min: Optional[Float64] = None,
        y_max: Optional[Float64] = None,
        var increasing: Increasing = True,
        var out_of_bounds: String = "nan",
    ):
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.y_min = y_min
        self.y_max = y_max
        self.increasing = increasing^
        self.out_of_bounds = out_of_bounds^
        self.X_min_ = 0
        self.X_max_ = 0
        self.X_thresholds_ = List[Scalar[Self.dtype]]()
        self.y_thresholds_ = List[Scalar[Self.dtype]]()
        self.increasing_ = True
        self.fit_warnings = []
        self._metadata = FitScoreMetadataRequest(SampleWeightRequest(), SampleWeightRequest())
        self._table_output = False
        self._fitted = False
        self._bounds_error = False

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.y_min,
            self.y_max,
            self.increasing.copy(),
            self.out_of_bounds.copy(),
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.y_min = params.y_min
        self.y_max = params.y_max
        self.increasing = params.increasing.copy()
        self.out_of_bounds = params.out_of_bounds.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        y_min: Optional[Float64] = None,
        y_max: Optional[Float64] = None,
        increasing: Optional[Increasing] = None,
        out_of_bounds: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Update supplied parameters; use the Params record to clear a bound.
        """
        if y_min:
            self.y_min = y_min
        if y_max:
            self.y_max = y_max
        if increasing:
            self.increasing = increasing.value().copy()
        if out_of_bounds:
            self.out_of_bounds = out_of_bounds.value().copy()
        return self

    def set_fit_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        self._metadata.fit.set(sample_weight)
        return self

    def set_score_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        self._metadata.score.set(sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        return self._metadata.copy()

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        return [self._metadata.fit.copy()]

    def __sklearn_tags__(self) -> EstimatorTags:
        return EstimatorTags(
            InputTags(one_d_array=True, two_d_array=False),
            target_tags=TargetTags(required=True, single_output=True, multi_output=False),
        )

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(
            y_min=self.y_min,
            y_max=self.y_max,
            increasing=self.increasing.copy(),
            out_of_bounds=self.out_of_bounds.copy(),
        )
        cloned._metadata = self._metadata.copy()
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Vector,
        ref[y_origin] y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y, sample_weight)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Vector,
        ref[y_origin] y: Self.Vector,
        *,
        ref[weight_origin] sample_weight: Self.Vector,
    ) raises -> ref[self] Self:
        self._fit(X, y, sample_weight.copy())
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: List[List[Scalar[Self.dtype]]],
        ref[y_origin] y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> ref[self] Self:
        self._fit(_column(X), y, sample_weight)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: List[Self.Vector],
        ref[y_origin] y: Self.Vector,
        *,
        ref[weight_origin] sample_weight: Self.Vector,
    ) raises -> ref[self] Self:
        return self.fit(_column(X), y, sample_weight=sample_weight)

    def _fit(
        mut self,
        X: Self.Vector,
        y: Self.Vector,
        sample_weight: Optional[Self.Vector],
    ) raises:
        _validate(X, "X")
        _validate(y, "y")
        if sample_weight:
            check_consistent_length(len(X), len(y), len(sample_weight.value()))
        else:
            check_consistent_length(len(X), len(y))
        if (
            self.out_of_bounds != "nan"
            and self.out_of_bounds != "clip"
            and self.out_of_bounds != "raise"
        ):
            raise Error("ValueError: out_of_bounds must be nan, clip, or raise")
        var direction: Bool
        var warnings = List[FitWarning]()
        if self.increasing.isa[Bool]():
            direction = self.increasing[Bool]
        else:
            if self.increasing[String] != "auto":
                raise Error("ValueError: increasing must be a Bool or auto")
            # sklearn infers direction before filtering nonpositive weights.
            var rho = _spearman_correlation(X, y)
            direction = rho >= 0
            # Fit has validated finiteness. After excluding singletons, an
            # undefined correlation can only be due to a constant input.
            warnings = _direction_warnings(rho, len(X), isnan(rho))
        var weights = _weights[Self.dtype](len(X), sample_weight)
        var order = _order(X, y)
        var unique_x = List[Scalar[Self.dtype]]()
        var unique_y = List[Scalar[Self.dtype]]()
        var unique_w = List[Scalar[Self.dtype]]()
        var sum_y: Scalar[Self.dtype] = 0
        var sum_w: Scalar[Self.dtype] = 0
        var current_x: Scalar[Self.dtype] = 0
        for i in order:
            if weights[i] <= 0:
                continue
            if sum_w == 0:
                current_x = X[i]
            elif X[i] - current_x >= Scalar[Self.dtype](1e-6 if Self.dtype == DType.float32 else 1e-15):
                # Match numpy.finfo(dtype).resolution in sklearn._make_unique.
                unique_x.append(current_x)
                unique_y.append(sum_y / sum_w)
                unique_w.append(sum_w)
                current_x = X[i]
                sum_y = 0
                sum_w = 0
            sum_y += y[i] * weights[i]
            sum_w += weights[i]
        if sum_w == 0:
            raise Error(
                "ValueError: at least one sample must have positive weight"
            )
        unique_x.append(current_x)
        unique_y.append(sum_y / sum_w)
        unique_w.append(sum_w)
        var fitted = isotonic_regression(
            unique_y,
            sample_weight=unique_w^,
            increasing=direction,
            y_min=self.y_min,
            y_max=self.y_max,
        )
        var thresholds_x = List[Scalar[Self.dtype]]()
        var thresholds_y = List[Scalar[Self.dtype]]()
        for i in range(len(unique_x)):
            if i > 0 and i + 1 < len(unique_x):
                if fitted[i - 1] == fitted[i] and fitted[i] == fitted[i + 1]:
                    continue
            thresholds_x.append(unique_x[i])
            thresholds_y.append(fitted[i])
        self.X_min_ = unique_x[0]
        self.X_max_ = unique_x[len(unique_x) - 1]
        self.X_thresholds_ = thresholds_x^
        self.y_thresholds_ = thresholds_y^
        self.increasing_ = direction
        self.fit_warnings = warnings^
        self._bounds_error = self.out_of_bounds == "raise"
        self._fitted = True

    def _interpolate(self, x: Scalar[Self.dtype]) raises -> Scalar[Self.dtype]:
        var n = len(self.X_thresholds_)
        # sklearn uses a constant callable for a single threshold, even for OOB.
        if n == 1:
            return self.y_thresholds_[0]
        if isnan(x):
            return x
        if x < self.X_min_ or x > self.X_max_:
            if self._bounds_error:
                raise Error(
                    "ValueError: input is outside the interpolation range"
                )
            return Scalar[Self.dtype](Float64("nan"))
        var left = 0
        var right = n - 1
        while left + 1 < right:
            var middle = left + (right - left) // 2
            if self.X_thresholds_[middle] < x:
                left = middle
            else:
                right = middle
        var x_left = self.X_thresholds_[left]
        var x_right = self.X_thresholds_[right]
        var y_left = self.y_thresholds_[left]
        var y_right = self.y_thresholds_[right]
        comptime if Self.dtype == DType.float32:
            # SciPy uses the interval ending at an exact knot and blends its
            # targets by normalized distances. Forming the slope can overflow.
            var width = x_right - x_left
            return ((x - x_left) / width) * y_right + ((x_right - x) / width) * y_left
        else:
            if x == x_left:
                return y_left
            if x == x_right:
                return y_right
            var slope = (y_right - y_left) / (x_right - x_left)
            var estimate = y_left + slope * (x - x_left)
            if isnan(estimate):
                # SciPy delegates Float64 interpolation to NumPy. Retry from
                # the right when a zero slope meets an overflowing distance.
                estimate = y_right + slope * (x - x_right)
                if isnan(estimate) and y_left == y_right:
                    return y_left
            return estimate

    def f_(self, T: Self.Vector) raises -> Self.Vector:
        """Evaluate the fitted interpolator directly, without input clipping."""
        check_is_fitted(self)
        var result = List[Scalar[Self.dtype]](capacity=len(T))
        for x in T:
            result.append(self._interpolate(x))
        return result^

    def predict(self, X: Self.Vector) raises -> Self.Vector:
        check_is_fitted(self)
        _validate(X, "X")
        var result = List[Scalar[Self.dtype]]()
        for value in X:
            var x = value
            if self.out_of_bounds == "clip":
                x = min(max(x, self.X_min_), self.X_max_)
            result.append(self._interpolate(x))
        return result^

    def predict(self, X: List[List[Scalar[Self.dtype]]]) raises -> Self.Vector:
        return self.predict(_column(X))

    def transform(self, X: Self.Vector) raises -> Self.Vector:
        return self.predict(X)

    def transform(self, X: List[List[Scalar[Self.dtype]]]) raises -> Self.Vector:
        return self.predict(X)

    def fit_transform(
        mut self,
        X: Self.Vector,
        y: Optional[Self.Vector] = None,
    ) raises -> Self.Vector:
        if not y:
            raise Error("ValueError: IsotonicRegression requires y")
        return self.fit_transform(X, y.value())

    def fit_transform(mut self, X: Self.Vector, y: Self.Vector) raises -> Self.Vector:
        return self.fit_transform(X, y, sample_weight=None)

    def fit_transform(
        mut self,
        X: Self.Vector,
        y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector],
    ) raises -> Self.Vector:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def fit_transform(
        mut self,
        X: Self.Vector,
        y: Self.Vector,
        *,
        sample_weight: Self.Vector,
    ) raises -> Self.Vector:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def fit_transform(
        mut self,
        X: List[List[Scalar[Self.dtype]]],
        y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> Self.Vector:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def fit_transform(
        mut self,
        X: List[Self.Vector],
        y: Self.Vector,
        *,
        sample_weight: Self.Vector,
    ) raises -> Self.Vector:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def score(
        self,
        X: Self.Vector,
        y: Self.Vector,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> Float64:
        if sample_weight:
            return self.score(X, y, sample_weight.value())
        return self._score[weighted=False](X, y, _weights[Self.dtype](len(y), None))

    def score(
        self, X: Self.Vector, y: Self.Vector, sample_weight: Self.Vector,
    ) raises -> Float64:
        return self._score[weighted=True](X, y, sample_weight)

    def _score[weighted: Bool](
        self, X: Self.Vector, y: Self.Vector, weights: Self.Vector,
    ) raises -> Float64:
        var predicted = self.predict(X)
        _validate(y, "y")
        _validate(predicted, "predictions")
        comptime if weighted:
            check_consistent_length(len(y), len(predicted), len(weights))
        else:
            check_consistent_length(len(y), len(predicted))
        var n = len(y)
        comptime if weighted:
            _validate(weights, "sample_weight")

        def weight(i: Int) {weights} -> Scalar[Self.dtype]:
            return weights[i]

        var total_weight = Scalar[Self.dtype](n)
        comptime if weighted:
            total_weight = _score_sum[Self.dtype](n, weight)
        if total_weight == 0:
            raise Error("ValueError: score weights must not sum to zero")
        if n < 2:
            print(
                "UndefinedMetricWarning: R^2 score is not well-defined with less than two samples.",
                file=stderr,
            )
            return Float64("nan")

        def weighted_target(i: Int) {weights, y} -> Scalar[Self.dtype]:
            return weights[i] * y[i]

        var mean = _score_sum[Self.dtype](n, weighted_target) / total_weight

        def squared_error(i: Int) {weights, y, predicted} -> Scalar[Self.dtype]:
            var residual = y[i] - predicted[i]
            return weights[i] * (residual * residual)

        def squared_deviation(i: Int) {weights, y, mean} -> Scalar[Self.dtype]:
            var centered = y[i] - mean
            return weights[i] * (centered * centered)

        var numerator = _score_sum[Self.dtype](n, squared_error)
        var denominator = _score_sum[Self.dtype](n, squared_deviation)
        if numerator == 0:
            return 1.0
        if denominator == 0:
            return 0.0
        return Float64(Scalar[Self.dtype](1.0) - numerator / denominator)

    def score(
        self,
        X: List[List[Scalar[Self.dtype]]],
        y: Self.Vector,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> Float64:
        return self.score(_column(X), y, sample_weight)

    def score(
        self, X: List[Self.Vector], y: Self.Vector, sample_weight: Self.Vector,
    ) raises -> Float64:
        return self.score(_column(X), y, sample_weight)

    # Dense NDArray trait path: X is (n,) or (n, 1), y and weights are (n,).
    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(_feature(X), _vector(y, "y"), None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(_feature(X), _vector(y, "y"), _vector(sample_weight, "sample_weight"))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        sample_weight: Optional[Self.SampleWeight],
    ) raises -> ref[self] Self:
        if sample_weight:
            return self.fit(X, y, sample_weight=sample_weight.value())
        return self.fit(X, y)

    def f_(self, T: Self.Input) raises -> Self.Prediction:
        """Evaluate the fitted interpolator and preserve the query shape."""
        check_is_fitted(self)
        if len(self.X_thresholds_) == 1 and T.ndim != 1:
            # sklearn's single-knot callable repeats the fitted value by the
            # query's shape, which requires a single repeat count.
            raise Error("ValueError: single-knot interpolator requires a 1d query")
        if T.ndim == 0:
            # NuMojo's vector indexing constructs a populated rank-zero array.
            return array([self._interpolate(T.item())], [1])[0]
        var values = T.tolist()
        var predictions = empty[Self.dtype](T.shape)
        for i in range(len(values)):
            predictions.unsafe_set(i, self._interpolate(values[i]))
        return predictions^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        var predictions = self.predict(_feature(X))
        return array(predictions, [len(predictions)])

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        return self.predict(X)

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        if not y:
            raise Error("ValueError: IsotonicRegression requires y")
        return self.fit_transform(X, y.value())

    def fit_transform(
        mut self, X: Self.Input, y: Self.Target,
    ) raises -> Self.Transformed:
        _ = self.fit(X, y)
        return self.transform(X)

    def fit_transform(
        mut self, X: Self.Input, y: Self.Target, *, sample_weight: Self.SampleWeight,
    ) raises -> Self.Transformed:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def fit_transform(
        mut self, X: Self.Input, y: Self.Target, *, sample_weight: Optional[Self.SampleWeight],
    ) raises -> Self.Transformed:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def fit_transform_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.Transformed:
        """Fit and project a pipeline prefix with its parent-validated weights."""
        comptime assert W == Self.FitMetadataWeight, (
            "IsotonicRegression requires matching sample-weight types"
        )
        if not y:
            raise Error("ValueError: IsotonicRegression requires y")
        var name = self._metadata.fit.requested_name()
        if name and name.value() in metadata:
            return self.fit_transform(
                X, y.value(), sample_weight=rebind[Self.SampleWeight](metadata[name.value()]),
            )
        return self.fit_transform(X, y.value())

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        """Return an owned, one-column table of transformed values in input order."""
        check_is_fitted(self)
        return self.transform_table(_feature(X))

    def transform_table(self, X: Self.Vector) raises -> Self.LabeledOutput:
        var names = self.get_feature_names_out()
        var values = self.transform(X)
        return Self.LabeledOutput(array(values, [len(values), 1]), names)

    def transform_table(self, X: List[Self.Vector]) raises -> Self.LabeledOutput:
        check_is_fitted(self)
        return self.transform_table(_column(X))

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        """Transform dense samples using the container selected by set_output."""
        check_is_fitted(self)
        return self.transform_output(_feature(X))

    def transform_output(self, X: Self.Vector) raises -> Self.TransformOutput:
        """Return a rank-one array or one-column table for a flat List."""
        if self._table_output:
            return Self.TransformOutput(self.transform_table(X))
        var values = self.transform(X)
        return Self.TransformOutput(array(values, [len(values)]))

    def transform_output(self, X: List[Self.Vector]) raises -> Self.TransformOutput:
        check_is_fitted(self)
        return self.transform_output(_column(X))

    def fit_transform_output(
        mut self,
        X: Self.Vector,
        y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> Self.TransformOutput:
        """Fit flat Lists with optional weights and return the selected container."""
        self._fit(X, y, sample_weight)
        return self.transform_output(X)

    def fit_transform_output(
        mut self,
        X: List[Self.Vector],
        y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> Self.TransformOutput:
        return self.fit_transform_output(_column(X), y, sample_weight=sample_weight)

    def fit_transform_output(
        mut self,
        X: Self.Vector,
        y: Self.Vector,
        *,
        sample_weight: Self.Vector,
    ) raises -> Self.TransformOutput:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform_output(X)

    def fit_transform_output(
        mut self,
        X: List[Self.Vector],
        y: Self.Vector,
        *,
        sample_weight: Self.Vector,
    ) raises -> Self.TransformOutput:
        return self.fit_transform_output(_column(X), y, sample_weight=sample_weight)

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        """Fit dense samples and transform them using the selected container."""
        return self.fit_transform_output(X, y, sample_weight=None)

    def fit_transform_output(
        mut self,
        X: Self.Input,
        y: Optional[Self.Target] = None,
        *,
        sample_weight: Optional[Self.SampleWeight],
    ) raises -> Self.TransformOutput:
        """Fit with optional weights and return the selected container."""
        if not y:
            raise Error("ValueError: IsotonicRegression requires y")
        return self.fit_transform_output(X, y.value(), sample_weight=sample_weight)

    def fit_transform_output(
        mut self, X: Self.Input, y: Self.Target,
    ) raises -> Self.TransformOutput:
        """Fit with a borrowed target and return the selected container."""
        _ = self.fit(X, y)
        return self.transform_output(X)

    def fit_transform_output(
        mut self,
        X: Self.Input,
        y: Self.Target,
        *,
        sample_weight: Optional[Self.SampleWeight],
    ) raises -> Self.TransformOutput:
        """Fit with a borrowed target and optional weights."""
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform_output(X)

    def fit_transform_output(
        mut self,
        X: Self.Input,
        y: Self.Target,
        *,
        sample_weight: Self.SampleWeight,
    ) raises -> Self.TransformOutput:
        """Fit with borrowed target and weights and return the selected container."""
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform_output(X)

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        """Fit with the required target and return an owned labeled table."""
        if not y:
            raise Error("ValueError: IsotonicRegression requires y")
        return self.fit_transform_table(X, y.value(), sample_weight=None)

    def fit_transform_table(
        mut self,
        X: Self.Input,
        y: Self.Target,
        *,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Self.LabeledOutput:
        """Fit from dense samples and return their transformed values as a table."""
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform_table(X)

    def fit_transform_table(
        mut self,
        X: Self.Input,
        y: Self.Target,
        *,
        sample_weight: Self.SampleWeight,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform_table(X)

    def fit_transform_table(
        mut self,
        X: Self.Vector,
        y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> Self.LabeledOutput:
        """Fit flat Lists with optional weights and return an owned labeled table."""
        self._fit(X, y, sample_weight)
        return self.transform_table(X)

    def fit_transform_table(
        mut self,
        X: Self.Vector,
        y: Self.Vector,
        *,
        sample_weight: Self.Vector,
    ) raises -> Self.LabeledOutput:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform_table(X)

    def fit_transform_table(
        mut self,
        X: List[Self.Vector],
        y: Self.Vector,
        *,
        sample_weight: Optional[Self.Vector] = None,
    ) raises -> Self.LabeledOutput:
        return self.fit_transform_table(_column(X), y, sample_weight=sample_weight)

    def fit_transform_table(
        mut self,
        X: List[Self.Vector],
        y: Self.Vector,
        *,
        sample_weight: Self.Vector,
    ) raises -> Self.LabeledOutput:
        return self.fit_transform_table(_column(X), y, sample_weight=sample_weight)

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        if sample_weight:
            return self.score(X, y, sample_weight.value())
        return self.score(_feature(X), _single_column(y, "y", "output"))

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Self.SampleWeight,
    ) raises -> Float64:
        return self.score(
            _feature(X), _single_column(y, "y", "output"),
            _vector(sample_weight, "sample_weight"),
        )

    def set_output[origin: MutOrigin](
        ref[origin] self,
        *,
        transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the native container returned by the runtime output methods."""
        if transform:
            ref mode = transform.value()
            if mode != "default" and mode != "table":
                raise Error(
                    String("ValueError: isotonic output must be 'default' or 'table', got '", mode, "'")
                )
            self._table_output = mode == "table"
        return self

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        check_is_fitted(self)
        return [String("isotonicregression0")]
