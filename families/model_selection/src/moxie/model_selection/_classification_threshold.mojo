# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Binary threshold predictions and cross-validation curve reduction."""

from std.collections import Set
from std.iter import downcast
from std.math import abs, inf, isfinite, isnan
from std.utils import Variant

from moxie.utils.validation import InputFeatureCount
from moxie.utils.multiclass import StringTarget, type_of_target
from moxie._multiclass_contracts import pairwise_input
from moxie.utils._random import RandomState
from moxie.base import (
    ClassifierClasses, DecisionFunction, LogProbabilityPredictor, NumericClassifierClasses,
    ProbabilityAvailability, ProbabilityPredictor, WeightedSupervisedEstimator, clone,
)
from moxie.metadata_routing import (
    FitMetadataRequestProvider, FitScoreMetadataRequestProvider, FitWeightRouter,
    SampleWeightRequest, SampleWeightUpdate,
)
from moxie.metrics._classification import accuracy_score
from moxie.metrics._ranking import average_precision_score, roc_auc_score
from moxie.model_selection._base import CrossValidator
from moxie.model_selection._classification_scoring import (
    _REGRESSION_METRICS, _score_labels, _score_partition, _score_regression,
    _score_response_metric,
)
from moxie.model_selection._indices import IndexArray, IndexSplit, SplitCursor
from moxie.model_selection._split import (
    SplitLabels, SplitSize, StratifiedKFold, StratifiedShuffleSplit, select_rows,
)
from moxie.utils.validation import check_is_fitted, not_fitted_error
from numojo import Item, NDArray, Shape, array, linspace, zeros


def _validate_threshold_metadata[W: Copyable & Deinitable](
    metadata: Dict[String, W], requests: List[SampleWeightRequest], owner: String,
) raises:
    var used = Set[String]()
    var unset = False
    for request in requests:
        var name = request.requested_name()
        if name and name.value() in metadata:
            used.add(name.value())
        elif "sample_weight" in metadata and request.value().isa[NoneType]():
            used.add("sample_weight")
            unset = True
    if len(used) != len(metadata):
        raise Error("TypeError: " + owner + ".fit got unexpected metadata keys")
    if unset:
        raise Error("UnsetMetadataPassedError: sample_weight was not requested")


def _list_label_vector[dtype: DType](
    values: List[Scalar[dtype]],
) raises -> NDArray[DType.int64 if dtype == DType.int32 else dtype]:
    """Materialize scalar labels for metrics and splitters with exact Int32 widening."""
    comptime result_dtype = DType.int64 if dtype == DType.int32 else dtype
    comptime if dtype == DType.int32:
        var widened = NDArray[result_dtype](Shape(len(values)))
        for i in range(len(values)):
            widened[Item(i)] = values[i].cast[result_dtype]()
        return widened^
    else:
        return rebind_var[NDArray[result_dtype]](array[dtype](values, [len(values)]))


def _string_regression_labels(values: List[String]) raises -> NDArray[DType.float64]:
    var numeric = NDArray[DType.float64](Shape(len(values)))
    for row in range(len(values)):
        numeric[Item(row)] = Float64(values[row])
    return numeric^


def _boolean_metric_labels(values: NDArray[DType.bool]) raises -> IndexArray:
    """Widen validated binary labels for metrics that require numeric arrays."""
    var numeric = IndexArray(Shape(values.shape[0]))
    for row in range(numeric.size):
        var value = values[Item(row)] if values.ndim == 1 else values[Item(row, 0)]
        numeric[Item(row)] = Int64(value)
    return numeric^


def _threshold_grid[dtype: DType](
    lower: Scalar[dtype], upper: Scalar[dtype], count: Int,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Generate a response-dtype grid with both endpoints represented exactly."""
    if count < 1:
        raise Error("ValueError: thresholds must be positive")
    if not isfinite(lower) or not isfinite(upper) or lower > upper:
        raise Error("ValueError: invalid threshold bounds")
    if count == 1:
        return array[dtype]([lower], [1])
    if not isfinite(upper - lower):
        raise Error("ValueError: threshold range is too wide for the response dtype")
    var thresholds = linspace[dtype](lower, upper, count)
    thresholds[Item(count - 1)] = upper
    return thresholds^


struct _ThresholdCurve[dtype: DType](Movable):
    var thresholds: NDArray[Self.dtype]
    var scores: NDArray[DType.float64]
    var widened_from_float32: Bool

    def __init__(
        out self, var thresholds: NDArray[Self.dtype], var scores: NDArray[DType.float64],
        widened_from_float32: Bool = False,
    ):
        self.thresholds = thresholds^
        self.scores = scores^
        self.widened_from_float32 = widened_from_float32


@fieldwise_init
struct _ThresholdSelection[dtype: DType](Movable):
    var curve: _ThresholdCurve[Self.dtype]
    var best_index: Int


struct _ThresholdFit[E: Movable & Deinitable, dtype: DType](Movable):
    var estimator: Optional[Self.E]
    var selection: _ThresholdSelection[Self.dtype]

    def __init__(out self, var estimator: Self.E, var selection: _ThresholdSelection[Self.dtype]):
        self.estimator = estimator^
        self.selection = selection^


def _check_threshold_grid[dtype: DType](grid: NDArray[dtype]) raises:
    if grid.ndim != 1 or grid.size == 0:
        raise Error("ValueError: expected a nonempty threshold vector")
    for index in range(grid.size):
        var knot = grid[Item(index)]
        if not isfinite(knot) or (index > 0 and knot < grid[Item(index - 1)]):
            raise Error("ValueError: thresholds must be finite and ascending")


def _fold_threshold_bounds[dtype: DType](
    folds: List[_ThresholdCurve[dtype]],
) raises -> Tuple[Scalar[dtype], Scalar[dtype], Bool] where dtype.is_floating_point():
    if len(folds) == 0:
        raise Error("ValueError: threshold tuning requires at least one fold")
    var lower = inf[dtype]()
    var upper = -inf[dtype]()
    var lower_widened = False
    var upper_widened = False
    for fold in range(len(folds)):
        ref curve = folds[fold]
        ref knots = curve.thresholds
        if knots.ndim != 1 or knots.size == 0 or curve.scores.shape != knots.shape:
            raise Error("ValueError: threshold fold requires aligned nonempty vectors")
        _check_threshold_grid(knots)
        var first = knots[Item(0)]
        var last = knots[Item(knots.size - 1)]
        if abs(Float64(first) - Float64(last)) <= 1e-8 + 1e-5 * abs(Float64(last)):
            raise Error("ValueError: the estimator makes constant predictions on a fold")
        if first < lower:
            lower = first
            lower_widened = curve.widened_from_float32
        if last > upper:
            upper = last
            upper_widened = curve.widened_from_float32

    return lower, upper, lower_widened and upper_widened


def _select_threshold[dtype: DType](
    folds: List[_ThresholdCurve[dtype]], count: Int,
) raises -> _ThresholdSelection[dtype] where dtype.is_floating_point():
    var lower, upper, widened = _fold_threshold_bounds(folds)
    if widened:
        # NumPy linspace takes its dtype from the two selected endpoints.
        var grid = _threshold_grid(lower.cast[DType.float32](), upper.cast[DType.float32](), count)
        return _reduce_threshold_curves(folds, grid.astype[dtype]())
    return _reduce_threshold_curves(folds, _threshold_grid(lower, upper, count))


def _select_threshold[dtype: DType](
    folds: List[_ThresholdCurve[dtype]], grid: NDArray[dtype],
) raises -> _ThresholdSelection[dtype] where dtype.is_floating_point():
    _check_threshold_grid(grid)
    _ = _fold_threshold_bounds(folds)
    return _reduce_threshold_curves(folds, grid.contiguous())


def _reduce_threshold_curves[dtype: DType](
    folds: List[_ThresholdCurve[dtype]], var thresholds: NDArray[dtype],
) raises -> _ThresholdSelection[dtype] where dtype.is_floating_point():
    """Interpolate onto one grid and select the first maximum of the fold means."""
    var count = thresholds.size
    var means = zeros[DType.float64](Shape(count))
    for fold in range(len(folds)):
        ref curve = folds[fold]
        ref knots = curve.thresholds
        ref scores = curve.scores
        var right = 0
        for point in range(count):
            var threshold = thresholds[Item(point)]
            # Both grids ascend. Advance once through the knots, retaining
            # the last score at repeated knots as NumPy interpolation does.
            while right < knots.size and knots[Item(right)] <= threshold:
                right += 1
            var closest = max(0, right - 1)
            var score = scores[Item(closest)]
            if right > 0 and right < knots.size and threshold != knots[Item(closest)]:
                var left_knot = Float64(knots[Item(closest)])
                var right_knot = Float64(knots[Item(right)])
                var right_score = scores[Item(right)]
                var slope = (right_score - score) / (right_knot - left_knot)
                var interpolated = slope * (Float64(threshold) - left_knot) + score
                # The opposite endpoint can preserve a signed infinite score.
                if isnan(interpolated):
                    interpolated = slope * (Float64(threshold) - right_knot) + right_score
                    if isnan(interpolated) and score == right_score:
                        interpolated = score
                score = interpolated
            means[Item(point)] = means[Item(point)] + score

    var best = 0
    for point in range(count):
        var current = means[Item(point)] / Float64(len(folds))
        means[Item(point)] = current
        var incumbent = means[Item(best)]
        if not isnan(incumbent) and (isnan(current) or current > incumbent):
            best = point
    return _ThresholdSelection(_ThresholdCurve(thresholds^, means^), best)


comptime _NumericLabelDType[E: ClassifierClasses] = (
    E.ClassLabelDType if conforms_to(E, NumericClassifierClasses) else DType.int64
)
comptime _ThresholdLabel[E: ClassifierClasses] = (
    Scalar[_NumericLabelDType[E]] if conforms_to(E, NumericClassifierClasses) else String
)


@fieldwise_init
struct FixedThresholdParams[E: ClassifierClasses](Copyable):
    var estimator: Self.E.Params
    var threshold: Optional[Float64]
    var pos_label: Optional[_ThresholdLabel[Self.E]]
    var response_method: String


comptime _RequestsFitWeight[E: ClassifierClasses] = (
    conforms_to(E, WeightedSupervisedEstimator)
    and conforms_to(E.SampleWeight, Copyable & Deinitable)
    and (conforms_to(E, FitScoreMetadataRequestProvider)
         or conforms_to(E, FitMetadataRequestProvider))
)
comptime _FixedFitMetadataWeight[E: ClassifierClasses] = (
    E.FitMetadataWeight if conforms_to(E, FitWeightRouter)
    else E.SampleWeight if _RequestsFitWeight[E] else NoneType
)


struct FixedThresholdClassifier[E: ClassifierClasses & Deinitable](
    ClassifierClasses,
    NumericClassifierClasses where conforms_to(E, NumericClassifierClasses),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    LogProbabilityPredictor where conforms_to(E, LogProbabilityPredictor),
    DecisionFunction where conforms_to(E, DecisionFunction),
    InputFeatureCount where conforms_to(E, InputFeatureCount),
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    FitWeightRouter where (conforms_to(E, FitWeightRouter) or _RequestsFitWeight[E])
    and conforms_to(_FixedFitMetadataWeight[E], Copyable & Deinitable),
):
    """Apply a fixed threshold to an owned classifier's binary response.

    None represents the automatic threshold. Use a fitted estimator directly,
    or fit a clone of its configuration through this wrapper.
    """

    comptime Input = Self.E.Input
    comptime Target = Self.E.Target
    comptime Prediction = Self.Target
    comptime SampleWeight = Self.E.SampleWeight
    comptime FitMetadataWeight = downcast[_FixedFitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime ClassLabelDType = _NumericLabelDType[Self.E]
    comptime _InputDType = DType.float32 if Self.Input == NDArray[DType.float32] else DType.float64
    comptime _Labels = NDArray[Self.ClassLabelDType]
    comptime _Label = _ThresholdLabel[Self.E]
    comptime _UsesStringTarget = Self.Target == StringTarget
    comptime _ListLabel = Int if Self.Target == List[Int] else Self._Label
    comptime _UsesList = Self.Target == List[Self._ListLabel]
    comptime Params = FixedThresholdParams[Self.E]
    comptime Probabilities where conforms_to(
        Self.E, ProbabilityPredictor
    ) = Self.E.Probabilities
    comptime Decision where conforms_to(Self.E, DecisionFunction) = Self.E.Decision

    var estimator: Self.E
    var estimator_: Optional[Self.E]
    var threshold: Optional[Float64]
    var pos_label: Optional[Self._Label]
    var response_method: String

    def __init__(
        out self, var estimator: Self.E, *,
        threshold: Optional[Float64] = None, var pos_label: Optional[Self._Label] = None,
        var response_method: String = "auto",
    ):
        comptime assert Self._UsesStringTarget or Self._UsesList or (
            conforms_to(Self.E, NumericClassifierClasses) and Self.Target == Self._Labels
        ), "Expected dense Boolean or numeric arrays, Boolean, numeric or string lists, or StringTarget"
        comptime assert Self.ClassLabelDType in (
            DType.bool, DType.int32, DType.int64, DType.float32, DType.float64,
        ), "Expected Boolean, Int32, Int64, Float32 or Float64 labels"
        comptime assert Self.ClassLabelDType != DType.int32 or Self.Target == List[Int32], (
            "Int32 thresholds require List[Int32] targets"
        )
        comptime assert Self.Target != List[Int] or (
            conforms_to(Self.E, NumericClassifierClasses)
            and Self.ClassLabelDType == DType.int64
        ), (
            "Expected Int64 label selection for List[Int] targets"
        )
        comptime assert Self.Input == NDArray[Self._InputDType], (
            "Expected Float32 or Float64 dense features"
        )
        comptime assert (
            Self.SampleWeight == NDArray[DType.float64]
            or Self.SampleWeight == NDArray[DType.float32]
            or Self.SampleWeight == List[Float64]
        ), "Expected Float64 or Float32 array weights or List[Float64] weights"
        comptime assert conforms_to(Self.E, ProbabilityPredictor) or conforms_to(
            Self.E, DecisionFunction
        ), "Expected a probability or decision response"
        self.estimator = estimator^
        self.estimator_ = None
        self.threshold = threshold
        self.pos_label = pos_label^
        self.response_method = response_method^

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.estimator.get_params(deep), self.threshold,
            self.pos_label.copy(), self.response_method.copy(),
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.estimator.set_params(params.estimator)
        self.threshold = params.threshold
        self.pos_label = params.pos_label.copy()
        self.response_method = params.response_method.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, threshold: Optional[Float64] = None,
        var pos_label: Optional[Self._Label] = None,
        response_method: Optional[String] = None,
    ) -> ref[self] Self:
        if threshold:
            self.threshold = threshold
        if pos_label:
            self.pos_label = pos_label^
        if response_method:
            self.response_method = response_method.value().copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, var estimator: Self.E,
    ) -> ref[self] Self:
        self.estimator = estimator^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            clone(self.estimator), threshold=self.threshold, pos_label=self.pos_label.copy(),
            response_method=self.response_method.copy(),
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.estimator_) or self.estimator.__sklearn_is_fitted__()

    def _fitted_estimator(ref self) raises -> ref[self.estimator, self.estimator_.value()] Self.E:
        check_is_fitted(self)
        if self.estimator_:
            return self.estimator_.value()
        return self.estimator

    def _take_estimator(deinit self) -> Self.E:
        return self.estimator^

    def get_classes(self) raises -> Self.Target:
        return self._fitted_estimator().get_classes()

    def classes_(self) raises -> Self.Target:
        return self.get_classes()

    def get_n_features_in(self) raises -> Int where conforms_to(
        Self.E, InputFeatureCount
    ):
        return self._fitted_estimator().get_n_features_in()

    def _validate_fit(self, X: Self.Input, y: Self.Target) raises:
        if (
            self.response_method != "auto"
            and self.response_method != "predict_proba"
            and self.response_method != "decision_function"
        ):
            raise Error("ValueError: unknown response_method")
        var rows: Int
        comptime if Self._UsesStringTarget:
            ref values = rebind[StringTarget](y)
            if type_of_target(values) != "binary":
                raise Error("ValueError: only binary classification is supported")
            rows = values.rows()
        elif Self._UsesList and (
            Self._ListLabel == Float32 or Self._ListLabel == Float64
        ):
            comptime dtype = Self.ClassLabelDType
            ref values = rebind[List[Scalar[dtype]]](y)
            rows = len(values)
            if type_of_target(array[dtype](values, [rows])) != "binary":
                raise Error("ValueError: only binary classification is supported")
        elif Self._UsesList:
            ref values = rebind[List[Self._ListLabel]](y)
            rows = len(values)
            if rows > 0:
                ref first = values[0]
                var second = first.copy()
                for value in values:
                    if value != first:
                        if second == first:
                            second = value.copy()
                        elif value != second:
                            raise Error("ValueError: only binary classification is supported")
        else:
            ref values = rebind[Self._Labels](y)
            if type_of_target(values) != "binary":
                raise Error("ValueError: only binary classification is supported")
            rows = values.shape[0]
        ref features = rebind[NDArray[Self._InputDType]](X)
        if features.ndim != 2 or features.shape[0] != rows:
            raise Error("ValueError: expected a dense matrix with one row per target")

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._validate_fit(X, y)
        var estimator = clone(self.estimator)
        _ = estimator.fit(X, y)
        self.estimator_ = estimator^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        self._validate_fit(X, y)
        var estimator = clone(self.estimator)
        _ = estimator.fit(X, y, sample_weight=sample_weight)
        self.estimator_ = estimator^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self, FitWeightRouter):
        """Validate named fit weights and route them to the classifier."""
        _validate_threshold_metadata(metadata, self.get_fit_weight_requests(), "FixedThresholdClassifier")
        self.fit_with_routed_weights(X, y, metadata)
        return self

    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(Self, FitWeightRouter):
        comptime if conforms_to(Self.E, FitWeightRouter):
            return self.estimator.get_fit_weight_requests()
        else:
            return [self._fit_weight_request()]

    def _fit_weight_request(self) -> SampleWeightRequest:
        comptime if conforms_to(Self.E, FitScoreMetadataRequestProvider):
            return self.estimator.get_metadata_routing().fit.copy()
        elif conforms_to(Self.E, FitMetadataRequestProvider):
            return self.estimator.get_metadata_routing()
        else:
            return SampleWeightRequest()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self, FitWeightRouter):
        """Fit from parent-validated metadata, leaving sibling keys to their consumers."""
        self._validate_fit(X, y)
        var estimator = clone(self.estimator)
        self._apply_routed_fit(estimator, X, y, metadata)
        self.estimator_ = estimator^

    def _apply_routed_fit(
        self, mut estimator: Self.E, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self, FitWeightRouter):
        comptime if conforms_to(Self.E, FitWeightRouter):
            estimator.fit_with_routed_weights(
                X, y, rebind[Dict[String, Self.E.FitMetadataWeight]](metadata),
            )
        elif _RequestsFitWeight[Self.E]:
            var weight = self._fit_weight_request().route(metadata)
            self._fit_with_weights(
                estimator, X, y, rebind[Optional[Self.SampleWeight]](weight),
            )

    def _uses_probability(self, estimator: Self.E) raises -> Bool:
        if self.response_method == "auto":
            comptime if conforms_to(Self.E, ProbabilityAvailability):
                return estimator.has_predict_proba()
            else:
                return conforms_to(Self.E, ProbabilityPredictor)
        if self.response_method == "predict_proba":
            return True
        if self.response_method == "decision_function":
            return False
        raise Error("ValueError: unknown response_method")

    def has_predict_proba(self) raises -> Bool where conforms_to(
        Self.E, ProbabilityAvailability
    ):
        if self.estimator_:
            return self.estimator_.value().has_predict_proba()
        return self.estimator.has_predict_proba()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(
        Self.E, ProbabilityPredictor
    ):
        return self._fitted_estimator().predict_proba(X)

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(
        Self.E, LogProbabilityPredictor
    ):
        return self._fitted_estimator().predict_log_proba(X)

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(
        Self.E, DecisionFunction
    ):
        return self._fitted_estimator().decision_function(X)

    def _binary_labels(self) raises -> Tuple[Self._Label, Self._Label]:
        comptime if Self._UsesStringTarget:
            var labels = rebind_var[StringTarget](self.get_classes())
            if labels.rank() == 1 and labels.rows() == 2:
                return (
                    rebind_var[Self._Label](labels.get(0)),
                    rebind_var[Self._Label](labels.get(1)),
                )
        elif Self._UsesList:
            var labels = rebind_var[List[Self._ListLabel]](self.get_classes())
            if len(labels) == 2:
                comptime if Self._ListLabel == Int:
                    return (
                        rebind[Self._Label](Int64(rebind[Int](labels[0]))),
                        rebind[Self._Label](Int64(rebind[Int](labels[1]))),
                    )
                else:
                    return (
                        rebind_var[Self._Label](labels[0].copy()),
                        rebind_var[Self._Label](labels[1].copy()),
                    )
        else:
            var labels = rebind_var[Self._Labels](self.get_classes())
            if labels.ndim == 1 and labels.size == 2:
                return (
                    rebind[Self._Label](labels[Item(0)]),
                    rebind[Self._Label](labels[Item(1)]),
                )
        raise Error("ValueError: expected a fitted binary classifier with two classes")

    @staticmethod
    def _check_response[dtype: DType, probability: Bool](response: NDArray[dtype]) raises:
        comptime if probability:
            if response.ndim != 2 or response.shape[1] != 2:
                raise Error("ValueError: expected two probability columns")
        else:
            if response.ndim != 1:
                raise Error("ValueError: expected a rank-one binary decision response")

    @staticmethod
    def _response_at[dtype: DType, probability: Bool](
        response: NDArray[dtype], row: Int, positive_column: Int,
    ) raises -> Scalar[dtype]:
        comptime if probability:
            return response[Item(row, positive_column)]
        else:
            var score = response[Item(row)]
            return -score if positive_column == 0 else score

    def _threshold_response[
        response_dtype: DType, probability: Bool, grid_dtype: DType = response_dtype,
    ](
        self, response: NDArray[response_dtype], positive_column: Int,
        first: Self._Label, second: Self._Label,
        cutoff: Scalar[grid_dtype],
    ) raises -> Self.Prediction:
        ref positive_label = first if positive_column == 0 else second
        ref negative_label = second if positive_column == 0 else first
        var rows = response.shape[0]

        comptime compare_dtype = response_dtype if response_dtype == grid_dtype else DType.float64
        var cutoff_value = cutoff.cast[compare_dtype]()

        def is_positive(row: Int) raises {imm response, cutoff_value, positive_column} -> Bool:
            var value = Self._response_at[response_dtype, probability](
                response, row, positive_column,
            )
            return value.cast[compare_dtype]() >= cutoff_value

        comptime if Self._UsesList or Self._UsesStringTarget:
            var predicted = List[Self._ListLabel](capacity=rows)
            var positive: Self._ListLabel
            var negative: Self._ListLabel
            comptime if Self._ListLabel == Int:
                positive = rebind[Self._ListLabel](Int(rebind[Int64](positive_label)))
                negative = rebind[Self._ListLabel](Int(rebind[Int64](negative_label)))
            else:
                positive = rebind[Self._ListLabel](positive_label).copy()
                negative = rebind[Self._ListLabel](negative_label).copy()
            for row in range(rows):
                predicted.append(positive.copy() if is_positive(row) else negative.copy())
            comptime if Self._UsesStringTarget:
                return rebind_var[Self.Prediction](
                    StringTarget(rebind_var[List[String]](predicted^))
                )
            else:
                return rebind_var[Self.Prediction](predicted^)
        else:
            var predicted = Self._Labels(Shape(rows))
            var positive = rebind[Scalar[Self.ClassLabelDType]](positive_label)
            var negative = rebind[Scalar[Self.ClassLabelDType]](negative_label)
            for row in range(rows):
                predicted[Item(row)] = positive if is_positive(row) else negative
            return rebind_var[Self.Prediction](predicted^)

    def _predict_from[
        R: Movable, probability: Bool, wide_cutoff: Bool,
    ](
        self, var response: R, positive_column: Int,
        first: Self._Label, second: Self._Label,
    ) raises -> Self.Prediction:
        comptime dtype = DType.float32 if R == NDArray[DType.float32] else DType.float64
        comptime assert R == NDArray[dtype], "Expected Float32 or Float64 response"
        var values = rebind_var[NDArray[dtype]](response^)
        Self._check_response[dtype, probability](values)
        var cutoff = self.threshold.or_else(0.5 if probability else 0.0)
        comptime if wide_cutoff:
            return self._threshold_response[dtype, probability](
                values, positive_column, first, second, cutoff,
            )
        else:
            return self._threshold_response[dtype, probability](
                values, positive_column, first, second, Scalar[dtype](cutoff),
            )

    def _positive_column(self, first: Self._Label, second: Self._Label) raises -> Int:
        if not self.pos_label:
            return 1
        ref positive = self.pos_label.value()
        if positive == first:
            return 0
        if positive == second:
            return 1
        raise Error("ValueError: pos_label is not a fitted class")

    @staticmethod
    def _response_bounds[dtype: DType, probability: Bool](
        response: NDArray[dtype], column: Int,
    ) raises -> Tuple[Scalar[dtype], Scalar[dtype]] where dtype.is_floating_point():
        if response.shape[0] == 0:
            raise Error("ValueError: threshold tuning requires a nonempty response")
        var lower = inf[dtype]()
        var upper = -inf[dtype]()
        for row in range(response.shape[0]):
            var value = Self._response_at[dtype, probability](response, row, column)
            if not isfinite(value):
                raise Error("ValueError: threshold tuning requires finite responses")
            lower = min(lower, value)
            upper = max(upper, value)
        return lower, upper

    def _score_response_curve[
        dtype: DType, probability: Bool, Metadata: Movable, storage_dtype: DType = dtype,
    ](
        self, response: NDArray[dtype], count: Int, y: Self.Target, metadata: Metadata,
        score: def(Self.Target, Self.Target, Metadata) thin raises -> Float64,
    ) raises -> _ThresholdCurve[storage_dtype] where dtype.is_floating_point() and conforms_to(Self.Target, Deinitable):
        """Score the held-out binary response on its own automatic grid."""
        Self._check_response[dtype, probability](response)
        var first, second = self._binary_labels()
        var column = self._positive_column(first, second)
        var lower, upper = Self._response_bounds[dtype, probability](response, column)
        return self._score_threshold_grid[dtype, probability, storage_dtype=storage_dtype](
            response, _threshold_grid(lower, upper, count), column, first, second,
            y, metadata, score,
        )

    def _score_response_curve[
        dtype: DType, probability: Bool, grid_dtype: DType,
        Metadata: Movable,
    ](
        self, response: NDArray[dtype], grid: NDArray[grid_dtype], y: Self.Target, metadata: Metadata,
        score: def(Self.Target, Self.Target, Metadata) thin raises -> Float64,
    ) raises -> _ThresholdCurve[grid_dtype] where dtype.is_floating_point() and grid_dtype.is_floating_point() and conforms_to(Self.Target, Deinitable):
        """Score one held-out response at the supplied cutoffs."""
        _check_threshold_grid(grid)
        Self._check_response[dtype, probability](response)
        var first, second = self._binary_labels()
        var column = self._positive_column(first, second)
        _ = Self._response_bounds[dtype, probability](response, column)
        return self._score_threshold_grid[dtype, probability](
            response, grid.contiguous(), column, first, second, y, metadata, score,
        )

    def _score_threshold_grid[
        dtype: DType, probability: Bool, grid_dtype: DType,
        Metadata: Movable, storage_dtype: DType = grid_dtype,
    ](
        self, response: NDArray[dtype], var thresholds: NDArray[grid_dtype],
        column: Int, first: Self._Label, second: Self._Label, y: Self.Target, metadata: Metadata,
        score: def(Self.Target, Self.Target, Metadata) thin raises -> Float64,
    ) raises -> _ThresholdCurve[storage_dtype] where conforms_to(Self.Target, Deinitable):
        var scores = NDArray[DType.float64](Shape(thresholds.size))
        for point in range(thresholds.size):
            var labels = self._threshold_response[dtype, probability, grid_dtype](
                response, column, first, second, thresholds[Item(point)],
            )
            scores[Item(point)] = score(y, labels, metadata)
        comptime if storage_dtype == grid_dtype:
            return _ThresholdCurve(rebind_var[NDArray[storage_dtype]](thresholds^), scores^)
        else:
            comptime assert grid_dtype == DType.float32 and storage_dtype == DType.float64
            return _ThresholdCurve(
                thresholds.astype[storage_dtype](), scores^, widened_from_float32=True,
            )

    def _target_rows(self, y: Self.Target, rows: IndexArray) raises -> Self.Target:
        comptime if Self._UsesStringTarget:
            ref values = rebind[StringTarget](y)
            var selected = List[String](capacity=rows.size)
            for index in range(rows.size):
                selected.append(values.get(Int(rows[Item(index)])))
            if values.rank() == 2:
                return rebind_var[Self.Target](StringTarget(selected, rows.size, 1))
            return rebind_var[Self.Target](StringTarget(selected^))
        elif Self._UsesList:
            return rebind_var[Self.Target](
                select_rows(rebind[List[Self._ListLabel]](y), rows)
            )
        else:
            return rebind_var[Self.Target](select_rows(rebind[Self._Labels](y), rows))

    def _fit_threshold_estimator(
        self, X: Self.Input, y: Self.Target,
        weights: Optional[Self.SampleWeight],
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.E:
        var estimator = clone(self.estimator)
        comptime if conforms_to(Self, FitWeightRouter):
            if len(metadata) != 0:
                self._apply_routed_fit(estimator, X, y, metadata)
                return estimator^
        self._fit_with_weights(estimator, X, y, weights)
        return estimator^

    def _fit_with_weights(
        self, mut estimator: Self.E, X: Self.Input, y: Self.Target,
        weights: Optional[Self.SampleWeight],
    ) raises:
        if weights:
            ref weight = weights.value()
            comptime if conforms_to(Self.E, WeightedSupervisedEstimator):
                _ = estimator.fit(X, y, sample_weight=weight)
            else:
                raise Error("ValueError: estimator does not support weighted fit")
        else:
            _ = estimator.fit(X, y)

    @staticmethod
    def _fit_weight_rows[W: Movable & Deinitable](
        weight: W, rows: IndexArray, samples: Int,
    ) raises -> W:
        comptime if W == List[Float64]:
            ref values = rebind[List[Float64]](weight)
            if len(values) != samples:
                raise Error("ValueError: expected one fit weight per sample")
            return rebind_var[W](select_rows(values, rows))
        elif W == NDArray[DType.float32] or W == NDArray[DType.float64]:
            comptime dtype = DType.float32 if W == NDArray[DType.float32] else DType.float64
            ref values = rebind[NDArray[dtype]](weight)
            if values.ndim != 1 or values.size != samples:
                raise Error("ValueError: expected one fit weight per sample")
            return rebind_var[W](select_rows(values, rows))
        else:
            raise Error("TypeError: expected a dense array or List[Float64] for fit weights")

    def _fit_threshold_fold(
        self, X: NDArray[Self._InputDType], y: Self.Target, train: IndexArray,
        fit_weights: Optional[Self.SampleWeight],
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.E where conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        var features = select_rows(X, train, columns=train) if pairwise_input(
            self.estimator
        ) else select_rows(X, train)
        var weights: Optional[Self.SampleWeight] = None
        if fit_weights:
            ref weight = fit_weights.value()
            weights = Self._fit_weight_rows(weight, train, X.shape[0])
        var routed = Dict[String, Self.FitMetadataWeight]()
        comptime if conforms_to(Self, FitWeightRouter):
            if len(metadata) != 0:
                for request in self.get_fit_weight_requests():
                    var name = request.requested_name()
                    if name and name.value() in metadata and name.value() not in routed:
                        routed[name.value()] = Self._fit_weight_rows(
                            metadata[name.value()], train, X.shape[0],
                        )
        return self._fit_threshold_estimator(
            rebind[Self.Input](features), self._target_rows(y, train), weights, routed,
        )

    def _score_held_out[grid_dtype: DType](
        self, X: Self.Input, y: Self.Target, samples: Int,
        count: Int, grid: Optional[NDArray[grid_dtype]],
        weights: Optional[NDArray[DType.float64]],
        score: def(Self.Target, Self.Target, Optional[NDArray[DType.float64]]) thin raises -> Float64,
    ) raises -> _ThresholdCurve[grid_dtype] where grid_dtype.is_floating_point() and conforms_to(Self.Target, Deinitable):
        if self._uses_probability(self._fitted_estimator()):
            comptime if conforms_to(Self.E, ProbabilityPredictor):
                comptime if Self.E.Probabilities == NDArray[DType.float32]:
                    return self._score_held_out_response[DType.float32, True](
                        X, y, samples, count, grid, weights, score,
                    )
                else:
                    return self._score_held_out_response[DType.float64, True](
                        X, y, samples, count, grid, weights, score,
                    )
            else:
                raise Error("ValueError: estimator does not provide predict_proba")
        comptime if conforms_to(Self.E, DecisionFunction):
            comptime if Self.E.Decision == NDArray[DType.float32]:
                return self._score_held_out_response[DType.float32, False](
                    X, y, samples, count, grid, weights, score,
                )
            else:
                return self._score_held_out_response[DType.float64, False](
                    X, y, samples, count, grid, weights, score,
                )
        else:
            raise Error("ValueError: estimator does not provide decision_function")

    def _score_held_out_response[response_dtype: DType, probability: Bool, grid_dtype: DType](
        self, X: Self.Input, y: Self.Target, samples: Int,
        count: Int, grid: Optional[NDArray[grid_dtype]],
        weights: Optional[NDArray[DType.float64]],
        score: def(Self.Target, Self.Target, Optional[NDArray[DType.float64]]) thin raises -> Float64,
    ) raises -> _ThresholdCurve[grid_dtype] where response_dtype.is_floating_point() and grid_dtype.is_floating_point() and conforms_to(Self.Target, Deinitable):
        var response: NDArray[response_dtype]
        comptime if probability:
            comptime if conforms_to(Self.E, ProbabilityPredictor):
                comptime assert Self.E.Probabilities == NDArray[response_dtype]
                response = rebind_var[NDArray[response_dtype]](self.predict_proba(X))
            else:
                raise Error("ValueError: estimator does not provide predict_proba")
        else:
            comptime if conforms_to(Self.E, DecisionFunction):
                comptime assert Self.E.Decision == NDArray[response_dtype]
                response = rebind_var[NDArray[response_dtype]](self.decision_function(X))
            else:
                raise Error("ValueError: estimator does not provide decision_function")
        if response.ndim == 0 or response.shape[0] != samples:
            raise Error("ValueError: expected one response per held-out sample")
        if grid:
            ref cutoffs = grid.value()
            return self._score_response_curve[response_dtype, probability](
                response, cutoffs, y, weights, score,
            )
        comptime if response_dtype == grid_dtype or grid_dtype == DType.float64:
            return self._score_response_curve[response_dtype, probability, storage_dtype=grid_dtype](
                response, count, y, weights, score,
            )
        else:
            raise Error("ValueError: automatic thresholds require Float64 curve storage")

    def _fit_tuned_threshold[grid_dtype: DType](
        self, X: Self.Input, y: Self.Target, folds: List[IndexSplit],
        score: def(Self.Target, Self.Target, Optional[NDArray[DType.float64]]) thin raises -> Float64,
        *, count: Int = 100, grid: Optional[NDArray[grid_dtype]] = None,
        refit: Bool = True, fit_weights: Optional[Self.SampleWeight] = None,
        score_weights: Optional[NDArray[DType.float64]] = None,
        prefit: Bool = False,
        pos_label: Optional[Self._Label] = None,
        metadata: Dict[String, Self.FitMetadataWeight] = {},
    ) raises -> _ThresholdFit[Self.E, grid_dtype] where grid_dtype.is_floating_point() and conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        """Select a cutoff from validation responses and retain the classifier."""
        self._validate_fit(X, y)
        if grid:
            _check_threshold_grid(grid.value())
        elif count < 1:
            raise Error("ValueError: thresholds must be positive")
        ref features = rebind[NDArray[Self._InputDType]](X)
        var samples = features.shape[0]
        if score_weights:
            ref weight = score_weights.value()
            if weight.ndim != 1 or weight.size != samples:
                raise Error("ValueError: expected one score weight per sample")

        if prefit:
            comptime if conforms_to(Self.E, Copyable):
                var model = Self(
                    self.estimator.copy(), pos_label=pos_label.copy(),
                    response_method=self.response_method.copy(),
                )
                var curves = List[_ThresholdCurve[grid_dtype]](capacity=1)
                curves.append(model._score_held_out(
                    X, y, samples, count, grid, score_weights, score,
                ))
                var selection = Self._select_cutoff(curves, count, grid)
                return _ThresholdFit((model^)._take_estimator(), selection^)
            else:
                raise Error("TypeError: prefit CV requires a copyable estimator or FrozenEstimator")

        if len(folds) == 0:
            raise Error("ValueError: threshold tuning requires at least one fold")
        if not refit and len(folds) != 1:
            raise Error("ValueError: several folds require refit=True")
        for index in range(len(folds)):
            folds[index].validate(samples)
            if folds[index].train.size == 0 or folds[index].test.size == 0:
                raise Error("ValueError: threshold folds require nonempty train and test indices")

        var final_estimator = self._fit_threshold_estimator(X, y, fit_weights, metadata) if refit else (
            self._fit_threshold_fold(features, y, folds[0].train, fit_weights, metadata)
        )
        var curves = List[_ThresholdCurve[grid_dtype]](capacity=len(folds))
        for index in range(len(folds)):
            ref fold = folds[index]
            var estimator = self._fit_threshold_fold(features, y, fold.train, fit_weights, metadata)
            var model = Self(
                estimator^, pos_label=pos_label.copy(), response_method=self.response_method.copy(),
            )
            var held_out = select_rows(features, fold.test, columns=fold.train) if pairwise_input(
                self.estimator
            ) else select_rows(features, fold.test)
            var weights: Optional[NDArray[DType.float64]] = None
            if score_weights:
                ref weight = score_weights.value()
                weights = select_rows(weight, fold.test)
            curves.append(model._score_held_out(
                rebind[Self.Input](held_out), self._target_rows(y, fold.test), fold.test.size,
                count, grid, weights, score,
            ))
        return _ThresholdFit(final_estimator^, Self._select_cutoff(curves, count, grid))

    @staticmethod
    def _select_cutoff[dtype: DType](
        curves: List[_ThresholdCurve[dtype]], count: Int, grid: Optional[NDArray[dtype]],
    ) raises -> _ThresholdSelection[dtype] where dtype.is_floating_point():
        if grid:
            return _select_threshold(curves, grid.value())
        return _select_threshold(curves, count)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self._predict[False](X)

    def _predict[wide_cutoff: Bool](self, X: Self.Input) raises -> Self.Prediction:
        var first, second = self._binary_labels()
        var column = self._positive_column(first, second)

        if self._uses_probability(self._fitted_estimator()):
            comptime if conforms_to(Self.E, ProbabilityPredictor):
                return self._predict_from[Self.Probabilities, True, wide_cutoff](
                    self.predict_proba(X), column, first, second,
                )
        else:
            comptime if conforms_to(Self.E, DecisionFunction):
                return self._predict_from[Self.Decision, False, wide_cutoff](
                    self.decision_function(X), column, first, second,
                )
        raise Error("ValueError: estimator does not provide the requested response_method")

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self._score[False](X, y, sample_weight)

    def _score[wide_cutoff: Bool](
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
    ) raises -> Float64:
        comptime if Self.SampleWeight == NDArray[DType.float64]:
            return self._accuracy(
                y, self._predict[wide_cutoff](X), rebind[Optional[NDArray[DType.float64]]](sample_weight),
            )
        var weights: Optional[NDArray[DType.float64]] = None
        if sample_weight:
            comptime if Self.SampleWeight == List[Float64]:
                ref weight = rebind[List[Float64]](sample_weight.value())
                weights = array[DType.float64](weight, [len(weight)])
            else:
                ref weight = rebind[NDArray[DType.float32]](sample_weight.value())
                if weight.ndim != 1:
                    raise Error("ValueError: sample_weight must be a vector")
                # NuMojo astype loads linearly, so widen through the logical stride.
                var widened = NDArray[DType.float64](weight.shape)
                for row in range(weight.size):
                    widened[Item(row)] = Float64(weight[Item(row)])
                weights = widened^
        return self._accuracy(y, self._predict[wide_cutoff](X), weights)

    def _accuracy(
        self, y: Self.Target, var predicted: Self.Prediction,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if Self._UsesStringTarget:
            return accuracy_score(
                rebind[StringTarget](y), rebind_var[StringTarget](predicted^),
                sample_weight=weights,
            )
        elif Self._UsesList and (Self._ListLabel == Int or Self._ListLabel == String):
            return accuracy_score(
                rebind[List[Self._ListLabel]](y),
                rebind_var[List[Self._ListLabel]](predicted^), sample_weight=weights,
            )
        elif Self._UsesList:
            comptime dtype = Self.ClassLabelDType
            ref actual = rebind[List[Scalar[dtype]]](y)
            var estimates = rebind_var[List[Scalar[dtype]]](predicted^)
            return accuracy_score(
                _list_label_vector(actual), _list_label_vector(estimates),
                sample_weight=weights,
            )
        else:
            return accuracy_score(
                rebind[Self._Labels](y), rebind_var[Self._Labels](predicted^), sample_weight=weights,
            )

    @staticmethod
    def _score_labels_at_cutoff[metric: StaticString, average: StaticString = ""](
        y: Self.Target, predicted: Self.Prediction,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if Self._UsesStringTarget:
            return _score_labels[metric=metric](
                rebind[StringTarget](y), rebind[StringTarget](predicted), weights, String(average),
            )
        elif Self._UsesList and (Self._ListLabel == Int or Self._ListLabel == String):
            return _score_labels[metric=metric](
                rebind[List[Self._ListLabel]](y),
                rebind[List[Self._ListLabel]](predicted), weights, String(average),
            )
        elif Self._UsesList:
            comptime dtype = Self.ClassLabelDType
            ref actual = rebind[List[Scalar[dtype]]](y)
            ref estimates = rebind[List[Scalar[dtype]]](predicted)
            return _score_labels[metric=metric](
                _list_label_vector(actual), _list_label_vector(estimates),
                weights, String(average),
            )
        else:
            return _score_labels[metric=metric](
                rebind[Self._Labels](y), rebind[Self._Labels](predicted), weights, String(average),
            )


    @staticmethod
    def _score_ranking_at_cutoff[average_precision: Bool](
        y: Self.Target, predicted: Self.Prediction,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        # Preserve prediction order and ties before converting to floating-point scores.
        comptime if Self._UsesList:
            ref labels = rebind[List[Self._ListLabel]](predicted)
            var scores = NDArray[DType.float64](Shape(len(labels)))
            var pivot = labels[0].copy()
            for row in range(len(labels)):
                scores[Item(row)] = Float64(Int(labels[row] > pivot) - Int(labels[row] < pivot))
            comptime if Self._ListLabel == Int:
                return Self._rank_cutoff[average_precision](rebind[List[Int]](y), scores, weights)
            else:
                comptime dtype = Self.ClassLabelDType
                var actual = _list_label_vector(rebind[List[Scalar[dtype]]](y))
                return Self._rank_cutoff[average_precision](actual, scores, weights)
        else:
            ref labels = rebind[Self._Labels](predicted)
            var scores = NDArray[DType.float64](labels.shape)
            var pivot = labels[Item(0)]
            for row in range(labels.size):
                var label = labels[Item(row)]
                scores[Item(row)] = Float64(Int(label > pivot) - Int(label < pivot))
            return Self._rank_cutoff[average_precision](rebind[Self._Labels](y), scores, weights)

    @staticmethod
    def _rank_cutoff[average_precision: Bool, dtype: DType](
        y: NDArray[dtype], scores: NDArray[DType.float64], weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if average_precision:
            return average_precision_score(y, scores, sample_weight=weights)
        else:
            return roc_auc_score(y, scores, sample_weight=weights)

    @staticmethod
    def _rank_cutoff[average_precision: Bool](
        y: List[Int], scores: NDArray[DType.float64], weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if average_precision:
            return average_precision_score(y, scores, sample_weight=weights)
        else:
            return roc_auc_score(y, scores, sample_weight=weights)

    @staticmethod
    def _score_hard_response_at_cutoff[metric: StaticString](
        y: Self.Target, predicted: Self.Prediction,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        # sklearn passes the hard predictions to the metric. Log loss retains
        # Float32 predictions when choosing its clipping epsilon.
        comptime label_dtype = Self.ClassLabelDType
        comptime score_dtype = DType.float32 if label_dtype == DType.float32 and (
            metric == "neg_log_loss" or metric == "d2_log_loss_score"
        ) else DType.float64
        comptime if Self._UsesStringTarget:
            ref labels = rebind[StringTarget](predicted)
            var scores = NDArray[DType.float64](Shape(labels.rows()))
            for row in range(labels.rows()):
                scores[Item(row)] = Float64(labels.get(row))
            return _score_response_metric(rebind[StringTarget](y).values(), scores, weights, String(metric))
        elif Self.Target == List[String]:
            ref labels = rebind[List[String]](predicted)
            var scores = NDArray[DType.float64](Shape(len(labels)))
            for row in range(len(labels)):
                scores[Item(row)] = Float64(labels[row])
            return _score_response_metric(rebind[List[String]](y), scores, weights, String(metric))
        elif Self.Target == List[Int]:
            ref labels = rebind[List[Int]](predicted)
            var scores = NDArray[DType.float64](Shape(len(labels)))
            for row in range(len(labels)):
                scores[Item(row)] = Float64(labels[row])
            return _score_response_metric(rebind[List[Int]](y), scores, weights, String(metric))
        elif Self._UsesList:
            ref labels = rebind[List[Scalar[label_dtype]]](predicted)
            var scores = NDArray[score_dtype](Shape(len(labels)))
            for row in range(len(labels)):
                scores[Item(row)] = labels[row].cast[score_dtype]()
            var actual = _list_label_vector(rebind[List[Scalar[label_dtype]]](y))
            return _score_response_metric(actual, scores, weights, String(metric))
        else:
            ref labels = rebind[Self._Labels](predicted)
            var scores = NDArray[score_dtype](labels.shape)
            for row in range(labels.size):
                scores[Item(row)] = labels[Item(row)].cast[score_dtype]()
            return _score_response_metric(rebind[Self._Labels](y), scores, weights, String(metric))

    @staticmethod
    def _score_regression_at_cutoff[metric: StaticString](
        y: Self.Target, predicted: Self.Prediction,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        comptime if metric == "neg_max_error":
            if weights:
                raise Error("TypeError: scorer 'neg_max_error' does not accept sample_weight")
        comptime if metric == "neg_max_error" or metric == "neg_median_absolute_error":
            comptime if Self._UsesStringTarget or Self.Target == List[String]:
                raise Error(t"ValueError: scorer '{metric}' requires numeric labels")
        comptime if Self.ClassLabelDType == DType.bool:
            comptime if metric == "neg_max_error" or metric == "neg_median_absolute_error":
                raise Error(t"TypeError: scorer '{metric}' does not support Boolean subtraction")
            else:
                return _score_regression(
                    String(metric), Self._boolean_labels_for_metric(y),
                    Self._boolean_labels_for_metric(predicted), weights,
                )
        elif Self._UsesStringTarget:
            return _score_regression(
                String(metric), _string_regression_labels(rebind[StringTarget](y).values()),
                _string_regression_labels(rebind[StringTarget](predicted).values()), weights,
            )
        elif Self.Target == List[String]:
            return _score_regression(
                String(metric), _string_regression_labels(rebind[List[String]](y)),
                _string_regression_labels(rebind[List[String]](predicted)), weights,
            )
        elif Self.Target == List[Int]:
            ref actual = rebind[List[Int]](y)
            ref labels = rebind[List[Int]](predicted)
            var targets = NDArray[DType.int64](Shape(len(actual)))
            var estimates = NDArray[DType.int64](Shape(len(labels)))
            for row in range(len(actual)):
                targets[Item(row)] = Int64(actual[row])
                estimates[Item(row)] = Int64(labels[row])
            return _score_regression(String(metric), targets, estimates, weights)
        elif Self._UsesList:
            comptime dtype = Self.ClassLabelDType
            return _score_regression(
                String(metric), _list_label_vector(rebind[List[Scalar[dtype]]](y)),
                _list_label_vector(rebind[List[Scalar[dtype]]](predicted)), weights,
            )
        else:
            return _score_regression(
                String(metric), rebind[Self._Labels](y), rebind[Self._Labels](predicted), weights,
            )

    @staticmethod
    def _boolean_labels_for_metric(labels: Self.Target) raises -> IndexArray:
        comptime if Self._UsesList:
            ref values = rebind[List[Scalar[DType.bool]]](labels)
            var numeric = IndexArray(Shape(len(values)))
            for row in range(len(values)):
                numeric[Item(row)] = Int64(values[row])
            return numeric^
        else:
            return _boolean_metric_labels(rebind[NDArray[DType.bool]](labels))

    @staticmethod
    def _score_partition_at_cutoff[metric: StaticString](
        y: Self.Target, predicted: Self.Prediction,
        weights: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        if weights:
            raise Error(t"TypeError: scorer '{metric}' does not accept sample_weight")
        comptime if Self.ClassLabelDType == DType.bool:
            return _score_partition(
                Self._boolean_labels_for_metric(y), Self._boolean_labels_for_metric(predicted),
                String(metric),
            )
        else:
            return _score_partition(y, predicted, String(metric))


comptime _ThresholdGrid = Variant[Int, NDArray[DType.float32], NDArray[DType.float64]]
comptime _ThresholdScorer[Y: Movable] = def(
    Y, Y, Optional[NDArray[DType.float64]],
) thin raises -> Float64


comptime _ThresholdScoring[Y: Movable] = Variant[
    Optional[_ThresholdScorer[Y]], String,
]


struct _ThresholdCV(Copyable):
    var count: Int
    var fraction: Optional[Float64]
    var folds: Optional[List[IndexSplit]]
    var mode: Optional[String]

    @implicit
    def __init__(out self, count: Int):
        self.count = count
        self.fraction = None
        self.folds = None
        self.mode = None

    @implicit
    def __init__(out self, fraction: Float64):
        self.count = 0
        self.fraction = fraction
        self.folds = None
        self.mode = None

    @implicit
    def __init__(out self, folds: List[IndexSplit]):
        self.count = 0
        self.fraction = None
        self.folds = Self._copy_folds(folds)
        self.mode = None

    @implicit
    def __init__(out self, var mode: String):
        self.count = 0
        self.fraction = None
        self.folds = None
        self.mode = mode^

    def __init__(out self, *, copy: Self):
        self.count = copy.count
        self.fraction = copy.fraction
        self.folds = None
        self.mode = copy.mode.copy()
        if copy.folds:
            self.folds = Self._copy_folds(copy.folds.value())

    @staticmethod
    def _copy_folds(folds: List[IndexSplit]) -> List[IndexSplit]:
        var result = List[IndexSplit](capacity=len(folds))
        for index in range(len(folds)):
            ref fold = folds[index]
            result.append(IndexSplit(fold.train.copy(), fold.test.copy()))
        return result^


comptime _TunedFitMetadataWeight[E: ClassifierClasses] = (
    NDArray[DType.float64] if _FixedFitMetadataWeight[E] == NoneType else _FixedFitMetadataWeight[E]
)


@fieldwise_init
struct TunedThresholdParams[
    E: ClassifierClasses, CV: Copyable & Deinitable = _ThresholdCV,
](Copyable):
    var estimator: Self.E.Params
    var scoring: _ThresholdScoring[Self.E.Target]
    var response_method: String
    var thresholds: _ThresholdGrid
    var cv: Self.CV
    var refit: Bool
    var random_state: Optional[Int]
    var store_cv_results: Bool
    var pos_label: Optional[_ThresholdLabel[Self.E]]


@fieldwise_init
struct ThresholdCVResults(Copyable):
    var thresholds: NDArray[DType.float64]
    var scores: NDArray[DType.float64]


struct TunedThresholdClassifierCV[
    E: ClassifierClasses & Deinitable, CV: Copyable & Deinitable = _ThresholdCV,
](
    ClassifierClasses,
    NumericClassifierClasses where conforms_to(E, NumericClassifierClasses),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    LogProbabilityPredictor where conforms_to(E, LogProbabilityPredictor),
    DecisionFunction where conforms_to(E, DecisionFunction),
    InputFeatureCount where conforms_to(E, InputFeatureCount),
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    FitWeightRouter where (conforms_to(E, FitWeightRouter) or _RequestsFitWeight[E])
    and conforms_to(_TunedFitMetadataWeight[E], Copyable & Deinitable)
    and conforms_to(E.Target, Deinitable) and conforms_to(E.SampleWeight, Deinitable),
):
    """Tune a cutoff on held-out responses from a binary classifier."""

    comptime Params = TunedThresholdParams[Self.E, Self.CV]
    comptime Input = Self.E.Input
    comptime Target = Self.E.Target
    comptime Prediction = Self.Target
    comptime SampleWeight = Self.E.SampleWeight
    comptime ClassLabelDType = _NumericLabelDType[Self.E]
    comptime Probabilities where conforms_to(Self.E, ProbabilityPredictor) = Self.E.Probabilities
    comptime Decision where conforms_to(Self.E, DecisionFunction) = Self.E.Decision
    comptime _Fixed = FixedThresholdClassifier[Self.E]
    comptime FitMetadataWeight = downcast[_TunedFitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime _FitMetadata = Dict[String, Self._Fixed.FitMetadataWeight]
    comptime _Label = _ThresholdLabel[Self.E]
    comptime _Weights = Optional[NDArray[DType.float64]]
    comptime SplitTarget = Self.CV.Target if conforms_to(Self.CV, CrossValidator) else NoneType
    comptime Groups = Self.CV.Groups if conforms_to(Self.CV, CrossValidator) else NoneType

    var _model: Self._Fixed
    var _pos_label: Optional[Self._Label]
    var scoring: _ThresholdScoring[Self.Target]
    var thresholds: _ThresholdGrid
    var cv: Self.CV
    var refit: Bool
    var random_state: Optional[Int]
    var store_cv_results: Bool
    var _best_score: Optional[Float64]
    var _cv_results: Optional[ThresholdCVResults]
    var _score_weight_request: SampleWeightRequest

    def __init__(
        out self, var estimator: Self.E, *,
        scoring: Optional[_ThresholdScorer[Self.Target]] = None,
        var response_method: String = "auto", var thresholds: _ThresholdGrid = 100,
        var cv: _ThresholdCV = 5, refit: Bool = True, random_state: Optional[Int] = None,
        store_cv_results: Bool = False,
        var pos_label: Optional[_ThresholdLabel[Self.E]] = None,
    ) where Self.CV == _ThresholdCV:
        self = Self(
            estimator^, rebind_var[Self.CV](cv^), _ThresholdScoring[Self.Target](scoring),
            response_method^, thresholds^, refit, random_state, store_cv_results, pos_label^,
        )

    def __init__(
        out self, var estimator: Self.E, *,
        scoring: Optional[_ThresholdScorer[Self.Target]] = None,
        var response_method: String = "auto", var thresholds: _ThresholdGrid = 100,
        var cv: Self.CV, refit: Bool = True, random_state: Optional[Int] = None,
        store_cv_results: Bool = False,
        var pos_label: Optional[_ThresholdLabel[Self.E]] = None,
    ) where conforms_to(Self.CV, CrossValidator):
        self = Self(
            estimator^, cv^, _ThresholdScoring[Self.Target](scoring),
            response_method^, thresholds^, refit, random_state, store_cv_results, pos_label^,
        )

    def __init__(
        out self, var estimator: Self.E, *,
        var scoring: String,
        var response_method: String = "auto", var thresholds: _ThresholdGrid = 100,
        var cv: _ThresholdCV = 5, refit: Bool = True, random_state: Optional[Int] = None,
        store_cv_results: Bool = False,
        var pos_label: Optional[_ThresholdLabel[Self.E]] = None,
    ) where Self.CV == _ThresholdCV:
        self = Self(
            estimator^, rebind_var[Self.CV](cv^), _ThresholdScoring[Self.Target](scoring^),
            response_method^, thresholds^, refit, random_state, store_cv_results, pos_label^,
        )

    def __init__(
        out self, var estimator: Self.E, *,
        var scoring: String,
        var response_method: String = "auto", var thresholds: _ThresholdGrid = 100,
        var cv: Self.CV, refit: Bool = True, random_state: Optional[Int] = None,
        store_cv_results: Bool = False,
        var pos_label: Optional[_ThresholdLabel[Self.E]] = None,
    ) where conforms_to(Self.CV, CrossValidator):
        self = Self(
            estimator^, cv^, _ThresholdScoring[Self.Target](scoring^),
            response_method^, thresholds^, refit, random_state, store_cv_results, pos_label^,
        )

    def __init__(
        out self, var estimator: Self.E, var cv: Self.CV,
        var scoring: _ThresholdScoring[Self.Target], var response_method: String,
        var thresholds: _ThresholdGrid, refit: Bool, random_state: Optional[Int],
        store_cv_results: Bool, var pos_label: Optional[_ThresholdLabel[Self.E]],
    ):
        self._model = Self._Fixed(estimator^, response_method=response_method^)
        self._pos_label = pos_label^
        self.scoring = scoring^
        self.thresholds = thresholds^
        self.cv = cv^
        self.refit = refit
        self.random_state = random_state
        self.store_cv_results = store_cv_results
        self._best_score = None
        self._cv_results = None
        self._score_weight_request = SampleWeightRequest(False)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self._model.estimator.get_params(deep), self.scoring.copy(),
            self._model.response_method.copy(), self.thresholds.copy(), self.cv.copy(),
            self.refit, self.random_state, self.store_cv_results, self._pos_label.copy(),
        )

    def set_params[
        origin: MutOrigin, params_origin: ImmOrigin,
    ](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        _ = self._model.estimator.set_params(params.estimator)
        self.scoring = params.scoring.copy()
        self._model.response_method = params.response_method.copy()
        self.thresholds = params.thresholds.copy()
        self.cv = params.cv.copy()
        self.refit = params.refit
        self.random_state = params.random_state
        self.store_cv_results = params.store_cv_results
        self._pos_label = params.pos_label.copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        var tuner = Self(
            clone(self._model.estimator), self.cv.copy(), self.scoring.copy(),
            self._model.response_method.copy(), self.thresholds.copy(), self.refit,
            self.random_state, self.store_cv_results, self._pos_label.copy(),
        )
        tuner._score_weight_request = self._score_weight_request.copy()
        return tuner^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._best_score)

    def estimator_(ref self) raises -> ref[origin_of(self._model.estimator_.value())] Self.E:
        check_is_fitted(self)
        return self._model.estimator_.value()

    def best_threshold_(self) raises -> Float64:
        check_is_fitted(self)
        return self._model.threshold.value()

    def best_score_(self) raises -> Float64:
        check_is_fitted(self)
        return self._best_score.value()

    def cv_results_(self) raises -> ThresholdCVResults:
        check_is_fitted(self)
        if not self._cv_results:
            raise Error("AttributeError: fit with store_cv_results=True to record cv_results_")
        return self._cv_results.value().copy()

    @staticmethod
    def _split_labels(y: Self.Target) raises -> SplitLabels:
        comptime if Self._Fixed._UsesStringTarget:
            return SplitLabels(rebind[StringTarget](y))
        elif not Self._Fixed._UsesList:
            return SplitLabels._numeric(rebind[Self._Fixed._Labels](y))
        elif Self._Fixed._ListLabel == String:
            return SplitLabels(rebind[List[String]](y))
        elif Self._Fixed._ListLabel == Int:
            ref values = rebind[List[Int]](y)
            var encoded = IndexArray(Shape(len(values)))
            for row in range(len(values)):
                encoded[Item(row)] = Int64(values[row])
            return SplitLabels(encoded)
        else:
            comptime dtype = Self.ClassLabelDType
            ref values = rebind[List[Scalar[dtype]]](y)
            return SplitLabels._numeric(_list_label_vector(values))

    def _resolve_scoring(self) raises -> Tuple[_ThresholdScorer[Self.Target], Optional[Self._Label]]:
        if self.scoring.isa[Optional[_ThresholdScorer[Self.Target]]]():
            var score = self.scoring[Optional[_ThresholdScorer[Self.Target]]].or_else(
                Self._Fixed._score_labels_at_cutoff["balanced_accuracy"],
            )
            return score, self._pos_label.copy()

        ref name = self.scoring[String]
        comptime single_label_metrics: Array[StaticString, 5] = [
            "accuracy", "balanced_accuracy", "matthews_corrcoef",
            "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
        ]
        comptime for metric in single_label_metrics:
            if name == metric:
                return Self._Fixed._score_labels_at_cutoff[metric], self._pos_label.copy()
        comptime partition_metrics: Array[StaticString, 9] = [
            "adjusted_mutual_info_score", "adjusted_rand_score", "completeness_score",
            "fowlkes_mallows_score", "homogeneity_score", "mutual_info_score",
            "normalized_mutual_info_score", "rand_score", "v_measure_score",
        ]
        comptime for metric in partition_metrics:
            if name == metric:
                return Self._Fixed._score_partition_at_cutoff[metric], self._pos_label.copy()

        if (
            name == "roc_auc" or name == "roc_auc_ovr" or name == "roc_auc_ovo"
            or name == "roc_auc_ovr_weighted" or name == "roc_auc_ovo_weighted"
        ):
            comptime if conforms_to(Self.E, NumericClassifierClasses):
                return Self._Fixed._score_ranking_at_cutoff[False], self._pos_label.copy()
            else:
                raise Error(t"ValueError: scorer '{name}' requires numeric predicted labels")
        if name == "average_precision":
            comptime if conforms_to(Self.E, NumericClassifierClasses):
                return Self._Fixed._score_ranking_at_cutoff[True], self._named_positive_label(name)
            else:
                raise Error(t"ValueError: scorer '{name}' requires numeric positive label 1")

        comptime log_metrics: Array[StaticString, 2] = ["neg_log_loss", "d2_log_loss_score"]
        comptime for metric in log_metrics:
            if name == metric:
                return Self._Fixed._score_hard_response_at_cutoff[metric], self._pos_label.copy()

        comptime numeric_response_metrics: Array[StaticString, 3] = [
            "neg_brier_score", "d2_brier_score", "top_k_accuracy",
        ]
        comptime for metric in numeric_response_metrics:
            if name == metric:
                comptime if conforms_to(Self.E, NumericClassifierClasses):
                    return Self._Fixed._score_hard_response_at_cutoff[metric], self._pos_label.copy()
                else:
                    raise Error(t"ValueError: scorer '{name}' requires numeric predicted labels")

        comptime for metric in _REGRESSION_METRICS:
            if name == metric:
                return Self._Fixed._score_regression_at_cutoff[metric], self._pos_label.copy()

        comptime metrics: Array[StaticString, 4] = ["precision", "recall", "f1", "jaccard"]
        comptime averages: Array[StaticString, 3] = ["macro", "micro", "weighted"]
        comptime for metric in metrics:
            if name == metric:
                return Self._Fixed._score_labels_at_cutoff[metric, "binary"], self._named_positive_label(name)
            if name == metric + "_samples":
                raise Error("ValueError: samplewise metrics are not available outside of multilabel classification")
            comptime for average in averages:
                if name == metric + "_" + average:
                    return Self._Fixed._score_labels_at_cutoff[metric, average], self._pos_label.copy()
        raise Error(t"ValueError: unsupported threshold scorer '{name}'")

    def _named_positive_label(self, name: String) raises -> Optional[Self._Label]:
        comptime if conforms_to(Self.E, NumericClassifierClasses):
            var positive: Self._Label
            comptime if Self.ClassLabelDType == DType.bool:
                var true_label: Scalar[DType.bool] = True
                positive = rebind[Self._Label](true_label)
            else:
                positive = rebind[Self._Label](Scalar[Self.ClassLabelDType](1))
            if self._pos_label and self._pos_label.value() != positive:
                raise Error(t"ValueError: scorer '{name}' requires pos_label=1")
            return Optional(positive)
        else:
            raise Error(t"ValueError: scorer '{name}' requires numeric positive label 1")

    def _folds(self, X: Self.Input, y: Self.Target, count: Int) raises -> List[IndexSplit]:
        var samples = rebind[NDArray[Self._Fixed._InputDType]](X).shape[0]
        var cursor = StratifiedKFold(count).split(samples, Self._split_labels(y))
        return Self._collect_folds(cursor^, count)

    @staticmethod
    def _collect_folds[C: SplitCursor & Deinitable](var cursor: C, count: Int) raises -> List[IndexSplit]:
        var folds = List[IndexSplit]()
        while True:
            var fold = cursor.next()
            if not fold:
                break
            folds.append(fold.take())
        if len(folds) != count:
            raise Error("ValueError: cv.split and cv.get_n_splits returned inconsistent counts")
        return folds^

    def _splitter_folds[C: CrossValidator](
        self, X: Self.Input, y: Self.Target, cv: C,
        var target: Optional[C.Target], var groups: Optional[C.Groups],
    ) raises -> List[IndexSplit] where C.Input == Int and conforms_to(C.Input, Deinitable) and conforms_to(C.Target, Deinitable) and conforms_to(C.Groups, Deinitable) and conforms_to(C.Splits, SplitCursor & Deinitable):
        self._model._validate_fit(X, y)
        var samples = rebind[NDArray[Self._Fixed._InputDType]](X).shape[0]
        if not target:
            comptime if C.Target == Self.Target and conforms_to(Self.Target, Copyable):
                target = rebind_var[C.Target](y.copy())
            elif C.Target == IndexArray:
                target = rebind_var[C.Target](Self._split_labels(y).class_codes())
        var count = cv.get_n_splits(rebind_var[C.Input](samples), target, groups)
        if not self.refit and count > 1:
            raise Error("ValueError: several folds require refit=True")
        return Self._collect_folds(cv.split(rebind_var[C.Input](samples), target, groups), count)

    def _fit_folds(
        mut self, X: Self.Input, y: Self.Target, folds: List[IndexSplit],
        fit_weights: Optional[Self.SampleWeight], score_weights: Self._Weights,
        metadata: Self._FitMetadata = {},
    ) raises where conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        var scoring, pos_label = self._resolve_scoring()
        var prefit = False
        comptime if Self.CV == _ThresholdCV:
            prefit = Bool(rebind[_ThresholdCV](self.cv).mode)
        if self.thresholds.isa[Int]():
            self._store(self._model._fit_tuned_threshold[DType.float64](
                X, y, folds, scoring, count=self.thresholds[Int], refit=self.refit,
                fit_weights=fit_weights, score_weights=score_weights, prefit=prefit,
                pos_label=pos_label, metadata=metadata,
            ), pos_label)
        elif self.thresholds.isa[NDArray[DType.float32]]():
            self._store(self._model._fit_tuned_threshold[DType.float32](
                X, y, folds, scoring, grid=self.thresholds[NDArray[DType.float32]].view(),
                refit=self.refit, fit_weights=fit_weights, score_weights=score_weights, prefit=prefit,
                pos_label=pos_label, metadata=metadata,
            ), pos_label)
        else:
            self._store(self._model._fit_tuned_threshold[DType.float64](
                X, y, folds, scoring, grid=self.thresholds[NDArray[DType.float64]].view(),
                refit=self.refit, fit_weights=fit_weights, score_weights=score_weights, prefit=prefit,
                pos_label=pos_label, metadata=metadata,
            ), pos_label)

    def _store[dtype: DType](
        mut self, var fitted: _ThresholdFit[Self.E, dtype], var pos_label: Optional[Self._Label],
    ) raises:
        var index = fitted.selection.best_index
        ref curve = fitted.selection.curve
        var cutoff = Float64(curve.thresholds[Item(index)])
        var score = curve.scores[Item(index)]
        var results: Optional[ThresholdCVResults] = None
        if self.store_cv_results:
            var thresholds = NDArray[DType.float64](curve.thresholds.shape)
            for point in range(thresholds.size):
                thresholds[Item(point)] = Float64(curve.thresholds[Item(point)])
            results = ThresholdCVResults(thresholds^, curve.scores.copy())
        self._model.estimator_ = fitted.estimator.take()
        self._model.threshold = cutoff
        self._model.pos_label = pos_label^
        self._best_score = score
        self._cv_results = results^

    def _fit(
        mut self, X: Self.Input, y: Self.Target,
        fit_weights: Optional[Self.SampleWeight], score_weights: Self._Weights,
        metadata: Self._FitMetadata = {},
    ) raises where conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        comptime if Self.CV == _ThresholdCV:
            self._fit_builtin_cv(X, y, fit_weights, score_weights, metadata)
        elif conforms_to(Self.CV, CrossValidator):
            comptime if (
                Self.CV.Input == Int and conforms_to(Self.CV.Input, Deinitable)
                and conforms_to(Self.CV.Target, Deinitable) and conforms_to(Self.CV.Groups, Deinitable)
                and conforms_to(Self.CV.Splits, SplitCursor & Deinitable)
            ):
                var target: Optional[Self.CV.Target] = None
                var groups: Optional[Self.CV.Groups] = None
                var folds = self._splitter_folds(X, y, self.cv, target^, groups^)
                self._fit_folds(X, y, folds, fit_weights, score_weights, metadata)
            else:
                comptime assert False, "cv must split an Int sample count into a SplitCursor"
        else:
            comptime assert False, "cv must be a built-in setting or a copyable CrossValidator"

    def _fit_builtin_cv(
        mut self, X: Self.Input, y: Self.Target,
        fit_weights: Optional[Self.SampleWeight], score_weights: Self._Weights,
        metadata: Self._FitMetadata = {},
    ) raises where Self.CV == _ThresholdCV and conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        ref cv = rebind[_ThresholdCV](self.cv)
        if cv.mode:
            if cv.mode.value() != "prefit":
                raise Error("ValueError: the only named CV mode is prefit")
            if self.refit:
                raise Error("ValueError: cv='prefit' requires refit=False")
            if not self._model.estimator.__sklearn_is_fitted__():
                # check_is_fitted(self.estimator, "classes_")
                raise not_fitted_error[Self.E]()
            if fit_weights:
                raise Error("ValueError: cv='prefit' accepts score_weights only")
            self._fit_folds(X, y, List[IndexSplit](), None, score_weights)
            return

        self._model._validate_fit(X, y)
        if cv.fraction:
            if not self.random_state:
                raise Error("ValueError: fractional CV requires a seed or an application-owned mutable RandomState")
            var rng = RandomState(self.random_state.value())
            self._fit_fractional(X, y, cv.fraction.value(), rng, fit_weights, score_weights, metadata)
        elif cv.folds:
            var folds = _ThresholdCV._copy_folds(cv.folds.value())
            self._fit_folds(X, y, folds, fit_weights, score_weights, metadata)
        else:
            self._fit_folds(X, y, self._folds(X, y, cv.count), fit_weights, score_weights, metadata)

    def _fit_fractional(
        mut self, X: Self.Input, y: Self.Target, fraction: Float64, mut rng: RandomState,
        fit_weights: Optional[Self.SampleWeight], score_weights: Self._Weights,
        metadata: Self._FitMetadata = {},
    ) raises where conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        var samples = rebind[NDArray[Self._Fixed._InputDType]](X).shape[0]
        var splitter = StratifiedShuffleSplit(1, test_size=SplitSize(fraction))
        var folds = Self._collect_folds(splitter.split(samples, rng, Self._split_labels(y)), 1)
        self._fit_folds(X, y, folds, fit_weights, score_weights, metadata)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *,
        var groups: Optional[Self.Groups], var split_target: Optional[Self.SplitTarget] = None,
        fit_weights: Optional[Self.SampleWeight] = None,
        score_weights: Self._Weights = None,
    ) raises -> ref[self] Self where conforms_to(Self.CV, CrossValidator) and conforms_to(Self.SplitTarget, Deinitable) and conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        comptime if (
            Self.CV.Input == Int and conforms_to(Self.CV.Input, Deinitable)
            and conforms_to(Self.CV.Target, Deinitable) and conforms_to(Self.CV.Groups, Deinitable)
            and conforms_to(Self.CV.Splits, SplitCursor & Deinitable)
        ):
            var folds = self._splitter_folds(
                X, y, self.cv, rebind_var[Optional[Self.CV.Target]](split_target^),
                rebind_var[Optional[Self.CV.Groups]](groups^),
            )
            self._fit_folds(X, y, folds, fit_weights, score_weights)
            return self
        else:
            comptime assert False, "cv must split an Int sample count into a SplitCursor"

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        comptime if conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
            comptime if Self.SampleWeight == List[Float64]:
                var weights: Optional[List[Float64]] = None
                self._fit(X, y, rebind[Optional[Self.SampleWeight]](weights), None)
            else:
                comptime dtype = DType.float32 if Self.SampleWeight == NDArray[DType.float32] else DType.float64
                var weights: Optional[NDArray[dtype]] = None
                self._fit(X, y, rebind[Optional[Self.SampleWeight]](weights), None)
            return self
        else:
            raise Error("TypeError: expected destructible dense targets and weights")

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *,
        fit_weights: Optional[Self.SampleWeight] = None, score_weights: Self._Weights,
    ) raises -> ref[self] Self where conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        self._fit(X, y, fit_weights, score_weights)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        mut rng: RandomState, *,
        fit_weights: Optional[Self.SampleWeight] = None, score_weights: Self._Weights = None,
    ) raises -> ref[self] Self where Self.CV == _ThresholdCV and conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        """Tune on one stratified shuffle split drawn from the borrowed RNG."""
        ref cv = rebind[_ThresholdCV](self.cv)
        if not cv.fraction:
            raise Error("ValueError: an application-owned RNG requires fractional CV")
        if self.random_state:
            raise Error("ValueError: use either the configured seed or an application-owned RNG")
        self._model._validate_fit(X, y)
        self._fit_fractional(X, y, cv.fraction.value(), rng, fit_weights, score_weights)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *,
        ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        comptime if conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
            comptime if Self.SampleWeight == List[Float64]:
                var weights = Optional(rebind[List[Float64]](sample_weight).copy())
                self._fit(X, y, rebind[Optional[Self.SampleWeight]](weights), None)
            else:
                comptime dtype = DType.float32 if Self.SampleWeight == NDArray[DType.float32] else DType.float64
                var weights = Optional(rebind[NDArray[dtype]](sample_weight).copy())
                self._fit(X, y, rebind[Optional[Self.SampleWeight]](weights), None)
            return self
        else:
            raise Error("TypeError: expected destructible dense targets and weights")

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.FitMetadataWeight], score_weights: Self._Weights = None,
    ) raises -> ref[self] Self where conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        """Route weights to classifier training and held-out threshold scoring."""
        _validate_threshold_metadata(metadata, self.get_fit_weight_requests(), "TunedThresholdClassifierCV")
        self._fit_with_metadata(X, y, metadata, score_weights)
        return self

    def set_tuning_score_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        """Set the held-out scorer's weight request for a named fit."""
        self._score_weight_request.set(sample_weight)
        return self

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        var requests = List[SampleWeightRequest]()
        comptime if conforms_to(Self._Fixed, FitWeightRouter):
            requests = self._model.get_fit_weight_requests()
        requests.append(self._score_weight_request.copy())
        return requests^

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self, FitWeightRouter):
        self._fit_with_metadata(X, y, metadata, None)

    def _fit_with_metadata(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight], score_weights: Self._Weights,
    ) raises where conforms_to(Self.Target, Deinitable) and conforms_to(Self.SampleWeight, Deinitable):
        var weights: Self._Weights = None
        if score_weights:
            ref values = score_weights.value()
            weights = values.view_with_layout(values.shape, values.strides, values.offset)
        var name = self._score_weight_request.requested_name()
        if name and name.value() in metadata:
            if score_weights:
                raise Error("ValueError: supply tuning score weights only once")
            weights = Self._score_weight_vector(metadata[name.value()])

        comptime if conforms_to(Self._Fixed, FitWeightRouter):
            self._fit(X, y, None, weights, rebind[Self._FitMetadata](metadata))
        else:
            self._fit(X, y, None, weights)

    @staticmethod
    def _score_weight_vector(weight: Self.FitMetadataWeight) raises -> NDArray[DType.float64]:
        comptime if Self.FitMetadataWeight == NDArray[DType.float64]:
            ref values = rebind[NDArray[DType.float64]](weight)
            return values.view_with_layout(values.shape, values.strides, values.offset)
        elif Self.FitMetadataWeight == List[Float64]:
            ref values = rebind[List[Float64]](weight)
            return array[DType.float64](values, [len(values)])
        elif Self.FitMetadataWeight == NDArray[DType.float32]:
            ref values = rebind[NDArray[DType.float32]](weight)
            if values.ndim != 1:
                raise Error("ValueError: score weights must be a vector")
            var widened = NDArray[DType.float64](values.shape)
            for row in range(values.size):
                widened[Item(row)] = Float64(values[Item(row)])
            return widened^
        else:
            raise Error("TypeError: expected a dense array or List[Float64] for score weights")

    def get_classes(self) raises -> Self.Target:
        return self.estimator_().get_classes()

    def classes_(self) raises -> Self.Target:
        return self.get_classes()

    def get_n_features_in(self) raises -> Int where conforms_to(Self.E, InputFeatureCount):
        return self.estimator_().get_n_features_in()

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        return self._model._predict[True](X)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        check_is_fitted(self)
        return self._model._score[True](X, y, sample_weight)

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityAvailability):
        return self._model.has_predict_proba()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        return self.estimator_().predict_proba(X)

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, LogProbabilityPredictor):
        return self.estimator_().predict_log_proba(X)

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        return self.estimator_().decision_function(X)
