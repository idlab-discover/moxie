# SPDX-License-Identifier: BSD-3-Clause
"""Typed native classifier calibration with deterministic stratified folds."""
import numojo as nm
from max.algorithm import parallelize
from std.iter import downcast
from std.memory import ArcPointer
from std.sys import num_logical_cores
from std.utils import Variant
from ._calibration_splits import (
    CalibrationCV,
    CalibrationSplit,
    is_grouped_cv,
    resolve_splits,
    validate_splits,
)
from ._calibration_display import CalibrationDisplayEstimator
from ._calibration_estimator import (
    CalibrationEstimator,
    ClassifierCalibrationAdapter,
    MAX_INTEGRAL_LABEL,
    _IsNumericArray,
    _adapt_linear_svc,
    _cast_calibration_array,
    _numeric_array_dtype,
    validate_integral_labels,
)
from .utils.multiclass import StringTarget, encode_column
from ._naive_bayes_dense import NumericDomain
from .base import (
    ClassifierClasses,
    ClassifierMixin,
    EstimatorTags,
    EstimatorTagsProvider,
    InputTags,
    NumericClassifierClasses,
    ProbabilityPredictor,
    WeightedSupervisedEstimator,
    clone,
)
from .compose._table import ColumnTable
from .metadata_routing import (
    FitGroupsWeightRouter,
    FitScoreMetadataRequest,
    FitScoreMetadataRequestProvider,
    GroupsRequest,
    SampleWeightRequest,
    SampleWeightUpdate,
)
from .model_selection import SplitLabels
from .svm._linear import LinearSVC
from ._calibration_algorithms import (
    Array,
    vector,
    matrix,
    weights,
    order,
    _SigmoidCalibration,
    _IsotonicCalibration,
    _TemperatureScaling,
)


trait CalibratedClassifier(ClassifierMixin, ProbabilityPredictor):
    pass


trait CalibrationFitParams(Movable, Deinitable):
    """Typed base-estimator fit arguments for one calibration call.

    Parallel folds borrow this record concurrently. Implementations may mutate
    their own selected records or fitted clones and must share only read-only
    state across folds.
    """

    comptime Base: CalibrationEstimator

    def select_rows(self, train: List[Int], sample_count: Int) raises -> Self:
        """Gather per-sample values in training order and retain other values."""
        ...

    def fit(
        self, mut estimator: Self.Base, X: Array, y: Array, sample_weight: Optional[Array],
    ) raises:
        """Fit the supplied base clone with the resolved arguments."""
        ...


@fieldwise_init
struct _FitWeights[E: CalibrationEstimator](CalibrationFitParams):
    comptime Base = Self.E

    var calibration: Optional[Array]
    var use_direct_weight: Bool
    var metadata: Dict[String, Array]

    @staticmethod
    def direct(weight: Optional[Array]) raises -> Self:
        if weight:
            return Self.direct(weight.value())
        return Self(None, True, {})

    @staticmethod
    def direct(weight: Array) raises -> Self:
        # NuMojo's flat vector reads require unit stride.
        if weight.ndim == 1 and weight.size > 0 and not weight.is_c_contiguous():
            return Self(weight.contiguous(), True, {})
        return Self(weight.copy(), True, {})

    def select_rows(self, train: List[Int], sample_count: Int) raises -> Self:
        if self.use_direct_weight:
            var train_weight: Optional[Array] = None
            if self.calibration:
                train_weight = rows(self.calibration.value(), train)
            return Self(train_weight^, True, {})
        var metadata = Dict[String, Array]()
        for key in self.metadata:
            metadata[key] = rows(self.metadata[key], train)
        return Self(None, False, metadata^)

    def fit(
        self, mut estimator: Self.E, X: Array, y: Array, sample_weight: Optional[Array],
    ) raises:
        if self.use_direct_weight:
            estimator.fit(X, y, self.calibration)
        else:
            estimator.fit_with_routed_weights(X, y, self.metadata)


@fieldwise_init
struct CalibratedClassifierParams[E: CalibrationEstimator](Copyable, Movable):
    var estimator: Self.E
    var method: String
    var cv: CalibrationCV
    var n_jobs: Optional[Int]
    var ensemble: Variant[Bool, String]


def rows(x: Array, indices: List[Int]) raises -> Array:
    if x.ndim == 1:
        var out = nm.zeros[DType.float64](nm.Shape(len(indices)))
        for i in range(len(indices)):
            out[nm.Item(i)] = x.item(indices[i])
        return out^
    var out = nm.zeros[DType.float64](nm.Shape(len(indices), x.shape[1]))
    for i in range(len(indices)):
        for j in range(x.shape[1]):
            out[nm.Item(i, j)] = x.item(indices[i], j)
    return out^


def column(x: Array, j: Int) raises -> Array:
    var out = nm.zeros[DType.float64](nm.Shape(x.shape[0]))
    for i in range(x.shape[0]):
        out[nm.Item(i)] = x.item(i, j)
    return out^


def unique(y: Array) raises -> Array:
    var indices = order(y)
    var count = 1
    for i in range(1, y.size):
        if y.item(indices[i]) != y.item(indices[i - 1]):
            count += 1
    var result = nm.zeros[DType.float64](nm.Shape(count))
    var j = 0
    result[nm.Item(0)] = y.item(indices[0])
    for i in range(1, y.size):
        if y.item(indices[i]) != y.item(indices[i - 1]):
            j += 1
            result[nm.Item(j)] = y.item(indices[i])
    return result^


def encoded(y: Array, classes: Array) raises -> Array:
    var out = nm.zeros[DType.float64](nm.Shape(y.size))
    for i in range(y.size):
        var found = False
        for j in range(classes.size):
            if y.item(i) == classes.item(j):
                out[nm.Item(i)] = Float64(j)
                found = True
                break
        if not found:
            raise Error(
                "ValueError: target class absent from estimator classes"
            )
    return out^


def response[
    E: CalibrationEstimator
](
    estimator: E,
    X: Array,
    classes: Array,
    method: String,
    *,
    pooled: Bool = False,
) raises -> Array:
    var labels = estimator.class_labels()
    vector(labels)
    var indices = encoded(labels, classes)
    for j in range(1, labels.size):
        if labels.item(j) <= labels.item(j - 1):
            raise Error(
                "ValueError: estimator classes must be sorted and unique"
            )
    var values = estimator.response(X)
    matrix(values)
    var columns = labels.size
    if labels.size == 2 and not estimator.uses_probabilities():
        columns = 1
    if values.shape[0] != X.shape[0] or values.shape[1] != columns:
        raise Error("ValueError: estimator response has incorrect shape")
    if estimator.uses_probabilities():
        var tolerance = estimator.probability_sum_tolerance()
        for i in range(values.shape[0]):
            var total = Float64(0)
            for j in range(columns):
                var p = values.item(i, j)
                if p < 0 or p > 1:
                    raise Error(
                        "ValueError: estimator probabilities must be in [0, 1]"
                    )
                total += p
            if abs(total - 1) > tolerance:
                raise Error(
                    "ValueError: estimator probabilities must sum to one"
                )
    if labels.size != classes.size:
        if method == "temperature" and not pooled:
            raise Error(
                "ValueError: temperature ensemble folds must contain all"
                " classes"
            )
        if pooled:
            if not estimator.uses_probabilities() and labels.size <= 2:
                raise Error(
                    "ValueError: pooled decision responses require at least"
                    " three classes in an incomplete fold"
                )
            var aligned = nm.zeros[DType.float64](
                nm.Shape(X.shape[0], classes.size)
            )
            for i in range(X.shape[0]):
                if not estimator.uses_probabilities():
                    for j in range(classes.size):
                        aligned[nm.Item(i, j)] = -1.7976931348623157e308
                for j in range(labels.size):
                    aligned[nm.Item(i, Int(indices.item(j)))] = values.item(
                        i, j
                    )
            values = aligned^
    if estimator.uses_probabilities():
        var response_classes = classes.size if pooled else labels.size
        if response_classes < 2:
            raise Error(
                "ValueError: a binary classifier needs two probability columns"
            )
        if response_classes == 2 and method != "temperature":
            var selected = nm.zeros[DType.float64](nm.Shape(X.shape[0], 1))
            for i in range(X.shape[0]):
                selected[nm.Item(i, 0)] = values.item(i, 1)
            return selected^
    return values^


def _clip_rounding(var proba: Array) raises -> Array:
    """Set probabilities in (1, 1 + 1e-5] to one, as the reference does."""
    for i in range(proba.shape[0]):
        for j in range(proba.shape[1]):
            var p = proba.item(i, j)
            if p > 1.0 and p <= 1.0 + 1e-5:
                proba[nm.Item(i, j)] = 1.0
    return proba^


struct _CalibratedClassifier[E: CalibrationEstimator](Copyable, Movable):
    var estimator: Self.E
    var classes: Array
    var method: String
    var sigmoid: List[_SigmoidCalibration]
    var isotonic: List[_IsotonicCalibration]
    var temperature: _TemperatureScaling
    var class_indices: List[Int]

    def __init__(
        out self, var estimator: Self.E, var classes: Array, var method: String
    ):
        self.estimator = estimator^
        self.classes = classes^
        self.method = method^
        self.sigmoid = List[_SigmoidCalibration]()
        self.isotonic = List[_IsotonicCalibration]()
        self.temperature = _TemperatureScaling()
        self.class_indices = List[Int]()

    def fit_calibrators(
        mut self, predictions: Array, y: Array, w: Array
    ) raises:
        var labels = encoded(y, self.classes)
        if self.method == "temperature":
            self.temperature.fit(predictions, labels, w.copy())
            return
        var estimator_classes = self.estimator.class_labels()
        var positions = encoded(estimator_classes, self.classes)
        for j in range(predictions.shape[1]):
            var target = nm.zeros[DType.float64](nm.Shape(y.size))
            var positive = 1 if self.classes.size == 2 else Int(
                positions.item(j)
            )
            self.class_indices.append(positive)
            for i in range(y.size):
                target[nm.Item(i)] = (
                    1.0 if labels.item(i) == Float64(positive) else 0.0
                )
            var values = column(predictions, j)
            if self.method == "sigmoid":
                var calibrator = _SigmoidCalibration()
                calibrator.fit(values, target, w.copy())
                self.sigmoid.append(calibrator^)
            else:
                var calibrator = _IsotonicCalibration()
                calibrator.fit(values, target, w.copy())
                self.isotonic.append(calibrator^)

    def predict_proba(self, X: Array) raises -> Array:
        var values = response(self.estimator, X, self.classes, self.method)
        if self.method == "temperature":
            return _clip_rounding(self.temperature.predict(values))
        var n = X.shape[0]
        var c = self.classes.size
        var out = nm.zeros[DType.float64](nm.Shape(n, c))
        for j in range(len(self.class_indices)):
            var input = column(values, j)
            var predicted = self.sigmoid[j].predict(
                input
            ) if self.method == "sigmoid" else self.isotonic[j].predict(input)
            for i in range(n):
                out[nm.Item(i, self.class_indices[j])] = predicted.item(i)
        for i in range(n):
            if c == 2:
                out[nm.Item(i, 0)] = 1 - out.item(i, 1)
            else:
                var total = Float64(0)
                for j in range(c):
                    total += out.item(i, j)
                for j in range(c):
                    out[nm.Item(i, j)] = out.item(
                        i, j
                    ) / total if total > 0 else 1 / Float64(c)
        return _clip_rounding(out^)


comptime _DefaultCalibrationEstimator = ClassifierCalibrationAdapter[LinearSVC[]]


@fieldwise_init
struct _FoldResult[E: CalibrationEstimator](Copyable, Movable):
    var pair: Optional[_CalibratedClassifier[Self.E]]
    var predictions: Optional[Array]
    var error: Optional[String]


def _widen_features(X: nm.NDArray[DType.float32]) raises -> Array:
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise Error("ValueError: expected a nonempty matrix")
    return _cast_calibration_array[target=DType.float64](X)


def _table_features[dtype: DType](X: ColumnTable[dtype]) raises -> Array:
    var values = X._numeric_input()
    comptime if dtype == DType.float64:
        return rebind_var[Array](values^)
    else:
        comptime assert dtype == DType.float32, "Calibration requires a Float32 or Float64 table"
        return _widen_features(rebind_var[nm.NDArray[DType.float32]](values^))


struct CalibratedClassifierCV[E: CalibrationEstimator = _DefaultCalibrationEstimator](
    CalibratedClassifier, NumericClassifierClasses, WeightedSupervisedEstimator,
    CalibrationDisplayEstimator, EstimatorTagsProvider,
    FitScoreMetadataRequestProvider, FitGroupsWeightRouter, Copyable, Movable,
):
    comptime Input = Array
    comptime Target = Array
    comptime ClassLabelDType = DType.float64
    comptime Prediction = Array
    comptime Probabilities = Array
    comptime SampleWeight = Array
    comptime FitMetadataWeight = Array
    comptime FitGroups = SplitLabels
    comptime Params = CalibratedClassifierParams[Self.E]
    var estimator: Self.E
    var method: String
    var cv: CalibrationCV
    var n_jobs: Optional[Int]
    var ensemble: Variant[Bool, String]
    var classes_: Array
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var calibrated_classifiers_: List[_CalibratedClassifier[Self.E]]
    var _fit_request: SampleWeightRequest
    var _score_request: SampleWeightRequest

    def __init__(
        out self,
        var estimator: Self.E,
        *,
        var method: String = "sigmoid",
        var cv: CalibrationCV = None,
        n_jobs: Optional[Int] = None,
        var ensemble: Variant[Bool, String] = "auto",
    ) raises:
        self.estimator = estimator^
        self.method = method^
        self.cv = cv^
        self.n_jobs = n_jobs
        self.ensemble = ensemble^
        self.classes_ = nm.zeros[DType.float64](nm.Shape(0))
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.calibrated_classifiers_ = List[_CalibratedClassifier[Self.E]]()
        self._fit_request = SampleWeightRequest()
        self._score_request = SampleWeightRequest()

    def __init__(
        out self,
        estimator: NoneType = None,
        *,
        var method: String = "sigmoid",
        var cv: CalibrationCV = None,
        n_jobs: Optional[Int] = None,
        var ensemble: Variant[Bool, String] = "auto",
    ) raises where Self.E == _DefaultCalibrationEstimator:
        var base = LinearSVC(random_state=0)
        _ = base.set_fit_request(sample_weight=True)
        self = Self(
            rebind_var[Self.E](_adapt_linear_svc(base^)),
            method=method^,
            cv=cv^,
            n_jobs=n_jobs,
            ensemble=ensemble^,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.estimator.copy(),
            self.method.copy(),
            self.cv.copy(),
            self.n_jobs,
            self.ensemble.copy(),
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.estimator = params.estimator.copy()
        self.method = params.method.copy()
        self.cv = params.cv.copy()
        self.n_jobs = params.n_jobs
        self.ensemble = params.ensemble.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        var estimator: Optional[Self.E] = None,
        var method: Optional[String] = None,
        var cv: Optional[CalibrationCV] = None,
        n_jobs: Optional[Int] = None,
        var ensemble: Optional[Variant[Bool, String]] = None,
    ) raises -> ref[self] Self:
        """Named partial update; omitted keywords keep their current values.

        Resetting n_jobs to None requires the full Params record.
        """
        if estimator:
            self.estimator = estimator.take()
        if method:
            self.method = method.take()
        if cv:
            self.cv = cv.take()
        if n_jobs:
            self.n_jobs = n_jobs
        if ensemble:
            self.ensemble = ensemble.take()
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(
            self.estimator.__sklearn_clone__(),
            method=self.method.copy(),
            cv=self.cv.copy(),
            n_jobs=self.n_jobs,
            ensemble=self.ensemble.copy(),
        )
        cloned._fit_request = self._fit_request.copy()
        cloned._score_request = self._score_request.copy()
        return cloned^

    def __sklearn_tags__(self) -> EstimatorTags:
        return EstimatorTags(InputTags(one_d_array=False, two_d_array=True))

    def __sklearn_is_fitted__(self) -> Bool:
        return len(self.calibrated_classifiers_) > 0

    def _require_fitted(self) raises:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: CalibratedClassifierCV is unfitted")

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        return self.fit(X, y, None)

    def fit(
        mut self,
        X: nm.NDArray[DType.float32],
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *, groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        return self.fit(_widen_features(X), y, sample_weight, groups=groups)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        sample_weight: Optional[Self.SampleWeight],
        *, groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y, _FitWeights[Self.E].direct(sample_weight), groups)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, _FitWeights[Self.E].direct(sample_weight))
        return self

    def fit(
        mut self, X: Self.Input, y: Self.Target, *,
        var groups: SplitLabels, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y, _FitWeights[Self.E].direct(sample_weight), groups^)
        return self

    def get_fit_groups_request(self) -> GroupsRequest:
        return GroupsRequest(is_grouped_cv(self.cv))

    def fit_with_groups(
        mut self, X: Self.Input, y: Self.Target, *, var groups: SplitLabels,
    ) raises:
        _ = self.fit(X, y, groups=groups^)

    def get_estimator_fit_request(self) -> Optional[SampleWeightRequest]:
        """Return the current base adapter's independent fit request."""
        return self.estimator.get_fit_request()

    def set_fit_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        """Request calibration weights from a parent that routes fit metadata."""
        self._fit_request.set(sample_weight)
        return self

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        var requests: List[SampleWeightRequest] = [self._fit_request.copy()]
        for request in self.estimator.get_fit_weight_requests():
            requests.append(request.copy())
        return requests^

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises:
        self.fit_with_routed_groups_and_weights(X, y, metadata, groups=None)

    def fit_with_routed_groups_and_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
        *, var groups: Optional[Self.FitGroups],
    ) raises:
        var routed = self._resolve_fit_metadata(metadata, y.size, self._fit_request)
        self._fit(X, y, routed, groups^)

    def set_score_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        """Request weights from a parent that routes score metadata."""
        self._score_request.set(sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        """Return the requests exposed to typed parents."""
        return FitScoreMetadataRequest(self._fit_request.copy(), self._score_request.copy())

    def fit[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *, groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(_table_features(X), y, sample_weight, groups=groups)
        self.feature_names_in_ = names^
        return self

    def fit[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(_table_features(X), y, metadata=metadata, groups=groups)
        self.feature_names_in_ = names^
        return self

    def fit(
        mut self, X: nm.NDArray[DType.float32], y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        return self.fit(_widen_features(X), y, metadata=metadata, groups=groups)

    def fit(
        mut self, X: Self.Input, y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        """Route base-fit weights independently of the calibration weights."""
        var routed = self._resolve_direct_fit_metadata(metadata, y.size)
        self._fit(X, y, routed, groups)
        return self

    def _resolve_direct_fit_metadata(
        self, metadata: Dict[String, Self.SampleWeight], sample_count: Int,
    ) raises -> _FitWeights[Self.E]:
        var request = SampleWeightRequest()
        request.set(True)
        return self._resolve_fit_metadata(metadata, sample_count, request, direct=True)

    def _resolve_fit_metadata(
        self, metadata: Dict[String, Self.SampleWeight], sample_count: Int,
        calibration_request: SampleWeightRequest, *, direct: Bool = False,
    ) raises -> _FitWeights[Self.E]:
        var requests = self.estimator.get_fit_weight_requests()
        if direct:
            for key in metadata:
                if key == "sample_weight":
                    continue
                var accepted = False
                for request in requests:
                    var name = request.requested_name()
                    if name and name.value() == key:
                        accepted = True
                        break
                if not accepted:
                    raise Error("TypeError: CalibratedClassifierCV.fit got unexpected metadata: " + key)
        var base_metadata = Dict[String, Array]()
        for request in requests:
            if "sample_weight" in metadata and request.value().isa[NoneType]():
                raise Error("UnsetMetadataPassedError: sample_weight was not requested")
            var name = request.requested_name()
            if name and name.value() in metadata and name.value() not in base_metadata:
                ref key = name.value()
                ref weight = metadata[key]
                if weight.ndim != 1 or weight.size != sample_count:
                    raise Error("ValueError: inconsistent classifier sample weights")
                base_metadata[key] = weight.contiguous()
        var calibration_weight = calibration_request.route(metadata)
        if calibration_weight:
            ref weight = calibration_weight.value()
            if weight.ndim == 1 and not weight.is_c_contiguous():
                calibration_weight = weight.contiguous()
        return _FitWeights[Self.E](calibration_weight^, False, base_metadata^)

    def fit[P: CalibrationFitParams](
        mut self, X: Self.Input, y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self.E:
        """Forward a typed argument record to the base estimator."""
        var fit_weights = _FitWeights[Self.E].direct(sample_weight)
        self._fit_using(X, y, fit_weights.calibration, fit_params, fit_weights.calibration, groups)
        return self

    def fit[P: CalibrationFitParams](
        mut self, X: nm.NDArray[DType.float32], y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self.E:
        return self.fit(
            _widen_features(X), y, fit_params=fit_params, sample_weight=sample_weight, groups=groups,
        )

    def fit[dtype: DType, P: CalibrationFitParams](
        mut self, X: ColumnTable[dtype], y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self.E:
        var names = X.schema().names.copy()
        _ = self.fit(
            _table_features(X), y, fit_params=fit_params, sample_weight=sample_weight, groups=groups,
        )
        self.feature_names_in_ = names^
        return self

    def _fit(
        mut self, X: Self.Input, y: Self.Target,
        fit_weights: _FitWeights[Self.E], groups: Optional[SplitLabels] = None,
    ) raises:
        self._fit_using(X, y, fit_weights.calibration, fit_weights, None, groups)

    def _fit_using[P: CalibrationFitParams](
        mut self, X: Self.Input, y: Self.Target, calibration_weight: Optional[Array],
        fit_params: P, base_weight: Optional[Array], groups: Optional[SplitLabels] = None,
    ) raises where P.Base == Self.E:
        if y.ndim == 2 and y.shape[1] == 1:
            return self._fit_using(
                X, y.reshape(nm.Shape(y.size)), calibration_weight, fit_params, base_weight, groups,
            )
        # NuMojo's rank-one flat reads assume unit stride.
        if y.ndim == 1 and y.size > 0 and not y.is_c_contiguous():
            return self._fit_using(
                X, y.contiguous(), calibration_weight, fit_params, base_weight, groups,
            )
        matrix(X)
        vector(y)
        if X.shape[0] != y.size:
            raise Error("ValueError: inconsistent sample count")
        validate_integral_labels(y)
        if (
            self.method != "sigmoid"
            and self.method != "isotonic"
            and self.method != "temperature"
        ):
            raise Error(
                "ValueError: method must be sigmoid, isotonic or temperature"
            )
        var jobs = self.n_jobs.or_else(1)
        if jobs == 0:
            raise Error("ValueError: n_jobs == 0 in Parallel has no meaning")
        if jobs < 0:
            jobs = max(1, num_logical_cores() + 1 + jobs)
        var use_ensemble = not self.estimator.is_frozen()
        if self.ensemble.isa[Bool]():
            use_ensemble = self.ensemble[Bool]
        elif self.ensemble[String] != "auto":
            raise Error("ValueError: ensemble must be auto or a Boolean")
        var w = weights(y.size, calibration_weight)
        var classes = unique(y)
        if classes.size < 2:
            raise Error("ValueError: at least two classes are required")
        var labels = encoded(y, classes)
        var splits = resolve_splits(self.cv, labels, classes.size, groups)
        validate_splits(splits, y.size, not use_ensemble)
        var workers = min(jobs, len(splits))
        var results = List[_FoldResult[Self.E]](
            length=len(splits), fill=_FoldResult[Self.E](None, None, None)
        )
        if workers > 1:
            var slots = results.unsafe_ptr()

            # Each worker borrows the inputs and owns one fold's result slot.
            def work(fold: Int) {
                self, X, y, w, fit_params, base_weight, classes, splits, use_ensemble, slots,
            }:
                try:
                    slots[unsafe_offset=fold] = self._fit_fold(
                        X, y, w, fit_params, base_weight, classes, splits[fold], use_ensemble
                    )
                except error:
                    slots[unsafe_offset=fold].error = String(error)

            parallelize(work, len(splits), workers)

        var fitted = List[_CalibratedClassifier[Self.E]]()
        var columns = classes.size
        if classes.size == 2 and (
            self.method != "temperature"
            or not self.estimator.uses_probabilities()
        ):
            columns = 1
        var oof = nm.zeros[DType.float64](nm.Shape(y.size, columns))
        for fold in range(len(splits)):
            if workers == 1:
                results[fold] = self._fit_fold(
                    X, y, w, fit_params, base_weight, classes, splits[fold], use_ensemble
                )
            if results[fold].error:
                raise Error(results[fold].error.value())
            if use_ensemble:
                fitted.append(results[fold].pair.take())
            else:
                ref test = splits[fold].test
                var predictions = results[fold].predictions.take()
                for i in range(len(test)):
                    for j in range(columns):
                        oof[nm.Item(test[i], j)] = predictions.item(i, j)
        if not use_ensemble:
            var estimator = self._fit_base(X, y, fit_params, base_weight)
            var pair = _CalibratedClassifier[Self.E](
                estimator^, classes.copy(), self.method.copy()
            )
            pair.fit_calibrators(oof, y, w)
            fitted.append(pair^)
        self.classes_ = classes^
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = None
        self.calibrated_classifiers_ = fitted^

    def _fit_base[P: CalibrationFitParams](
        self, X: Array, y: Array, fit_params: P, sample_weight: Optional[Array],
    ) raises -> Self.E where P.Base == Self.E:
        # Mojo 1.0 needs the associated type spelled exactly to borrow it mutably.
        var estimator = rebind_var[P.Base](self.estimator.__sklearn_clone__())
        fit_params.fit(estimator, X, y, sample_weight)
        return rebind_var[Self.E](estimator^)

    def _fit_fold[P: CalibrationFitParams](
        self, X: Array, y: Array, w: Array, fit_params: P, base_weight: Optional[Array],
        classes: Array, split: CalibrationSplit, use_ensemble: Bool,
    ) raises -> _FoldResult[Self.E] where P.Base == Self.E:
        var train_x = rows(X, split.train)
        var train_y = rows(y, split.train)
        var train_params = fit_params.select_rows(split.train, y.size)
        var train_weight: Optional[Array] = None
        if base_weight:
            train_weight = rows(base_weight.value(), split.train)
        var estimator = self._fit_base(train_x, train_y, train_params, train_weight)
        var test_x = rows(X, split.test)
        var predictions = response(
            estimator, test_x, classes, self.method, pooled=not use_ensemble
        )
        if use_ensemble:
            var pair = _CalibratedClassifier[Self.E](
                estimator^, classes.copy(), self.method.copy()
            )
            pair.fit_calibrators(predictions, rows(y, split.test), rows(w, split.test))
            return _FoldResult[Self.E](pair^, None, None)
        return _FoldResult[Self.E](None, predictions^, None)

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        self._require_fitted()
        matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise Error("ValueError: inconsistent feature count")
        var out = nm.zeros[DType.float64](
            nm.Shape(X.shape[0], self.classes_.size)
        )
        for pair in self.calibrated_classifiers_:
            var values = pair.predict_proba(X)
            for i in range(X.shape[0]):
                for j in range(self.classes_.size):
                    out[nm.Item(i, j)] = out.item(i, j) + (
                        values.item(i, j)
                        / Float64(len(self.calibrated_classifiers_))
                    )
        return out^

    def predict_proba(self, X: nm.NDArray[DType.float32]) raises -> Self.Probabilities:
        self._require_fitted()
        return self.predict_proba(_widen_features(X))

    def _check_table_names[dtype: DType](self, X: ColumnTable[dtype]) raises:
        self._require_fitted()
        if self.feature_names_in_ and X.schema().names != self.feature_names_in_.value():
            raise Error("ValueError: feature names must match the names and order used during fit")

    def predict_proba[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Probabilities:
        self._check_table_names(X)
        return self.predict_proba(_table_features(X))

    def get_classes(self) raises -> Self.Target:
        self._require_fitted()
        return self.classes_.copy()

    def class_labels(self) raises -> Array:
        return self.get_classes()

    def calibration_probabilities(self, X: Array) raises -> Array:
        return self.predict_proba(X)

    def display_name(self) -> String:
        return "CalibratedClassifierCV"

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var probabilities = self.predict_proba(X)
        var out = nm.zeros[DType.float64](nm.Shape(X.shape[0]))
        for i in range(X.shape[0]):
            var best = 0
            for j in range(1, self.classes_.size):
                if probabilities.item(i, j) > probabilities.item(i, best):
                    best = j
            out[nm.Item(i)] = self.classes_.item(best)
        return out^

    def predict(self, X: nm.NDArray[DType.float32]) raises -> Self.Prediction:
        self._require_fitted()
        return self.predict(_widen_features(X))

    def predict[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Prediction:
        self._check_table_names(X)
        return self.predict(_table_features(X))

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        if y.ndim == 2 and y.shape[1] == 1:
            return self.score(X, y.reshape(nm.Shape(y.size)), sample_weight)
        if y.ndim == 1 and y.size > 0 and not y.is_c_contiguous():
            return self.score(X, y.contiguous(), sample_weight)
        var predictions = self.predict(X)
        vector(y)
        if y.size != predictions.size:
            raise Error("ValueError: inconsistent sample count")
        var w = weights(y.size, sample_weight)
        var correct = Float64(0)
        var total = Float64(0)
        for i in range(y.size):
            total += w.item(i)
            if y.item(i) == predictions.item(i):
                correct += w.item(i)
        return correct / total

    def score(
        self,
        X: nm.NDArray[DType.float32],
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        self._require_fitted()
        return self.score(_widen_features(X), y, sample_weight)

    def score[dtype: DType](
        self, X: ColumnTable[dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        self._check_table_names(X)
        return self.score(_table_features(X), y, sample_weight)


struct CalibratedStringClassifierCV[E: ClassifierClasses & Deinitable](
    CalibratedClassifier, ClassifierClasses, EstimatorTagsProvider, WeightedSupervisedEstimator,
    FitScoreMetadataRequestProvider, FitGroupsWeightRouter, Copyable, Movable,
):
    """Calibrate a dense classifier with StringTarget or List[String] targets."""

    comptime Input = Array
    comptime Target = StringTarget
    comptime Prediction = StringTarget
    comptime Probabilities = Array
    comptime SampleWeight = Array
    comptime FitMetadataWeight = Array
    comptime FitGroups = SplitLabels
    comptime _Adapter = ClassifierCalibrationAdapter[Self.E]
    comptime Params = CalibratedClassifierParams[Self._Adapter]
    var _model: CalibratedClassifierCV[Self._Adapter]
    var classes_: StringTarget
    var n_features_in_: Int

    def __init__(
        out self,
        var estimator: Self.E,
        *,
        var method: String = "sigmoid",
        var cv: CalibrationCV = None,
        n_jobs: Optional[Int] = None,
        var ensemble: Variant[Bool, String] = "auto",
    ) raises:
        comptime assert Self._Adapter._string_target, (
            "CalibratedStringClassifierCV requires a StringTarget or List[String] classifier"
        )
        self._model = CalibratedClassifierCV(
            Self._Adapter(estimator^, String(reflect[Self.E].base_name()), _read_classes=None),
            method=method^, cv=cv^, n_jobs=n_jobs, ensemble=ensemble^,
        )
        self.classes_ = StringTarget([])
        self.n_features_in_ = 0

    def __init__(
        out self, *, var _engine: CalibratedClassifierCV[Self._Adapter],
        var _classes: StringTarget,
    ):
        self.n_features_in_ = _engine.n_features_in_
        self.classes_ = _classes^
        self._model = _engine^

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(
            clone(self._model.estimator.estimator()),
            method=self._model.method.copy(), cv=self._model.cv.copy(),
            n_jobs=self._model.n_jobs, ensemble=self._model.ensemble.copy(),
        )
        cloned._model._fit_request = self._model._fit_request.copy()
        cloned._model._score_request = self._model._score_request.copy()
        return cloned^

    def set_fit_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        _ = self._model.set_fit_request(sample_weight=sample_weight)
        return self

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        return self._model.get_fit_weight_requests()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises:
        self.fit_with_routed_groups_and_weights(X, y, metadata, groups=None)

    def fit_with_routed_groups_and_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
        *, var groups: Optional[Self.FitGroups],
    ) raises:
        var routed = self._model._resolve_fit_metadata(metadata, y.rows(), self._model._fit_request)
        self._fit(X, y, routed, groups^)

    def set_score_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        _ = self._model.set_score_request(sample_weight=sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        return self._model.get_metadata_routing()

    def __sklearn_tags__(self) -> EstimatorTags:
        return self._model.__sklearn_tags__()

    def __sklearn_is_fitted__(self) -> Bool:
        return self._model.__sklearn_is_fitted__()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._model.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self._model.set_params(params)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, _FitWeights[Self._Adapter].direct(None))
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var weight: Optional[Self.SampleWeight] = sample_weight.contiguous()
        self._fit(X, y, _FitWeights[Self._Adapter].direct(weight))
        return self

    def fit[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *, groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        self._fit(
            _table_features(X), y, _FitWeights[Self._Adapter].direct(sample_weight), groups,
        )
        self._model.feature_names_in_ = names^
        return self

    def fit[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(_table_features(X), y, metadata=metadata, groups=groups)
        self._model.feature_names_in_ = names^
        return self

    def fit(
        mut self, X: Self.Input, y: Self.Target, *,
        var groups: SplitLabels, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y, _FitWeights[Self._Adapter].direct(sample_weight), groups^)
        return self

    def get_fit_groups_request(self) -> GroupsRequest:
        return self._model.get_fit_groups_request()

    def fit_with_groups(
        mut self, X: Self.Input, y: Self.Target, *, var groups: SplitLabels,
    ) raises:
        _ = self.fit(X, y, groups=groups^)

    def get_estimator_fit_request(self) -> Optional[SampleWeightRequest]:
        """Return the current base adapter's independent fit request."""
        return self._model.get_estimator_fit_request()

    def fit(
        mut self, X: Self.Input, y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var routed = self._model._resolve_direct_fit_metadata(metadata, y.rows())
        self._fit(X, y, routed, groups)
        return self

    def fit(
        mut self, X: nm.NDArray[DType.float32], y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        return self.fit(_widen_features(X), y, metadata=metadata, groups=groups)

    def fit[P: CalibrationFitParams](
        mut self, X: Self.Input, y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self._Adapter:
        """Forward a typed argument record through the native-label adapter."""
        var weights = _FitWeights[Self._Adapter].direct(sample_weight)
        self._fit_using(X, y, weights.calibration, fit_params, weights.calibration, groups)
        return self

    def fit[P: CalibrationFitParams](
        mut self, X: nm.NDArray[DType.float32], y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self._Adapter:
        return self.fit(
            _widen_features(X), y, fit_params=fit_params, sample_weight=sample_weight, groups=groups,
        )

    def fit[dtype: DType, P: CalibrationFitParams](
        mut self, X: ColumnTable[dtype], y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self._Adapter:
        var names = X.schema().names.copy()
        _ = self.fit(
            _table_features(X), y, fit_params=fit_params, sample_weight=sample_weight, groups=groups,
        )
        self._model.feature_names_in_ = names^
        return self

    def _fit(
        mut self, X: Self.Input, y: Self.Target,
        fit_weights: _FitWeights[Self._Adapter], groups: Optional[SplitLabels] = None,
    ) raises:
        self._fit_using(X, y, fit_weights.calibration, fit_weights, None, groups)

    def _fit_using[P: CalibrationFitParams](
        mut self, X: Self.Input, y: Self.Target, calibration_weight: Optional[Array],
        fit_params: P, base_weight: Optional[Array], groups: Optional[SplitLabels] = None,
    ) raises where P.Base == Self._Adapter:
        if y.columns() != 1:
            raise Error("ValueError: expected a string label vector or single-column matrix")
        var encoding = encode_column(y)
        var codes = encoding.index.inverse.astype[DType.float64]()
        var classes = StringTarget(encoding.classes)
        var candidate = self._model.__sklearn_clone__()
        # Fold clones only need the domain, not the row indices from full y.
        candidate.estimator._string_encoding = ArcPointer(encode_column(classes))
        candidate._fit_using(X, codes, calibration_weight, fit_params, base_weight, groups)
        candidate.estimator._string_encoding = None
        self.n_features_in_ = candidate.n_features_in_
        self.classes_ = classes^
        self._model = candidate^

    def fit(
        mut self, X: nm.NDArray[DType.float32], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        if sample_weight:
            ref weight = sample_weight.value()
            if weight.ndim == 1 and weight.size > 0 and not weight.is_c_contiguous():
                sample_weight = weight.contiguous()
        self._fit(_widen_features(X), y, _FitWeights[Self._Adapter].direct(sample_weight), groups)
        return self

    def feature_names_in_(self) -> Optional[List[String]]:
        """Return an owned snapshot of the feature names from the last fit."""
        return self._model.feature_names_in_.copy()

    def get_classes(self) raises -> Self.Target:
        self._model._require_fitted()
        return self.classes_.copy()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return self._model.predict_proba(X)

    def predict_proba(self, X: nm.NDArray[DType.float32]) raises -> Self.Probabilities:
        return self._model.predict_proba(X)

    def predict_proba[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Probabilities:
        return self._model.predict_proba(X)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var codes = self._model.predict(X)
        var labels = List[String](capacity=codes.size)
        for i in range(codes.size):
            labels.append(self.classes_.get(Int(codes[nm.Item(i)])))
        return StringTarget(labels)

    def predict(self, X: nm.NDArray[DType.float32]) raises -> Self.Prediction:
        return self.predict(_widen_features(X))

    def predict[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Prediction:
        self._model._check_table_names(X)
        return self.predict(_table_features(X))

    def score[dtype: DType](
        self, X: ColumnTable[dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        self._model._check_table_names(X)
        return self.score(_table_features(X), y, sample_weight)

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        if sample_weight:
            ref weight = sample_weight.value()
            if weight.ndim == 1 and weight.size > 0 and not weight.is_c_contiguous():
                return self.score(X, y, weight.contiguous())
        var predictions = self.predict(X)
        if y.columns() != 1 or y.rows() != predictions.rows():
            raise Error("ValueError: expected one string label per sample")
        var w = weights(y.rows(), sample_weight)
        var correct = Float64(0)
        var total = Float64(0)
        for i in range(y.rows()):
            total += w.item(i)
            if y.get(i) == predictions.get(i):
                correct += w.item(i)
        return correct / total

    def score(
        self, X: nm.NDArray[DType.float32], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.score(_widen_features(X), y, sample_weight)


struct CalibratedNumericClassifierCV[
    E: ClassifierClasses & Deinitable,
    label_dtype: DType = DType.int64,
    TargetStorage: Copyable & Deinitable = downcast[E.Target, Copyable & Deinitable],
](
    CalibratedClassifier, NumericClassifierClasses, EstimatorTagsProvider, WeightedSupervisedEstimator,
    FitScoreMetadataRequestProvider, FitGroupsWeightRouter, Copyable, Movable,
):
    """Calibrate a classifier with native numeric lists, vectors or column arrays.

    The compiler infers the label storage from the base estimator's target.
    Use make_numeric_calibrator to infer dtype from class metadata or array storage.
    """

    comptime _Adapter = ClassifierCalibrationAdapter[Self.E]
    comptime _LabelArray = nm.NDArray[Self.label_dtype]
    comptime ClassLabelDType = Self.label_dtype
    comptime Input = Array
    comptime Target = Self.TargetStorage
    comptime Prediction = Self.Target
    comptime Probabilities = Array
    comptime SampleWeight = Array
    comptime FitMetadataWeight = Array
    comptime FitGroups = SplitLabels
    comptime Params = CalibratedClassifierParams[Self._Adapter]
    var _model: CalibratedClassifierCV[Self._Adapter]
    var classes_: Self.Target
    var n_features_in_: Int

    def __init__(
        out self,
        var estimator: Self.E,
        *,
        var method: String = "sigmoid",
        var cv: CalibrationCV = None,
        n_jobs: Optional[Int] = None,
        var ensemble: Variant[Bool, String] = "auto",
    ) raises:
        comptime assert Self.Target == Self.E.Target and (
            Self.label_dtype == Self._Adapter._array_label_dtype
        ) and (
            Self.Target == Self._LabelArray or Self._Adapter._domain.supported
        ), (
            "CalibratedNumericClassifierCV requires a supported numeric target matching label_dtype"
        )
        self._model = CalibratedClassifierCV(
            Self._Adapter(estimator^, String(reflect[Self.E].base_name()), _read_classes=None),
            method=method^, cv=cv^, n_jobs=n_jobs, ensemble=ensemble^,
        )
        self.classes_ = Self._restore_labels(Self._LabelArray(nm.Shape(0)))
        self.n_features_in_ = 0

    def __init__(
        out self, *, var _engine: CalibratedClassifierCV[Self._Adapter],
        var _classes: Self.Target,
    ):
        self.n_features_in_ = _engine.n_features_in_
        self.classes_ = _classes^
        self._model = _engine^

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(
            clone(self._model.estimator.estimator()),
            method=self._model.method.copy(), cv=self._model.cv.copy(),
            n_jobs=self._model.n_jobs, ensemble=self._model.ensemble.copy(),
        )
        cloned._model._fit_request = self._model._fit_request.copy()
        cloned._model._score_request = self._model._score_request.copy()
        return cloned^

    def set_fit_request[origin: MutOrigin](
        ref[origin] self, *, sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        _ = self._model.set_fit_request(sample_weight=sample_weight)
        return self

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        return self._model.get_fit_weight_requests()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises:
        self.fit_with_routed_groups_and_weights(X, y, metadata, groups=None)

    def fit_with_routed_groups_and_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
        *, var groups: Optional[Self.FitGroups],
    ) raises:
        var routed = self._model._resolve_fit_metadata(metadata, Self._sample_count(y), self._model._fit_request)
        self._fit(X, y, routed, groups^)

    def set_score_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        _ = self._model.set_score_request(sample_weight=sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        return self._model.get_metadata_routing()

    def __sklearn_tags__(self) -> EstimatorTags:
        return self._model.__sklearn_tags__()

    def __sklearn_is_fitted__(self) -> Bool:
        return self._model.__sklearn_is_fitted__()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._model.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self._model.set_params(params)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, _FitWeights[Self._Adapter].direct(None))
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        var weight: Optional[Self.SampleWeight] = sample_weight.contiguous()
        self._fit(X, y, _FitWeights[Self._Adapter].direct(weight))
        return self

    def fit[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *, groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        self._fit(
            _table_features(X), y, _FitWeights[Self._Adapter].direct(sample_weight), groups,
        )
        self._model.feature_names_in_ = names^
        return self

    def fit[dtype: DType](
        mut self, X: ColumnTable[dtype], y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(_table_features(X), y, metadata=metadata, groups=groups)
        self._model.feature_names_in_ = names^
        return self

    def fit(
        mut self, X: Self.Input, y: Self.Target, *,
        var groups: SplitLabels, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y, _FitWeights[Self._Adapter].direct(sample_weight), groups^)
        return self

    def get_fit_groups_request(self) -> GroupsRequest:
        return self._model.get_fit_groups_request()

    def fit_with_groups(
        mut self, X: Self.Input, y: Self.Target, *, var groups: SplitLabels,
    ) raises:
        _ = self.fit(X, y, groups=groups^)

    def get_estimator_fit_request(self) -> Optional[SampleWeightRequest]:
        """Return the current base adapter's independent fit request."""
        return self._model.get_estimator_fit_request()

    def fit(
        mut self, X: Self.Input, y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        var routed = self._model._resolve_direct_fit_metadata(metadata, Self._sample_count(y))
        self._fit(X, y, routed, groups)
        return self

    @staticmethod
    def _sample_count(y: Self.Target) -> Int:
        comptime if Self._Adapter._domain.supported:
            return len(rebind[List[Self._Adapter._domain.Label]](y))
        else:
            return rebind[Self._LabelArray](y).size

    def fit(
        mut self, X: nm.NDArray[DType.float32], y: Self.Target, *,
        metadata: Dict[String, Self.SampleWeight],
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        return self.fit(_widen_features(X), y, metadata=metadata, groups=groups)

    def fit[P: CalibrationFitParams](
        mut self, X: Self.Input, y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self._Adapter:
        """Forward a typed argument record through the native-label adapter."""
        var weights = _FitWeights[Self._Adapter].direct(sample_weight)
        self._fit_using(X, y, weights.calibration, fit_params, weights.calibration, groups)
        return self

    def fit[P: CalibrationFitParams](
        mut self, X: nm.NDArray[DType.float32], y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self._Adapter:
        return self.fit(
            _widen_features(X), y, fit_params=fit_params, sample_weight=sample_weight, groups=groups,
        )

    def fit[dtype: DType, P: CalibrationFitParams](
        mut self, X: ColumnTable[dtype], y: Self.Target, *,
        fit_params: P, sample_weight: Optional[Self.SampleWeight] = None,
        groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self where P.Base == Self._Adapter:
        var names = X.schema().names.copy()
        _ = self.fit(
            _table_features(X), y, fit_params=fit_params, sample_weight=sample_weight, groups=groups,
        )
        self._model.feature_names_in_ = names^
        return self

    def _fit(
        mut self, X: Self.Input, y: Self.Target,
        fit_weights: _FitWeights[Self._Adapter], groups: Optional[SplitLabels] = None,
    ) raises:
        self._fit_using(X, y, fit_weights.calibration, fit_weights, None, groups)

    def _fit_using[P: CalibrationFitParams](
        mut self, X: Self.Input, y: Self.Target, calibration_weight: Optional[Array],
        fit_params: P, base_weight: Optional[Array], groups: Optional[SplitLabels] = None,
    ) raises where P.Base == Self._Adapter:
        comptime if Self._Adapter._domain.supported:
            var labels = Self._Adapter._list_as_array(
                rebind[List[Self._Adapter._domain.Label]](y)
            )
            self._fit_labels(
                X, rebind[Self._LabelArray](labels), calibration_weight, fit_params, base_weight, groups,
            )
        else:
            self._fit_labels(
                X, rebind[Self._LabelArray](y), calibration_weight, fit_params, base_weight, groups,
            )

    def _fit_labels[P: CalibrationFitParams](
        mut self, X: Self.Input, y: Self._LabelArray, calibration_weight: Optional[Array],
        fit_params: P, base_weight: Optional[Array], groups: Optional[SplitLabels] = None,
    ) raises where P.Base == Self._Adapter:
        if y.size == 0:
            raise Error("ValueError: expected nonempty numeric labels")
        var target_domain = NumericDomain[Self.label_dtype].from_classes(y)
        ref encoding = target_domain.encoding
        var codes = encoding.index.inverse.astype[DType.float64]()
        var candidate = self._model.__sklearn_clone__()
        # Fold clones only need the sorted classes, without the full target's index.
        ref domain = rebind[Self._Adapter._array_target](encoding.classes)
        candidate.estimator._numeric_domain = ArcPointer(
            NumericDomain[Self._Adapter._array_label_dtype].from_classes(domain)
        )
        if candidate.estimator.is_frozen():
            var fitted_classes = candidate.estimator.class_labels()
            if fitted_classes.size != encoding.classes.size:
                raise Error("ValueError: calibration labels must match the frozen classifier's classes")
        candidate._fit_using(X, codes, calibration_weight, fit_params, base_weight, groups)
        candidate.estimator._numeric_domain = None
        var classes = Self._restore_labels(encoding.classes.copy())
        self.n_features_in_ = candidate.n_features_in_
        self.classes_ = classes^
        self._model = candidate^

    @staticmethod
    def _restore_labels(var labels: Self._LabelArray) raises -> Self.Target:
        comptime if Self._Adapter._domain.supported:
            return rebind_var[Self.Target](
                Self._Adapter._list_from_array(rebind[Self._Adapter._array_target](labels))
            )
        else:
            return rebind_var[Self.Target](labels^)

    def fit(
        mut self, X: nm.NDArray[DType.float32], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, groups: Optional[SplitLabels] = None,
    ) raises -> ref[self] Self:
        if sample_weight:
            sample_weight = sample_weight.value().contiguous()
        self._fit(_widen_features(X), y, _FitWeights[Self._Adapter].direct(sample_weight), groups)
        return self

    def feature_names_in_(self) -> Optional[List[String]]:
        """Return an owned snapshot of the feature names from the last fit."""
        return self._model.feature_names_in_.copy()

    def get_classes(self) raises -> Self.Target:
        self._model._require_fitted()
        return self.classes_.copy()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return self._model.predict_proba(X)

    def predict_proba(self, X: nm.NDArray[DType.float32]) raises -> Self.Probabilities:
        return self._model.predict_proba(X)

    def predict_proba[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Probabilities:
        return self._model.predict_proba(X)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var codes = self._model.predict(X)
        comptime if Self._Adapter._domain.supported:
            ref classes = rebind[List[Self._Adapter._domain.Label]](self.classes_)
            var labels = List[Self._Adapter._domain.Label](capacity=codes.size)
            for i in range(codes.size):
                labels.append(classes[Int(codes.item(i))])
            return rebind_var[Self.Target](labels^)
        else:
            ref classes = rebind[Self._LabelArray](self.classes_)
            var labels = Self._LabelArray(codes.shape)
            for i in range(codes.size):
                labels[nm.Item(i)] = classes[nm.Item(Int(codes.item(i)))]
            return rebind_var[Self.Target](labels^)

    def predict(self, X: nm.NDArray[DType.float32]) raises -> Self.Prediction:
        return self.predict(_widen_features(X))

    def predict[dtype: DType](self, X: ColumnTable[dtype]) raises -> Self.Prediction:
        self._model._check_table_names(X)
        return self.predict(_table_features(X))

    def score[dtype: DType](
        self, X: ColumnTable[dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        self._model._check_table_names(X)
        return self.score(_table_features(X), y, sample_weight)

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        if sample_weight and not sample_weight.value().is_c_contiguous():
            return self.score(X, y, sample_weight.value().contiguous())
        var predictions = self.predict(X)
        var size: Int
        comptime if Self._Adapter._domain.supported:
            ref expected = rebind[List[Self._Adapter._domain.Label]](y)
            ref actual = rebind[List[Self._Adapter._domain.Label]](predictions)
            if len(expected) != len(actual):
                raise Error("ValueError: expected one numeric label per sample")
            size = len(expected)
        else:
            ref expected = rebind[Self._LabelArray](y)
            ref actual = rebind[Self._LabelArray](predictions)
            if (
                expected.ndim != 1 and (expected.ndim != 2 or expected.shape[1] != 1)
            ) or expected.size != actual.size:
                raise Error("ValueError: expected one numeric label per sample")
            size = expected.size
        var w = weights(size, sample_weight)
        var correct = Float64(0)
        var total = Float64(0)
        for i in range(size):
            var weight = w.item(i)
            total += weight
            var matches: Bool
            comptime if Self._Adapter._domain.supported:
                ref expected = rebind[List[Self._Adapter._domain.Label]](y)
                ref actual = rebind[List[Self._Adapter._domain.Label]](predictions)
                matches = expected[i] == actual[i]
            else:
                ref expected = rebind[Self._LabelArray](y)
                ref actual = rebind[Self._LabelArray](predictions)
                matches = NumericDomain[Self.label_dtype].equal_at(expected, actual, i)
            if matches:
                correct += weight
        return correct / total

    def score(
        self, X: nm.NDArray[DType.float32], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.score(_widen_features(X), y, sample_weight)


def make_numeric_calibrator[E: NumericClassifierClasses & Deinitable](
    var estimator: E,
    *,
    var method: String = "sigmoid",
    var cv: CalibrationCV = None,
    n_jobs: Optional[Int] = None,
    var ensemble: Variant[Bool, String] = "auto",
) raises -> CalibratedNumericClassifierCV[E, E.ClassLabelDType]:
    """Construct a calibrator using the classifier's declared label dtype."""
    return CalibratedNumericClassifierCV[E, E.ClassLabelDType](
        estimator^, method=method^, cv=cv^, n_jobs=n_jobs, ensemble=ensemble^,
    )


def make_numeric_calibrator[E: ClassifierClasses & Deinitable](
    var estimator: E,
    *,
    var method: String = "sigmoid",
    var cv: CalibrationCV = None,
    n_jobs: Optional[Int] = None,
    var ensemble: Variant[Bool, String] = "auto",
) raises -> CalibratedNumericClassifierCV[E, _numeric_array_dtype[E.Target]()] where (
    _IsNumericArray[E.Target] and not conforms_to(E, NumericClassifierClasses)
):
    """Construct a calibrator using the dtype of the classifier's numeric array target."""
    comptime LabelDType = _numeric_array_dtype[E.Target]()
    return CalibratedNumericClassifierCV[E, LabelDType](
        estimator^, method=method^, cv=cv^, n_jobs=n_jobs, ensemble=ensemble^,
    )
