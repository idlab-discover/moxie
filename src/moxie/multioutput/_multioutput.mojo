# Adapted from sklearn/multioutput.py; BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Dense multioutput estimators with independently cloned component models."""
from std.math import log
import numojo as nm
from numojo import NDArray, Shape, Item
from std.builtin.sort import sort
from std.collections import Set
from std.math import isfinite, floor, nan
from std.time import perf_counter_ns
from std.iter import downcast
from std.utils import Variant
from moxie.base import (BaseEstimator, SupervisedEstimator, Predictor, ProbabilityAvailability, ProbabilityPredictor,
    DecisionFunction, LogProbabilityPredictor, IncrementalClassifier, IncrementalRegressor,
    WeightedSupervisedEstimator, WeightedIncrementalClassifier, WeightedIncrementalRegressor,
    ClassifierClasses, ClassifierMixin, EstimatorTags, EstimatorTagsProvider, InputTags, TargetTags, clone)
from moxie.utils.multiclass import StringTarget, encode_column
from moxie.dummy import Label
from moxie.compose._table import ColumnTable
from moxie.metadata_routing import (
    ClassesRequest, PartialFitClassesRequestProvider,
    FitMetadataRequestProvider, FitScoreMetadataRequestProvider,
    FitWeightRouter,
    PartialFitMetadataRequestProvider, SampleWeightRequest,
)
from moxie.multioutput._contracts import (
    MultiOutputClassifierAPI, MultiOutputClassifierPartialFitMetadata,
    MultiOutputClassifierPartialFitParameters,
    MultiOutputFitMetadata, MultiOutputFitParameters, MultiOutputProbability,
    MultiOutputRegressorAPI, MultiOutputRegressorPartialFitMetadata,
    MultiOutputRegressorPartialFitParameters,
)
from moxie.multioutput._utils import (
    validate_targets, clone_outputs, target_column, stack_predictions,
    augment_features, ChainOrder, ChainResponses, output_workers, fit_outputs,
    partial_fit_outputs, validate_n_jobs,
)
from moxie.utils._random import RandomState, check_random_state
from moxie.model_selection import IndexSplit, KFold, StratifiedKFold
from moxie.model_selection._indices import IndexArray, SplitCursor
from moxie.model_selection._split import SplitLabels, check_cv, _counts, _rows
from moxie.model_selection._validation import (
    _align_class_response, _checked_prediction_splits, _scatter_prediction,
)
from moxie.warnings import FitWarning
from moxie.utils.validation import (
    check_array_shape, check_feature_names, check_n_features, not_fitted_error,
)


@fieldwise_init
struct IndependentParams[P: Copyable & Deinitable](Copyable, Movable):
    var estimator: Self.P
    var n_jobs: Optional[Int]


struct ChainFolds(Copyable, Movable):
    """An owned, reusable snapshot of fixed train/test splits."""

    var _splits: List[IndexSplit]

    def __init__(out self, splits: List[IndexSplit]):
        self._splits = List[IndexSplit](capacity=len(splits))
        for i in range(len(splits)):
            ref split = splits[i]
            self._splits.append(IndexSplit(split.train.copy(), split.test.copy()))

    def __init__[C: SplitCursor & Deinitable](out self, var cursor: C) raises:
        self._splits = _materialize_chain_folds(cursor^)

    def __init__(out self, *, copy: Self):
        self = Self(copy._splits)


comptime ChainCV = Variant[type_of(None), Int, KFold, StratifiedKFold, ChainFolds]
comptime ChainMethod = Variant[String, List[String]]


trait ChainSplitter(Copyable):
    """Generate a fresh cursor for the current augmented input and target column."""

    comptime Input: Movable
    comptime Target: Movable
    comptime Splits: SplitCursor & Deinitable

    def split(self, X: Self.Input, y: Self.Target) raises -> Self.Splits:
        ...


struct ChainParams[
    P: Copyable & Deinitable,
    CV: Copyable & Deinitable = ChainCV,
    Method: Copyable & Deinitable = String,
](Copyable, Movable):
    var estimator: Self.P
    var order: Optional[List[Int]]
    var random_state: Optional[Int]
    var random_order: Bool
    var verbose: Bool
    var chain_method: Self.Method
    var cv: Self.CV

    def __init__(
        out self, var estimator: Self.P, var order: Optional[List[Int]], random_state: Optional[Int],
        random_order: Bool, verbose: Bool, var chain_method: Self.Method,
        var cv: Self.CV = rebind_var[Self.CV](ChainCV(None)),
    ):
        self.estimator = estimator^
        self.order = order^
        self.random_state = random_state
        self.random_order = random_order
        self.verbose = verbose
        self.chain_method = chain_method^
        self.cv = cv^


def _chain_message(index: Int, total: Int, column: Int, nanoseconds: Int) -> String:
    """sklearn `_message_with_time("Chain", "(i of n) Processing order k", t)`."""
    var seconds = Float64(nanoseconds) / 1e9
    var time_text: String
    if seconds > 60:
        time_text = _fixed(seconds / 60, 4) + "min"
    else:
        time_text = " " + _fixed(seconds, 5) + "s"
    var start = String("[Chain] ")
    var end = String(" (", index, " of ", total, ") Processing order ", column, ", total=", time_text)
    var out = start
    for _ in range(70 - start.byte_length() - end.byte_length()):
        out += "."
    return out + end


def _fixed(value: Float64, width: Int) -> String:
    """`'%{width}.1f' % value` for nonnegative values."""
    var tenths = Int(value * 10 + 0.5)
    var text = String(tenths // 10, ".", tenths % 10)
    while text.byte_length() < width:
        text = " " + text
    return text^


def _features[E: AnyType, dtype: DType](X: NDArray[dtype], expected: Optional[Int] = None) raises:
    """`check_array` minimums and `_check_n_features(reset=False)` on behalf of `E`."""
    if X.ndim != 2:
        raise Error("ValueError: X must be a matrix")
    check_array_shape[E](X.shape[0], X.shape[1])
    if expected:
        check_n_features[E](X.shape[1], expected.value())


def _string_output_count(labels: StringTarget, rows: Int) raises -> Int:
    if labels.rank() != 2:
        raise Error("ValueError: multioutput targets must have rank 2")
    if rows <= 0 or labels.rows() != rows or labels.columns() <= 0:
        raise Error("ValueError: nonempty targets must match sample count")
    return labels.columns()


def _finite[dtype: DType](matrix: NDArray[dtype]) raises:
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if not isfinite(Float64(matrix.unsafe_get(i * Int(matrix.strides[0]) + j * Int(matrix.strides[1])))):
                raise Error("ValueError: input contains NaN or infinity")


def _classes[label: DType](y: NDArray[label]) raises -> NDArray[label]:
    if y.ndim != 1 or y.shape[0] == 0:
        raise Error("ValueError: class labels must be a nonempty vector")
    var values = List[Scalar[label]]()
    for i in range(y.shape[0]):
        var value = y.unsafe_get(i * Int(y.strides[0]))
        if not isfinite(Float64(value)) or Float64(value) != floor(Float64(value)):
            raise Error("ValueError: classification targets must be discrete and finite")
        var found = False
        for j in range(len(values)):
            found = found or values[j] == value
        if not found:
            values.append(value)
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if values[j] < values[i]:
                var tmp = values[i]
                values[i] = values[j]
                values[j] = tmp
    var result = nm.zeros[label](Shape(len(values)))
    for i in range(len(values)):
        result.unsafe_set(i, values[i])
    return result^


def _put_column[dtype: DType, label: DType](mut matrix: NDArray[dtype], j: Int, values: NDArray[label]) raises:
    if values.ndim != 1 or values.shape[0] != matrix.shape[0]:
        raise Error("ValueError: component response must be a vector with one value per sample")
    for i in range(matrix.shape[0]):
        matrix.unsafe_set(i * Int(matrix.strides[0]) + j * Int(matrix.strides[1]), values.unsafe_get(i * Int(values.strides[0])).cast[dtype]())


def _dense[T: Movable, dtype: DType](var values: T) raises -> NDArray[dtype]:
    """Convert a Float32 or Float64 response while preserving logical order."""
    comptime if T == NDArray[dtype]:
        return rebind_var[NDArray[dtype]](values^)
    elif T == NDArray[DType.float64] or T == NDArray[DType.float32]:
        comptime source = DType.float64 if T == NDArray[DType.float64] else DType.float32
        var response = rebind_var[NDArray[source]](values^)
        if response.size == 0:
            return NDArray[dtype](response.shape)
        if response.is_c_contiguous() or response.is_f_contiguous():
            return response.astype[dtype]()
        # NuMojo astype reads consecutive physical elements.
        return response.contiguous().astype[dtype]()
    else:
        comptime assert False, "component probabilities and decisions must be Float32 or Float64 NDArrays"


def _probability_matrix[T: Movable, dtype: DType](var values: T) raises -> NDArray[dtype]:
    """Unwrap the sole output from components with a list-valued probability API."""
    comptime if T == List[NDArray[DType.float64]]:
        var outputs = rebind_var[List[NDArray[DType.float64]]](values^)
        if len(outputs) != 1:
            raise Error("ValueError: a single-target component must return one probability matrix")
        return _dense[NDArray[DType.float64], dtype](outputs.pop())
    else:
        return _dense[T, dtype](values^)


def _list_target[T: Copyable & Deinitable, label: DType](target: NDArray[label]) raises -> List[T]:
    if target.ndim != 1:
        raise Error("ValueError: component target must be a vector")
    comptime if T == Scalar[label]:
        return rebind_var[List[T]](target.tolist())
    elif T == Label:
        var values = List[Label](capacity=target.size)
        for i in range(target.size):
            comptime if label == DType.int64:
                values.append(Label(Int(target.item(i))))
            else:
                comptime assert label in (DType.float32, DType.float64)
                values.append(Label(Float64(target.item(i))))
        return rebind_var[List[T]](values^)
    else:
        comptime assert label == DType.int64 and T == Int
        var values = List[Int](capacity=target.size)
        for i in range(target.size):
            values.append(Int(target.item(i)))
        return rebind_var[List[T]](values^)


def _prediction_vector[T: Movable, label: DType](var values: T) raises -> NDArray[label]:
    comptime if T == NDArray[label]:
        return rebind_var[NDArray[label]](values^)
    elif T == List[Scalar[label]]:
        var labels = rebind_var[List[Scalar[label]]](values^)
        return nm.array[label](labels, [len(labels)])
    elif T == List[Label]:
        var labels = rebind_var[List[Label]](values^)
        var result = NDArray[label](Shape(len(labels)))
        for i in range(len(labels)):
            ref value = labels[i]
            comptime if label == DType.int64:
                if value.kind != 0:
                    raise Error("ValueError: component must predict integer labels")
                result.unsafe_set(i, Scalar[label](value.integer))
            else:
                comptime assert label in (DType.float32, DType.float64)
                if value.kind != 1:
                    raise Error("ValueError: component must predict floating-point labels")
                result.unsafe_set(i, Scalar[label](value.number))
        return result^
    else:
        comptime assert label == DType.int64 and T == List[Int]
        var labels = rebind_var[List[Int]](values^)
        var result = NDArray[label](Shape(len(labels)))
        for i in range(len(labels)):
            result.unsafe_set(i, Scalar[label](labels[i]))
        return result^


def _string_vector[T: Movable](var values: T) raises -> List[String]:
    comptime if T == StringTarget:
        var target = rebind_var[StringTarget](values^)
        if target.rank() != 1:
            raise Error("ValueError: component labels must have rank 1")
        return target.values()
    elif T == List[String]:
        return rebind_var[List[String]](values^)
    else:
        comptime assert T == List[Label]
        var tagged = rebind_var[List[Label]](values^)
        var strings = List[String](capacity=len(tagged))
        for value in tagged:
            if value.kind != 2:
                raise Error("ValueError: component must predict string labels")
            strings.append(value.text.copy())
        return strings^


def _fitted_chain_classes[E: ClassifierClasses, label: DType](
    model: E, expected: NDArray[label],
) raises -> NDArray[label]:
    var fitted = _prediction_vector[E.Target, label](model.get_classes())
    if fitted.ndim != 1 or fitted.size != expected.size:
        raise Error("ValueError: component classes must match the chain target domain")
    var sorted_classes = fitted.tolist()
    sort(Span(sorted_classes))
    if sorted_classes != expected.tolist():
        raise Error("ValueError: component classes must match the chain target domain")
    return fitted^


def _fit_weight_request[E: BaseEstimator](estimator: E) -> SampleWeightRequest:
    comptime if conforms_to(E, FitScoreMetadataRequestProvider):
        var requests = estimator.get_metadata_routing()
        return requests.fit.copy()
    elif conforms_to(E, FitMetadataRequestProvider):
        return estimator.get_metadata_routing()
    else:
        return SampleWeightRequest()


comptime _FitMetadataWeight[E: SupervisedEstimator] = (
    E.FitMetadataWeight if conforms_to(E, FitWeightRouter) else NDArray[DType.float64]
)


comptime _DirectFitParams[E: SupervisedEstimator] = (
    E.FitParams if conforms_to(E, MultiOutputFitParameters) else NoneType
)


def _validate_nested_fit_weights[W: Copyable & Deinitable](
    requests: List[SampleWeightRequest], metadata: Dict[String, W],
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
        raise Error("ValueError: unexpected fit metadata for multioutput estimator")
    if unset:
        raise Error("UnsetMetadataPassedError: sample_weight was not requested")


def _route_fit_weights[E: BaseEstimator](
    estimator: E, metadata: Dict[String, NDArray[DType.float64]],
) raises -> Optional[NDArray[DType.float64]]:
    if len(metadata) == 0:
        return None
    comptime if (
        conforms_to(E, FitScoreMetadataRequestProvider)
        or conforms_to(E, FitMetadataRequestProvider)
    ):
        if len(metadata) == 1:
            var weights = _fit_weight_request(estimator).route(metadata)
            if weights:
                comptime if conforms_to(E, WeightedSupervisedEstimator):
                    return weights^
                else:
                    raise Error("ValueError: component does not support sample weights")
    raise Error("ValueError: unexpected fit metadata for multioutput estimator")


def _route_partial_fit_weights[E: PartialFitMetadataRequestProvider](
    estimator: E, metadata: Dict[String, NDArray[DType.float64]], method: String,
) raises -> Optional[NDArray[DType.float64]]:
    if len(metadata) == 0:
        return None
    if len(metadata) == 1:
        var weights = estimator.get_partial_fit_request().route(metadata)
        if weights:
            return weights^
    raise Error("TypeError: " + method + " got unexpected metadata keys")


def _fit_component[
    E: SupervisedEstimator, dtype: DType, label: DType,
    params_origin: ImmOrigin = ImmStaticOrigin,
](
    mut model: E, X: NDArray[dtype], target: NDArray[label],
    weights: Optional[NDArray[DType.float64]] = None,
    *, metadata: Dict[String, downcast[_FitMetadataWeight[E], Copyable & Deinitable]] = {},
    fit_params: Optional[Pointer[_DirectFitParams[E], params_origin]] = (
        Optional[Pointer[_DirectFitParams[E], params_origin]]()
    ),
) raises:
    comptime if E.Target == NDArray[label]:
        _fit_native_component(
            model, rebind[E.Input](X), rebind[E.Target](target), weights,
            X.shape[0], metadata=metadata, fit_params=fit_params,
        )
    else:
        comptime NativeLabel = (
            Label if E.Target == List[Label] else Int if E.Target == List[Int] else Scalar[label]
        )
        var native_target = _list_target[NativeLabel, label](target)
        _fit_native_component(
            model, rebind[E.Input](X), rebind[E.Target](native_target), weights,
            X.shape[0], metadata=metadata, fit_params=fit_params,
        )


def _fit_native_component[
    E: SupervisedEstimator, params_origin: ImmOrigin = ImmStaticOrigin,
](
    mut model: E, X: E.Input, target: E.Target,
    weights: Optional[NDArray[DType.float64]], rows: Int,
    *, metadata: Dict[String, downcast[_FitMetadataWeight[E], Copyable & Deinitable]] = {},
    fit_params: Optional[Pointer[_DirectFitParams[E], params_origin]] = (
        Optional[Pointer[_DirectFitParams[E], params_origin]]()
    ),
) raises:
    comptime if conforms_to(E, MultiOutputFitParameters):
        if fit_params:
            var params = fit_params.value()
            model.fit_with_params(X, target, rebind[E.FitParams](params[]))
            return
    comptime if conforms_to(E, FitWeightRouter):
        if len(metadata):
            model.fit_with_routed_weights(
                X, target, rebind[Dict[String, E.FitMetadataWeight]](metadata),
            )
            return
    if weights:
        ref sample_weight = weights.value()
        comptime if conforms_to(E, WeightedSupervisedEstimator):
            comptime if E.SampleWeight == List[Float64]:
                if sample_weight.ndim != 1 or sample_weight.shape[0] != rows:
                    raise Error("ValueError: sample weights must be a vector with one value per sample")
                var native_weights = sample_weight.tolist()
                _ = model.fit(X, target, sample_weight=rebind[E.SampleWeight](native_weights))
            elif E.SampleWeight == NDArray[DType.float32]:
                if sample_weight.ndim != 1 or sample_weight.shape[0] != rows:
                    raise Error("ValueError: sample weights must be a vector with one value per sample")
                var narrow = _narrow_weights(sample_weight)
                _ = model.fit(X, target, sample_weight=rebind[E.SampleWeight](narrow))
            else:
                comptime assert E.SampleWeight == NDArray[DType.float64], (
                    "classifier component weights must be Float32 or Float64 NDArrays or List[Float64]"
                )
                _ = model.fit(X, target, sample_weight=rebind[E.SampleWeight](sample_weight))
        else:
            raise Error("ValueError: component does not support sample weights")
    else:
        _ = model.fit(X, target)


def _validate_incremental_weights(weights: NDArray[DType.float64], rows: Int) raises:
    if weights.ndim != 1 or weights.shape[0] != rows:
        raise Error("ValueError: sample weights must be a vector with one value per sample")
    var stride = Int(weights.strides[0])
    for i in range(rows):
        if not isfinite(weights.unsafe_get(i * stride)):
            raise Error("ValueError: sample weights must be finite")


def _narrow_weights(weights: NDArray[DType.float64]) raises -> NDArray[DType.float32]:
    # NuMojo's vectorized astype reads consecutive physical elements.
    var narrow = (
        weights.astype[DType.float32]()
        if weights.is_c_contiguous()
        else weights.contiguous().astype[DType.float32]()
    )
    for i in range(narrow.shape[0]):
        if not isfinite(narrow.item(i)):
            raise Error("ValueError: sample weights must be finite in the component dtype")
    return narrow^


def _partial_fit_classifier_link[E: IncrementalClassifier, T: Movable, W: Movable, //, weighted: Bool](
    mut model: E, X: E.Input, target: T, classes: Optional[T], weights: W,
) raises:
    comptime if weighted and conforms_to(E, WeightedIncrementalClassifier):
        _ = model.partial_fit(
            X, rebind[E.Target](target), rebind[Optional[E.Classes]](classes),
            sample_weight=rebind[E.PartialFitWeight](weights),
        )
    else:
        _ = model.partial_fit(X, rebind[E.Target](target), rebind[Optional[E.Classes]](classes))


def _predict_response[E: Predictor, dtype: DType, label: DType, out: DType](
    estimator: E, X: NDArray[dtype],
) raises -> NDArray[out]:
    var raw = _prediction_vector[E.Prediction, label](estimator.predict(rebind[E.Input](X)))
    var result = nm.zeros[out](Shape(X.shape[0]))
    if raw.ndim != 1 or raw.shape[0] != X.shape[0]:
        raise Error("ValueError: component prediction must match samples")
    for i in range(X.shape[0]):
        result.unsafe_set(i, raw.unsafe_get(i * Int(raw.strides[0])).cast[out]())
    return result^


def _response[E: Predictor, dtype: DType, label: DType, out: DType = dtype](estimator: E, X: NDArray[dtype], method: String) raises -> NDArray[out]:
    """One chain link's response vector in dtype `out` (positive-class column for probabilities)."""
    if method == "predict":
        return _predict_response[E, dtype, label, out](estimator, X)
    if method == "decision_function":
        comptime if conforms_to(E, DecisionFunction):
            return _dense[E.Decision, out](estimator.decision_function(rebind[E.Input](X)))
    if method == "predict_proba":
        comptime if conforms_to(E, ProbabilityPredictor):
            var probability = _probability_matrix[E.Probabilities, out](estimator.predict_proba(rebind[E.Input](X)))
            if probability.ndim != 2 or probability.shape[1] != 2:
                raise Error("ValueError: chain response requires two probability columns")
            return target_column(probability, 1)
    if method == "predict_log_proba":
        comptime if conforms_to(E, LogProbabilityPredictor):
            var probability = _probability_matrix[E.Probabilities, out](estimator.predict_log_proba(rebind[E.Input](X)))
            if probability.ndim != 2 or probability.shape[1] != 2:
                raise Error("ValueError: chain response requires two log probability columns")
            return target_column(probability, 1)
    raise Error("ValueError: component lacks requested chain response")


def _all_outputs_have_proba[E: Predictor & Deinitable](
    models: List[E],
) raises -> Bool where conforms_to(E, ProbabilityAvailability):
    if not len(models):
        return False
    for j in range(len(models)):
        if not models[j].has_predict_proba():
            return False
    return True


def _supports_chain_method[E: Predictor](method: String) -> Bool:
    return (
        method == "predict"
        or (method == "predict_proba" and conforms_to(E, ProbabilityPredictor))
        or (method == "predict_log_proba" and conforms_to(E, LogProbabilityPredictor))
        or (method == "decision_function" and conforms_to(E, DecisionFunction))
    )


def _chain_method_available[E: Predictor](estimator: E, method: String) raises -> Bool:
    if not _supports_chain_method[E](method):
        return False
    comptime if conforms_to(E, ProbabilityAvailability):
        if method == "predict_proba" or method == "predict_log_proba":
            return estimator.has_predict_proba()
    return True


def _select_chain_method[E: Predictor](estimator: E, preference: ChainMethod) raises -> String:
    if preference.isa[String]():
        ref method = preference[String]
        if _chain_method_available(estimator, method):
            return method
        raise Error(t"ValueError: unavailable chain_method '{method}'")
    ref methods = preference[List[String]]
    if not len(methods):
        raise Error("ValueError: chain_method preference list must not be empty")
    for method in methods:
        if _chain_method_available(estimator, method):
            return method
    raise Error("ValueError: component lacks all requested chain_method responses")


def _materialize_chain_folds[C: SplitCursor & Deinitable](var cursor: C) raises -> List[IndexSplit]:
    var splits = List[IndexSplit]()
    while True:
        var pair = cursor.next()
        if not pair:
            break
        splits.append(pair.take())
    return splits^


def _aligned_chain_response[T: Movable, out: DType](
    var values: T, classes: IndexArray, fitted_classes: Optional[IndexArray], n_classes: Int, method: String,
) raises -> NDArray[out]:
    comptime raw_dtype = DType.float32 if T == NDArray[DType.float32] else DType.float64
    var raw = _probability_matrix[T, raw_dtype](values^)
    if classes.size != n_classes and fitted_classes and fitted_classes.value().tolist() != classes.tolist():
        # Full folds retain component order, as in sklearn cross_val_predict.
        # For incomplete folds the shared aligner requires sorted global codes.
        if raw.ndim != 2 or raw.shape[1] != classes.size or (
            method == "decision_function" and classes.size <= 2
        ):
            raise Error("ValueError: irregular class response columns cannot be aligned")
        var positions = encode_column(classes).encode(fitted_classes.value())
        var ordered = NDArray[raw_dtype](Shape(raw.shape[0], raw.shape[1]))
        for i in range(raw.shape[0]):
            for j in range(raw.shape[1]):
                ordered[Item(i, Int(positions.item(j)))] = raw.item(i, j)
        raw = ordered^
    var aligned = _align_class_response(classes, raw, n_classes, method)
    if aligned.ndim == 2:
        aligned = target_column(aligned, 1)
    return _dense[type_of(aligned), out](aligned^)


def _chain_fold_response[E: Predictor, dtype: DType, label: DType](
    model: E, X: NDArray[dtype], method: String, fold_classes: IndexArray, n_classes: Int,
) raises -> NDArray[dtype]:
    if method == "predict":
        return _predict_response[E, dtype, label, dtype](model, X)
    var fitted_classes = Optional[IndexArray]()
    comptime if conforms_to(E, ClassifierClasses):
        if fold_classes.size != n_classes:
            var fitted = _fitted_chain_classes(model, fold_classes.astype[label]())
            comptime if label == DType.int64:
                fitted_classes = rebind_var[IndexArray](fitted^)
            else:
                fitted_classes = (
                    fitted.astype[DType.int64]() if fitted.is_c_contiguous()
                    else fitted.contiguous().astype[DType.int64]()
                )
    if method == "predict_proba":
        comptime if conforms_to(E, ProbabilityPredictor):
            comptime if (
                E.Probabilities == NDArray[DType.float32]
                or E.Probabilities == NDArray[DType.float64]
                or E.Probabilities == List[NDArray[DType.float64]]
            ):
                return _aligned_chain_response[E.Probabilities, dtype](
                    model.predict_proba(rebind[E.Input](X)), fold_classes, fitted_classes, n_classes, method,
                )
    if method == "predict_log_proba":
        comptime if conforms_to(E, LogProbabilityPredictor):
            comptime if (
                E.Probabilities == NDArray[DType.float32]
                or E.Probabilities == NDArray[DType.float64]
                or E.Probabilities == List[NDArray[DType.float64]]
            ):
                return _aligned_chain_response[E.Probabilities, dtype](
                    model.predict_log_proba(rebind[E.Input](X)), fold_classes, fitted_classes, n_classes, method,
                )
    if method == "decision_function":
        comptime if conforms_to(E, DecisionFunction):
            comptime if E.Decision == NDArray[DType.float32] or E.Decision == NDArray[DType.float64]:
                return _aligned_chain_response[E.Decision, dtype](
                    model.decision_function(rebind[E.Input](X)), fold_classes, fitted_classes, n_classes, method,
                )
    raise Error("ValueError: component lacks the requested Float32 or Float64 CV response")


struct _SplitterResponses[
    E: SupervisedEstimator & Predictor & Deinitable,
    dtype: DType,
    label: DType,
    CV: Copyable & Deinitable,
](ChainResponses):
    comptime Estimator = Self.E
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.label]
    comptime Response = Self.Input

    var cv: Self.CV

    def __init__(out self, var cv: Self.CV) raises:
        comptime if Self.CV == ChainCV:
            ref native_cv = rebind[ChainCV](cv)
            if native_cv.isa[Int]() and native_cv[Int] < 2:
                raise Error("ValueError: n_splits must be at least 2")
        self.cv = cv^

    def _split_labels(self, y: Self.Target) raises -> SplitLabels:
        # Chain target columns are contiguous. Int32 widens losslessly for
        # the shared splitter while fold fits retain the component dtype.
        comptime if Self.label == DType.int32:
            return SplitLabels(y.astype[DType.int64]())
        else:
            return SplitLabels._numeric(y)

    def _stratified_splits(
        self, splitter: StratifiedKFold, labels: SplitLabels,
        mut warnings: List[FitWarning],
    ) raises -> List[IndexSplit]:
        var codes = labels.class_codes()
        var counts = _counts(codes, Int(nm.max(codes)) + 1)
        var smallest = Int(nm.min(counts))
        var n_splits = splitter.n_splits
        var rows = codes.size
        var cursor: StratifiedKFold.Splits
        if splitter.shuffle and not splitter.random_state:
            with check_random_state() as rng:
                cursor = splitter.split(rows, codes, rng[])
        else:
            cursor = splitter.split(rows, codes^)
        var splits = _materialize_chain_folds(cursor^)
        if smallest < n_splits:
            warnings.append(FitWarning("UserWarning", String(
                "The least populated class in y has only ", smallest,
                " members, which is less than n_splits=", n_splits, ".",
            )))
        return splits^

    def _splits(
        self, cv: ChainCV, y: Self.Target, mut warnings: List[FitWarning],
    ) raises -> List[IndexSplit]:
        if cv.isa[KFold]():
            ref splitter = cv[KFold]
            if splitter.shuffle and not splitter.random_state:
                var cursor: KFold.Splits
                with check_random_state() as rng:
                    cursor = splitter.split(y.size, rng[])
                return _materialize_chain_folds(cursor^)
            return _materialize_chain_folds(splitter.split(y.size))
        if cv.isa[StratifiedKFold]():
            return self._stratified_splits(cv[StratifiedKFold], self._split_labels(y), warnings)
        comptime if conforms_to(Self.E, ClassifierMixin):
            var labels = self._split_labels(y)
            var splitter = check_cv(Optional[Int](cv[Int]), labels, classifier=True)
            if splitter.stratified:
                return self._stratified_splits(StratifiedKFold(cv[Int]), labels, warnings)
            return _materialize_chain_folds(splitter.split(y.size, labels))
        else:
            return _materialize_chain_folds(KFold(cv[Int]).split(y.size))

    def cross_val_response(self, estimator: Self.E, X: Self.Input, y: Self.Target, method: String) raises -> Self.Response:
        var warnings = List[FitWarning]()
        return self.cross_val_response_with_warnings(estimator, X, y, method, warnings)

    def cross_val_response_with_warnings(
        self, estimator: Self.E, X: Self.Input, y: Self.Target, method: String,
        mut warnings: List[FitWarning],
    ) raises -> Self.Response:
        comptime if Self.label in (DType.bool, DType.int32, DType.int64, DType.float32, DType.float64):
            comptime if conforms_to(Self.CV, ChainSplitter):
                comptime assert Self.CV.Input == Self.Input, "splitter input must match chain input"
                comptime assert Self.CV.Target == Self.Target, "splitter target must match a chain target column"
                var splits = _materialize_chain_folds(self.cv.split(
                    rebind[Self.CV.Input](X), rebind[Self.CV.Target](y),
                ))
                return self._fit_folds(estimator, X, y, method, splits, warnings)
            else:
                ref cv = rebind[ChainCV](self.cv)
                if cv.isa[ChainFolds]():
                    return self._fit_folds(estimator, X, y, method, cv[ChainFolds]._splits, warnings)
                var splits = self._splits(cv, y, warnings)
                return self._fit_folds(estimator, X, y, method, splits, warnings)
        else:
            raise Error("ValueError: native chain CV targets must use Boolean, Int32, Int64, Float32 or Float64")

    def _fit_folds(
        self, estimator: Self.E, X: Self.Input, y: Self.Target, method: String,
        splits: List[IndexSplit], mut warnings: List[FitWarning],
    ) raises -> Self.Response:
        _checked_prediction_splits(splits, y.size)
        var codes = IndexArray(Shape(0))
        var n_classes = 0
        if method != "predict":
            comptime if Self.label == DType.int32:
                var domain = encode_column(y.astype[DType.int64]())
                codes = domain.index.inverse.copy()
                n_classes = domain.classes.size
            else:
                var domain = encode_column(y)
                codes = domain.index.inverse.copy()
                n_classes = domain.classes.size
            if Int(Scalar[Self.label](n_classes - 1)) != n_classes - 1:
                raise Error("ValueError: global class codes do not fit the component target dtype")
        var output: Optional[Self.Response] = None
        for fold in range(len(splits)):
            ref split = splits[fold]
            var train_X = _rows(X, split.train)
            var test_X = _rows(X, split.test)
            var fold_classes = IndexArray(Shape(0))
            var train_y: Self.Target
            if method == "predict":
                train_y = _rows(y, split.train)
            else:
                var train_codes = _rows(codes, split.train)
                fold_classes = encode_column(train_codes).classes.copy()
                train_y = train_codes.astype[Self.label]()
            var model = clone(estimator)
            _fit_component(model, train_X, train_y)
            var predicted = _chain_fold_response[Self.E, Self.dtype, Self.label](
                model, test_X, method, fold_classes, n_classes,
            )
            if method != "predict" and fold_classes.size != n_classes:
                warnings.append(FitWarning("RuntimeWarning", String(
                    "Number of classes in training fold (", fold_classes.size,
                    ") does not match total number of classes (", n_classes,
                    "). Results may not be appropriate for your use case. ",
                    "To fix this, use a cross-validation technique resulting in properly stratified folds",
                )))
            _scatter_prediction(output, predicted, split.test, y.size)
        return output.take()


def _score_weights(n: Int, weights: Optional[NDArray[DType.float64]]) raises -> Tuple[NDArray[DType.float64], Float64]:
    var w = nm.ones[DType.float64](Shape(n))
    if weights:
        if weights.value().ndim != 1 or weights.value().shape[0] != n:
            raise Error("ValueError: sample_weight must have one value per sample")
        w = weights.value().copy()
    for i in range(n):
        if not isfinite(w.unsafe_get(i * Int(w.strides[0]))):
            raise Error("ValueError: sample weights must be finite")
    var total = Float64(nm.sum(w))
    if total == 0:
        raise Error("ValueError: sample weights sum to zero")
    return (w^, total)


def _score[label: DType, classifier: Bool](y: NDArray[label], pred: NDArray[label], weights: Optional[NDArray[DType.float64]]) raises -> Float64:
    validate_targets(y, pred.shape[0])
    _finite(y)
    _finite(pred)
    if y.shape[1] != pred.shape[1]:
        raise Error("ValueError: score output count differs from fit")
    var n = y.shape[0]
    var q = y.shape[1]
    var weighted = _score_weights(n, weights)
    ref w = weighted[0]
    var total = weighted[1]
    comptime if classifier:
        var correct = nm.zeros[DType.float64](Shape(n))
        for i in range(n):
            var equal = True
            for j in range(q):
                equal = equal and y.unsafe_get(i * Int(y.strides[0]) + j * Int(y.strides[1])) == pred.unsafe_get(i * q + j)
            if equal:
                correct.unsafe_set(i, w.unsafe_get(i * Int(w.strides[0])))
        return Float64(nm.sum(correct)) / total
    else:
        if n < 2:
            return nan[DType.float64]()
        var scores = nm.zeros[DType.float64](Shape(q))
        for j in range(q):
            var terms = nm.zeros[DType.float64](Shape(n))
            for i in range(n):
                terms.unsafe_set(i, Float64(y.unsafe_get(i * Int(y.strides[0]) + j * Int(y.strides[1]))) * w.unsafe_get(i * Int(w.strides[0])))
            var mean = Float64(nm.sum(terms)) / total
            var residuals = nm.zeros[DType.float64](Shape(n))
            for i in range(n):
                var actual = Float64(y.unsafe_get(i * Int(y.strides[0]) + j * Int(y.strides[1])))
                var error = actual - Float64(pred.unsafe_get(i * q + j))
                var centered = actual - mean
                terms.unsafe_set(i, centered * centered * w.unsafe_get(i * Int(w.strides[0])))
                residuals.unsafe_set(i, error * error * w.unsafe_get(i * Int(w.strides[0])))
            var numerator = Float64(nm.sum(residuals))
            var denominator = Float64(nm.sum(terms))
            var score: Float64 = 0
            if numerator == 0:
                score = 1
            elif denominator != 0:
                score = 1 - numerator / denominator
            scores.unsafe_set(j, score)
        return Float64(nm.sum(scores)) / Float64(q)


def _check_column_names[dtype: DType](
    X: ColumnTable[dtype], fitted_names: Optional[List[String]],
) raises:
    check_feature_names(X.schema().names.copy(), fitted_names)


struct MultiOutputRegressor[E: SupervisedEstimator & Predictor & Deinitable, dtype: DType = DType.float64, label: DType = dtype](
    MultiOutputRegressorAPI,
    EstimatorTagsProvider,
    Copyable where conforms_to(E, Copyable),
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    FitMetadataRequestProvider where conforms_to(E, WeightedSupervisedEstimator) and (
        conforms_to(E, FitMetadataRequestProvider) or conforms_to(E, FitScoreMetadataRequestProvider)
    ),
    FitWeightRouter where conforms_to(E, FitWeightRouter),
    MultiOutputFitParameters where conforms_to(E, MultiOutputFitParameters),
    MultiOutputFitMetadata where conforms_to(E, MultiOutputFitMetadata),
    IncrementalRegressor where conforms_to(E, IncrementalRegressor),
    MultiOutputRegressorPartialFitParameters where conforms_to(E, MultiOutputRegressorPartialFitParameters),
    MultiOutputRegressorPartialFitMetadata where conforms_to(E, MultiOutputRegressorPartialFitMetadata),
    WeightedIncrementalRegressor where conforms_to(E, WeightedIncrementalRegressor),
    PartialFitMetadataRequestProvider where conforms_to(
        E, WeightedIncrementalRegressor & PartialFitMetadataRequestProvider
    ),
):
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime SampleWeight = NDArray[DType.float64]
    comptime FitMetadataWeight = downcast[_FitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime PartialFitWeight = Self.SampleWeight
    comptime FitParams where conforms_to(Self.E, MultiOutputFitParameters) = Self.E.FitParams
    comptime FitMetadata where conforms_to(Self.E, MultiOutputFitMetadata) = Self.E.FitMetadata
    comptime PartialFitParams where conforms_to(
        Self.E, MultiOutputRegressorPartialFitParameters,
    ) = Self.E.PartialFitParams
    comptime PartialFitMetadata where conforms_to(
        Self.E, MultiOutputRegressorPartialFitMetadata,
    ) = Self.E.PartialFitMetadata
    comptime Params = IndependentParams[Self.E.Params]
    var estimator: Self.E
    var n_jobs: Optional[Int]
    var estimators_: List[Self.E]
    var n_features_in_: Optional[Int]
    var feature_names_in_: Optional[List[String]]

    def __init__(out self, var estimator: Self.E, *, n_jobs: Optional[Int] = None) raises:
        comptime assert Self.dtype in (DType.float32, DType.float64), "features must use Float32 or Float64"
        comptime assert Self.E.Input == Self.Input, "component Input must match feature dtype"
        comptime assert Self.E.Target == Self.Target, "component Target must match target dtype"
        comptime assert Self.E.Prediction == Self.Target, "component Prediction must match target dtype"
        self.estimator = estimator^
        self.n_jobs = n_jobs
        self.estimators_ = List[Self.E]()
        self.n_features_in_ = None
        self.feature_names_in_ = None

    def get_metadata_routing(self) -> SampleWeightRequest where conforms_to(
        Self.E, WeightedSupervisedEstimator
    ) and (
        conforms_to(Self.E, FitMetadataRequestProvider)
        or conforms_to(Self.E, FitScoreMetadataRequestProvider)
    ):
        """Expose the configured component's fit-weight request to a parent."""
        return _fit_weight_request(self.estimator)

    def get_partial_fit_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, WeightedIncrementalRegressor & PartialFitMetadataRequestProvider
    ):
        """Expose the configured component's update-weight request to a parent."""
        return self.estimator.get_partial_fit_request()

    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(
        Self.E, FitWeightRouter
    ):
        """Expose the configured component's fit requests before or after fit."""
        return self.estimator.get_fit_weight_requests()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self.E, FitWeightRouter):
        """Forward a parent's validated fit metadata to each output component."""
        self._fit(X, y, None, metadata)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.estimator.get_params(deep), self.n_jobs)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        _ = self.estimator.set_params(params.estimator)
        self.n_jobs = params.n_jobs
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, n_jobs: Optional[Optional[Int]] = None) raises -> ref[self] Self:
        if n_jobs:
            self.n_jobs = n_jobs.value()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, var estimator: Self.E) raises -> ref[self] Self:
        self.estimator = estimator^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.estimator), n_jobs=self.n_jobs)

    def __sklearn_tags__(self) -> EstimatorTags:
        return EstimatorTags(
            InputTags(one_d_array=False, two_d_array=True),
            target_tags=TargetTags(required=True, single_output=False, multi_output=True),
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.n_features_in_)

    def _check(self, X: Self.Input) raises:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[Self]()
        _features[Self.E](X, self.n_features_in_)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y)
        self.feature_names_in_ = names^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        self._fit(X, y, sample_weight.copy())
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, sample_weight=sample_weight)
        self.feature_names_in_ = names^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        comptime if conforms_to(Self.E, FitWeightRouter):
            if len(metadata):
                _validate_nested_fit_weights(self.get_fit_weight_requests(), metadata)
            self.fit_with_routed_weights(X, y, metadata)
        else:
            var weights = _route_fit_weights(
                self.estimator, rebind[Dict[String, Self.SampleWeight]](metadata),
            )
            self._fit(X, y, weights^)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, metadata=metadata)
        self.feature_names_in_ = names^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit each output with the component's typed fit arguments."""
        def fit_component(mut model: Self.E, target: Self.E.Target) raises {imm X, imm fit_params}:
            model.fit_with_params(rebind[Self.E.Input](X), target, fit_params)

        self._fit_columns(X, y, fit_component)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, fit_params=fit_params)
        self.feature_names_in_ = names^
        return self

    def fit_with_params(
        mut self, X: Self.Input, y: Self.Target, fit_params: Self.FitParams[],
    ) raises where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit with the resolved arguments supplied by a typed parent."""
        _ = self.fit(X, y, fit_params=fit_params)

    def route_fit_metadata(
        self, metadata: Self.FitMetadata[],
    ) raises -> Self.FitParams[] where conforms_to(Self.E, MultiOutputFitMetadata):
        """Resolve metadata using the configured component's requests."""
        return self.estimator.route_fit_metadata(metadata)

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def _fit(
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        metadata: Dict[String, Self.FitMetadataWeight] = {},
    ) raises:
        def fit_component(
            mut model: Self.E, target: Self.E.Target,
        ) raises {imm X, imm sample_weight, imm metadata}:
            _fit_native_component(
                model, rebind[Self.E.Input](X), target, sample_weight, X.shape[0],
                metadata=metadata,
            )

        self._fit_columns(X, y, fit_component)

    def _fit_columns[F: def(mut Self.E, Self.E.Target) raises -> None](
        mut self, X: Self.Input, y: Self.Target, fit_component: F,
    ) raises:
        _features[Self.E](X)
        validate_targets(y, X.shape[0])
        _finite(y)
        var workers = output_workers(self.n_jobs, y.shape[1])
        var models = clone_outputs(self.estimator, y.shape[1])

        def fit_one(mut model: Self.E, j: Int) raises {imm y, fit_component}:
            var target = target_column(y, j)
            fit_component(model, rebind[Self.E.Target](target))

        fit_outputs(models, fit_one, workers)
        self.estimators_ = models^
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = None

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        self._check(X)
        validate_n_jobs(self.n_jobs)
        var columns = List[Self.Target]()
        for j in range(len(self.estimators_)):
            var column = self.estimators_[j].predict(rebind[Self.E.Input](X))
            columns.append(rebind_var[Self.Target](column^))
        var result = stack_predictions(columns)
        if result.shape[0] != X.shape[0]:
            raise Error("ValueError: component prediction sample count differs")
        return result^

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        var prediction = self.predict(X)
        return _score[Self.label, False](y, prediction, sample_weight)

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self where conforms_to(Self.E, IncrementalRegressor):
        _features[Self.E](X, self.n_features_in_)
        self._partial_fit[weighted=False](X, y, None)
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedIncrementalRegressor):
        _features[Self.E](X, self.n_features_in_)
        _validate_incremental_weights(sample_weight, X.shape[0])
        comptime if Self.E.PartialFitWeight == NDArray[DType.float32]:
            var weights = _narrow_weights(sample_weight)
            self._partial_fit[weighted=True](X, y, weights)
        else:
            comptime assert Self.E.PartialFitWeight == Self.PartialFitWeight, (
                "incremental regressor weights must be Float32 or Float64 NDArrays"
            )
            self._partial_fit[weighted=True](X, y, sample_weight)
        return self

    def _partial_fit[W: Movable, //, weighted: Bool](
        mut self, X: Self.Input, y: Self.Target, weights: W,
    ) raises where conforms_to(Self.E, IncrementalRegressor):
        def update(mut model: Self.E, column: Self.E.Target) raises {imm X, imm weights}:
            comptime if weighted and conforms_to(Self.E, WeightedIncrementalRegressor):
                _ = model.partial_fit(
                    rebind[Self.E.Input](X), column,
                    sample_weight=rebind[Self.E.PartialFitWeight](weights),
                )
            else:
                _ = model.partial_fit(rebind[Self.E.Input](X), column)

        self._update_columns(X, y, update)

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[params_origin] partial_fit_params: Self.PartialFitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputRegressorPartialFitParameters):
        """Update each output using the component's typed incremental arguments."""
        self.partial_fit_with_params(X, y, partial_fit_params)
        return self

    def partial_fit_with_params(
        mut self, X: Self.Input, y: Self.Target,
        partial_fit_params: Self.PartialFitParams[],
    ) raises where conforms_to(Self.E, MultiOutputRegressorPartialFitParameters):
        """Apply a typed parent's resolved arguments to each output."""
        _features[Self.E](X, self.n_features_in_)

        def update(mut model: Self.E, column: Self.E.Target) raises {imm X, imm partial_fit_params}:
            model.partial_fit_with_params(rebind[Self.E.Input](X), column, partial_fit_params)

        self._update_columns(X, y, update)

    def route_partial_fit_metadata(
        self, metadata: Self.PartialFitMetadata[],
    ) raises -> Self.PartialFitParams[] where conforms_to(
        Self.E, MultiOutputRegressorPartialFitMetadata,
    ):
        """Resolve metadata using the configured component's requests."""
        return self.estimator.route_partial_fit_metadata(metadata)

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[metadata_origin] partial_fit_metadata: Self.PartialFitMetadata[],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, MultiOutputRegressorPartialFitMetadata,
    ):
        """Resolve component requests before applying an incremental batch."""
        var params = self.route_partial_fit_metadata(partial_fit_metadata)
        _ = self.partial_fit(X, y, partial_fit_params=params)
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
        *,
        ref[metadata_origin] partial_fit_metadata: Self.PartialFitMetadata[],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, MultiOutputRegressorPartialFitMetadata,
    ):
        """Resolve component requests before applying an incremental batch."""
        var params = self.route_partial_fit_metadata(partial_fit_metadata)
        _ = self.partial_fit(X, y, partial_fit_params=params)
        return self

    def _update_columns[F: def(mut Self.E, Self.E.Target) raises -> None](
        mut self, X: Self.Input, y: Self.Target, update: F,
    ) raises:
        validate_targets(y, X.shape[0])
        _finite(y)
        var workers = output_workers(self.n_jobs, y.shape[1])
        var first_fit = not self.__sklearn_is_fitted__()
        if not first_fit and y.shape[1] != len(self.estimators_):
            raise Error("ValueError: partial_fit output count differs from fit")

        def fit_one(mut model: Self.E, j: Int) raises {imm y, imm update}:
            var column = target_column(y, j)
            update(model, rebind[Self.E.Target](column))

        partial_fit_outputs(
            self.estimators_, self.estimator, first_fit, y.shape[1], fit_one, workers,
        )
        self.n_features_in_ = X.shape[1]

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.PartialFitWeight],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, WeightedIncrementalRegressor & PartialFitMetadataRequestProvider,
    ):
        """Route one requested weight vector to every incremental component."""
        var weights = _route_partial_fit_weights(
            self.estimator, metadata, "MultiOutputRegressor.partial_fit",
        )
        if weights:
            return self.partial_fit(X, y, sample_weight=weights.value())
        return self.partial_fit(X, y)

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalRegressor):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedIncrementalRegressor):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y, sample_weight=sample_weight)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.PartialFitWeight],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, WeightedIncrementalRegressor & PartialFitMetadataRequestProvider,
    ):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y, metadata=metadata)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[params_origin] partial_fit_params: Self.PartialFitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputRegressorPartialFitParameters):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y, partial_fit_params=partial_fit_params)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def predict(self, X: ColumnTable[Self.dtype]) raises -> Self.Prediction:
        _check_column_names(X, self.feature_names_in_)
        return self.predict(X._numeric_input())

    def score(self, X: ColumnTable[Self.dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        _check_column_names(X, self.feature_names_in_)
        return self.score(X._numeric_input(), y, sample_weight)

struct MultiOutputClassifier[
    E: SupervisedEstimator & Predictor & Deinitable,
    dtype: DType = DType.float64,
    label: DType = DType.int64,
    string_labels: Bool = False,
](
    MultiOutputClassifierAPI,
    EstimatorTagsProvider,
    Copyable where conforms_to(E, Copyable),
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    FitMetadataRequestProvider where conforms_to(E, WeightedSupervisedEstimator) and (
        conforms_to(E, FitMetadataRequestProvider) or conforms_to(E, FitScoreMetadataRequestProvider)
    ),
    FitWeightRouter where conforms_to(E, FitWeightRouter),
    MultiOutputFitParameters where conforms_to(E, MultiOutputFitParameters),
    MultiOutputFitMetadata where conforms_to(E, MultiOutputFitMetadata),
    IncrementalClassifier where conforms_to(E, IncrementalClassifier),
    MultiOutputClassifierPartialFitParameters where conforms_to(E, MultiOutputClassifierPartialFitParameters),
    MultiOutputClassifierPartialFitMetadata where conforms_to(E, MultiOutputClassifierPartialFitMetadata),
    PartialFitClassesRequestProvider where conforms_to(
        E, IncrementalClassifier & PartialFitClassesRequestProvider
    ),
    WeightedIncrementalClassifier where conforms_to(E, WeightedIncrementalClassifier),
    PartialFitMetadataRequestProvider where conforms_to(
        E, WeightedIncrementalClassifier & PartialFitMetadataRequestProvider
    ),
    MultiOutputProbability where conforms_to(E, ProbabilityPredictor),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
):
    comptime ClassVector = List[String] if Self.string_labels else NDArray[Self.label]
    comptime Classes = List[Self.ClassVector]
    # Each supported single-output target is owned and deinitializable.
    comptime _NativeTarget = (
        StringTarget if Self.E.Target == StringTarget
        else List[String] if Self.E.Target == List[String]
        else List[Label] if Self.E.Target == List[Label]
        else List[Int] if Self.E.Target == List[Int]
        else List[Scalar[Self.label]] if Self.E.Target == List[Scalar[Self.label]]
        else NDArray[Self.label]
    )
    comptime Input = NDArray[Self.dtype]
    comptime Target = StringTarget if Self.string_labels else NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime Probabilities = List[NDArray[DType.float64]]
    comptime SampleWeight = NDArray[DType.float64]
    comptime FitMetadataWeight = downcast[_FitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime PartialFitWeight = Self.SampleWeight
    comptime FitParams where conforms_to(Self.E, MultiOutputFitParameters) = Self.E.FitParams
    comptime FitMetadata where conforms_to(Self.E, MultiOutputFitMetadata) = Self.E.FitMetadata
    comptime PartialFitParams where conforms_to(
        Self.E, MultiOutputClassifierPartialFitParameters,
    ) = Self.E.PartialFitParams
    comptime PartialFitMetadata where conforms_to(
        Self.E, MultiOutputClassifierPartialFitMetadata,
    ) = Self.E.PartialFitMetadata
    comptime Params = IndependentParams[Self.E.Params]
    var estimator: Self.E
    var n_jobs: Optional[Int]
    var estimators_: List[Self.E]
    var classes_: Self.Classes
    var n_features_in_: Optional[Int]
    var feature_names_in_: Optional[List[String]]

    def __init__(out self, var estimator: Self.E, *, n_jobs: Optional[Int] = None) raises:
        comptime assert Self.dtype in (DType.float32, DType.float64), "features must use Float32 or Float64"
        comptime assert Self.E.Input == Self.Input, "component Input must match feature dtype"
        comptime if Self.string_labels:
            comptime assert (
                Self.E.Target == StringTarget or Self.E.Target == List[String]
                or Self.E.Target == List[Label]
            ), (
                "string classifier components must use StringTarget, List[String], or List[Label]"
            )
        else:
            comptime assert (
                Self.E.Target == Self.Target or Self.E.Target == List[Scalar[Self.label]]
                or (Self.label == DType.int64 and Self.E.Target == List[Int])
                or (Self.E.Target == List[Label] and Self.label in (DType.int64, DType.float32, DType.float64))
            ), "component target must use the wrapper label dtype as an NDArray or a compatible List"
        comptime assert Self.E.Prediction == Self.E.Target, "component prediction and target types must match"
        self.estimator = estimator^
        self.n_jobs = n_jobs
        self.estimators_ = List[Self.E]()
        self.classes_ = Self.Classes()
        self.n_features_in_ = None
        self.feature_names_in_ = None

    def get_metadata_routing(self) -> SampleWeightRequest where conforms_to(
        Self.E, WeightedSupervisedEstimator
    ) and (
        conforms_to(Self.E, FitMetadataRequestProvider)
        or conforms_to(Self.E, FitScoreMetadataRequestProvider)
    ):
        """Expose the configured component's fit-weight request to a parent."""
        return _fit_weight_request(self.estimator)

    def get_partial_fit_request(self) -> SampleWeightRequest where conforms_to(
        Self.E, WeightedIncrementalClassifier & PartialFitMetadataRequestProvider
    ):
        """Expose the configured component's update-weight request to a parent."""
        return self.estimator.get_partial_fit_request()

    def get_partial_fit_classes_request(self) -> ClassesRequest where conforms_to(
        Self.E, IncrementalClassifier & PartialFitClassesRequestProvider
    ):
        """Expose the configured component's classes request to a parent."""
        return self.estimator.get_partial_fit_classes_request()

    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(
        Self.E, FitWeightRouter
    ):
        """Expose the configured component's fit requests before or after fit."""
        return self.estimator.get_fit_weight_requests()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self.E, FitWeightRouter):
        """Forward a parent's validated fit metadata to each output component."""
        self._fit(X, y, None, metadata)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.estimator.get_params(deep), self.n_jobs)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        _ = self.estimator.set_params(params.estimator)
        self.n_jobs = params.n_jobs
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, n_jobs: Optional[Optional[Int]] = None) raises -> ref[self] Self:
        if n_jobs:
            self.n_jobs = n_jobs.value()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, var estimator: Self.E) raises -> ref[self] Self:
        self.estimator = estimator^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.estimator), n_jobs=self.n_jobs)

    def __sklearn_tags__(self) -> EstimatorTags:
        return EstimatorTags(
            InputTags(one_d_array=False, two_d_array=True),
            target_tags=TargetTags(required=True, single_output=False, multi_output=True),
            _skip_test=True,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.n_features_in_)

    def _check(self, X: Self.Input) raises:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[Self]()
        _features[Self.E](X, self.n_features_in_)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y)
        self.feature_names_in_ = names^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        self._fit(X, y, sample_weight.copy())
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, sample_weight=sample_weight)
        self.feature_names_in_ = names^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        comptime if conforms_to(Self.E, FitWeightRouter):
            if len(metadata):
                _validate_nested_fit_weights(self.get_fit_weight_requests(), metadata)
            self.fit_with_routed_weights(X, y, metadata)
        else:
            var weights = _route_fit_weights(
                self.estimator, rebind[Dict[String, Self.SampleWeight]](metadata),
            )
            self._fit(X, y, weights^)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, metadata=metadata)
        self.feature_names_in_ = names^
        return self

    @staticmethod
    def _output_count(y: Self.Target, rows: Int) raises -> Int:
        comptime if Self.string_labels:
            return _string_output_count(rebind[StringTarget](y), rows)
        else:
            ref labels = rebind[NDArray[Self.label]](y)
            validate_targets(labels, rows)
            _finite(labels)
            return labels.shape[1]

    @staticmethod
    def _target_column(y: Self.Target, j: Int) raises -> Self.ClassVector:
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            var values = List[String](capacity=labels.rows())
            for i in range(labels.rows()):
                values.append(labels.get(i, j))
            return rebind_var[Self.ClassVector](values^)
        else:
            return rebind_var[Self.ClassVector](target_column(rebind[NDArray[Self.label]](y), j))

    @staticmethod
    def _class_values(values: Self.ClassVector) raises -> Self.ClassVector:
        comptime if Self.string_labels:
            ref strings = rebind[List[String]](values)
            if len(strings) == 0:
                raise Error("ValueError: class labels must be a nonempty vector")
            var encoded = encode_column(StringTarget(strings))
            return rebind_var[Self.ClassVector](encoded.classes.copy())
        else:
            return rebind_var[Self.ClassVector](_classes(rebind[NDArray[Self.label]](values)))

    @staticmethod
    def _component_target(var column: Self.ClassVector) raises -> Self._NativeTarget:
        comptime if Self.E.Target == Self.ClassVector:
            return rebind_var[Self._NativeTarget](column^)
        elif Self.string_labels:
            ref strings = rebind[List[String]](column)
            comptime if Self.E.Target == StringTarget:
                return rebind_var[Self._NativeTarget](StringTarget(strings))
            else:
                var tagged = List[Label](capacity=len(strings))
                for value in strings:
                    tagged.append(Label(value))
                return rebind_var[Self._NativeTarget](tagged^)
        else:
            comptime NativeLabel = (
                Label if Self.E.Target == List[Label] else Int if Self.E.Target == List[Int] else Scalar[Self.label]
            )
            return rebind_var[Self._NativeTarget](
                _list_target[NativeLabel, Self.label](rebind[NDArray[Self.label]](column)),
            )

    @staticmethod
    def _fitted_classes(model: Self.E) raises -> Self.ClassVector where conforms_to(
        Self.E, ClassifierClasses
    ):
        var ordered: Self.ClassVector
        comptime if Self.string_labels:
            var classes = _string_vector(model.get_classes())
            ordered = rebind_var[Self.ClassVector](classes^)
            var unique = Self._class_values(ordered)
            if len(rebind[List[String]](unique)) != len(rebind[List[String]](ordered)):
                raise Error("ValueError: component classes must be unique")
        else:
            var classes = _prediction_vector[Self.E.Target, Self.label](model.get_classes())
            ordered = rebind_var[Self.ClassVector](classes^)
            var unique = Self._class_values(ordered)
            if rebind[NDArray[Self.label]](unique).size != rebind[NDArray[Self.label]](ordered).size:
                raise Error("ValueError: component classes must be unique")
        return ordered^

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit each output with the component's typed fit arguments."""
        def fit_component(mut model: Self.E, target: Self.E.Target) raises {imm X, imm fit_params}:
            model.fit_with_params(rebind[Self.E.Input](X), target, fit_params)

        self._fit_columns(X, y, fit_component)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, fit_params=fit_params)
        self.feature_names_in_ = names^
        return self

    def fit_with_params(
        mut self, X: Self.Input, y: Self.Target, fit_params: Self.FitParams[],
    ) raises where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit with the resolved arguments supplied by a typed parent."""
        _ = self.fit(X, y, fit_params=fit_params)

    def route_fit_metadata(
        self, metadata: Self.FitMetadata[],
    ) raises -> Self.FitParams[] where conforms_to(Self.E, MultiOutputFitMetadata):
        """Resolve metadata using the configured component's requests."""
        return self.estimator.route_fit_metadata(metadata)

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def _fit(
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        metadata: Dict[String, Self.FitMetadataWeight] = {},
    ) raises:
        def fit_component(
            mut model: Self.E, target: Self.E.Target,
        ) raises {imm X, imm sample_weight, imm metadata}:
            _fit_native_component(
                model, rebind[Self.E.Input](X), target, sample_weight, X.shape[0],
                metadata=metadata,
            )

        self._fit_columns(X, y, fit_component)

    def _fit_columns[F: def(mut Self.E, Self.E.Target) raises -> None](
        mut self, X: Self.Input, y: Self.Target, fit_component: F,
    ) raises:
        _features[Self.E](X)
        var outputs = Self._output_count(y, X.shape[0])
        var workers = output_workers(self.n_jobs, outputs)
        var models = clone_outputs(self.estimator, outputs)
        var class_slots = List[Optional[Self.ClassVector]](length=outputs, fill=None)
        var class_ptr = class_slots.unsafe_ptr()

        def fit_one(mut model: Self.E, j: Int) raises {imm y, fit_component, class_ptr}:
            var column = Self._target_column(y, j)
            var observed_classes = Self._class_values(column)
            var target = Self._component_target(column^)
            fit_component(model, rebind[Self.E.Target](target))

            # Each fit owns the class slot for its target column.
            comptime if conforms_to(Self.E, ClassifierClasses):
                class_ptr[unsafe_offset=j] = Self._fitted_classes(model)
            else:
                class_ptr[unsafe_offset=j] = observed_classes^

        fit_outputs(models, fit_one, workers)
        var classes = Self.Classes(capacity=outputs)
        for j in range(outputs):
            classes.append(class_slots[j].take())
        self.estimators_ = models^
        self.classes_ = classes^
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = None

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        self._check(X)
        validate_n_jobs(self.n_jobs)
        comptime if Self.string_labels:
            var rows = X.shape[0]
            var outputs = len(self.estimators_)
            var columns = List[List[String]](capacity=outputs)
            for j in range(outputs):
                ref model = self.estimators_[j]
                var column = _string_vector(model.predict(rebind[Self.E.Input](X)))
                if len(column) != rows:
                    raise Error("ValueError: component prediction sample count differs")
                columns.append(column^)
            var flat = List[String]()
            for i in range(rows):
                for j in range(outputs):
                    flat.append(columns[j][i].copy())
            return rebind_var[Self.Prediction](StringTarget(flat, rows, outputs))
        else:
            var columns = List[NDArray[Self.label]]()
            for j in range(len(self.estimators_)):
                ref model = self.estimators_[j]
                columns.append(_prediction_vector[Self.E.Prediction, Self.label](
                    model.predict(rebind[Self.E.Input](X)),
                ))
            var result = stack_predictions(columns)
            if result.shape[0] != X.shape[0]:
                raise Error("ValueError: component prediction sample count differs")
            return rebind_var[Self.Prediction](result^)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        if sample_weight:
            raise Error("ValueError: MultiOutputClassifier.score does not accept sample_weight")
        var prediction = self.predict(X)
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            ref predicted = rebind[StringTarget](prediction)
            if Self._output_count(y, X.shape[0]) != predicted.columns():
                raise Error("ValueError: score target shape differs from predictions")
            var matches = 0
            # A flag, not for/else: Mojo 1.2 -O3 drops writes in a for/else body.
            for i in range(labels.rows()):
                var row_matches = True
                for j in range(labels.columns()):
                    if predicted.get(i, j) != labels.get(i, j):
                        row_matches = False
                        break
                if row_matches:
                    matches += 1
            return Float64(matches) / Float64(labels.rows())
        else:
            return _score[Self.label, True](
                rebind[NDArray[Self.label]](y), rebind[NDArray[Self.label]](prediction), sample_weight,
            )

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityAvailability):
        if self.__sklearn_is_fitted__():
            return _all_outputs_have_proba(self.estimators_)
        return self.estimator.has_predict_proba()

    def predict_proba(self, X: Self.Input) raises -> List[NDArray[DType.float64]] where conforms_to(Self.E, ProbabilityPredictor):
        """Float64 per-output probabilities: component values are kept exactly."""
        self._check(X)
        var result = List[NDArray[DType.float64]]()
        for j in range(len(self.estimators_)):
            var probability = self.estimators_[j].predict_proba(rebind[Self.E.Input](X))
            var dense = _probability_matrix[Self.E.Probabilities, DType.float64](probability^)
            var classes: Int
            comptime if Self.string_labels:
                classes = len(rebind[List[String]](self.classes_[j]))
            else:
                classes = rebind[NDArray[Self.label]](self.classes_[j]).shape[0]
            if dense.ndim != 2 or dense.shape[0] != X.shape[0] or dense.shape[1] != classes:
                raise Error("ValueError: probability shape must match samples and classes")
            result.append(dense^)
        return result^

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, classes: Optional[Self.Classes] = None) raises -> ref[self] Self where conforms_to(Self.E, IncrementalClassifier):
        _features[Self.E](X, self.n_features_in_)
        self._partial_fit[weighted=False](X, y, classes, None)
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedIncrementalClassifier):
        _features[Self.E](X, self.n_features_in_)
        _validate_incremental_weights(sample_weight, X.shape[0])
        comptime if Self.E.PartialFitWeight == List[Float64]:
            var weights = sample_weight.tolist()
            self._partial_fit[weighted=True](X, y, classes, weights)
        elif Self.E.PartialFitWeight == NDArray[DType.float32]:
            var weights = _narrow_weights(sample_weight)
            self._partial_fit[weighted=True](X, y, classes, weights)
        else:
            comptime assert Self.E.PartialFitWeight == Self.PartialFitWeight, (
                "incremental component weights must be Float32 or Float64 NDArrays or List[Float64]"
            )
            self._partial_fit[weighted=True](X, y, classes, sample_weight)
        return self

    def _partial_fit[W: Movable, //, weighted: Bool](
        mut self, X: Self.Input, y: Self.Target, classes: Optional[Self.Classes], weights: W,
    ) raises where conforms_to(Self.E, IncrementalClassifier):
        def update(
            mut model: Self.E, target: Self._NativeTarget, known: Optional[Self._NativeTarget],
        ) raises {imm X, imm weights}:
            _partial_fit_classifier_link[weighted=weighted](
                model, rebind[Self.E.Input](X), target, known, weights,
            )

        self._update_columns(X, y, classes, update)

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, ref[params_origin] partial_fit_params: Self.PartialFitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputClassifierPartialFitParameters):
        """Update each output using the component's typed incremental arguments."""
        self.partial_fit_with_params(X, y, classes, partial_fit_params)
        return self

    def partial_fit_with_params(
        mut self, X: Self.Input, y: Self.Target,
        classes: Optional[Self.Classes],
        partial_fit_params: Self.PartialFitParams[],
    ) raises where conforms_to(Self.E, MultiOutputClassifierPartialFitParameters):
        """Apply a typed parent's resolved arguments to each output."""
        _features[Self.E](X, self.n_features_in_)

        def update(
            mut model: Self.E, target: Self._NativeTarget, known: Optional[Self._NativeTarget],
        ) raises {imm X, imm partial_fit_params}:
            model.partial_fit_with_params(
                rebind[Self.E.Input](X), rebind[Self.E.Target](target),
                rebind[Optional[Self.E.Classes]](known), partial_fit_params,
            )

        self._update_columns(X, y, classes, update)

    def route_partial_fit_metadata(
        self, metadata: Self.PartialFitMetadata[],
    ) raises -> Self.PartialFitParams[] where conforms_to(
        Self.E, MultiOutputClassifierPartialFitMetadata,
    ):
        """Resolve metadata using the configured component's requests."""
        return self.estimator.route_partial_fit_metadata(metadata)

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *,
        ref[metadata_origin] partial_fit_metadata: Self.PartialFitMetadata[],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, MultiOutputClassifierPartialFitMetadata,
    ):
        """Resolve component requests before applying an incremental batch."""
        var params = self.route_partial_fit_metadata(partial_fit_metadata)
        _ = self.partial_fit(X, y, classes, partial_fit_params=params)
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *,
        ref[metadata_origin] partial_fit_metadata: Self.PartialFitMetadata[],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, MultiOutputClassifierPartialFitMetadata,
    ):
        """Resolve component requests before applying an incremental batch."""
        var params = self.route_partial_fit_metadata(partial_fit_metadata)
        _ = self.partial_fit(X, y, classes, partial_fit_params=params)
        return self

    def _update_columns[
        F: def(mut Self.E, Self._NativeTarget, Optional[Self._NativeTarget]) raises -> None,
    ](
        mut self, X: Self.Input, y: Self.Target, classes: Optional[Self.Classes], update: F,
    ) raises where conforms_to(Self.E, IncrementalClassifier):
        comptime assert Self.E.Classes == Self.E.Target, "component classes and target types must match"
        var outputs = Self._output_count(y, X.shape[0])
        var workers = output_workers(self.n_jobs, outputs)
        var first_fit = not self.__sklearn_is_fitted__()
        if not first_fit and outputs != len(self.estimators_):
            raise Error("ValueError: partial_fit output count differs from fit")
        if classes and len(classes.value()) != outputs:
            raise Error("ValueError: supply one class vector per output")
        if first_fit and not classes:
            raise Error("ValueError: first partial_fit requires classes for every output")

        var values = Self.Classes()
        if classes:
            ref class_vectors = classes.value()
            for j in range(outputs):
                values.append(Self._class_values(class_vectors[j]))

        var class_slots = List[Optional[Self.ClassVector]]()
        comptime if conforms_to(Self.E, ClassifierClasses):
            class_slots = List[Optional[Self.ClassVector]](length=outputs, fill=None)
        var class_ptr = class_slots.unsafe_ptr()

        def fit_one(mut model: Self.E, j: Int) raises {imm y, imm classes, imm update, class_ptr}:
            var target = Self._component_target(Self._target_column(y, j))
            var known: Optional[Self._NativeTarget] = None
            if classes:
                known = Self._component_target(classes.value()[j].copy())
            update(model, target, known)

            comptime if conforms_to(Self.E, ClassifierClasses):
                class_ptr[unsafe_offset=j] = Self._fitted_classes(model)

        partial_fit_outputs(
            self.estimators_, self.estimator, first_fit, outputs, fit_one, workers,
        )
        comptime if conforms_to(Self.E, ClassifierClasses):
            var fitted = Self.Classes(capacity=outputs)
            for j in range(outputs):
                fitted.append(class_slots[j].take())
            self.classes_ = fitted^
        else:
            if classes:
                self.classes_ = values^
        self.n_features_in_ = X.shape[1]

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, metadata: Dict[String, Self.PartialFitWeight],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, WeightedIncrementalClassifier & PartialFitMetadataRequestProvider,
    ):
        """Route one requested weight vector to every incremental component."""
        var weights = _route_partial_fit_weights(
            self.estimator, metadata, "MultiOutputClassifier.partial_fit",
        )
        if weights:
            return self.partial_fit(X, y, classes, sample_weight=weights.value())
        return self.partial_fit(X, y, classes)

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, classes_metadata: Dict[String, Self.Classes],
        metadata: Dict[String, Self.PartialFitWeight] = Dict[String, Self.PartialFitWeight](),
    ) raises -> ref[self] Self where conforms_to(
        Self.E, IncrementalClassifier & PartialFitClassesRequestProvider,
    ):
        """Resolve class declarations and optional weights before updating any component."""
        var classes: Optional[Self.Classes] = None
        if len(classes_metadata):
            classes = self.get_partial_fit_classes_request().route(classes_metadata)
            if not classes or len(classes_metadata) != 1:
                raise Error("TypeError: MultiOutputClassifier.partial_fit got unexpected classes metadata keys")
        if len(metadata):
            comptime if conforms_to(
                Self.E, WeightedIncrementalClassifier & PartialFitMetadataRequestProvider,
            ):
                return self.partial_fit(X, y, classes, metadata=metadata)
            else:
                raise Error("TypeError: MultiOutputClassifier.partial_fit got unexpected weight metadata keys")
        return self.partial_fit(X, y, classes)

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target, classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalClassifier):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y, classes)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, ref[weight_origin] sample_weight: Self.PartialFitWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedIncrementalClassifier):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y, classes, sample_weight=sample_weight)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, metadata: Dict[String, Self.PartialFitWeight],
    ) raises -> ref[self] Self where conforms_to(
        Self.E, WeightedIncrementalClassifier & PartialFitMetadataRequestProvider,
    ):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y, classes, metadata=metadata)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target, *, classes_metadata: Dict[String, Self.Classes],
        metadata: Dict[String, Self.PartialFitWeight] = Dict[String, Self.PartialFitWeight](),
    ) raises -> ref[self] Self where conforms_to(
        Self.E, IncrementalClassifier & PartialFitClassesRequestProvider,
    ):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(
            X._numeric_input(), y, classes_metadata=classes_metadata, metadata=metadata,
        )
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def partial_fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, ref[params_origin] partial_fit_params: Self.PartialFitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputClassifierPartialFitParameters):
        _check_column_names(X, self.feature_names_in_)
        var first_fit = not self.__sklearn_is_fitted__()
        var names = X.schema().names.copy() if first_fit else List[String]()
        _ = self.partial_fit(X._numeric_input(), y, classes, partial_fit_params=partial_fit_params)
        if first_fit:
            self.feature_names_in_ = names^
        return self

    def predict(self, X: ColumnTable[Self.dtype]) raises -> Self.Prediction:
        _check_column_names(X, self.feature_names_in_)
        return self.predict(X._numeric_input())

    def score(self, X: ColumnTable[Self.dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        _check_column_names(X, self.feature_names_in_)
        return self.score(X._numeric_input(), y, sample_weight)

    def predict_proba(self, X: ColumnTable[Self.dtype]) raises -> List[NDArray[DType.float64]] where conforms_to(Self.E, ProbabilityPredictor):
        _check_column_names(X, self.feature_names_in_)
        return self.predict_proba(X._numeric_input())


def _chain_order[rng_origin: MutOrigin](
    outputs: Int, explicit: Optional[List[Int]], random_order: Bool,
    seed: Optional[Int], stream: Optional[Pointer[RandomState, rng_origin]],
) raises -> List[Int]:
    if explicit:
        if random_order:
            raise Error("ValueError: explicit and random order are mutually exclusive")
        return explicit.value().copy()

    var order = List[Int](capacity=outputs)
    if not random_order:
        for j in range(outputs):
            order.append(j)
        return order^

    var permutation: NDArray[DType.int64]
    if stream:
        permutation = stream.value()[].permutation(outputs)
    else:
        # Release the default-stream lease before fitting any component.
        var rng = check_random_state(seed)
        permutation = rng[].permutation(outputs)
    for j in range(outputs):
        order.append(Int(permutation.unsafe_get(j)))
    return order^


struct RegressorChain[
    E: SupervisedEstimator & Predictor & Deinitable,
    dtype: DType = DType.float64,
    label: DType = dtype,
    Splitter: Copyable & Deinitable = ChainCV,
    feature_dtype: DType = dtype,
](
    MultiOutputRegressorAPI,
    EstimatorTagsProvider,
    Copyable where conforms_to(E, Copyable),
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    FitMetadataRequestProvider where conforms_to(E, WeightedSupervisedEstimator) and (
        conforms_to(E, FitMetadataRequestProvider) or conforms_to(E, FitScoreMetadataRequestProvider)
    ),
    FitWeightRouter where conforms_to(E, FitWeightRouter),
    MultiOutputFitParameters where conforms_to(E, MultiOutputFitParameters),
    MultiOutputFitMetadata where conforms_to(E, MultiOutputFitMetadata),
):
    comptime Input = NDArray[Self.dtype]
    comptime _AugmentedInput = NDArray[Self.feature_dtype]
    comptime Target = NDArray[Self.label]
    comptime Prediction = Self.Target
    comptime SampleWeight = NDArray[DType.float64]
    comptime FitMetadataWeight = downcast[_FitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime FitParams where conforms_to(Self.E, MultiOutputFitParameters) = Self.E.FitParams
    comptime FitMetadata where conforms_to(Self.E, MultiOutputFitMetadata) = Self.E.FitMetadata
    comptime Params = ChainParams[Self.E.Params, Self.Splitter]
    var estimator: Self.E
    var n_jobs: Optional[Int]
    var order: Optional[List[Int]]
    var random_state: Optional[Int]
    var random_order: Bool
    var verbose: Bool
    var chain_method: String
    var cv: Self.Splitter
    var chain_method_: String
    var estimators_: List[Self.E]
    var classes_: List[NDArray[Self.label]]
    var order_: List[Int]
    var n_features_in_: Optional[Int]
    var feature_names_in_: Optional[List[String]]
    var fit_warnings: List[FitWarning]

    def __init__(out self, var estimator: Self.E, *, order: Optional[List[Int]] = None, random_state: Optional[Int] = None,
                 random_order: Bool = False, verbose: Bool = False, chain_method: String = "predict",
                 cv: ChainCV = None) raises where Self.Splitter == ChainCV:
        self = Self(estimator^, rebind[Self.Splitter](cv), order, random_state, random_order, verbose, chain_method)

    def __init__(
        out self, var estimator: Self.E, *, cv: Self.Splitter,
        order: Optional[List[Int]] = None, random_state: Optional[Int] = None,
        random_order: Bool = False, verbose: Bool = False, chain_method: String = "predict",
    ) raises where conforms_to(Self.Splitter, ChainSplitter):
        self = Self(estimator^, cv, order, random_state, random_order, verbose, chain_method)

    def __init__(
        out self, var estimator: Self.E, _cv: Self.Splitter,
        order: Optional[List[Int]], random_state: Optional[Int], random_order: Bool,
        verbose: Bool, chain_method: String,
    ):
        comptime assert Self.Splitter == ChainCV or conforms_to(Self.Splitter, ChainSplitter)
        comptime assert Self.dtype in (DType.float32, DType.float64), "features must use Float32 or Float64"
        comptime assert Self.feature_dtype == Self.dtype or Self.feature_dtype == DType.float64, (
            "chain feature dtype must preserve or widen the input dtype"
        )
        comptime assert Self.E.Input == Self._AugmentedInput, "component Input must match chain feature dtype"
        comptime assert Self.E.Target == Self.Target, "component Target must match target dtype"
        comptime assert Self.E.Prediction == Self.Target, "component Prediction must match target dtype"
        self.estimator = estimator^
        self.n_jobs = None
        self.order = order.copy()
        self.random_state = random_state
        self.random_order = random_order
        self.verbose = verbose
        self.chain_method = chain_method
        self.cv = _cv.copy()
        self.chain_method_ = "predict"
        self.estimators_ = List[Self.E]()
        self.classes_ = List[NDArray[Self.label]]()
        self.order_ = List[Int]()
        self.n_features_in_ = None
        self.feature_names_in_ = None
        self.fit_warnings = List[FitWarning]()

    def get_metadata_routing(self) -> SampleWeightRequest where conforms_to(
        Self.E, WeightedSupervisedEstimator
    ) and (
        conforms_to(Self.E, FitMetadataRequestProvider)
        or conforms_to(Self.E, FitScoreMetadataRequestProvider)
    ):
        """Expose the configured component's fit-weight request to a parent."""
        return _fit_weight_request(self.estimator)

    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(
        Self.E, FitWeightRouter
    ):
        """Expose the configured component's fit requests before or after fit."""
        return self.estimator.get_fit_weight_requests()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self.E, FitWeightRouter):
        """Forward a parent's validated fit metadata to each full-data link."""
        self._fit_native_cv(X, y, None, self.cv.copy(), metadata=metadata)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.estimator.get_params(deep), self.order.copy(), self.random_state, self.random_order, self.verbose, self.chain_method, self.cv.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        _ = self.estimator.set_params(params.estimator)
        self.order = params.order.copy()
        self.random_state = params.random_state
        self.random_order = params.random_order
        self.verbose = params.verbose
        self.chain_method = params.chain_method
        self.cv = params.cv.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        var estimator: Optional[Self.E] = None,
        var order: Optional[Optional[List[Int]]] = None,
        random_state: Optional[Optional[Int]] = None,
        random_order: Optional[Bool] = None,
        verbose: Optional[Bool] = None,
        var cv: Optional[Self.Splitter] = None,
    ) raises -> ref[self] Self:
        """Update supplied configuration keywords for the next fit."""
        if estimator:
            self.estimator = estimator.take()
        if order:
            self.order = order.take()
        self.random_state = random_state.or_else(self.random_state)
        self.random_order = random_order.or_else(self.random_order)
        self.verbose = verbose.or_else(self.verbose)
        if cv:
            self.cv = cv.take()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            clone(self.estimator), self.cv, self.order, self.random_state,
            self.random_order, self.verbose, self.chain_method,
        )

    def __sklearn_tags__(self) -> EstimatorTags:
        return EstimatorTags(
            InputTags(one_d_array=False, two_d_array=True),
            target_tags=TargetTags(required=True, single_output=False, multi_output=True),
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.n_features_in_)

    def _check(self, X: Self.Input) raises:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[Self]()
        _features[Self](X, self.n_features_in_)
        _finite(X)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        self._fit_native_cv(X, y, None, self.cv.copy())
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y)
        self.feature_names_in_ = names^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        self._fit_native_cv(X, y, sample_weight.copy(), self.cv.copy())
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, sample_weight=sample_weight)
        self.feature_names_in_ = names^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        comptime if conforms_to(Self.E, FitWeightRouter):
            if len(metadata):
                _validate_nested_fit_weights(self.get_fit_weight_requests(), metadata)
            self.fit_with_routed_weights(X, y, metadata)
        else:
            var weights = _route_fit_weights(
                self.estimator, rebind[Dict[String, Self.SampleWeight]](metadata),
            )
            self._fit_native_cv(X, y, weights^, self.cv.copy())
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, metadata=metadata)
        self.feature_names_in_ = names^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, mut random_state: RandomState, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        """Borrow a mutable stream for this fit's random chain order."""
        self._fit_native_cv[Self.Splitter, origin_of(random_state)](
            X, y, sample_weight, self.cv.copy(), stream=Pointer(to=random_state),
        )
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, mut random_state: RandomState, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, random_state=random_state, sample_weight=sample_weight)
        self.feature_names_in_ = names^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit each full-data link with the component's typed fit arguments."""
        self._fit_native_cv(
            X, y, None, self.cv.copy(),
            fit_params=Optional(rebind[Pointer[_DirectFitParams[Self.E], params_origin]](
                Pointer(to=fit_params),
            )),
        )
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, fit_params=fit_params)
        self.feature_names_in_ = names^
        return self

    def fit_with_params(
        mut self, X: Self.Input, y: Self.Target, fit_params: Self.FitParams[],
    ) raises where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit with the resolved arguments supplied by a typed parent."""
        _ = self.fit(X, y, fit_params=fit_params)

    def route_fit_metadata(
        self, metadata: Self.FitMetadata[],
    ) raises -> Self.FitParams[] where conforms_to(Self.E, MultiOutputFitMetadata):
        """Resolve metadata using the configured component's requests."""
        return self.estimator.route_fit_metadata(metadata)

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def _fit_native_cv[
        C: Copyable & Deinitable, rng_origin: MutOrigin = MutUntrackedOrigin,
        params_origin: ImmOrigin = ImmStaticOrigin,
    ](
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight], var cv: C,
        *, metadata: Dict[String, Self.FitMetadataWeight] = {},
        fit_params: Optional[Pointer[_DirectFitParams[Self.E], params_origin]] = (
            Optional[Pointer[_DirectFitParams[Self.E], params_origin]]()
        ),
        stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises:
        var use_cv = True
        comptime if C == ChainCV:
            use_cv = not rebind[ChainCV](cv).isa[type_of(None)]()
        var provider = _SplitterResponses[Self.E, Self.feature_dtype, Self.label, C](cv^)
        self._fit[type_of(provider), rng_origin](
            X, y, sample_weight, provider, use_cv=use_cv, metadata=metadata,
            fit_params=fit_params, stream=stream,
        )

    def _fit[
        CV: ChainResponses, rng_origin: MutOrigin = MutUntrackedOrigin,
        params_origin: ImmOrigin = ImmStaticOrigin,
    ](
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight], cv: CV,
        *, use_cv: Bool = True,
        metadata: Dict[String, Self.FitMetadataWeight] = {},
        fit_params: Optional[Pointer[_DirectFitParams[Self.E], params_origin]] = (
            Optional[Pointer[_DirectFitParams[Self.E], params_origin]]()
        ),
        stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises:
        comptime assert CV.Estimator == Self.E, "CV provider estimator type mismatch"
        comptime assert CV.Input == Self._AugmentedInput, "CV provider input must match chain feature dtype"
        comptime assert CV.Target == Self.Target, "CV provider target type mismatch"
        comptime assert CV.Response == Self._AugmentedInput, "CV provider returns a chain feature-dtype vector"
        _features[Self](X)
        _finite(X)
        validate_targets(y, X.shape[0])
        _finite(y)
        if self.n_jobs and self.n_jobs.value() == 0:
            raise Error("ValueError: n_jobs == 0 in Parallel has no meaning")
        if self.chain_method != "predict":
            raise Error("ValueError: this implementation supports chain_method='predict'")
        var order = _chain_order[rng_origin](
            y.shape[1], self.order, self.random_order, self.random_state, stream,
        )
        var checked = ChainOrder(order, y.shape[1])
        var models = clone_outputs(self.estimator, y.shape[1])
        var classes = List[NDArray[Self.label]]()
        var responses = nm.zeros[Self.feature_dtype](Shape(X.shape[0], y.shape[1]))
        var warnings = List[FitWarning]()
        for j in range(y.shape[1]):
            var target = target_column(y, order[j])
            var input = augment_features(X, responses, j)
            var started = perf_counter_ns()
            _fit_native_component(
                models[j], rebind[Self.E.Input](input), rebind[Self.E.Target](target),
                sample_weight, X.shape[0], metadata=metadata, fit_params=fit_params,
            )
            if self.verbose:
                print(_chain_message(j + 1, y.shape[1], order[j], perf_counter_ns() - started))
            if j + 1 < y.shape[1]:
                if use_cv:
                    var response = rebind_var[Self._AugmentedInput](cv.cross_val_response_with_warnings(
                        rebind[CV.Estimator](self.estimator), rebind[CV.Input](input),
                        rebind[CV.Target](target), self.chain_method, warnings,
                    ))
                    _put_column(responses, j, response)
                else:
                    _put_column(responses, j, target)
        self.fit_warnings = warnings^
        self.estimators_ = models^
        self.classes_ = classes^
        self.order_ = order^
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = None
        self.chain_method_ = self.chain_method

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        self._check(X)
        var responses = nm.zeros[Self.feature_dtype](Shape(X.shape[0], len(self.estimators_)))
        var output = nm.zeros[Self.label](Shape(X.shape[0], len(self.estimators_)))
        for j in range(len(self.estimators_)):
            var input = augment_features(X, responses, j)
            var column = rebind_var[Self.Target](self.estimators_[j].predict(rebind[Self.E.Input](input)))
            _put_column(responses, j, rebind[Self.Target](column))
            _put_column(output, self.order_[j], rebind[Self.Target](column))
        return output^

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        var prediction = self.predict(X)
        return _score[Self.label, False](y, prediction, sample_weight)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, cv: ChainCV,
    ) raises -> ref[self] Self:
        """Override the configured splitter for this fit."""
        self._fit_native_cv(X, y, None, cv.copy())
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target, *, cv: ChainCV,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, cv=cv)
        self.feature_names_in_ = names^
        return self

    def fit[CV: ChainResponses, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, cv: CV,
    ) raises -> ref[self] Self:
        """Use a custom out-of-fold provider for this fit."""
        self._fit(X, y, None, cv)
        return self

    def fit[CV: ChainResponses, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target, *, cv: CV,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, cv=cv)
        self.feature_names_in_ = names^
        return self

    def predict(self, X: ColumnTable[Self.dtype]) raises -> Self.Prediction:
        _check_column_names(X, self.feature_names_in_)
        return self.predict(X._numeric_input())

    def score(self, X: ColumnTable[Self.dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        _check_column_names(X, self.feature_names_in_)
        return self.score(X._numeric_input(), y, sample_weight)

struct ClassifierChain[
    E: SupervisedEstimator & Predictor & Deinitable,
    dtype: DType = DType.float64,
    label: DType = DType.int64,
    Splitter: Copyable & Deinitable = ChainCV,
    feature_dtype: DType = dtype,
    string_labels: Bool = False,
](
    MultiOutputClassifierAPI,
    EstimatorTagsProvider,
    Copyable where conforms_to(E, Copyable),
    WeightedSupervisedEstimator where conforms_to(E, WeightedSupervisedEstimator),
    FitMetadataRequestProvider where conforms_to(E, WeightedSupervisedEstimator) and (
        conforms_to(E, FitMetadataRequestProvider) or conforms_to(E, FitScoreMetadataRequestProvider)
    ),
    FitWeightRouter where conforms_to(E, FitWeightRouter),
    MultiOutputFitParameters where conforms_to(E, MultiOutputFitParameters),
    MultiOutputFitMetadata where conforms_to(E, MultiOutputFitMetadata),
    MultiOutputProbability where conforms_to(E, ProbabilityPredictor),
    ProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    ProbabilityAvailability where conforms_to(E, ProbabilityAvailability),
    LogProbabilityPredictor where conforms_to(E, ProbabilityPredictor),
    DecisionFunction where conforms_to(E, DecisionFunction),
):
    comptime Input = NDArray[Self.dtype]
    comptime _AugmentedInput = NDArray[Self.feature_dtype]
    comptime _EncodedTarget = NDArray[Self.label]
    comptime Target = StringTarget if Self.string_labels else Self._EncodedTarget
    comptime ClassVector = List[String] if Self.string_labels else Self._EncodedTarget
    comptime Prediction = Self.Target
    comptime Probabilities = NDArray[DType.float64]
    comptime Decision = NDArray[DType.float64]
    comptime SampleWeight = NDArray[DType.float64]
    comptime FitMetadataWeight = downcast[_FitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime FitParams where conforms_to(Self.E, MultiOutputFitParameters) = Self.E.FitParams
    comptime FitMetadata where conforms_to(Self.E, MultiOutputFitMetadata) = Self.E.FitMetadata
    comptime Params = ChainParams[Self.E.Params, Self.Splitter, ChainMethod]
    var estimator: Self.E
    var n_jobs: Optional[Int]
    var order: Optional[List[Int]]
    var random_state: Optional[Int]
    var random_order: Bool
    var verbose: Bool
    var chain_method: ChainMethod
    var cv: Self.Splitter
    var chain_method_: String
    var estimators_: List[Self.E]
    var classes_: List[Self.ClassVector]
    var order_: List[Int]
    var n_features_in_: Optional[Int]
    var feature_names_in_: Optional[List[String]]
    var fit_warnings: List[FitWarning]

    def __init__(
        out self,
        var estimator: Self.E,
        *,
        order: Optional[List[Int]] = None,
        random_state: Optional[Int] = None,
        random_order: Bool = False,
        verbose: Bool = False,
        var chain_method: ChainMethod = String("predict"),
        cv: ChainCV = None,
    ) raises where Self.Splitter == ChainCV:
        self = Self(
            estimator^, rebind[Self.Splitter](cv), order, random_state,
            random_order, verbose, chain_method^,
        )

    def __init__(
        out self, var estimator: Self.E, *, cv: Self.Splitter,
        order: Optional[List[Int]] = None, random_state: Optional[Int] = None,
        random_order: Bool = False, verbose: Bool = False,
        var chain_method: ChainMethod = String("predict"),
    ) raises where conforms_to(Self.Splitter, ChainSplitter):
        self = Self(estimator^, cv, order, random_state, random_order, verbose, chain_method^)

    def __init__(
        out self, var estimator: Self.E, _cv: Self.Splitter,
        order: Optional[List[Int]], random_state: Optional[Int], random_order: Bool,
        verbose: Bool, var chain_method: ChainMethod,
    ):
        comptime assert Self.Splitter == ChainCV or conforms_to(Self.Splitter, ChainSplitter)
        comptime assert Self.dtype in (DType.float32, DType.float64), "features must use Float32 or Float64"
        comptime assert Self.feature_dtype == Self.dtype or Self.feature_dtype == DType.float64, (
            "chain feature dtype must preserve or widen the input dtype"
        )
        comptime assert Self.E.Input == Self._AugmentedInput, "component Input must match chain feature dtype"
        comptime assert not Self.string_labels or Self.label == DType.int64, (
            "string chains use Int64 component class codes"
        )
        comptime assert (
            Self.E.Target == Self._EncodedTarget or Self.E.Target == List[Scalar[Self.label]]
            or (Self.label == DType.int64 and Self.E.Target == List[Int])
            or (Self.E.Target == List[Label] and Self.label in (DType.int64, DType.float32, DType.float64))
        ), "component target must use the wrapper label dtype as an NDArray or a compatible List"
        comptime assert Self.E.Prediction == Self.E.Target, "component prediction and target types must match"
        self.estimator = estimator^
        self.n_jobs = None
        self.order = order.copy()
        self.random_state = random_state
        self.random_order = random_order
        self.verbose = verbose
        self.chain_method = chain_method^
        self.cv = _cv.copy()
        self.chain_method_ = "predict"
        self.estimators_ = List[Self.E]()
        self.classes_ = List[Self.ClassVector]()
        self.order_ = List[Int]()
        self.n_features_in_ = None
        self.feature_names_in_ = None
        self.fit_warnings = List[FitWarning]()

    def get_metadata_routing(self) -> SampleWeightRequest where conforms_to(
        Self.E, WeightedSupervisedEstimator
    ) and (
        conforms_to(Self.E, FitMetadataRequestProvider)
        or conforms_to(Self.E, FitScoreMetadataRequestProvider)
    ):
        """Expose the configured component's fit-weight request to a parent."""
        return _fit_weight_request(self.estimator)

    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(
        Self.E, FitWeightRouter
    ):
        """Expose the configured component's fit requests before or after fit."""
        return self.estimator.get_fit_weight_requests()

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self.E, FitWeightRouter):
        """Forward a parent's validated fit metadata to each full-data link."""
        self._fit_native_cv(X, y, None, self.cv.copy(), metadata=metadata)

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.estimator.get_params(deep), self.order.copy(), self.random_state,
            self.random_order, self.verbose, self.chain_method.copy(), self.cv.copy(),
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        _ = self.estimator.set_params(params.estimator)
        self.order = params.order.copy()
        self.random_state = params.random_state
        self.random_order = params.random_order
        self.verbose = params.verbose
        self.chain_method = params.chain_method.copy()
        self.cv = params.cv.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        var estimator: Optional[Self.E] = None,
        var order: Optional[Optional[List[Int]]] = None,
        random_state: Optional[Optional[Int]] = None,
        random_order: Optional[Bool] = None,
        verbose: Optional[Bool] = None,
        var chain_method: Optional[ChainMethod] = None,
        var cv: Optional[Self.Splitter] = None,
    ) raises -> ref[self] Self:
        """Update supplied configuration keywords for the next fit."""
        if estimator:
            self.estimator = estimator.take()
        if order:
            self.order = order.take()
        self.random_state = random_state.or_else(self.random_state)
        self.random_order = random_order.or_else(self.random_order)
        self.verbose = verbose.or_else(self.verbose)
        if chain_method:
            self.chain_method = chain_method.take()
        if cv:
            self.cv = cv.take()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            clone(self.estimator), self.cv, self.order, self.random_state,
            self.random_order, self.verbose, self.chain_method.copy(),
        )

    def __sklearn_tags__(self) -> EstimatorTags:
        return EstimatorTags(
            InputTags(one_d_array=False, two_d_array=True),
            target_tags=TargetTags(required=True, single_output=False, multi_output=True),
            _skip_test=True,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.n_features_in_)

    def _check(self, X: Self.Input) raises:
        if not self.__sklearn_is_fitted__():
            raise not_fitted_error[Self]()
        _features[Self](X, self.n_features_in_)
        _finite(X)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        self._fit_native_cv(X, y, None, self.cv.copy())
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y)
        self.feature_names_in_ = names^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, sample_weight_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, ref[sample_weight_origin] sample_weight: Self.SampleWeight) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        self._fit_native_cv(X, y, sample_weight.copy(), self.cv.copy())
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self where conforms_to(Self.E, WeightedSupervisedEstimator):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, sample_weight=sample_weight)
        self.feature_names_in_ = names^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        comptime if conforms_to(Self.E, FitWeightRouter):
            if len(metadata):
                _validate_nested_fit_weights(self.get_fit_weight_requests(), metadata)
            self.fit_with_routed_weights(X, y, metadata)
        else:
            var weights = _route_fit_weights(
                self.estimator, rebind[Dict[String, Self.SampleWeight]](metadata),
            )
            self._fit_native_cv(X, y, weights^, self.cv.copy())
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, metadata=metadata)
        self.feature_names_in_ = names^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, mut random_state: RandomState, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        """Borrow a mutable stream for this fit's random chain order."""
        self._fit_native_cv[Self.Splitter, origin_of(random_state)](
            X, y, sample_weight, self.cv.copy(), stream=Pointer(to=random_state),
        )
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, mut random_state: RandomState, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, random_state=random_state, sample_weight=sample_weight)
        self.feature_names_in_ = names^
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit each full-data link with the component's typed fit arguments."""
        self._fit_native_cv(
            X, y, None, self.cv.copy(),
            fit_params=Optional(rebind[Pointer[_DirectFitParams[Self.E], params_origin]](
                Pointer(to=fit_params),
            )),
        )
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, params_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[params_origin] fit_params: Self.FitParams[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitParameters):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, fit_params=fit_params)
        self.feature_names_in_ = names^
        return self

    def fit_with_params(
        mut self, X: Self.Input, y: Self.Target, fit_params: Self.FitParams[],
    ) raises where conforms_to(Self.E, MultiOutputFitParameters):
        """Fit with the resolved arguments supplied by a typed parent."""
        _ = self.fit(X, y, fit_params=fit_params)

    def route_fit_metadata(
        self, metadata: Self.FitMetadata[],
    ) raises -> Self.FitParams[] where conforms_to(Self.E, MultiOutputFitMetadata):
        """Resolve metadata using the configured component's requests."""
        return self.estimator.route_fit_metadata(metadata)

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, metadata_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target,
        *, ref[metadata_origin] fit_metadata: Self.FitMetadata[],
    ) raises -> ref[self] Self where conforms_to(Self.E, MultiOutputFitMetadata):
        var params = self.route_fit_metadata(fit_metadata)
        _ = self.fit(X, y, fit_params=params)
        return self

    def _fit_native_cv[
        C: Copyable & Deinitable, rng_origin: MutOrigin = MutUntrackedOrigin,
        params_origin: ImmOrigin = ImmStaticOrigin,
    ](
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight], var cv: C,
        *, metadata: Dict[String, Self.FitMetadataWeight] = {},
        fit_params: Optional[Pointer[_DirectFitParams[Self.E], params_origin]] = (
            Optional[Pointer[_DirectFitParams[Self.E], params_origin]]()
        ),
        stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises:
        var use_cv = True
        comptime if C == ChainCV:
            use_cv = not rebind[ChainCV](cv).isa[type_of(None)]()
        var provider = _SplitterResponses[Self.E, Self.feature_dtype, Self.label, C](cv^)
        self._fit[type_of(provider), rng_origin](
            X, y, sample_weight, provider, use_cv=use_cv, metadata=metadata,
            fit_params=fit_params, stream=stream,
        )

    @staticmethod
    def _ordered_classes(model: Self.E, var domain: Self.ClassVector) raises -> Self.ClassVector:
        comptime if conforms_to(Self.E, ClassifierClasses):
            comptime if Self.string_labels:
                ref strings = rebind[List[String]](domain)
                var codes = NDArray[Self.label](Shape(len(strings)))
                for i in range(len(strings)):
                    codes.unsafe_set(i, Scalar[Self.label](i))
                var fitted = _fitted_chain_classes(model, codes)
                var ordered = List[String](capacity=len(strings))
                for i in range(fitted.size):
                    ordered.append(strings[Int(fitted.item(i))].copy())
                return rebind_var[Self.ClassVector](ordered^)
            else:
                return rebind_var[Self.ClassVector](
                    _fitted_chain_classes(model, rebind[Self._EncodedTarget](domain)),
                )
        else:
            return domain^

    def _fit[
        CV: ChainResponses, rng_origin: MutOrigin = MutUntrackedOrigin,
        params_origin: ImmOrigin = ImmStaticOrigin,
    ](
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight], cv: CV,
        *, use_cv: Bool = True,
        metadata: Dict[String, Self.FitMetadataWeight] = {},
        fit_params: Optional[Pointer[_DirectFitParams[Self.E], params_origin]] = (
            Optional[Pointer[_DirectFitParams[Self.E], params_origin]]()
        ),
        stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises:
        comptime assert CV.Estimator == Self.E, "CV provider estimator type mismatch"
        comptime assert CV.Input == Self._AugmentedInput, "CV provider input must match chain feature dtype"
        comptime assert CV.Target == Self._EncodedTarget, "CV provider target type mismatch"
        comptime assert CV.Response == Self._AugmentedInput, "CV provider returns a chain feature-dtype vector"
        _features[Self](X)
        _finite(X)
        var outputs: Int
        comptime if Self.string_labels:
            outputs = _string_output_count(rebind[StringTarget](y), X.shape[0])
        else:
            ref labels = rebind[Self._EncodedTarget](y)
            validate_targets(labels, X.shape[0])
            _finite(labels)
            outputs = labels.shape[1]
        if self.n_jobs and self.n_jobs.value() == 0:
            raise Error("ValueError: n_jobs == 0 in Parallel has no meaning")
        var method = _select_chain_method(self.estimator, self.chain_method)
        var order = _chain_order[rng_origin](
            outputs, self.order, self.random_order, self.random_state, stream,
        )
        _ = ChainOrder(order, outputs)
        var models = clone_outputs(self.estimator, outputs)
        var classes = List[Self.ClassVector]()
        var responses = nm.zeros[Self.feature_dtype](Shape(X.shape[0], outputs))
        var warnings = List[FitWarning]()
        for j in range(outputs):
            var target: Self._EncodedTarget
            var class_domain: Self.ClassVector
            comptime if Self.string_labels:
                var domain = encode_column(rebind[StringTarget](y), order[j])
                target = rebind_var[Self._EncodedTarget](domain.index.inverse.view())
                class_domain = rebind_var[Self.ClassVector](domain.classes.copy())
            else:
                target = target_column(rebind[Self._EncodedTarget](y), order[j])
                class_domain = rebind_var[Self.ClassVector](_classes(target))
            var input = augment_features(X, responses, j)
            var started = perf_counter_ns()
            _fit_component(
                models[j], input, target, sample_weight, metadata=metadata, fit_params=fit_params,
            )
            if self.verbose:
                print(_chain_message(j + 1, outputs, order[j], perf_counter_ns() - started))
            classes.append(Self._ordered_classes(models[j], class_domain^))
            if j + 1 < outputs:
                if use_cv:
                    var response = rebind_var[Self._AugmentedInput](cv.cross_val_response_with_warnings(
                        rebind[CV.Estimator](self.estimator), rebind[CV.Input](input),
                        rebind[CV.Target](target), method, warnings,
                    ))
                    _put_column(responses, j, response)
                else:
                    _put_column(responses, j, target)
        self.fit_warnings = warnings^
        self.estimators_ = models^
        self.classes_ = classes^
        self.order_ = order^
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = None
        self.chain_method_ = method^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        self._check(X)
        var responses = nm.zeros[Self.feature_dtype](Shape(X.shape[0], len(self.estimators_)))
        var output = nm.zeros[Self.label](Shape(X.shape[0], len(self.estimators_)))
        for j in range(len(self.estimators_)):
            var input = augment_features(X, responses, j)
            var column = _prediction_vector[Self.E.Prediction, Self.label](
                self.estimators_[j].predict(rebind[Self.E.Input](input)),
            )
            var feature = _response[Self.E, Self.feature_dtype, Self.label](self.estimators_[j], input, self.chain_method_)
            _put_column(responses, j, feature)
            _put_column(output, self.order_[j], column)
        comptime if Self.string_labels:
            var rows = output.shape[0]
            var columns = output.shape[1]
            var order = ChainOrder(self.order_, columns)
            var domains = List[List[String]](capacity=columns)
            for j in range(columns):
                var domain = rebind[List[String]](self.classes_[order.position(j)]).copy()
                comptime if conforms_to(Self.E, ClassifierClasses):
                    sort(Span(domain))
                domains.append(domain^)
            var values = List[String](capacity=output.size)
            for i in range(rows):
                for j in range(columns):
                    ref classes = domains[j]
                    var code = Int(output.item(i, j))
                    if code < 0 or code >= len(classes):
                        raise Error("ValueError: component predicted an unknown class code")
                    values.append(classes[code].copy())
            return rebind_var[Self.Prediction](StringTarget(values, rows, columns))
        else:
            return rebind_var[Self.Prediction](output^)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        var prediction = self.predict(X)
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            ref predicted = rebind[StringTarget](prediction)
            var rows = predicted.rows()
            if _string_output_count(labels, rows) != predicted.columns():
                raise Error("ValueError: score output count differs from fit")
            var weighted = _score_weights(rows, sample_weight)
            ref weights = weighted[0]
            var total = weighted[1]
            var correct = nm.zeros[DType.float64](Shape(rows))
            # A flag, not for/else: Mojo 1.2 -O3 drops writes in a for/else body.
            for i in range(rows):
                var row_matches = True
                for j in range(labels.columns()):
                    if labels.get(i, j) != predicted.get(i, j):
                        row_matches = False
                        break
                if row_matches:
                    correct.unsafe_set(i, weights.unsafe_get(i * Int(weights.strides[0])))
            return Float64(nm.sum(correct)) / total
        else:
            return _score[Self.label, True](
                rebind[Self._EncodedTarget](y), rebind[Self._EncodedTarget](prediction), sample_weight,
            )

    def _outputs(self, X: Self.Input, method: String) raises -> NDArray[DType.float64]:
        """sklearn `_get_predictions`: Float64 outputs in original target order."""
        self._check(X)
        var responses = nm.zeros[Self.feature_dtype](Shape(X.shape[0], len(self.estimators_)))
        var result = nm.zeros[DType.float64](Shape(X.shape[0], len(self.estimators_)))
        for j in range(len(self.estimators_)):
            var input = augment_features(X, responses, j)
            var feature = _response[Self.E, Self.feature_dtype, Self.label](self.estimators_[j], input, self.chain_method_)
            var output = _response[Self.E, Self.feature_dtype, Self.label, DType.float64](self.estimators_[j], input, method)
            _put_column(responses, j, feature)
            _put_column(result, self.order_[j], output)
        return result^

    def has_predict_proba(self) raises -> Bool where conforms_to(Self.E, ProbabilityAvailability):
        return self.estimator.has_predict_proba() or _all_outputs_have_proba(self.estimators_)

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64] where conforms_to(Self.E, ProbabilityPredictor):
        return self._outputs(X, "predict_proba")

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where conforms_to(Self.E, ProbabilityPredictor):
        var result = self.predict_proba(X)
        for i in range(result.shape[0] * result.shape[1]):
            result.unsafe_set(i, log(result.unsafe_get(i)))
        return result^

    def decision_function(self, X: Self.Input) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        return self._outputs(X, "decision_function")

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, cv: ChainCV,
    ) raises -> ref[self] Self:
        """Override the configured splitter for this fit."""
        self._fit_native_cv(X, y, None, cv.copy())
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target, *, cv: ChainCV,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, cv=cv)
        self.feature_names_in_ = names^
        return self

    def fit[CV: ChainResponses, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target, *, cv: CV,
    ) raises -> ref[self] Self:
        """Use a custom out-of-fold provider for this fit."""
        self._fit(X, y, None, cv)
        return self

    def fit[CV: ChainResponses, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], ref[y_origin] y: Self.Target, *, cv: CV,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, cv=cv)
        self.feature_names_in_ = names^
        return self

    def predict(self, X: ColumnTable[Self.dtype]) raises -> Self.Prediction:
        _check_column_names(X, self.feature_names_in_)
        return self.predict(X._numeric_input())

    def score(self, X: ColumnTable[Self.dtype], y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        _check_column_names(X, self.feature_names_in_)
        return self.score(X._numeric_input(), y, sample_weight)

    def predict_proba(self, X: ColumnTable[Self.dtype]) raises -> NDArray[DType.float64] where conforms_to(Self.E, ProbabilityPredictor):
        _check_column_names(X, self.feature_names_in_)
        return self.predict_proba(X._numeric_input())

    def predict_log_proba(self, X: ColumnTable[Self.dtype]) raises -> NDArray[DType.float64] where conforms_to(Self.E, ProbabilityPredictor):
        _check_column_names(X, self.feature_names_in_)
        return self.predict_log_proba(X._numeric_input())

    def decision_function(self, X: ColumnTable[Self.dtype]) raises -> NDArray[DType.float64] where conforms_to(Self.E, DecisionFunction):
        _check_column_names(X, self.feature_names_in_)
        return self.decision_function(X._numeric_input())
