# Adapted from sklearn.pipeline; BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Dense FeatureUnion with typed, recursively composed branch ownership."""
from numojo import NDArray, Shape, zeros
from numojo.routines.manipulation import _concatenate_list
from std.collections import Set
from std.iter import downcast
from std.time import perf_counter_ns
from moxie.base import (
    TransformerMixin, FitTransformer, SupervisedEstimator, UnsupervisedEstimator,
    WeightedFitTransformer, WeightedUnsupervisedEstimator, clone,
)
from moxie._feature_metadata import FeatureNamesOut as UnionFeatureNames, InputFeatureCount
from moxie.frozen._base import FrozenEstimatorAPI
from moxie._pipeline import (
    CompositionStep, PairParams, StepMode, validate_names, check_union_rows,
    _ProjectionCopyRoutingPipeline, _TrainingCopyRouter, _fit_transform_with_training_copy,
    _project_step_with_copy,
    _resolve_projection_step, _validate_copy_metadata, _TrainingCopyWeightRouter,
    _fit_transform_weight_router, _resolve_fit_weight,
)
from moxie.metadata_routing import (
    FitMetadataRequestProvider, FitTransformWeightRouter, SampleWeightRequest,
)
from moxie.utils.validation import check_is_fitted

comptime UnionWeights = Optional[Dict[String, Float64]]


trait UnionInputFeatures:
    """Optional native adapter exposing the constituent feature count."""
    def n_features_in_(self) raises -> Int: ...


trait UnionBranches(CompositionStep):
    comptime Params: Copyable & Deinitable
    comptime dtype: DType
    def names(self) -> List[String]: ...
    def active_count(self) -> Int: ...
    def input_feature_count(self) raises -> Int: ...
    @staticmethod
    def param_names(params: Self.Params) -> List[String]: ...
    def fit_branches[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T], transform: Bool,
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
    ) raises: ...
    def _append_fit_only_weight_requests(self, mut requests: List[SampleWeightRequest]):
        pass
    def _fit_branches_with_weights[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T], verbose: Bool,
        metadata: Dict[String, NDArray[Self.dtype]],
    ) raises:
        var outputs = List[NDArray[Self.dtype]]()
        self.fit_branches(X, y, False, None, verbose, outputs)
    def transform_branches(self, X: NDArray[Self.dtype], weights: UnionWeights,
                           mut outputs: List[NDArray[Self.dtype]]) raises: ...
    def _resolve_branch_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        return False
    def _transform_branches_with_copy(
        self, X: NDArray[Self.dtype], weights: UnionWeights,
        mut outputs: List[NDArray[Self.dtype]], requests: List[Optional[Bool]], mut index: Int,
    ) raises:
        self.transform_branches(X, weights, outputs)
    def _resolve_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        return False
    def _fit_transform_branches_with_copy[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T],
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises:
        self.fit_branches(X, y, True, weights, verbose, outputs)
    def _fit_transform_branches_with_metadata[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T],
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
        requests: List[Optional[Bool]], mut index: Int,
        metadata: Dict[String, NDArray[Self.dtype]],
    ) raises:
        if len(requests) > 0:
            self._fit_transform_branches_with_copy(X, y, weights, verbose, outputs, requests, index)
        else:
            self.fit_branches(X, y, True, weights, verbose, outputs)
    def feature_names(self, input_features: Optional[List[String]], prefix: Bool) raises -> List[String]: ...


trait _WeightedUnionBranches(UnionBranches):
    def _append_fit_weight_requests(self, mut requests: List[SampleWeightRequest]): ...


trait _UnionFitWeightRouter(UnsupervisedEstimator):
    """The fit-only request set can differ from the training-transform request set."""

    comptime FitOnlyWeight: Copyable & Deinitable

    def _append_fit_only_weight_requests(self, mut requests: List[SampleWeightRequest]): ...

    def _fit_with_weights(
        mut self, X: Self.Input, y: Optional[Self.Target],
        metadata: Dict[String, Self.FitOnlyWeight],
    ) raises: ...


comptime _RoutesUnionDirectFitWeight[E: TransformerMixin, dtype: DType] = (
    E.FitWeight == NDArray[dtype]
    if conforms_to(E, WeightedUnsupervisedEstimator & FitMetadataRequestProvider)
    and not conforms_to(E, SupervisedEstimator)
    else False
)


comptime _RoutesUnionFitWeight[E: TransformerMixin, dtype: DType] = (
    (E.FitMetadataWeight == NDArray[dtype]) if conforms_to(E, FitTransformWeightRouter)
    else (
        E.FitTransformWeight == NDArray[dtype]
        if conforms_to(E, WeightedFitTransformer & FitMetadataRequestProvider)
        and not conforms_to(E, _TrainingCopyRouter)
        else False
    )
)


def _append_names(mut result: List[String], names: List[String]):
    for name in names:
        result.append(name)


def _named_features(name: String, var features: List[String], prefix: Bool) -> List[String]:
    if prefix:
        for i in range(len(features)):
            features[i] = name + "__" + features[i]
    return features^


def _collect[dtype: DType](name: String, var output: NDArray[dtype],
                          weights: UnionWeights, mut outputs: List[NDArray[dtype]]) raises:
    if weights:
        if name in weights.value():
            output = output * Scalar[dtype](weights.value()[name])
    outputs.append(output^)


def _validate_union_fit_metadata[W: Copyable & Deinitable](
    method: String, requests: List[SampleWeightRequest], metadata: Dict[String, W],
) raises:
    var used = Set[String]()
    var keys = List[Optional[String]]()
    var unset = False
    for request in requests:
        if _resolve_fit_weight(request, metadata, used, keys):
            unset = True
    if len(used) != len(metadata):
        raise Error("TypeError: FeatureUnion." + method + " got unexpected metadata keys")
    if unset:
        raise Error("UnsetMetadataPassedError: sample_weight was not requested")


def _fit_branch[dtype: DType, E: TransformerMixin, T: Copyable & Deinitable](
    mut estimator: E, X: NDArray[dtype], y: Optional[T],
) raises:
    comptime assert E.Input == NDArray[dtype], "union input must be NDArray[dtype]"
    comptime if conforms_to(E, FrozenEstimatorAPI):
        # A frozen branch only checks fitted state. Its original target is unused.
        check_is_fitted(estimator)
    elif conforms_to(E, UnsupervisedEstimator):
        comptime if E.Target == T:
            _ = estimator.fit(rebind[E.Input](X), rebind[Optional[E.Target]](y))
        else:
            comptime assert not conforms_to(E, SupervisedEstimator), "supervised union branch target must match FeatureUnion.target_type"
            var none = Optional[downcast[E.Target, Movable & Deinitable]](None)
            _ = estimator.fit(rebind[E.Input](X), rebind[Optional[E.Target]](none))
    elif conforms_to(E, SupervisedEstimator):
        comptime assert E.Target == T, "supervised union branch target must match FeatureUnion.target_type"
        if not y:
            raise Error("ValueError: supervised union branch requires y")
        _ = estimator.fit(rebind[E.Input](X), rebind[E.Target](y.value()))
    else:
        raise Error("TypeError: branch has no fit; use fit_transform")


def _fit_transform_branch[dtype: DType, E: TransformerMixin, T: Copyable & Deinitable](
    mut estimator: E, X: NDArray[dtype], y: Optional[T],
) raises -> NDArray[dtype]:
    comptime assert E.Input == NDArray[dtype], "union input must be NDArray[dtype]"
    comptime assert E.Transformed == NDArray[dtype], "union output must be NDArray[dtype]"
    comptime if conforms_to(E, FitTransformer):
        comptime if E.Target == T:
            return rebind_var[NDArray[dtype]](
                estimator.fit_transform(rebind[E.Input](X), rebind[Optional[E.Target]](y))
            )
        else:
            comptime assert conforms_to(E, UnsupervisedEstimator) and not conforms_to(E, SupervisedEstimator), "union branch target must match FeatureUnion.target_type"
            var none = Optional[downcast[E.Target, Movable & Deinitable]](None)
            return rebind_var[NDArray[dtype]](
                estimator.fit_transform(rebind[E.Input](X), rebind[Optional[E.Target]](none))
            )
    else:
        _fit_branch(estimator, X, y)
        return rebind_var[NDArray[dtype]](estimator.transform(rebind[E.Input](X)))


@fieldwise_init
struct UnionStepParams[P: Copyable & Deinitable](Copyable, Movable):
    var name: String
    var estimator: Self.P


struct UnionStep[dtype_: DType, E: TransformerMixin & Deinitable](
    UnionBranches, Copyable where conforms_to(E, Copyable),
    _WeightedUnionBranches where _RoutesUnionFitWeight[E, dtype_],
):
    comptime dtype = Self.dtype_
    comptime Params = UnionStepParams[Self.E.Params]
    var name: String
    var estimator: Self.E

    def __init__(out self, name: String, var estimator: Self.E):
        comptime assert Self.E.Input == NDArray[Self.dtype], "union input must be NDArray[dtype]"
        comptime assert Self.E.Transformed == NDArray[Self.dtype], "union output must be NDArray[dtype]"
        comptime assert conforms_to(Self.E, FitTransformer) or conforms_to(Self.E, SupervisedEstimator) or conforms_to(Self.E, UnsupervisedEstimator), "union branch needs fit or fit_transform"
        self.name = name
        self.estimator = estimator^

    def active_count(self) -> Int:
        return 1
    def input_feature_count(self) raises -> Int:
        comptime if conforms_to(Self.E, UnionInputFeatures):
            return self.estimator.n_features_in_()
        elif conforms_to(Self.E, InputFeatureCount):
            return self.estimator.get_n_features_in()
        else:
            raise Error("AttributeError: first union transformer does not expose n_features_in_")
    def names(self) -> List[String]:
        return [self.name]
    @staticmethod
    def param_names(params: Self.Params) -> List[String]:
        return [params.name]
    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.name, self.estimator.get_params(deep))
    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.name = params.name
        _ = self.estimator.set_params(params.estimator)
        return self
    def __sklearn_clone__(self) raises -> Self:
        return Self(self.name, clone(self.estimator))
    def __sklearn_is_fitted__(self) -> Bool:
        return self.estimator.__sklearn_is_fitted__()
    def fit_branches[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T], transform: Bool,
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
    ) raises:
        var start = perf_counter_ns()
        if transform:
            var output = _fit_transform_branch(self.estimator, X, y)
            _collect(self.name, output^, weights, outputs)
        else:
            _fit_branch(self.estimator, X, y)
        self._report_fit(verbose, start)
    def _report_fit(self, verbose: Bool, start: Int):
        if verbose:
            print("[FeatureUnion] Processing", self.name, "total seconds:", Float64(perf_counter_ns() - start) / 1e9)

    def _append_fit_only_weight_requests(self, mut requests: List[SampleWeightRequest]):
        comptime if conforms_to(Self.E, _UnionFitWeightRouter):
            self.estimator._append_fit_only_weight_requests(requests)
        elif conforms_to(Self.E, FitMetadataRequestProvider) and _RoutesUnionDirectFitWeight[Self.E, Self.dtype]:
            requests.append(self.estimator.get_metadata_routing())

    def _fit_branches_with_weights[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T], verbose: Bool,
        metadata: Dict[String, NDArray[Self.dtype]],
    ) raises:
        var start = perf_counter_ns()
        comptime if conforms_to(Self.E, _UnionFitWeightRouter):
            comptime assert Self.E.FitOnlyWeight == NDArray[Self.dtype], "union fit weights must match the branch dtype"
            comptime if Self.E.Target == T:
                self.estimator._fit_with_weights(
                    rebind[Self.E.Input](X), rebind[Optional[Self.E.Target]](y),
                    rebind[Dict[String, Self.E.FitOnlyWeight]](metadata),
                )
            else:
                var none = Optional[downcast[Self.E.Target, Movable & Deinitable]](None)
                self.estimator._fit_with_weights(
                    rebind[Self.E.Input](X), rebind[Optional[Self.E.Target]](none),
                    rebind[Dict[String, Self.E.FitOnlyWeight]](metadata),
                )
        elif conforms_to(Self.E, WeightedUnsupervisedEstimator & FitMetadataRequestProvider) and _RoutesUnionDirectFitWeight[Self.E, Self.dtype]:
            var key = self.estimator.get_metadata_routing().requested_name()
            if key and key.value() in metadata:
                _ = self.estimator.fit(
                    rebind[Self.E.Input](X),
                    sample_weight=rebind[Self.E.FitWeight](metadata[key.value()]),
                )
            else:
                _fit_branch(self.estimator, X, y)
        else:
            _fit_branch(self.estimator, X, y)
        self._report_fit(verbose, start)

    def transform_branches(self, X: NDArray[Self.dtype], weights: UnionWeights,
                           mut outputs: List[NDArray[Self.dtype]]) raises:
        var output = rebind_var[NDArray[Self.dtype]](self.estimator.transform(rebind[Self.E.Input](X)))
        _collect(self.name, output^, weights, outputs)
    def _resolve_branch_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        return _resolve_projection_step(self.estimator, metadata, accepted, requests)
    def _transform_branches_with_copy(
        self, X: NDArray[Self.dtype], weights: UnionWeights,
        mut outputs: List[NDArray[Self.dtype]], requests: List[Optional[Bool]], mut index: Int,
    ) raises:
        var output = rebind_var[NDArray[Self.dtype]](
            _project_step_with_copy(self.estimator, rebind[Self.E.Input](X), requests, index),
        )
        _collect(self.name, output^, weights, outputs)
    def _resolve_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        comptime if conforms_to(Self.E, _TrainingCopyRouter):
            return self.estimator._resolve_training_copy(metadata, accepted, requests)
        elif not conforms_to(Self.E, FitTransformer):
            return self._resolve_branch_copy(metadata, accepted, requests)
        else:
            return False
    def _append_fit_weight_requests(self, mut requests: List[SampleWeightRequest]):
        comptime if _RoutesUnionFitWeight[Self.E, Self.dtype]:
            comptime if conforms_to(Self.E, FitTransformWeightRouter):
                for request in self.estimator.get_fit_weight_requests():
                    requests.append(request.copy())
            elif conforms_to(Self.E, FitMetadataRequestProvider):
                requests.append(self.estimator.get_metadata_routing())

    def _fit_transform_branches_with_metadata[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T],
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
        requests: List[Optional[Bool]], mut index: Int,
        metadata: Dict[String, NDArray[Self.dtype]],
    ) raises:
        var start = perf_counter_ns()
        comptime if _RoutesUnionFitWeight[Self.E, Self.dtype]:
            if len(metadata) > 0:
                comptime if conforms_to(Self.E, FitTransformWeightRouter):
                    comptime BranchTarget = downcast[Self.E.Target, Movable & Deinitable]
                    var target = Optional[BranchTarget](None)
                    comptime if Self.E.Target == T:
                        target = rebind_var[Optional[BranchTarget]](y.copy())
                    else:
                        comptime assert conforms_to(Self.E, UnsupervisedEstimator) and not conforms_to(
                            Self.E, SupervisedEstimator
                        ), "supervised union branch target must match FeatureUnion.target_type"
                    var output = _fit_transform_weight_router(
                        self.estimator, rebind[Self.E.Input](X),
                        rebind[Optional[Self.E.Target]](target), metadata, requests, index,
                    )
                    _collect(self.name, rebind_var[NDArray[Self.dtype]](output^), weights, outputs)
                    self._report_fit(verbose, start)
                    return
                elif conforms_to(Self.E, WeightedFitTransformer & FitMetadataRequestProvider):
                    var key = self.estimator.get_metadata_routing().requested_name()
                    if key and key.value() in metadata:
                        var output = self.estimator.fit_transform(
                            rebind[Self.E.Input](X),
                            sample_weight=rebind[Self.E.FitTransformWeight](metadata[key.value()]),
                        )
                        _collect(self.name, rebind_var[NDArray[Self.dtype]](output^), weights, outputs)
                        self._report_fit(verbose, start)
                        return
        if len(requests) > 0:
            comptime if conforms_to(Self.E, _TrainingCopyRouter):
                var output = _fit_transform_with_training_copy(
                    self.estimator, rebind[Self.E.Input](X), y, requests, index,
                )
                _collect(self.name, rebind_var[NDArray[Self.dtype]](output^), weights, outputs)
                self._report_fit(verbose, start)
                return
            elif not conforms_to(Self.E, FitTransformer):
                _fit_branch(self.estimator, X, y)
                self._transform_branches_with_copy(X, weights, outputs, requests, index)
                self._report_fit(verbose, start)
                return
        self.fit_branches(X, y, True, weights, verbose, outputs)

    def feature_names(self, input_features: Optional[List[String]], prefix: Bool) raises -> List[String]:
        comptime if conforms_to(Self.E, UnionFeatureNames):
            return _named_features(self.name, self.estimator.get_feature_names_out(input_features), prefix)
        else:
            raise Error("AttributeError: union transformer does not provide get_feature_names_out")


def union_step[E: TransformerMixin & Deinitable, //, dtype: DType = DType.float64](
    name: String, var estimator: E,
) -> UnionStep[dtype, E]:
    return UnionStep[dtype, E](name, estimator^)


@fieldwise_init
struct UnionSentinelParams(Copyable, Movable):
    var name: String
    var mode: Int


struct UnionSentinel[dtype_: DType = DType.float64](UnionBranches, Copyable):
    """Passthrough/drop without an estimator or learned array buffers."""
    comptime dtype = Self.dtype_
    comptime Params = UnionSentinelParams
    var name: String
    var mode: Int
    var _n_features: Optional[Int]

    def __init__(out self, name: String, mode: Int = StepMode.passthrough) raises:
        if mode != StepMode.passthrough and mode != StepMode.drop:
            raise Error("ValueError: union sentinel must be passthrough or drop")
        self.name = name
        self.mode = mode
        self._n_features = None
    def active_count(self) -> Int:
        return 0 if self.mode == StepMode.drop else 1
    def input_feature_count(self) raises -> Int:
        if self.mode != StepMode.passthrough or not self._n_features:
            raise Error("AttributeError: first union branch has no n_features_in_")
        return self._n_features.value()
    def names(self) -> List[String]:
        return [self.name]
    @staticmethod
    def param_names(params: Self.Params) -> List[String]:
        return [params.name]
    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.name, self.mode)
    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        if params.mode != StepMode.passthrough and params.mode != StepMode.drop:
            raise Error("ValueError: union sentinel must be passthrough or drop")
        if self.mode != params.mode:
            self._n_features = None
        self.name = params.name
        self.mode = params.mode
        return self
    def __sklearn_clone__(self) raises -> Self:
        return Self(self.name, self.mode)
    def __sklearn_is_fitted__(self) -> Bool:
        return True
    def fit_branches[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T], transform: Bool,
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
    ) raises:
        if self.mode == StepMode.passthrough:
            self._n_features = X.shape[1]
            if transform:
                self.transform_branches(X, weights, outputs)
            if verbose:
                print("[FeatureUnion] Processing", self.name, "(passthrough)")
        elif self.mode != StepMode.drop:
            raise Error("ValueError: invalid union sentinel mode")
    def transform_branches(self, X: NDArray[Self.dtype], weights: UnionWeights,
                           mut outputs: List[NDArray[Self.dtype]]) raises:
        if self.mode == StepMode.passthrough:
            _collect(self.name, X.copy(), weights, outputs)
        elif self.mode != StepMode.drop:
            raise Error("ValueError: invalid union sentinel mode")
    def feature_names(self, input_features: Optional[List[String]], prefix: Bool) raises -> List[String]:
        if self.mode == StepMode.drop:
            return List[String]()
        if self.mode != StepMode.passthrough:
            raise Error("ValueError: invalid union sentinel mode")
        var result = List[String]()
        if input_features:
            if self._n_features and len(input_features.value()) != self._n_features.value():
                raise Error("ValueError: input_features length differs from n_features_in_")
            result = input_features.value().copy()
        else:
            if not self._n_features:
                raise Error("ValueError: supply input_features or fit the passthrough first")
            for i in range(self._n_features.value()):
                result.append("x" + String(i))
        return _named_features(self.name, result^, prefix)


struct UnionPair[A: UnionBranches, B: UnionBranches](
    UnionBranches, Copyable where conforms_to(A, Copyable) and conforms_to(B, Copyable),
    _WeightedUnionBranches where conforms_to(A, _WeightedUnionBranches) or conforms_to(B, _WeightedUnionBranches),
):
    """Recursive heterogeneous branch list; nesting here is flattened."""
    comptime dtype = Self.A.dtype
    comptime Params = PairParams[Self.A.Params, Self.B.Params]
    var first: Self.A
    var second: Self.B
    def __init__(out self, var first: Self.A, var second: Self.B):
        comptime assert Self.A.dtype == Self.B.dtype, "union branch dtypes must match"
        self.first = first^
        self.second = second^
    def active_count(self) -> Int:
        return self.first.active_count() + self.second.active_count()
    def input_feature_count(self) raises -> Int:
        return self.first.input_feature_count()
    def names(self) -> List[String]:
        var names = self.first.names()
        _append_names(names, self.second.names())
        return names^
    @staticmethod
    def param_names(params: Self.Params) -> List[String]:
        var names = Self.A.param_names(params.first)
        _append_names(names, Self.B.param_names(params.second))
        return names^
    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var first: Self.A.Params = self.first.get_params(deep)
        var second: Self.B.Params = self.second.get_params(deep)
        return Self.Params(first^, second^)
    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.first.set_params(params.first)
        _ = self.second.set_params(params.second)
        return self
    def __sklearn_clone__(self) raises -> Self:
        var first: Self.A = clone(self.first)
        var second: Self.B = clone(self.second)
        return Self(first^, second^)
    def __sklearn_is_fitted__(self) -> Bool:
        return self.first.__sklearn_is_fitted__() and self.second.__sklearn_is_fitted__()
    def fit_branches[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T], transform: Bool,
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
    ) raises:
        self.first.fit_branches(X, y, transform, weights, verbose, outputs)
        self.second.fit_branches(
            rebind[NDArray[Self.B.dtype]](X), y, transform, weights, verbose,
            rebind[List[NDArray[Self.B.dtype]]](outputs),
        )
    def _append_fit_only_weight_requests(self, mut requests: List[SampleWeightRequest]):
        self.first._append_fit_only_weight_requests(requests)
        self.second._append_fit_only_weight_requests(requests)
    def _fit_branches_with_weights[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T], verbose: Bool,
        metadata: Dict[String, NDArray[Self.dtype]],
    ) raises:
        self.first._fit_branches_with_weights(X, y, verbose, metadata)
        self.second._fit_branches_with_weights(
            rebind[NDArray[Self.B.dtype]](X), y, verbose,
            rebind[Dict[String, NDArray[Self.B.dtype]]](metadata),
        )
    def transform_branches(self, X: NDArray[Self.dtype], weights: UnionWeights,
                           mut outputs: List[NDArray[Self.dtype]]) raises:
        self.first.transform_branches(X, weights, outputs)
        self.second.transform_branches(rebind[NDArray[Self.B.dtype]](X), weights, rebind[List[NDArray[Self.B.dtype]]](outputs))
    def _resolve_branch_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        var first_unset = self.first._resolve_branch_copy(metadata, accepted, requests)
        var second_unset = self.second._resolve_branch_copy(metadata, accepted, requests)
        return first_unset or second_unset
    def _transform_branches_with_copy(
        self, X: NDArray[Self.dtype], weights: UnionWeights,
        mut outputs: List[NDArray[Self.dtype]], requests: List[Optional[Bool]], mut index: Int,
    ) raises:
        self.first._transform_branches_with_copy(X, weights, outputs, requests, index)
        self.second._transform_branches_with_copy(
            rebind[NDArray[Self.B.dtype]](X), weights,
            rebind[List[NDArray[Self.B.dtype]]](outputs), requests, index,
        )
    def _resolve_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        var first_unset = self.first._resolve_training_copy(metadata, accepted, requests)
        var second_unset = self.second._resolve_training_copy(metadata, accepted, requests)
        return first_unset or second_unset
    def _append_fit_weight_requests(self, mut requests: List[SampleWeightRequest]):
        comptime if conforms_to(Self.A, _WeightedUnionBranches):
            self.first._append_fit_weight_requests(requests)
        comptime if conforms_to(Self.B, _WeightedUnionBranches):
            self.second._append_fit_weight_requests(requests)

    def _fit_transform_branches_with_metadata[T: Copyable & Deinitable](
        mut self, X: NDArray[Self.dtype], y: Optional[T],
        weights: UnionWeights, verbose: Bool, mut outputs: List[NDArray[Self.dtype]],
        requests: List[Optional[Bool]], mut index: Int,
        metadata: Dict[String, NDArray[Self.dtype]],
    ) raises:
        self.first._fit_transform_branches_with_metadata(
            X, y, weights, verbose, outputs, requests, index, metadata,
        )
        self.second._fit_transform_branches_with_metadata(
            rebind[NDArray[Self.B.dtype]](X), y, weights, verbose,
            rebind[List[NDArray[Self.B.dtype]]](outputs), requests, index,
            rebind[Dict[String, NDArray[Self.B.dtype]]](metadata),
        )
    def feature_names(self, input_features: Optional[List[String]], prefix: Bool) raises -> List[String]:
        var result = self.first.feature_names(input_features, prefix)
        _append_names(result, self.second.feature_names(input_features, prefix))
        return result^


@fieldwise_init
struct FeatureUnionParams[P: Copyable & Deinitable](Copyable, Movable):
    var transformer_list: Self.P
    var n_jobs: Optional[Int]
    var transformer_weights: UnionWeights
    var verbose: Bool
    var verbose_feature_names_out: Bool


def _validate_union(names: List[String], n_jobs: Optional[Int], weights: UnionWeights) raises:
    if len(names) == 0:
        raise Error("ValueError: FeatureUnion needs at least one declared branch")
    validate_names(names, ["transformer_list", "n_jobs", "transformer_weights", "verbose", "verbose_feature_names_out"])
    if n_jobs and n_jobs.value() != 1:
        raise Error("NotImplementedError: native FeatureUnion supports n_jobs=None or 1")
    if weights:
        for name in weights.value():
            var found = False
            for candidate in names:
                found = found or name == candidate
            if not found:
                raise Error("ValueError: weight names must belong to transformer_list")


struct FeatureUnion[
    B: UnionBranches, target_type: Copyable & Deinitable = NDArray[B.dtype],
](
    TransformerMixin, FitTransformer, _UnionFitWeightRouter,
    UnionFeatureNames, UnionInputFeatures, InputFeatureCount,
    _ProjectionCopyRoutingPipeline, _TrainingCopyRouter,
    FitTransformWeightRouter where conforms_to(B, _WeightedUnionBranches),
    _TrainingCopyWeightRouter where conforms_to(B, _WeightedUnionBranches),
    Copyable where conforms_to(B, Copyable),
):
    comptime Input = NDArray[Self.B.dtype]
    comptime Target = Self.target_type
    comptime Transformed = Self.Input
    comptime FitMetadataWeight = Self.Input
    comptime FitOnlyWeight = Self.Input
    comptime Params = FeatureUnionParams[Self.B.Params]
    var transformer_list: Self.B
    var n_jobs: Optional[Int]
    var transformer_weights: UnionWeights
    var verbose: Bool
    var verbose_feature_names_out: Bool

    def __init__(out self, var transformer_list: Self.B, *, n_jobs: Optional[Int] = None,
                 transformer_weights: UnionWeights = None, verbose: Bool = False,
                 verbose_feature_names_out: Bool = True) raises:
        comptime assert Self.B.dtype == DType.float32 or Self.B.dtype == DType.float64, "FeatureUnion requires Float32 or Float64"
        _validate_union(transformer_list.names(), n_jobs, transformer_weights)
        self.transformer_list = transformer_list^
        self.n_jobs = n_jobs
        self.transformer_weights = transformer_weights.copy()
        self.verbose = verbose
        self.verbose_feature_names_out = verbose_feature_names_out
    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.transformer_list.get_params(deep), self.n_jobs, self.transformer_weights.copy(), self.verbose, self.verbose_feature_names_out)
    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _validate_union(Self.B.param_names(params.transformer_list), params.n_jobs, params.transformer_weights)
        _ = self.transformer_list.set_params(params.transformer_list)
        self.n_jobs = params.n_jobs
        self.transformer_weights = params.transformer_weights.copy()
        self.verbose = params.verbose
        self.verbose_feature_names_out = params.verbose_feature_names_out
        return self
    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.transformer_list), n_jobs=self.n_jobs, transformer_weights=self.transformer_weights,
                    verbose=self.verbose, verbose_feature_names_out=self.verbose_feature_names_out)
    def __sklearn_is_fitted__(self) -> Bool:
        return self.transformer_list.__sklearn_is_fitted__()
    def n_features_in_(self) raises -> Int:
        return self.transformer_list.input_feature_count()
    def get_n_features_in(self) raises -> Int:
        return self.n_features_in_()
    def _validate(self, X: Self.Input) raises:
        _validate_union(self.transformer_list.names(), self.n_jobs, self.transformer_weights)
        if X.ndim != 2:
            raise Error("ValueError: dense FeatureUnion input must be rank 2")
    def _hstack(self, outputs: List[Self.Input], rows: Int) raises -> Self.Transformed:
        for output in outputs:
            if output.ndim != 2:
                raise Error("ValueError: union transformer must return a rank-2 array")
            check_union_rows(rows, output.shape[0])
        if len(outputs) == 0:
            return zeros[Self.B.dtype](Shape(rows, 0))
        if len(outputs) == 1:
            return outputs[0].copy()
        return _concatenate_list(outputs, axis=1)
    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self._validate(X)
        var outputs = List[Self.Input]()
        self.transformer_list.fit_branches(X, y, False, self.transformer_weights, self.verbose, outputs)
        return self
    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitOnlyWeight],
    ) raises -> ref[self] Self:
        """Route requested sample weights without computing training projections."""
        if len(metadata) == 0:
            return self.fit(X, y)
        var requests = List[SampleWeightRequest]()
        self._append_fit_only_weight_requests(requests)
        _validate_union_fit_metadata("fit", requests, metadata)
        self._fit_with_weights(X, y, metadata)
        return self

    def _append_fit_only_weight_requests(self, mut requests: List[SampleWeightRequest]):
        self.transformer_list._append_fit_only_weight_requests(requests)

    def _fit_with_weights(
        mut self, X: Self.Input, y: Optional[Self.Target],
        metadata: Dict[String, Self.FitOnlyWeight],
    ) raises:
        self._validate(X)
        self.transformer_list._fit_branches_with_weights(X, y, self.verbose, metadata)

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        self._validate(X)
        var outputs = List[Self.Input]()
        self.transformer_list.fit_branches(X, y, True, self.transformer_weights, self.verbose, outputs)
        return self._hstack(outputs, X.shape[0])
    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Bool],
    ) raises -> Self.Transformed:
        """Route copy requests to the transform phase of training branches."""
        if len(metadata) == 0:
            return self.fit_transform(X, y)
        var requests = self._training_copy_requests(metadata)
        var index = 0
        return self._fit_transform_with_copy(X, y, requests, index)
    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
        copy_metadata: Dict[String, Bool] = Dict[String, Bool](),
    ) raises -> Self.Transformed where conforms_to(Self.B, _WeightedUnionBranches):
        """Route fit weights and optional copy flags to training branches."""
        if len(metadata) == 0:
            return self.fit_transform(X, y, metadata=copy_metadata)
        _validate_union_fit_metadata("fit_transform", self.get_fit_weight_requests(), metadata)
        var requests = self._training_copy_requests(copy_metadata)
        var index = 0
        return self._fit_transform_metadata(X, y, requests, index, metadata)

    def _training_copy_requests(
        self, metadata: Dict[String, Bool],
    ) raises -> List[Optional[Bool]]:
        var requests = List[Optional[Bool]]()
        if len(metadata) > 0:
            var accepted = Set[String]()
            var unset = self._resolve_training_copy(metadata, accepted, requests)
            _validate_copy_metadata(
                "fit_transform", len(metadata), len(accepted), unset, owner="FeatureUnion",
            )
        return requests^

    def _resolve_training_copy(
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        return self.transformer_list._resolve_training_copy(metadata, accepted, requests)
    def get_fit_weight_requests(self) -> List[SampleWeightRequest] where conforms_to(
        Self.B, _WeightedUnionBranches
    ):
        var requests = List[SampleWeightRequest]()
        self.transformer_list._append_fit_weight_requests(requests)
        return requests^

    def fit_transform_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.Transformed where conforms_to(Self.B, _WeightedUnionBranches):
        var index = 0
        return self._fit_transform_with_copy_and_weights(
            X, y, metadata, List[Optional[Bool]](), index,
        )

    def _fit_transform_with_copy_and_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
        copy_requests: List[Optional[Bool]], mut copy_index: Int,
    ) raises -> Self.Transformed where conforms_to(Self.B, _WeightedUnionBranches):
        comptime assert W == Self.FitMetadataWeight, "FeatureUnion requires matching sample-weight types"
        return self._fit_transform_metadata(
            X, y, copy_requests, copy_index, rebind[Dict[String, Self.FitMetadataWeight]](metadata),
        )

    def _fit_transform_with_copy(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed:
        return self._fit_transform_metadata(X, y, requests, index, Dict[String, Self.FitMetadataWeight]())

    def _fit_transform_metadata(
        mut self, X: Self.Input, y: Optional[Self.Target],
        requests: List[Optional[Bool]], mut index: Int,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.Transformed:
        self._validate(X)
        var outputs = List[Self.Input]()
        self.transformer_list._fit_transform_branches_with_metadata(
            X, y, self.transformer_weights, self.verbose, outputs, requests, index, metadata,
        )
        return self._hstack(outputs, X.shape[0])
    def transform(self, X: Self.Input) raises -> Self.Transformed:
        self._validate(X)
        var outputs = List[Self.Input]()
        self.transformer_list.transform_branches(X, self.transformer_weights, outputs)
        return self._hstack(outputs, X.shape[0])
    def transform(self, X: Self.Input, *, metadata: Dict[String, Bool]) raises -> Self.Transformed:
        """Route transform copy requests to the active branches."""
        if len(metadata) == 0:
            return self.transform(X)
        var accepted = Set[String]()
        var requests = List[Optional[Bool]]()
        var unset = self._resolve_projection_copy(metadata, accepted, requests)
        _validate_copy_metadata("transform", len(metadata), len(accepted), unset, owner="FeatureUnion")
        var index = 0
        return self._project_with_copy(X, requests, index)
    def _resolve_projection_copy[mutable_input: Bool = False](
        self, metadata: Dict[String, Bool], mut accepted: Set[String],
        mut requests: List[Optional[Bool]],
    ) raises -> Bool:
        return self.transformer_list._resolve_branch_copy(metadata, accepted, requests)
    def _project_with_copy(
        self, X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed:
        self._validate(X)
        var outputs = List[Self.Input]()
        self.transformer_list._transform_branches_with_copy(
            X, self.transformer_weights, outputs, requests, index,
        )
        return self._hstack(outputs, X.shape[0])
    def _project_mutable_with_copy(
        self, mut X: Self.Input, requests: List[Optional[Bool]], mut index: Int,
    ) raises -> Self.Transformed:
        # Each branch must see the original values even when the parent owns X.
        return self._project_with_copy(X, requests, index)
    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        var result = self.transformer_list.feature_names(input_features, self.verbose_feature_names_out)
        if not self.verbose_feature_names_out:
            if self.transformer_list.active_count() == 0:
                raise Error("ValueError: no feature names to concatenate")
            for i in range(len(result)):
                for j in range(i):
                    if result[i] == result[j]:
                        raise Error("ValueError: output feature names are not unique; enable verbose_feature_names_out")
        return result^
