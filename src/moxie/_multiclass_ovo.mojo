# Adapted from scikit-learn multiclass.py and utils/multiclass.py; BSD-3-Clause,
# see LICENSES/multiclass-scikit-learn.txt.
"""One-vs-one classification over numeric or string class labels."""
from numojo import NDArray, Shape, Item
import numojo as nm
from moxie.utils.multiclass import StringTarget
from std.collections import Set
from std.iter import downcast
from moxie._multiclass_labels import (
    MulticlassLabels, NumericLabels, StringLabels, _column_target_warnings, _shape_repr,
)
from std.math import isnan
from moxie.base import (
    ClassifierClasses,
    ClassifierMixin,
    DecisionFunction,
    IncrementalClassifier,
    NumericClassifierClasses,
    Predictor,
    ProbabilityPredictor,
    RegressorMixin,
    SupervisedEstimator,
    WeightedIncrementalClassifier,
    clone,
)
from moxie._multiclass_binary import (
    BinaryTarget,
    SupportsBinaryTarget,
    SupportsRegressorPrediction,
    fit_binary_target,
    predict_binary,
    binary_threshold,
    fit_components,
    n_workers,
)
from moxie._multiclass_contracts import (
    MulticlassClassifier, MulticlassDecision, PairwiseInput, pairwise_input,
)
from moxie.compose._table import ColumnTable
from moxie.metadata_routing import (
    FitGroupsRequestProvider, FitGroupsWeightRouter, FitWeightRouter,
    GroupsRequest, PartialFitMetadataRequestProvider, SampleWeightRequest,
)
from moxie.model_selection._split import SplitLabels
from moxie._multiclass_ovr import (
    _FitMetadataWeight, _RoutesLeafFitWeight, _validate_fit_metadata,
)
from moxie.warnings import FitWarning

comptime _NAME = "OneVsOneClassifier"
comptime _NOT_FITTED = (
    "NotFittedError: This OneVsOneClassifier instance is not fitted yet."
    " Call 'fit' with appropriate arguments before using this estimator."
)


comptime _SupportsPairWeight[W: AnyType] = (
    W == List[Float64] or W == NDArray[DType.float32] or W == NDArray[DType.float64]
)
comptime _RoutesPairGroups[E: SupervisedEstimator] = (
    E.FitGroups == SplitLabels if conforms_to(E, FitGroupsRequestProvider) else False
)


def _subset_pair_weight[W: Copyable & Deinitable](
    weight: W, rows: List[Int], n_samples: Int,
) raises -> Optional[W]:
    comptime assert _SupportsPairWeight[W]
    # sklearn forwards non-aligned weights unchanged for component validation.
    comptime if W == List[Float64]:
        ref values = rebind[List[Float64]](weight)
        if len(values) != n_samples:
            return None
        var subset = List[Float64](capacity=len(rows))
        for row in rows:
            subset.append(values[row])
        return rebind_var[W](subset^)
    else:
        comptime dtype = DType.float32 if W == NDArray[DType.float32] else DType.float64
        ref values = rebind[NDArray[dtype]](weight)
        if values.ndim != 1 or values.shape[0] != n_samples:
            return None
        var subset = NDArray[dtype](Shape(len(rows)))
        for i in range(len(rows)):
            subset[Item(i)] = values[Item(rows[i])]
        return rebind_var[W](subset^)


def _check_X[dtype: DType](X: NDArray[dtype]) raises:
    """validate_data's check_array for 2-D numeric X; NaN/inf pass through."""
    if X.ndim == 0:
        raise Error("ValueError: Expected 2D array, got scalar array instead")
    if X.ndim == 1:
        raise Error("ValueError: Expected 2D array, got 1D array instead")
    if X.ndim > 2:
        raise Error(
            String("ValueError: Found array with dim ", X.ndim,
                   ", while dim <= 2 is required by ", _NAME, ".")
        )
    if X.shape[0] < 1:
        raise Error(
            String("ValueError: Found array with ", X.shape[0], " sample(s) (shape=", _shape_repr(X),
                   ") while a minimum of 1 is required by ", _NAME, ".")
        )
    if X.shape[1] < 1:
        raise Error(
            String("ValueError: Found array with ", X.shape[1], " feature(s) (shape=", _shape_repr(X),
                   ") while a minimum of 1 is required by ", _NAME, ".")
        )


def _binary_labels(values: BinaryTarget, n_samples: Int) raises -> BinaryTarget:
    """A component's `predict` output as a rank-one vector of length n_samples."""
    if values.size != n_samples or values.ndim > 2 or (values.ndim == 2 and values.shape[1] != 1):
        raise Error("ValueError: binary predict must have shape (n_samples,)")
    var result = nm.zeros[DType.int64](Shape(n_samples))
    for i in range(n_samples):
        result[Item(i)] = values[Item(i)] if values.ndim == 1 else values[Item(i, 0)]
    return result^


def _accumulate_votes(
    prediction: NDArray,
    confidence: NDArray[DType.float64],
    i: Int,
    j: Int,
    mut votes: NDArray[DType.float64],
    mut sums: NDArray[DType.float64],
) raises:
    for sample in range(confidence.size):
        var value = confidence[Item(sample)]
        sums[Item(sample, i)] = sums[Item(sample, i)] - value
        sums[Item(sample, j)] = sums[Item(sample, j)] + value
        var vote = prediction[Item(sample)]
        if vote == 0:
            votes[Item(sample, i)] = votes[Item(sample, i)] + 1.0
        elif vote == 1:
            votes[Item(sample, j)] = votes[Item(sample, j)] + 1.0


@fieldwise_init
struct OneVsOneParams[P: Copyable & Deinitable](Copyable, Movable):
    """Typed `get_params` record: nested estimator parameters and n_jobs."""

    var estimator: Self.P
    var n_jobs: Optional[Int]


struct OneVsOneClassifier[
    E: SupervisedEstimator & Predictor & Copyable & Deinitable,
    dtype: DType = DType.float64,
    label: DType = DType.int64,
    kind: MulticlassLabels = NumericLabels[label],
    ClassValues: Copyable & Deinitable = kind.Classes,
    Domain: Copyable & Deinitable = kind.Encoding,
](
    MulticlassClassifier, MulticlassDecision, PairwiseInput,
    ClassifierClasses where ClassValues == kind.Target or kind == StringLabels,
    NumericClassifierClasses where (ClassValues == kind.Target or kind == StringLabels) and kind == NumericLabels[label],
    IncrementalClassifier where conforms_to(E, IncrementalClassifier),
    FitWeightRouter where (
        conforms_to(E, FitWeightRouter) or _RoutesLeafFitWeight[E]
    ) and _SupportsPairWeight[_FitMetadataWeight[E]],
    FitGroupsRequestProvider where conforms_to(E, FitGroupsRequestProvider) and _RoutesPairGroups[E],
    FitGroupsWeightRouter where (
        _RoutesPairGroups[E] and conforms_to(E, FitGroupsWeightRouter)
        and _SupportsPairWeight[_FitMetadataWeight[E]]
    ),
):
    """One-vs-one (OvO) multiclass strategy: one binary classifier per class pair.

    For classes `i < j` (in `classes_` order) a clone of `E` is fitted on the
    samples labelled `classes_[i]` (target 0) or `classes_[j]` (target 1).
    Prediction counts each component's `predict` as a vote and breaks ties with
    the normalized sum of its confidences: `decision_function` when `E`
    provides one, otherwise `predict_proba(X)[:, 1]`. Regressors use `predict`
    for confidence; only exact 0/1 predictions cast votes.
    `E` takes `NDArray[dtype]` features and 0/1 targets. Classifiers take
    and predict `NDArray[int64]`. Regressors can also take Float32 or Float64
    targets and predict a floating array or a variant of both float dtypes.
    Class labels are a rank-one `NDArray[label]` (or
    an `(n, 1)` column). `kind=StringLabels` selects StringTarget inputs.
    PairwiseInput components can consume dense precomputed kernels in fit.
    Batch `fit` can route sample weights and row groups to each class pair.
    `partial_fit` requires an IncrementalClassifier component and updates only
    pairs represented in the batch; untouched pairs can remain unfitted.
    """

    comptime Params = OneVsOneParams[Self.E.Params]
    comptime Input = NDArray[Self.dtype]
    comptime Classes = Self.kind.Target
    comptime Target = Self.kind.Target
    comptime ClassLabelDType = Self.label
    comptime Prediction = Self.kind.Target
    comptime SampleWeight = NDArray[DType.float64]
    comptime Decision = NDArray[DType.float64]
    comptime FitMetadataWeight = downcast[_FitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime FitGroups = SplitLabels

    comptime _PartialFitWeight = Self.E.PartialFitWeight if conforms_to(
        Self.E, WeightedIncrementalClassifier
    ) else NoneType

    var estimator: Self.E
    var n_jobs: Optional[Int]

    var estimators_: List[Self.E]
    var classes_: Self.ClassValues
    var n_features_in_: Optional[Int]
    var feature_names_in_: Optional[List[String]]
    var pairwise_indices_: Optional[List[NDArray[DType.int64]]]
    """Training row indices per pair for pairwise batch fit; otherwise None."""
    var fit_warnings: List[FitWarning]
    """Diagnostics from the most recent successful fit or partial_fit."""
    var _encoding: Optional[Self.Domain]

    def __init__(out self, var estimator: Self.E, *, n_jobs: Optional[Int] = None) raises:
        comptime assert Self.E.Input == NDArray[Self.dtype], (
            "OneVsOneClassifier component Input must be NDArray[dtype]"
        )
        comptime assert SupportsBinaryTarget[Self.E], (
            "component Target must be NDArray[DType.int64] or a Float32/Float64 NDArray for regressors"
        )
        comptime assert conforms_to(Self.E, ClassifierMixin) or conforms_to(Self.E, RegressorMixin), (
            "OneVsOneClassifier requires a classifier or regressor component"
        )
        comptime if conforms_to(Self.E, RegressorMixin):
            comptime assert SupportsRegressorPrediction[Self.E], (
                "regressor predictions must be Float32 or Float64 arrays or their Variant"
            )
        else:
            comptime assert Self.E.Prediction == BinaryTarget, (
                "OneVsOneClassifier classifier Prediction must be NDArray[DType.int64]"
            )
            comptime assert conforms_to(Self.E, DecisionFunction) or conforms_to(
                Self.E, ProbabilityPredictor
            ), "classifier component needs decision_function or predict_proba"
        comptime assert Self.label in [DType.int64, DType.float32, DType.float64], (
            "class labels must be NDArray[int64/float32/float64]"
        )
        comptime assert Self.ClassValues == Self.kind.Classes, "ClassValues must match the label kind"
        comptime assert Self.Domain == Self.kind.Encoding, "Domain must match the label kind"
        self.estimator = estimator^
        self.n_jobs = n_jobs
        self.estimators_ = List[Self.E]()
        self.classes_ = rebind_var[Self.ClassValues](Self.kind.empty())
        self.n_features_in_ = None
        self.feature_names_in_ = None
        self.pairwise_indices_ = None
        self.fit_warnings = List[FitWarning]()
        self._encoding = None

    # ----- configuration -------------------------------------------------

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.estimator.get_params(deep), self.n_jobs)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        _ = self.estimator.set_params(params.estimator)
        self.n_jobs = params.n_jobs
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, n_jobs: Optional[Optional[Int]] = None) raises -> ref[self] Self:
        """Partial update of the wrapper's own parameters."""
        if n_jobs:
            self.n_jobs = n_jobs.value()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, var estimator: Self.E) raises -> ref[self] Self:
        """Replace the wrapped estimator (sklearn `set_params(estimator=...)`)."""
        self.estimator = estimator^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.estimator), n_jobs=self.n_jobs)

    def pairwise_input(self) -> Bool:
        return pairwise_input(self.estimator)

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._encoding)

    # ----- learned state ---------------------------------------------------

    def get_classes(self) raises -> Self.Target where (
        Self.ClassValues == Self.Target or Self.kind == StringLabels
    ):
        """Return an independent snapshot in fitted class order."""
        if not self.__sklearn_is_fitted__():
            raise Error(_NOT_FITTED)
        comptime if Self.kind == StringLabels:
            return rebind_var[Self.Target](
                StringTarget(rebind[List[String]](self.classes_))
            )
        else:
            return rebind_var[Self.Target](self.classes_.copy())

    def n_classes_(self) raises -> Int:
        if not self._encoding:
            raise Error(_NOT_FITTED)
        return Self.kind.count(rebind[Self.kind.Classes](self.classes_))

    # ----- fitting ---------------------------------------------------------

    def _flat_target(self, y: Self.Target) raises -> Self.Target:
        return Self.kind.flat(y, 1)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        """Fit one binary component per pair of classes."""
        def fit_component(
            mut component: Self.E, X: Self.E.Input, codes: BinaryTarget, rows: List[Int],
        ) raises:
            fit_binary_target(component, X, codes)

        self._fit(X, y, fit_component)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self, FitWeightRouter):
        """Route sample weights to the binary fits in training-row order."""
        if len(metadata) == 0:
            return self.fit(X, y)
        _validate_fit_metadata(self.get_fit_weight_requests(), metadata, _NAME)
        self.fit_with_routed_weights(X, y, metadata)
        return self

    def get_fit_weight_requests(
        self,
    ) -> List[SampleWeightRequest] where conforms_to(Self, FitWeightRouter):
        """Return owned fit-weight requests from the configured component."""
        comptime if conforms_to(Self.E, FitWeightRouter):
            return self.estimator.get_fit_weight_requests()
        elif _RoutesLeafFitWeight[Self.E]:
            return [self.estimator.get_metadata_routing().fit.copy()]
        else:
            comptime assert False, "component must support fit-weight routing"

    def _pair_weight_keys(
        self, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Set[String] where conforms_to(Self, FitWeightRouter):
        var keys = Set[String]()
        for request in self.get_fit_weight_requests():
            var key = request.requested_name()
            if key and key.value() in metadata:
                keys.add(key.value())
        return keys^

    @staticmethod
    def _pair_weights(
        metadata: Dict[String, Self.FitMetadataWeight],
        keys: Set[String], rows: List[Int], n_samples: Int,
    ) raises -> Dict[String, Self.FitMetadataWeight] where conforms_to(Self, FitWeightRouter):
        var pair_metadata = Dict[String, Self.FitMetadataWeight]()
        for key in keys:
            ref weight = metadata[key]
            var subset = _subset_pair_weight(weight, rows, n_samples)
            if subset:
                pair_metadata[key] = subset.take()
            else:
                pair_metadata[key] = weight.copy()
        return pair_metadata^

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self, FitWeightRouter):
        """Subset this component's parent-validated weights for every class pair."""
        if len(metadata) == 0:
            _ = self.fit(X, y)
            return
        var n_samples = X.shape[0] if X.ndim else 0
        comptime if conforms_to(Self.E, FitWeightRouter):
            var keys = self._pair_weight_keys(metadata)
            if len(keys) == 0:
                _ = self.fit(X, y)
                return

            def fit_nested(
                mut component: Self.E, X: Self.E.Input, codes: BinaryTarget, rows: List[Int],
            ) raises {imm metadata, imm keys, n_samples}:
                var pair_metadata = rebind_var[Dict[String, Self.E.FitMetadataWeight]](
                    Self._pair_weights(metadata, keys, rows, n_samples)
                )
                comptime if Self.E.Target == BinaryTarget:
                    component.fit_with_routed_weights(X, rebind[Self.E.Target](codes), pair_metadata)
                else:
                    comptime target_dtype = (
                        DType.float32 if Self.E.Target == NDArray[DType.float32] else DType.float64
                    )
                    var target = codes.astype[target_dtype]()
                    component.fit_with_routed_weights(X, rebind[Self.E.Target](target), pair_metadata)

            self._fit(X, y, fit_nested)
        elif _RoutesLeafFitWeight[Self.E]:
            var weights = self.estimator.get_metadata_routing().fit.route(metadata)
            if not weights:
                _ = self.fit(X, y)
                return

            def fit_weighted(
                mut component: Self.E, X: Self.E.Input, codes: BinaryTarget, rows: List[Int],
            ) raises {imm weights, n_samples}:
                ref weight = weights.value()
                var subset = _subset_pair_weight(weight, rows, n_samples)
                if subset:
                    fit_binary_target(
                        component, X, codes,
                        sample_weight=rebind[Self.E.SampleWeight](subset.value()),
                    )
                else:
                    fit_binary_target(component, X, codes, sample_weight=rebind[Self.E.SampleWeight](weight))

            self._fit(X, y, fit_weighted)
        else:
            comptime assert False, "component must support fit-weight routing"

    def get_fit_groups_request(self) -> GroupsRequest where conforms_to(Self, FitGroupsRequestProvider):
        """Return the configured component's batch-fit group request."""
        return self.estimator.get_fit_groups_request()

    def _route_fit_groups(
        self, metadata: Dict[String, Self.FitGroups],
    ) raises -> Optional[Self.FitGroups] where conforms_to(Self, FitGroupsRequestProvider):
        var groups = self.get_fit_groups_request().route(metadata)
        if len(metadata) != (1 if groups else 0):
            raise Error(String("TypeError: ", _NAME, ".fit got unexpected metadata keys"))
        return groups^

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, groups_metadata: Dict[String, Self.FitGroups],
    ) raises -> ref[self] Self where conforms_to(Self, FitGroupsRequestProvider):
        """Route row groups to each class pair."""
        var groups = self._route_fit_groups(groups_metadata)
        if groups:
            self.fit_with_groups(X, y, groups=groups.take())
            return self
        return self.fit(X, y)

    def fit_with_groups(
        mut self, X: Self.Input, y: Self.Target, *, var groups: Self.FitGroups,
    ) raises where conforms_to(Self, FitGroupsRequestProvider):
        def fit_grouped(
            mut component: Self.E, X: Self.E.Input, target: Self.E.Target,
            rows: List[Int], var pair_groups: SplitLabels,
        ) raises:
            component.fit_with_groups(X, target, groups=rebind_var[Self.E.FitGroups](pair_groups^))

        self._fit_grouped(X, y, groups, fit_grouped)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, groups_metadata: Dict[String, Self.FitGroups],
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self, FitGroupsWeightRouter):
        """Route row groups and sample weights in the same batch fit."""
        var groups = self._route_fit_groups(groups_metadata)
        _validate_fit_metadata(self.get_fit_weight_requests(), metadata, _NAME)
        self.fit_with_routed_groups_and_weights(X, y, metadata, groups=groups^)
        return self

    def fit_with_routed_groups_and_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
        *, var groups: Optional[Self.FitGroups],
    ) raises where conforms_to(Self, FitGroupsWeightRouter):
        if not groups:
            self.fit_with_routed_weights(X, y, metadata)
            return
        var keys = self._pair_weight_keys(metadata)
        if len(keys) == 0:
            self.fit_with_groups(X, y, groups=groups.take())
            return
        var n_samples = X.shape[0] if X.ndim else 0

        def fit_joint(
            mut component: Self.E, X: Self.E.Input, target: Self.E.Target,
            rows: List[Int], var pair_groups: SplitLabels,
        ) raises {imm metadata, imm keys, n_samples}:
            var pair_metadata = rebind_var[Dict[String, Self.E.FitMetadataWeight]](
                Self._pair_weights(metadata, keys, rows, n_samples)
            )
            var component_groups = rebind_var[Self.E.FitGroups](pair_groups^)
            component.fit_with_routed_groups_and_weights(
                X, target, pair_metadata, groups=Optional[Self.E.FitGroups](component_groups^),
            )

        self._fit_grouped(X, y, groups.value(), fit_joint)

    def _fit_grouped[
        F: def(mut Self.E, Self.E.Input, Self.E.Target, List[Int], var SplitLabels) raises -> None,
    ](
        mut self, X: Self.Input, y: Self.Target, groups: SplitLabels, fit_component: F,
    ) raises:
        var group_codes: Optional[BinaryTarget] = None
        if X.ndim and len(groups) == X.shape[0]:
            group_codes = groups.group_codes()

        def fit_pair(
            mut component: Self.E, X: Self.E.Input, codes: BinaryTarget, rows: List[Int],
        ) raises {imm groups, imm group_codes, fit_component}:
            # Like weights, metadata with a different row count passes through.
            var pair_groups = SplitLabels(group_codes.value()[rows]) if group_codes else groups.copy()
            comptime if Self.E.Target == BinaryTarget:
                fit_component(component, X, rebind[Self.E.Target](codes), rows, pair_groups^)
            else:
                comptime target_dtype = DType.float32 if Self.E.Target == NDArray[DType.float32] else DType.float64
                var target = codes.astype[target_dtype]()
                fit_component(component, X, rebind[Self.E.Target](target), rows, pair_groups^)

        self._fit(X, y, fit_pair)

    def fit(
        mut self, X: ColumnTable[Self.dtype], y: Self.Target,
    ) raises -> ref[self] Self:
        """Fit on named numeric columns in table order."""
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y)
        self.feature_names_in_ = names^
        return self

    def fit(
        mut self, X: ColumnTable[Self.dtype], y: Self.Target,
        *, groups_metadata: Dict[String, Self.FitGroups],
    ) raises -> ref[self] Self where conforms_to(Self, FitGroupsRequestProvider):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, groups_metadata=groups_metadata)
        self.feature_names_in_ = names^
        return self

    def fit(
        mut self, X: ColumnTable[Self.dtype], y: Self.Target,
        *, groups_metadata: Dict[String, Self.FitGroups],
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self, FitGroupsWeightRouter):
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, groups_metadata=groups_metadata, metadata=metadata)
        self.feature_names_in_ = names^
        return self

    def fit(
        mut self, X: ColumnTable[Self.dtype], y: Self.Target,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self, FitWeightRouter):
        """Fit on named numeric columns with routed sample weights."""
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, metadata=metadata)
        self.feature_names_in_ = names^
        return self

    def _fit[F: def(mut Self.E, Self.E.Input, BinaryTarget, List[Int]) raises -> None](
        mut self, X: Self.Input, y: Self.Target, fit_component: F,
    ) raises:
        _check_X(X)
        var target = self._flat_target(y)
        var warnings = _column_target_warnings(Self.kind.rank(y))
        var n_samples = X.shape[0]
        if Self.kind.size(target) != n_samples:
            raise Error(
                String("ValueError: Found input variables with inconsistent numbers of samples: [",
                       n_samples, ", ", Self.kind.size(target), "]")
            )
        var target_kind = Self.kind.kind(target)
        if target_kind != "binary" and target_kind != "multiclass":
            raise Error(
                String("ValueError: Unknown label type: ", target_kind, ". Maybe you are trying to fit a"
                       " classifier, which expects discrete classes on a regression target with"
                       " continuous values.")
            )
        var encoding = Self.kind.make(target)
        var n_classes = Self.kind.domain_count(encoding)
        if n_classes == 1:
            raise Error("ValueError: OneVsOneClassifier can not be fit when only one class is present.")
        var pairs = List[Tuple[Int, Int]]()
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                pairs.append((i, j))
        # joblib.Parallel rejects n_jobs=0 before any component is fitted.
        var workers = n_workers(self.n_jobs, len(pairs))
        # Row indices of each class in sample order, so a pair merges two lists
        # instead of rescanning every sample.
        var class_rows = List[List[Int]](length=n_classes, fill=List[Int]())
        var codes = Self.kind.codes(encoding)
        for s in range(n_samples):
            class_rows[Int(codes[Item(s)])].append(s)
        var pairwise = self.pairwise_input()
        if pairwise and X.shape[0] != X.shape[1]:
            raise Error("ValueError: X should be a square kernel matrix")
        ref template = self.estimator
        comptime FitResult = Tuple[Optional[Self.E], Optional[NDArray[DType.int64]]]

        def fit_pair(k: Int) raises {imm template, imm class_rows, imm pairs, imm X, pairwise, fit_component} -> FitResult:
            # _fit_ovo_binary: rows of classes i or j in sample order, i -> 0, j -> 1.
            ref first = class_rows[pairs[k][0]]
            ref second = class_rows[pairs[k][1]]
            var rows = List[Int](capacity=len(first) + len(second))
            var binary = nm.zeros[DType.int64](Shape(len(first) + len(second)))
            var a = 0
            var b = 0
            while a < len(first) or b < len(second):
                if b == len(second) or (a < len(first) and first[a] < second[b]):
                    rows.append(first[a])
                    a += 1
                else:
                    binary[Item(len(rows))] = 1
                    rows.append(second[b])
                    b += 1
            var component = clone(template)
            var indices: Optional[NDArray[DType.int64]] = None
            if pairwise:
                var selected = nm.zeros[DType.int64](Shape(len(rows)))
                for s in range(len(rows)):
                    selected[Item(s)] = Int64(rows[s])
                var gather = selected.astype[DType.int]()
                var subset = X.take(gather, axis=0).take(gather, axis=1)
                fit_component(component, rebind[Self.E.Input](subset), binary, rows)
                indices = selected^
            else:
                fit_component(component, rebind[Self.E.Input](X[rows]), binary, rows)
            return (Optional[Self.E](component^), indices^)

        var fitted = fit_components[FitResult](fit_pair, len(pairs), workers)
        var components = List[Self.E]()
        var indices = List[NDArray[DType.int64]]()
        for k in range(len(fitted)):
            components.append(fitted[k][0].take())
            if pairwise:
                indices.append(fitted[k][1].take())

        # Commit learned state only after every component fitted successfully.
        self.classes_ = rebind_var[Self.ClassValues](Self.kind.classes(encoding))
        self.estimators_ = components^
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = None
        self.pairwise_indices_ = indices^ if pairwise else None
        self._encoding = rebind_var[Self.Domain](encoding^)
        self.fit_warnings = warnings^

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalClassifier):
        """Update nonempty class pairs, retaining untouched (possibly unfitted) pairs."""
        def update_component(
            mut component: Self.E, X: Self.E.Input, codes: Self.E.Target,
            binary_classes: Optional[BinaryTarget], rows: List[Int],
        ) raises:
            _ = component.partial_fit(X, codes, rebind[Optional[Self.E.Classes]](binary_classes))

        self._partial_fit(X, y, classes, update_component)
        return self

    def partial_fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, metadata: Dict[String, Self._PartialFitWeight],
    ) raises -> ref[self] Self where (
        conforms_to(Self.E, WeightedIncrementalClassifier & PartialFitMetadataRequestProvider)
        and conforms_to(Self._PartialFitWeight, Copyable & Deinitable)
        and _SupportsPairWeight[Self._PartialFitWeight]
    ):
        """Route sample weights to each nonempty class pair in batch-row order."""
        if len(metadata) == 0:
            return self.partial_fit(X, y, classes)
        if len(metadata) != 1:
            raise Error("TypeError: OneVsOneClassifier.partial_fit got unexpected metadata keys")
        var weights = self.estimator.get_partial_fit_request().route(metadata)
        if not weights:
            raise Error("TypeError: OneVsOneClassifier.partial_fit got unexpected metadata keys")
        var n_samples = X.shape[0] if X.ndim else 0

        def update_component(
            mut component: Self.E, X: Self.E.Input, codes: Self.E.Target,
            binary_classes: Optional[BinaryTarget], rows: List[Int],
        ) raises {imm weights, n_samples}:
            ref weight = weights.value()
            var subset = _subset_pair_weight(weight, rows, n_samples)
            if subset:
                _ = component.partial_fit(
                    X, codes, rebind[Optional[Self.E.Classes]](binary_classes),
                    sample_weight=rebind[Self.E.PartialFitWeight](subset.value()),
                )
                return
            _ = component.partial_fit(
                X, codes, rebind[Optional[Self.E.Classes]](binary_classes),
                sample_weight=rebind[Self.E.PartialFitWeight](weight),
            )

        self._partial_fit(X, y, classes, update_component)
        return self

    def partial_fit(
        mut self, X: ColumnTable[Self.dtype], y: Self.Target,
        classes: Optional[Self.Classes] = None,
    ) raises -> ref[self] Self where conforms_to(Self.E, IncrementalClassifier):
        """Update on named columns, recording their order on the first call."""
        var first_call = not self.__sklearn_is_fitted__()
        self._check_feature_names(X)
        _ = self.partial_fit(X._numeric_input(), y, classes)
        if first_call:
            self.feature_names_in_ = X.schema().names.copy()
        return self

    def partial_fit(
        mut self, X: ColumnTable[Self.dtype], y: Self.Target,
        classes: Optional[Self.Classes] = None,
        *, metadata: Dict[String, Self._PartialFitWeight],
    ) raises -> ref[self] Self where (
        conforms_to(Self.E, WeightedIncrementalClassifier & PartialFitMetadataRequestProvider)
        and conforms_to(Self._PartialFitWeight, Copyable & Deinitable)
        and _SupportsPairWeight[Self._PartialFitWeight]
    ):
        """Update on named columns with routed sample weights."""
        var first_call = not self.__sklearn_is_fitted__()
        self._check_feature_names(X)
        _ = self.partial_fit(X._numeric_input(), y, classes, metadata=metadata)
        if first_call:
            self.feature_names_in_ = X.schema().names.copy()
        return self

    def _partial_fit[
        F: def(mut Self.E, Self.E.Input, Self.E.Target, Optional[BinaryTarget], List[Int]) raises -> None,
    ](
        mut self, X: Self.Input, y: Self.Target, classes: Optional[Self.Classes],
        update_component: F,
    ) raises where conforms_to(Self.E, IncrementalClassifier):
        comptime assert Self.E.Classes == BinaryTarget, (
            "OneVsOneClassifier incremental component Classes must be NDArray[DType.int64]"
        )
        var first_call = not self.__sklearn_is_fitted__()
        if first_call and not classes:
            raise Error("ValueError: classes must be passed on the first call to partial_fit.")
        var encoding: Self.kind.Encoding
        if classes:
            if Self.kind.rank(classes.value()) != 1 or Self.kind.size(classes.value()) < 2:
                raise Error("ValueError: classes must be a rank-one array with at least two distinct classes")
            encoding = Self.kind.make(self._flat_target(classes.value()))
            if not first_call:
                var same = Self.kind.same(Self.kind.classes(encoding), rebind[Self.kind.Classes](self.classes_))
                if not same:
                    raise Error("ValueError: classes is not the same as on last call to partial_fit")
        else:
            encoding = Self.kind.from_classes(rebind[Self.kind.Classes](self.classes_))
        if Self.kind.domain_count(encoding) < 2:
            raise Error("ValueError: OneVsOneClassifier requires at least two distinct classes")
        if first_call:
            _check_X(X)
        else:
            self._check_input(X)
        var target = self._flat_target(y)
        var warnings = _column_target_warnings(Self.kind.rank(y))
        if Self.kind.size(target) != X.shape[0]:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples")
        # Validate discrete targets even if the declaration was valid.
        var target_kind = Self.kind.kind(target)
        if target_kind != "binary" and target_kind != "multiclass":
            raise Error("ValueError: unsupported classification target: " + target_kind)
        var codes: BinaryTarget
        try:
            codes = Self.kind.encode(encoding, target)
        except:
            raise Error("ValueError: Mini-batch contains labels outside classes; labels must be subset of classes")
        var pairs = List[Tuple[Int, Int]]()
        for i in range(Self.kind.domain_count(encoding)):
            for j in range(i + 1, Self.kind.domain_count(encoding)):
                pairs.append((i, j))
        var workers = n_workers(self.n_jobs, len(pairs))
        ref template = self.estimator
        ref previous = self.estimators_

        def update_pair(k: Int) raises {imm template, imm previous, imm pairs, imm codes, imm X, first_call, update_component} -> Self.E:
            var component: Self.E
            if first_call:
                component = clone(template)
            else:
                component = previous[k].copy()
            var rows = List[Int]()
            for s in range(codes.size):
                if Int(codes[Item(s)]) == pairs[k][0] or Int(codes[Item(s)]) == pairs[k][1]:
                    rows.append(s)
            if len(rows) == 0:
                return component^
            var binary = nm.zeros[DType.int64](Shape(len(rows)))
            for s in range(len(rows)):
                if Int(codes[Item(rows[s])]) == pairs[k][1]:
                    binary[Item(s)] = 1
            var binary_classes = nm.zeros[DType.int64](Shape(2))
            binary_classes[Item(1)] = 1
            var options = Optional[BinaryTarget](binary_classes^)
            update_component(
                component, rebind[Self.E.Input](X[rows]), rebind[Self.E.Target](binary),
                options, rows,
            )
            return component^

        var components = fit_components[Self.E](update_pair, len(pairs), workers)
        self.estimators_ = components^
        self.classes_ = rebind_var[Self.ClassValues](Self.kind.classes(encoding))
        self._encoding = rebind_var[Self.Domain](encoding^)
        self.n_features_in_ = X.shape[1]
        self.pairwise_indices_ = None
        self.fit_warnings = warnings^

    # ----- inference -------------------------------------------------------

    def _check_feature_names(self, X: ColumnTable[Self.dtype]) raises:
        if self.feature_names_in_ and X.schema().names != self.feature_names_in_.value():
            raise Error("ValueError: feature names must match the names and order used during fit")

    def _table_input(self, X: ColumnTable[Self.dtype]) raises -> Self.Input:
        if not self.__sklearn_is_fitted__():
            raise Error(_NOT_FITTED)
        self._check_feature_names(X)
        return X._numeric_input()

    def decision_function(self, X: ColumnTable[Self.dtype]) raises -> Self.Decision:
        return self.decision_function(self._table_input(X))

    def predict(self, X: ColumnTable[Self.dtype]) raises -> Self.Prediction:
        return self.predict(self._table_input(X))

    def score(
        self, X: ColumnTable[Self.dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.score(self._table_input(X), y, sample_weight)

    def _check_input(self, X: Self.Input) raises:
        if not self._encoding:
            raise Error(_NOT_FITTED)
        _check_X(X)
        var expected = self.n_features_in_.value()
        if X.shape[1] != expected:
            raise Error(
                String("ValueError: X has ", X.shape[1], " features, but ", _NAME,
                       " is expecting ", expected, " features as input.")
            )

    @staticmethod
    def _accumulate_pair(
        component: Self.E,
        X: Self.Input,
        i: Int,
        j: Int,
        mut votes: NDArray[DType.float64],
        mut sums: NDArray[DType.float64],
    ) raises:
        var n_samples = X.shape[0]
        ref features = rebind[Self.E.Input](X)
        comptime if conforms_to(Self.E, RegressorMixin):
            var prediction = predict_binary(component, features, n_samples)
            _accumulate_votes(prediction, prediction, i, j, votes, sums)
        else:
            var prediction = _binary_labels(
                rebind_var[BinaryTarget](component.predict(features)), n_samples
            )
            var confidence = predict_binary(component, features, n_samples)
            _accumulate_votes(prediction, confidence, i, j, votes, sums)

    def _votes_and_confidences(self, X: Self.Input) raises -> NDArray[DType.float64]:
        """sklearn `_ovr_decision_function`: votes plus confidences mapped into (-1/3, 1/3)."""
        var n_samples = X.shape[0]
        var n_classes = Self.kind.count(rebind[Self.kind.Classes](self.classes_))
        var votes = nm.zeros[DType.float64](Shape(n_samples, n_classes))
        var sums = nm.zeros[DType.float64](Shape(n_samples, n_classes))
        var k = 0
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                ref component = self.estimators_[k]
                if self.pairwise_indices_:
                    var Xi = X.take(self.pairwise_indices_.value()[k].astype[DType.int](), axis=1)
                    Self._accumulate_pair(component, Xi, i, j, votes, sums)
                else:
                    Self._accumulate_pair(component, X, i, j, votes, sums)
                k += 1
        for s in range(n_samples):
            for c in range(n_classes):
                var total = sums[Item(s, c)]
                votes[Item(s, c)] = votes[Item(s, c)] + total / (3.0 * (abs(total) + 1.0))
        return votes^

    def decision_function(self, X: Self.Input) raises -> Self.Decision:
        """Shape (n_samples,) for two classes, else (n_samples, n_classes)."""
        self._check_input(X)
        var Y = self._votes_and_confidences(X)
        if Self.kind.count(rebind[Self.kind.Classes](self.classes_)) != 2:
            return Y^
        var column = nm.zeros[DType.float64](Shape(X.shape[0]))
        for s in range(X.shape[0]):
            column[Item(s)] = Y[Item(s, 1)]
        return column^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        """Class with the highest decision value; thresholded for two classes."""
        var Y = self.decision_function(X)
        var n_samples = X.shape[0]
        var codes = nm.zeros[DType.int64](Shape(n_samples))
        if Self.kind.count(rebind[Self.kind.Classes](self.classes_)) == 2:
            var threshold: Float64 = 0.5
            comptime if not conforms_to(Self.E, RegressorMixin):
                threshold = binary_threshold[Self.E]()
            for s in range(n_samples):
                if Y[Item(s)] > threshold:
                    codes[Item(s)] = 1
        else:
            for s in range(n_samples):
                # np.argmax: the first maximum wins, and the first NaN beats everything.
                var best = 0
                for c in range(Self.kind.count(rebind[Self.kind.Classes](self.classes_))):
                    var value = Y[Item(s, c)]
                    if isnan(value):
                        best = c
                        break
                    if value > Y[Item(s, best)]:
                        best = c
                codes[Item(s)] = Int64(best)
        return Self.kind.decode(rebind[Self.kind.Encoding](self._encoding.value()), codes)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        """Mean accuracy, weighted by `sample_weight` when given."""
        var predicted = self.predict(X)
        return Self.kind.accuracy(self._flat_target(y), predicted, sample_weight)
