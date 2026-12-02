# Adapted from scikit-learn multiclass.py; BSD-3-Clause, see LICENSES/multiclass-scikit-learn.txt.
"""Random output-code classification over numeric or string class labels."""
from numojo import NDArray, Shape, Item
import numojo as nm
from moxie.utils.multiclass import StringTarget
from moxie._multiclass_labels import MulticlassLabels, NumericLabels, StringLabels, _column_target_warnings
from std.iter import downcast
from std.math import isfinite, inf
from moxie.base import (
    ClassifierClasses, ClassifierMixin, DecisionFunction, NumericClassifierClasses,
    Predictor, ProbabilityPredictor,
    RegressorMixin, SupervisedEstimator, clone,
)
from moxie.compose._table import ColumnTable
from moxie.metadata_routing import (
    FitGroupsRequestProvider, FitGroupsWeightRouter, FitWeightRouter,
    GroupsRequest, SampleWeightRequest,
)
from moxie.warnings import FitWarning
from moxie.utils._random import RandomState, check_random_state
from moxie._multiclass_binary import BinaryTarget, predict_binary, fit_components, n_workers
from moxie._multiclass_contracts import MulticlassClassifier
from moxie._multiclass_ovr import (
    BinaryComponent, _FitMetadataWeight, _RoutesFitWeight, _RoutesLeafFitWeight,
    _validate_fit_metadata,
)

comptime _NOT_FITTED = (
    "NotFittedError: This OutputCodeClassifier instance is not fitted yet."
    " Call 'fit' with appropriate arguments before using this estimator."
)


@fieldwise_init
struct OutputCodeParams[P: Copyable & Deinitable](Copyable, Movable):
    """Constructor configuration, including the component's typed parameters."""
    var estimator: Self.P
    var code_size: Float64
    var random_state: Optional[Int]
    var n_jobs: Optional[Int]


struct OutputCodeClassifier[
    E: SupervisedEstimator & Predictor & Copyable & Deinitable,
    dtype: DType = DType.float64,
    label: DType = DType.int64,
    kind: MulticlassLabels = NumericLabels[label],
    ClassValues: Copyable & Deinitable = kind.Classes,
    Domain: Copyable & Deinitable = kind.Encoding,
](
    MulticlassClassifier,
    ClassifierClasses where ClassValues == kind.Target or kind == StringLabels,
    NumericClassifierClasses where (ClassValues == kind.Target or kind == StringLabels) and kind == NumericLabels[label],
    FitWeightRouter where _RoutesFitWeight[E],
    FitGroupsRequestProvider where conforms_to(E, FitGroupsRequestProvider),
    FitGroupsWeightRouter where (
        conforms_to(E, FitGroupsRequestProvider)
        and conforms_to(E, FitGroupsWeightRouter)
        and _RoutesFitWeight[E]
    ),
):
    """Fit binary classifiers on random code bits; predict the closest codeword.

    Components receive -1/+1 targets when they expose DecisionFunction, else
    0/1 targets. `random_state` accepts an integer seed or None (the shared
    Moxie default stream). Pass a mutable RandomState to fit to borrow a
    caller-owned stream for that call.
    """
    comptime Params = OutputCodeParams[Self.E.Params]
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.kind.Target
    comptime ClassLabelDType = Self.label
    comptime Prediction = Self.kind.Target
    comptime SampleWeight = NDArray[DType.float64]
    comptime FitMetadataWeight = downcast[_FitMetadataWeight[Self.E], Copyable & Deinitable]
    comptime FitGroups = downcast[
        Self.E.FitGroups if conforms_to(Self.E, FitGroupsRequestProvider) else NoneType,
        Copyable & Deinitable,
    ]

    var estimator: Self.E
    var code_size: Float64
    var random_state: Optional[Int]
    var n_jobs: Optional[Int]
    var estimators_: List[BinaryComponent[Self.E]]
    var classes_: Self.ClassValues
    var code_book_: NDArray[DType.float64]
    var n_features_in_: Optional[Int]
    var feature_names_in_: Optional[List[String]]
    var fit_warnings: List[FitWarning]
    var _encoding: Optional[Self.Domain]

    def __init__(
        out self, var estimator: Self.E, *, code_size: Float64 = 1.5,
        random_state: Optional[Int] = None, n_jobs: Optional[Int] = None,
    ) raises:
        comptime assert Self.E.Input == Self.Input, "OutputCodeClassifier component Input must be NDArray[dtype]"
        comptime assert Self.E.Target == BinaryTarget, "OutputCodeClassifier component Target must be NDArray[DType.int64]"
        comptime assert conforms_to(Self.E, ClassifierMixin) or conforms_to(Self.E, RegressorMixin), "OutputCodeClassifier requires a classifier or regressor component"
        comptime assert conforms_to(Self.E, DecisionFunction) or conforms_to(Self.E, ProbabilityPredictor), "component needs decision_function or predict_proba"
        comptime assert Self.label in [DType.int64, DType.float32, DType.float64], "class labels must be NDArray[int64/float32/float64]"
        comptime assert Self.ClassValues == Self.kind.Classes, "ClassValues must match the label kind"
        comptime assert Self.Domain == Self.kind.Encoding, "Domain must match the label kind"
        self.estimator = estimator^
        self.code_size = code_size
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.estimators_ = List[BinaryComponent[Self.E]]()
        self.classes_ = rebind_var[Self.ClassValues](Self.kind.empty())
        self.code_book_ = nm.zeros[DType.float64](Shape(0, 0))
        self.n_features_in_ = None
        self.feature_names_in_ = None
        self.fit_warnings = List[FitWarning]()
        self._encoding = None

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.estimator.get_params(deep), self.code_size, self.random_state, self.n_jobs)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.estimator.set_params(params.estimator)
        self.code_size = params.code_size
        self.random_state = params.random_state
        self.n_jobs = params.n_jobs
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, code_size: Optional[Float64] = None,
        random_state: Optional[Optional[Int]] = None,
        n_jobs: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if code_size:
            self.code_size = code_size.value()
        if random_state:
            self.random_state = random_state.value()
        if n_jobs:
            self.n_jobs = n_jobs.value()
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, var estimator: Self.E) raises -> ref[self] Self:
        self.estimator = estimator^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(clone(self.estimator), code_size=self.code_size,
                    random_state=self.random_state, n_jobs=self.n_jobs)

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._encoding)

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

    def _flat_target(self, y: Self.Target) raises -> Self.Target:
        return Self.kind.flat(y, 2)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target) raises -> ref[self] Self:
        """Replace learned state only after every code column fits successfully."""
        self._fit(X, y, Self._fit_component)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        """Advance a caller-owned stream while generating this fit's codebook."""
        self._fit(X, y, Self._fit_component, stream=Optional(Pointer(to=random_state)))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self, FitWeightRouter):
        """Route the requested sample weight to every nonconstant code column."""
        self._fit_with_metadata(X, y, metadata)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, metadata: Dict[String, Self.FitMetadataWeight], mut random_state: RandomState,
    ) raises -> ref[self] Self where conforms_to(Self, FitWeightRouter):
        """Route sample weights while borrowing the caller's random stream."""
        self._fit_with_metadata(X, y, metadata, stream=Optional(Pointer(to=random_state)))
        return self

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
        *, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        """Fit on named numeric columns using the caller's random stream."""
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, random_state=random_state)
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

    def fit(
        mut self, X: ColumnTable[Self.dtype], y: Self.Target,
        *, metadata: Dict[String, Self.FitMetadataWeight], mut random_state: RandomState,
    ) raises -> ref[self] Self where conforms_to(Self, FitWeightRouter):
        """Fit on named numeric columns with routed weights and a caller stream."""
        var names = X.schema().names.copy()
        _ = self.fit(X._numeric_input(), y, metadata=metadata, random_state=random_state)
        self.feature_names_in_ = names^
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, groups_metadata: Dict[String, Self.FitGroups],
    ) raises -> ref[self] Self where conforms_to(Self, FitGroupsRequestProvider):
        """Route the complete set of training groups to each nonconstant code column."""
        var groups = self._route_fit_groups(groups_metadata)
        if groups:
            self.fit_with_groups(X, y, groups=groups.take())
            return self
        return self.fit(X, y)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, groups_metadata: Dict[String, Self.FitGroups],
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self, FitGroupsWeightRouter):
        """Route row groups alongside aliased sample weights."""
        var groups = self._route_fit_groups(groups_metadata)
        _validate_fit_metadata(self.get_fit_weight_requests(), metadata, "OutputCodeClassifier")
        self.fit_with_routed_groups_and_weights(X, y, metadata, groups=groups^)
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

    def get_fit_groups_request(self) -> GroupsRequest where conforms_to(Self, FitGroupsRequestProvider):
        """Return the configured component's groups request."""
        return self.estimator.get_fit_groups_request()

    def _route_fit_groups(
        self, metadata: Dict[String, Self.FitGroups],
    ) raises -> Optional[Self.FitGroups] where conforms_to(Self, FitGroupsRequestProvider):
        var groups = self.get_fit_groups_request().route(metadata)
        if len(metadata) != (1 if groups else 0):
            raise Error("TypeError: OutputCodeClassifier.fit got unexpected metadata keys")
        return groups^

    def fit_with_groups(
        mut self, X: Self.Input, y: Self.Target, *, var groups: Self.FitGroups,
    ) raises where conforms_to(Self, FitGroupsRequestProvider):
        def fit_grouped(
            mut component: Self.E, X: Self.Input, codes: BinaryTarget,
        ) raises {imm groups}:
            var component_groups = rebind_var[Self.E.FitGroups](groups.copy())
            component.fit_with_groups(
                rebind[Self.E.Input](X), rebind[Self.E.Target](codes), groups=component_groups^,
            )

        self._fit(X, y, fit_grouped)

    def fit_with_routed_groups_and_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
        *, var groups: Optional[Self.FitGroups],
    ) raises where conforms_to(Self, FitGroupsWeightRouter):
        if not groups:
            self._fit_routed(X, y, metadata)
            return
        if len(metadata) == 0:
            self.fit_with_groups(X, y, groups=groups.take())
            return

        def fit_grouped_weighted(
            mut component: Self.E, X: Self.Input, codes: BinaryTarget,
        ) raises {imm groups, imm metadata}:
            var component_groups = rebind_var[Optional[Self.E.FitGroups]](groups.copy())
            component.fit_with_routed_groups_and_weights(
                rebind[Self.E.Input](X), rebind[Self.E.Target](codes),
                rebind[Dict[String, Self.E.FitMetadataWeight]](metadata), groups=component_groups^,
            )

        self._fit(X, y, fit_grouped_weighted)

    @staticmethod
    def _fit_component(mut component: Self.E, X: Self.Input, codes: BinaryTarget) raises:
        _ = component.fit(rebind[Self.E.Input](X), rebind[Self.E.Target](codes))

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

    def fit_with_routed_weights(
        mut self, X: Self.Input, y: Self.Target,
        metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self, FitWeightRouter):
        """Fit using parent-validated metadata."""
        self._fit_routed(X, y, metadata)

    def _fit_with_metadata[rng_origin: MutOrigin = MutUntrackedOrigin](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, Self.FitMetadataWeight],
        *, stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises where conforms_to(Self, FitWeightRouter):
        if len(metadata):
            _validate_fit_metadata(self.get_fit_weight_requests(), metadata, "OutputCodeClassifier")
        self._fit_routed(X, y, metadata, stream=stream)

    def _fit_routed[rng_origin: MutOrigin = MutUntrackedOrigin](
        mut self, X: Self.Input, y: Self.Target, metadata: Dict[String, Self.FitMetadataWeight],
        *, stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises where conforms_to(Self, FitWeightRouter):
        if len(metadata) == 0:
            self._fit(X, y, Self._fit_component, stream=stream)
            return
        comptime if conforms_to(Self.E, FitWeightRouter):
            def fit_nested(
                mut component: Self.E, X: Self.Input, codes: BinaryTarget,
            ) raises {imm metadata}:
                component.fit_with_routed_weights(
                    rebind[Self.E.Input](X), rebind[Self.E.Target](codes),
                    rebind[Dict[String, Self.E.FitMetadataWeight]](metadata),
                )

            self._fit(X, y, fit_nested, stream=stream)
        elif _RoutesLeafFitWeight[Self.E]:
            var weights = self.estimator.get_metadata_routing().fit.route(metadata)
            if not weights:
                self._fit(X, y, Self._fit_component, stream=stream)
                return

            def fit_weighted(
                mut component: Self.E, X: Self.Input, codes: BinaryTarget,
            ) raises {imm weights}:
                _ = component.fit(
                    rebind[Self.E.Input](X), rebind[Self.E.Target](codes),
                    sample_weight=rebind[Self.E.SampleWeight](weights.value()),
                )

            self._fit(X, y, fit_weighted, stream=stream)
        else:
            comptime assert False, "component must support fit-weight routing"

    @staticmethod
    def _fill_book(mut rng: RandomState, mut book: NDArray[DType.float64]) raises:
        var negative: Float64 = 0.0
        comptime if conforms_to(Self.E, DecisionFunction):
            negative = -1.0
        for c in range(book.shape[0]):
            for k in range(book.shape[1]):
                book[Item(c, k)] = 1.0 if rng.uniform() > 0.5 else negative

    def _fit[
        F: def(mut Self.E, Self.Input, BinaryTarget) raises -> None,
        rng_origin: MutOrigin = MutUntrackedOrigin,
    ](
        mut self, X: Self.Input, y: Self.Target, fit_component: F,
        *, stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises:
        if not isfinite(self.code_size) or self.code_size <= 0:
            raise Error("ValueError: code_size must be finite and strictly positive")
        if not stream and self.random_state and not (0 <= self.random_state.value() <= 4294967295):
            raise Error("ValueError: random_state must be between 0 and 2**32 - 1")
        var target = self._flat_target(y)
        if Self.kind.size(target) == 0:
            raise Error("ValueError: OutputCodeClassifier can not be fit when no class is present.")
        var encoding = Self.kind.make(target)
        var n_classes = Self.kind.domain_count(encoding)
        var width = Float64(n_classes) * self.code_size
        if not isfinite(width) or width >= 9223372036854775808.0:
            raise Error("ValueError: code_size produces too many estimators")
        var n_columns = Int(width)
        if n_columns == 0:
            raise Error("ValueError: code_size must produce at least one estimator")
        var book = nm.zeros[DType.float64](Shape(n_classes, n_columns))
        if stream:
            Self._fill_book(stream.value()[], book)
        else:
            # Release the global RNG lease before fitting: components may use it too.
            with check_random_state(self.random_state) as rng:
                Self._fill_book(rng[], book)
        var workers = n_workers(self.n_jobs, n_columns)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise Error("ValueError: X must be a nonempty two-dimensional array")
        if X.shape[0] != Self.kind.size(target):
            raise Error("ValueError: X and y have inconsistent numbers of samples")
        var n_samples = Self.kind.size(target)
        var n_features = X.shape[1]
        var codes = Self.kind.codes(encoding)
        ref template = self.estimator

        def fit_column(k: Int) raises {
            imm template, imm codes, imm book, imm X,
            fit_component, n_samples, n_classes, n_features,
        } -> BinaryComponent[Self.E]:
            var first = book[Item(0, k)]
            var constant = True
            for c in range(1, n_classes):
                if book[Item(c, k)] != first:
                    constant = False
                    break
            if constant:
                return BinaryComponent[Self.E](constant=Int64(first), n_features=n_features)
            var binary = nm.zeros[DType.int64](Shape(n_samples))
            for i in range(n_samples):
                binary[Item(i)] = Int64(book[Item(Int(codes[Item(i)]), k)])
            var component = clone(template)
            fit_component(component, X, binary)
            return BinaryComponent[Self.E](component^)

        var components = fit_components[BinaryComponent[Self.E]](fit_column, n_columns, workers)
        var warnings = _column_target_warnings(Self.kind.rank(y))
        self.classes_ = rebind_var[Self.ClassValues](Self.kind.classes(encoding))
        self.code_book_ = book^
        self.estimators_ = components^
        self.n_features_in_ = n_features
        self.feature_names_in_ = None
        self._encoding = rebind_var[Self.Domain](encoding^)
        self.fit_warnings = warnings^

    def _table_input(self, X: ColumnTable[Self.dtype]) raises -> Self.Input:
        if not self.__sklearn_is_fitted__():
            raise Error(_NOT_FITTED)
        if self.feature_names_in_ and X.schema().names != self.feature_names_in_.value():
            raise Error("ValueError: feature names must match the names and order used during fit")
        return X._numeric_input()

    def predict(self, X: ColumnTable[Self.dtype]) raises -> Self.Prediction:
        return self.predict(self._table_input(X))

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        """Euclidean nearest codeword, with the first class winning exact ties."""
        if not self._encoding:
            raise Error(_NOT_FITTED)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise Error("ValueError: X must be a nonempty two-dimensional array")
        var n_samples = X.shape[0]
        var scores = List[NDArray[DType.float64]]()
        for component in self.estimators_:
            var column: NDArray[DType.float64]
            if component.is_constant():
                component._check_constant_input(X)
                column = nm.full[DType.float64](Shape(n_samples), Float64(component.constant()))
            else:
                column = predict_binary[Self.E, rank_one=True](component.estimator(), rebind[Self.E.Input](X), n_samples)
            for i in range(n_samples):
                if not isfinite(column[Item(i)]):
                    raise Error("ValueError: component predictions contain NaN or infinity")
            scores.append(column^)
        # sklearn decodes with euclidean_distances(Y, code_book_, squared=True):
        # -2 Y.C^T, then += ||Y||^2, += ||C||^2, clipped at 0, first argmin.
        # The expanded form decides exact codeword ties the way the reference
        # usually rounds them (tree probabilities of 0, 0.5 and 1 tie often).
        var n_classes = Self.kind.count(rebind[Self.kind.Classes](self.classes_))
        var code_norms = List[Float64](capacity=n_classes)
        for c in range(n_classes):
            var norm: Float64 = 0.0
            for k in range(len(scores)):
                var bit = self.code_book_[Item(c, k)]
                norm += bit * bit
            code_norms.append(norm)
        var predicted = nm.zeros[DType.int64](Shape(n_samples))
        for i in range(n_samples):
            var score_norm: Float64 = 0.0
            for k in range(len(scores)):
                var value = scores[k][Item(i)]
                score_norm += value * value
            var best = inf[DType.float64]()
            var winner = 0
            for c in range(n_classes):
                var dot: Float64 = 0.0
                for k in range(len(scores)):
                    dot += scores[k][Item(i)] * self.code_book_[Item(c, k)]
                var distance = -2.0 * dot
                distance += score_norm
                distance += code_norms[c]
                if not isfinite(distance):
                    raise Error("ValueError: output-code distance overflow")
                distance = max(distance, 0.0)
                if distance < best:
                    best = distance
                    winner = c
            predicted[Item(i)] = Int64(winner)
        return Self.kind.decode(rebind[Self.kind.Encoding](self._encoding.value()), predicted)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        var predicted = self.predict(X)
        return Self.kind.accuracy(self._flat_target(y), predicted, sample_weight)

    def score(
        self, X: ColumnTable[Self.dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self.score(self._table_input(X), y, sample_weight)
