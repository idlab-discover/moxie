# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense bootstrap aggregation over typed classification estimators."""

from std.iter import downcast
from std.math import inf, isnan

import numojo as nm
from std.math import log
from numojo import Item, NDArray, Shape, Strides

from moxie.utils.multiclass import (
    NumericEncoding,
    StringEncoding,
    StringTarget,
    encode_column,
)
from moxie.utils._random import RandomState
from moxie.base import (
    ClassifierClasses,
    ClassifierMixin,
    DecisionFunction,
    LogProbabilityPredictor,
    NumericClassifierClasses,
    ProbabilityAvailability,
    ProbabilityPredictor,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.compose import ColumnTable
from moxie.metrics import accuracy_score
from moxie.model_selection import select_rows
from moxie.tree import DecisionTreeClassifier, ExtraTreeClassifier
from moxie.utils.validation import FittedState, check_is_fitted

from ._aggregation import ForestAggregator, argmax_rows
from ._bagging import (
    _BaggingDraws,
    _FeatureCount,
    _prepare_bagging_draws,
    _bagging_seeds,
    _fit_weighted_bagging_member,
    _select_features,
    _validate_bagging_X,
)
from ._base import ProbabilisticEnsemble
from ._engine_api import SeededEstimator
from ._gb import _boosting_weights_view, _named_boosting_input
from ._hist_gradient_boosting.losses import _log1pexp
from ._plumbing import (
    additional_estimators,
    next_estimator_seed,
    validate_alignment,
    validate_oob,
    warn,
)
from ._records import ClassAlignment, Indices, SampleSelection, Values
from ._sampling import MaxSamples, unsampled_rows

comptime _Classifier = ClassifierMixin & Copyable & Deinitable
comptime _Float32 = NDArray[DType.float32]


def _dense_response[T: Movable & Deinitable](var response: T) raises -> Values:
    comptime if T == Values:
        return rebind_var[Values](response^)
    elif T == _Float32:
        return rebind_var[_Float32](response^).astype[DType.float64]()
    elif T == List[Values]:
        var outputs = rebind_var[List[Values]](response^)
        if len(outputs) != 1:
            raise Error(
                "ValueError: expected a single member probability matrix"
            )
        return outputs.pop()
    else:
        raise Error("TypeError: incompatible member response type")


def _add_log_probabilities(a: Float64, b: Float64) -> Float64:
    if a == b:
        return a + log(Float64(2))
    if isnan(a) or isnan(b):
        return a + b
    var high = max(a, b)
    return high + _log1pexp(min(a, b) - high)


@fieldwise_init
struct BaggingClassifierParams[E: _Classifier](Copyable, Movable):
    var estimator: Self.E
    var n_estimators: Int
    var max_samples: MaxSamples
    var max_features: _FeatureCount
    var bootstrap: Bool
    var bootstrap_features: Bool
    var oob_score: Bool
    var warm_start: Bool
    var n_jobs: Optional[Int]
    var random_state: Optional[Int]
    var verbose: Int


struct BaggingClassifier[
    feature_dtype: DType = DType.float64,
    label_dtype: DType = DType.float64,
    string_labels: Bool = False,
    E: _Classifier = DecisionTreeClassifier[
        label_dtype, string_labels, feature_dtype
    ],
](
    ClassifierClasses,
    Copyable,
    DecisionFunction where conforms_to(E, DecisionFunction),
    LogProbabilityPredictor,
    NumericClassifierClasses where not string_labels,
    ProbabilisticEnsemble,
    Sized,
    WeightedSupervisedEstimator,
):
    """Fit independent classifiers on draws of rows and features and aggregate their votes.
    """

    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = StringTarget if Self.string_labels else NDArray[
        Self.label_dtype
    ]
    comptime Prediction = Self.Target
    comptime ClassLabelDType = Self.label_dtype
    comptime Probabilities = Values
    comptime Decision = Values
    comptime SampleWeight = Values
    comptime Params = BaggingClassifierParams[Self.E]
    comptime _Tree = DecisionTreeClassifier[
        Self.label_dtype, Self.string_labels, Self.feature_dtype
    ]
    comptime _ExtraTree = ExtraTreeClassifier[
        Self.label_dtype, Self.string_labels, Self.feature_dtype
    ]
    comptime _Encoding = StringEncoding if Self.string_labels else NumericEncoding[
        Self.label_dtype
    ]

    var _params: Self.Params
    var _state: FittedState
    var _draws: Optional[_BaggingDraws]
    var _all_columns: List[Bool]
    var _encoding: Optional[Self._Encoding]
    var n_classes_: Int
    var estimator_: Optional[Self.E]
    var estimators_: List[Self.E]
    var estimators_features_: List[Indices]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var oob_decision_function_: Optional[Values]
    var oob_score_: Optional[Float64]
    var warnings_: List[String]

    def __init__(
        out self,
        estimator: Self.E,
        n_estimators: Int = 10,
        *,
        max_samples: MaxSamples = NoneType(),
        max_features: _FeatureCount = 1.0,
        bootstrap: Bool = True,
        bootstrap_features: Bool = False,
        oob_score: Bool = False,
        warm_start: Bool = False,
        n_jobs: Optional[Int] = None,
        random_state: Optional[Int] = None,
        verbose: Int = 0,
    ) raises:
        self = Self(
            Self.Params(
                estimator.copy(),
                n_estimators,
                max_samples,
                max_features,
                bootstrap,
                bootstrap_features,
                oob_score,
                warm_start,
                n_jobs,
                random_state,
                verbose,
            )
        )

    def __init__(
        out self,
        estimator: NoneType = None,
        n_estimators: Int = 10,
        *,
        max_samples: MaxSamples = NoneType(),
        max_features: _FeatureCount = 1.0,
        bootstrap: Bool = True,
        bootstrap_features: Bool = False,
        oob_score: Bool = False,
        warm_start: Bool = False,
        n_jobs: Optional[Int] = None,
        random_state: Optional[Int] = None,
        verbose: Int = 0,
    ) raises where Self.E == Self._Tree:
        self = Self(
            rebind_var[Self.E](Self._Tree()),
            n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            bootstrap=bootstrap,
            bootstrap_features=bootstrap_features,
            oob_score=oob_score,
            warm_start=warm_start,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )

    def __init__(out self, var params: Self.Params) raises:
        comptime assert Self.feature_dtype in (DType.float32, DType.float64)
        comptime assert (
            Self.E.Input == Self.Input
        ), "member features must match bagging features"
        comptime assert (
            Self.E.Target == Self.Target and Self.E.Prediction == Self.Target
        ), "member target and prediction types must match the bagger"
        params.estimator = clone(params.estimator)
        self._params = params^
        self._state = FittedState()
        self._draws = None
        self._all_columns = []
        self._encoding = None
        self.n_classes_ = 0
        self.estimator_ = None
        self.estimators_ = []
        self.estimators_features_ = []
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.oob_decision_function_ = None
        self.oob_score_ = None
        self.warnings_ = []

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var params = self._params.copy()
        if deep:
            _ = params.estimator.set_params(
                params.estimator.get_params(deep=True)
            )
        return params^

    def set_params[
        origin: MutOrigin, params_origin: ImmOrigin
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[
        self
    ] Self:
        var config = params.copy()
        config.estimator = clone(params.estimator)
        self._params = config^
        return self

    def set_params[
        origin: MutOrigin
    ](
        ref[origin] self,
        *,
        estimator: Optional[Self.E] = None,
        n_estimators: Optional[Int] = None,
        max_samples: Optional[MaxSamples] = None,
        max_features: Optional[_FeatureCount] = None,
        bootstrap: Optional[Bool] = None,
        bootstrap_features: Optional[Bool] = None,
        oob_score: Optional[Bool] = None,
        warm_start: Optional[Bool] = None,
        n_jobs: Optional[Optional[Int]] = None,
        random_state: Optional[Optional[Int]] = None,
        verbose: Optional[Int] = None,
    ) raises -> ref[self] Self:
        if estimator:
            self._params.estimator = clone(estimator.value())
        self._params.n_estimators = n_estimators.or_else(
            self._params.n_estimators
        )
        self._params.max_samples = max_samples.or_else(self._params.max_samples)
        self._params.max_features = max_features.or_else(
            self._params.max_features
        )
        self._params.bootstrap = bootstrap.or_else(self._params.bootstrap)
        self._params.bootstrap_features = bootstrap_features.or_else(
            self._params.bootstrap_features
        )
        self._params.oob_score = oob_score.or_else(self._params.oob_score)
        self._params.warm_start = warm_start.or_else(self._params.warm_start)
        self._params.n_jobs = n_jobs.or_else(self._params.n_jobs)
        self._params.random_state = random_state.or_else(
            self._params.random_state
        )
        self._params.verbose = verbose.or_else(self._params.verbose)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def __len__(self) -> Int:
        return len(self.estimators_)

    def __getitem__(
        ref self, index: Int
    ) raises -> ref[self.estimators_[0]] Self.E:
        var at = index + len(self) if index < 0 else index
        if at < 0 or at >= len(self):
            raise Error("IndexError: ensemble member index out of range")
        return self.estimators_[at]

    def estimators_samples_(self) raises -> List[Indices]:
        check_is_fitted(self)
        return self._draws.value().samples()

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, y, None, None, None)
        return self

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](
            X, y, _boosting_weights_view(sample_weight), None, None
        )
        return self

    def fit[
        origin: MutOrigin
    ](
        ref[origin] self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Values],
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, y, sample_weight, None, None)
        return self

    def fit[
        origin: MutOrigin
    ](
        ref[origin] self,
        X: ColumnTable[Self.feature_dtype],
        y: Self.Target,
        sample_weight: Optional[Values] = None,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](
            X._numeric_input(),
            y,
            sample_weight,
            X.schema().names.copy(),
            None,
        )
        return self

    def fit[
        origin: MutOrigin
    ](
        ref[origin] self,
        X: ColumnTable[Self.feature_dtype],
        y: Self.Target,
        *,
        sample_weight: Values,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight))

    def fit_with_random_state[
        origin: MutOrigin
    ](
        ref[origin] self,
        X: Self.Input,
        y: Self.Target,
        mut rng: RandomState,
        sample_weight: Optional[Values] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y, sample_weight, None, Pointer(to=rng))
        return self

    @staticmethod
    def _encode(y: Self.Target) raises -> Self._Encoding:
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            if labels.columns() != 1:
                raise Error(
                    "ValueError: BaggingClassifier requires a single"
                    " classification target"
                )
            return rebind_var[Self._Encoding](encode_column(labels))
        else:
            ref labels = rebind[NDArray[Self.label_dtype]](y)
            if labels.ndim != 1 and (labels.ndim != 2 or labels.shape[1] != 1):
                raise Error(
                    "ValueError: BaggingClassifier requires a single"
                    " classification target"
                )
            return rebind_var[Self._Encoding](encode_column(labels))

    @staticmethod
    def _codes(encoding: Self._Encoding, labels: Self.Target) raises -> Indices:
        comptime if Self.string_labels:
            return rebind[StringEncoding](encoding).encode(
                rebind[StringTarget](labels)
            )
        else:
            return rebind[NumericEncoding[Self.label_dtype]](encoding).encode(
                rebind[NDArray[Self.label_dtype]](labels)
            )

    @staticmethod
    def _decode(encoding: Self._Encoding, codes: Indices) raises -> Self.Target:
        comptime if Self.string_labels:
            return rebind_var[Self.Target](
                rebind[StringEncoding](encoding).decode(codes)
            )
        else:
            return rebind_var[Self.Target](
                rebind[NumericEncoding[Self.label_dtype]](encoding).decode(
                    codes
                )
            )

    @staticmethod
    def _classes(encoding: Self._Encoding) -> Self.Target:
        comptime if Self.string_labels:
            return rebind_var[Self.Target](
                StringTarget(rebind[StringEncoding](encoding).classes)
            )
        else:
            return rebind_var[Self.Target](
                rebind[NumericEncoding[Self.label_dtype]](
                    encoding
                ).classes.copy()
            )

    def classes_(self) raises -> Self.Target:
        check_is_fitted(self)
        return Self._classes(self._encoding.value())

    def get_classes(self) raises -> Self.Target:
        return self.classes_()

    @staticmethod
    def _seed_member(mut member: Self.E, mut rng: RandomState) raises:
        comptime if Self.E == Self._Tree or Self.E == Self._ExtraTree:
            var params = member.get_params(deep=False)
            rebind[Self._Tree.Params](
                params
            ).random_state = next_estimator_seed(rng)
            _ = member.set_params(params)
        elif conforms_to(Self.E, SeededEstimator):
            member.set_random_states(rng)

    @staticmethod
    def _fit_member(
        mut member: Self.E,
        X: Self.Input,
        target: Self.Target,
        sample: SampleSelection,
        use_all: Bool,
    ) raises:
        if _fit_weighted_bagging_member(
            member, X, rebind[Self.E.Target](target), sample, use_all
        ):
            return
        var rows = sample.rows.view_with_layout(
            sample.rows.shape, sample.rows.strides, sample.rows.offset
        )
        var features = select_rows(
            X, sample.rows
        ) if use_all else _select_features(X, sample.features, rows^)
        comptime if Self.string_labels:
            var labels = StringTarget(
                select_rows(rebind[StringTarget](target).values(), sample.rows)
            )
            _ = member.fit(
                rebind[Self.E.Input](features), rebind[Self.E.Target](labels)
            )
        else:
            var labels = select_rows(
                rebind[NDArray[Self.label_dtype]](target), sample.rows
            )
            _ = member.fit(
                rebind[Self.E.Input](features), rebind[Self.E.Target](labels)
            )

    def _fit[
        rng_origin: MutOrigin
    ](
        mut self,
        X: Self.Input,
        y: Self.Target,
        weights: Optional[Values],
        names: Optional[List[String]],
        stream: Optional[Pointer[RandomState, rng_origin]],
    ) raises:
        _validate_bagging_X(X)
        var encoding = Self._encode(y)
        var codes: Indices
        var classes: Int
        comptime if Self.string_labels:
            ref index = rebind[StringEncoding](encoding).index
            codes = index.inverse.view_with_layout(
                index.inverse.shape,
                index.inverse.strides,
                index.inverse.offset,
            )
            classes = index.counts.size
        else:
            ref index = rebind[NumericEncoding[Self.label_dtype]](
                encoding
            ).index
            codes = index.inverse.view_with_layout(
                index.inverse.shape,
                index.inverse.strides,
                index.inverse.offset,
            )
            classes = index.counts.size
        var n = X.shape[0]
        var width = X.shape[1]
        var next_state = FittedState()
        next_state.record_fit(n, width, n_targets=codes.size)
        ref p = self._params
        if p.oob_score:
            validate_oob(p.bootstrap, p.warm_start, bagging=True)
        var warnings = List[String]()
        var draws = _prepare_bagging_draws(
            p.max_samples,
            p.max_features,
            p.bootstrap,
            p.bootstrap_features,
            p.n_jobs,
            p.verbose,
            n,
            width,
            weights,
            "BaggingClassifier",
            warnings,
        )

        var prior = len(self) if p.warm_start else 0
        if prior > 0:
            self._state.check_features(width)
            if classes != self.n_classes_:
                raise Error("ValueError: warm start requires the same classes")
            var previous = Self._codes(encoding, self.classes_())
            for c in range(classes):
                if previous[Item(c)] != Int64(c):
                    raise Error(
                        "ValueError: warm start requires the same classes"
                    )
            if (
                Bool(names)
                and Bool(self.feature_names_in_)
                and self.feature_names_in_.value() != names.value()
            ):
                raise Error(
                    "ValueError: feature names must match the names and order"
                    " used during fit"
                )
        var count = additional_estimators(p.n_estimators, prior, p.warm_start)
        if count == 0:
            warn(
                warnings,
                (
                    "UserWarning: Warm-start fitting without increasing"
                    " n_estimators does not fit new trees."
                ),
            )
            self.warnings_ = warnings^
            return

        draws.seeds = _bagging_seeds(stream, p.random_state, prior, count)
        var members = List[Self.E](capacity=count)
        var features = List[Indices](capacity=count)
        var use_all = (
            not draws.plan.bootstrap_features
            and draws.plan.max_features == width
        )
        var target = Self._decode(encoding, codes)
        for i in range(count):
            if p.verbose > 1:
                print(
                    t"Building estimator {i + 1} of {count} for this parallel"
                    t" run (total {count})..."
                )
            var member = clone(p.estimator)
            var rng = RandomState(draws.seeds[i])
            Self._seed_member(member, rng)
            var selection = draws.selection(i)
            Self._fit_member(member, X, target, selection, use_all)
            members.append(member^)
            features.append(selection.features.copy())

        var decisions: Optional[Values] = None
        var score: Optional[Float64] = None
        if p.oob_score:
            var sums = nm.zeros[DType.float64](Shape(n, classes))
            for i in range(count):
                var sample = draws.selection(i)
                var rows = unsampled_rows(sample.multiplicities)
                if rows.size > 0:
                    var subset = _select_features(
                        X,
                        features[i],
                        rows.view_with_layout(
                            rows.shape, rows.strides, rows.offset
                        ),
                    )
                    Self._accumulate[False](
                        members[i], subset, encoding, rows^, sums
                    )
            var prediction = argmax_rows(sums)
            score = accuracy_score(codes, prediction)
            var missing = False
            for row in range(n):
                var total: Float64 = 0
                for c in range(classes):
                    total += sums[Item(row, c)]
                missing = missing or total == 0
                for c in range(classes):
                    sums[Item(row, c)] = sums[Item(row, c)] / total
            if missing:
                warn(
                    warnings,
                    (
                        "UserWarning: Some inputs do not have OOB scores. "
                        "This probably means too few estimators were used "
                        "to compute any reliable oob estimates."
                    ),
                )
            decisions = sums^

        var template = clone(p.estimator)
        # Persist the class domain without retaining the training-row label index.
        var class_domain = Self._encode(Self._classes(encoding))
        if prior == 0:
            self.estimators_ = []
            self.estimators_features_ = []
            self._all_columns = []
        for _ in range(count):
            self._all_columns.append(use_all)
        self.estimators_.extend(members^)
        self.estimators_features_.extend(features^)
        self.estimator_ = template^
        self._draws = draws^
        self._encoding = class_domain^
        self._state = next_state^
        self.n_classes_ = classes
        self.n_features_in_ = width
        self.feature_names_in_ = names.copy()
        self.oob_decision_function_ = decisions^
        self.oob_score_ = score
        self.warnings_ = warnings^

    @staticmethod
    def _member_classes(member: Self.E) raises -> Self.Target:
        comptime if Self.E == Self._Tree:
            return Self._tree_classes(rebind[Self._Tree](member).classes_[0])
        elif Self.E == Self._ExtraTree:
            return Self._tree_classes(
                rebind[Self._ExtraTree](member).classes_[0]
            )
        elif conforms_to(Self.E, ClassifierClasses):
            return rebind_var[Self.Target](member.get_classes())
        else:
            raise Error(
                "TypeError: probability members must expose ordered classes via"
                " ClassifierClasses"
            )

    @staticmethod
    def _tree_classes(labels: Self._Tree.ClassLabels) raises -> Self.Target:
        comptime if Self.string_labels:
            return rebind_var[Self.Target](
                StringTarget(rebind[List[String]](labels))
            )
        else:
            return rebind_var[Self.Target](
                rebind[NDArray[Self.label_dtype]](labels).copy()
            )

    @staticmethod
    def _accumulate[
        logarithmic: Bool
    ](
        member: Self.E,
        input: Self.Input,
        encoding: Self._Encoding,
        rows: Optional[Indices],
        mut sums: Values,
    ) raises:
        var n = input.shape[0]
        ref input_view = rebind[Self.E.Input](input)
        var use_probabilities = conforms_to(Self.E, ProbabilityPredictor)
        comptime if conforms_to(Self.E, ProbabilityAvailability):
            use_probabilities = member.has_predict_proba()
        comptime if conforms_to(Self.E, ProbabilityPredictor):
            if use_probabilities:
                comptime Response = downcast[
                    Self.E.Probabilities, Movable & Deinitable
                ]
                var response: Response
                comptime if logarithmic and conforms_to(
                    Self.E, LogProbabilityPredictor
                ):
                    response = rebind_var[Response](
                        member.predict_log_proba(input_view)
                    )
                else:
                    response = rebind_var[Response](
                        member.predict_proba(input_view)
                    )
                var probabilities = _dense_response(response^)
                var mapping = ClassAlignment(
                    Self._codes(encoding, Self._member_classes(member)),
                    sums.shape[1],
                )
                if probabilities.ndim != 2 or probabilities.shape[0] != n:
                    raise Error("ValueError: invalid member probability shape")
                validate_alignment(mapping, probabilities.shape[1])
                for i in range(n):
                    var row = Int(rows.value()[Item(i)]) if rows else i
                    for c in range(probabilities.shape[1]):
                        var column = Int(mapping.columns[Item(c)])
                        var value = probabilities[Item(i, c)]
                        comptime if logarithmic:
                            sums[Item(row, column)] = _add_log_probabilities(
                                sums[Item(row, column)], value
                            )
                        else:
                            sums[Item(row, column)] = (
                                sums[Item(row, column)] + value
                            )
                return
        var prediction = rebind_var[Self.Target](member.predict(input_view))
        var codes = Self._codes(encoding, prediction)
        if codes.size != n:
            raise Error("ValueError: expected one member prediction per row")
        for i in range(n):
            var row = Int(rows.value()[Item(i)]) if rows else i
            var column = Int(codes[Item(i)])
            comptime if logarithmic:
                sums[Item(row, column)] = _add_log_probabilities(
                    sums[Item(row, column)], 0
                )
            else:
                sums[Item(row, column)] = sums[Item(row, column)] + 1

    def _member_input(self, X: Self.Input, i: Int) raises -> Self.Input:
        if self._all_columns[i]:
            return X.view_with_layout(X.shape, X.strides, X.offset)
        return _select_features(X, self.estimators_features_[i])

    def _check_input(self, X: Self.Input) raises:
        check_is_fitted(self)
        _validate_bagging_X(X)
        self._state.check_features(X.shape[1])

    def _probabilities[logarithmic: Bool](self, X: Self.Input) raises -> Values:
        self._check_input(X)
        var result = nm.zeros[DType.float64](Shape(X.shape[0], self.n_classes_))
        comptime if logarithmic:
            for i in range(result.size):
                result.unsafe_set(i, -inf[DType.float64]())
        for i in range(len(self)):
            var features = self._member_input(X, i)
            Self._accumulate[logarithmic](
                self.estimators_[i],
                features,
                self._encoding.value(),
                None,
                result,
            )
        var count = Float64(len(self))
        comptime if logarithmic:
            var log_count = log(count)
            for i in range(result.size):
                result.unsafe_set(i, result.unsafe_get(i) - log_count)
        else:
            for i in range(result.size):
                result.unsafe_set(i, result.unsafe_get(i) / count)
        return result^

    def predict_proba(self, X: Self.Input) raises -> Values:
        return self._probabilities[False](X)

    def predict_log_proba(self, X: Self.Input) raises -> Values:
        comptime if conforms_to(Self.E, LogProbabilityPredictor):
            return self._probabilities[True](X)
        else:
            var result = self.predict_proba(X)
            for i in range(result.size):
                result.unsafe_set(i, log(result.unsafe_get(i)))
            return result^

    def predict(self, X: Self.Input) raises -> Self.Target:
        var codes = argmax_rows(self.predict_proba(X))
        return Self._decode(self._encoding.value(), codes)

    def _member_decision(
        self, X: Self.Input, i: Int
    ) raises -> Values where conforms_to(Self.E, DecisionFunction):
        var features = self._member_input(X, i)
        comptime Response = downcast[Self.E.Decision, Movable & Deinitable]
        var response = rebind_var[Response](
            self.estimators_[i].decision_function(
                rebind[Self.E.Input](features)
            )
        )
        var decision = _dense_response(response^)
        if (decision.ndim != 1 and decision.ndim != 2) or decision.shape[
            0
        ] != X.shape[0]:
            raise Error("ValueError: invalid member decision shape")
        return decision^

    def decision_function(
        self, X: Self.Input
    ) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        self._check_input(X)
        var first = self._member_decision(X, 0)
        var rows = X.shape[0]
        var columns = 1 if first.ndim == 1 else first.shape[1]
        var sums = nm.zeros[DType.float64](Shape(rows, columns))
        var aggregator = ForestAggregator()
        aggregator.add_regression(first, 1, sums)
        for i in range(1, len(self)):
            var decision = self._member_decision(X, i)
            if decision.shape != first.shape:
                raise Error("ValueError: member decision shapes must agree")
            aggregator.add_regression(decision, 1, sums)
        var count = Float64(len(self))
        for i in range(sums.size):
            sums.unsafe_set(i, sums.unsafe_get(i) / count)
        if first.ndim == 1:
            return sums.view_with_layout(Shape(rows), Strides(1), sums.offset)
        return sums^

    @staticmethod
    def _accuracy(
        y: Self.Target,
        prediction: Self.Prediction,
        sample_weight: Optional[Values],
    ) raises -> Float64:
        comptime if Self.string_labels:
            return accuracy_score(
                rebind[StringTarget](y),
                rebind[StringTarget](prediction),
                sample_weight=sample_weight,
            )
        else:
            return accuracy_score(
                rebind[NDArray[Self.label_dtype]](y),
                rebind[NDArray[Self.label_dtype]](prediction),
                sample_weight=sample_weight,
            )

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Values] = None,
    ) raises -> Float64:
        return Self._accuracy(y, self.predict(X), sample_weight)

    def _named_input(
        self, X: ColumnTable[Self.feature_dtype]
    ) raises -> Self.Input:
        check_is_fitted(self)
        return _named_boosting_input(X, self.feature_names_in_)

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Target:
        return self.predict(self._named_input(X))

    def predict_proba(
        self, X: ColumnTable[Self.feature_dtype]
    ) raises -> Values:
        return self.predict_proba(self._named_input(X))

    def predict_log_proba(
        self, X: ColumnTable[Self.feature_dtype]
    ) raises -> Values:
        return self.predict_log_proba(self._named_input(X))

    def decision_function(
        self, X: ColumnTable[Self.feature_dtype]
    ) raises -> Self.Decision where conforms_to(Self.E, DecisionFunction):
        return self.decision_function(self._named_input(X))

    def score(
        self,
        X: ColumnTable[Self.feature_dtype],
        y: Self.Target,
        sample_weight: Optional[Values] = None,
    ) raises -> Float64:
        return Self._accuracy(y, self.predict(X), sample_weight)
