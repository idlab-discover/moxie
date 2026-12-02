# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense voting over statically typed native estimators."""

from std.utils import Variant
from std.math import isnan
from std.time import perf_counter_ns

import numojo as nm
from numojo import Item, NDArray, Shape

from moxie.utils.multiclass import StringTarget, encode_column
from moxie.base import (
    ClassifierClasses,
    ClassifierMixin,
    FitTransformer,
    NumericClassifierClasses,
    ProbabilityAvailability,
    ProbabilityPredictor,
    RegressorMixin,
    TransformerMixin,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.ensemble._plumbing import validate_names
from moxie.metrics import accuracy_score, r2_score
from moxie.utils.validation import FittedState


def _voting_members(
    count: Int,
    names: List[String],
    dropped: List[String],
    weights: Optional[List[Float64]],
    n_jobs: Optional[Int],
    reserved: List[String],
) raises -> List[Bool]:
    if len(names) != count:
        raise Error("ValueError: one name is required per estimator")
    if weights:
        ref values = weights.value()
        if len(values) != count:
            raise Error("ValueError: one weight is required per estimator")
    if n_jobs.or_else(1) == 0:
        raise Error("ValueError: n_jobs cannot be zero")
    var active = List[Bool](capacity=count)
    for name in names:
        active.append(name not in dropped)
    for name in dropped:
        if name not in names:
            raise Error(t"ValueError: unknown dropped estimator {name}")
    validate_names(names, active, reserved)
    return active^


@fieldwise_init
struct VotingRegressorParams[*Es: RegressorMixin & Copyable & Deinitable](
    Copyable, Movable
):
    var names: List[String]
    var estimators: Tuple[*Self.Es]
    var weights: Optional[List[Float64]]
    var dropped: List[String]
    var n_jobs: Optional[Int]
    var verbose: Bool


struct VotingRegressor[dtype: DType, *Es: RegressorMixin & Copyable & Deinitable](
    RegressorMixin, TransformerMixin, FitTransformer, WeightedSupervisedEstimator,
    Copyable,
):
    """Fit independent clones of the named regressors and average predictions."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[DType.float64]
    comptime Prediction = Self.Target
    comptime Transformed = Self.Target
    comptime SampleWeight = Self.Target
    comptime Members = Tuple[*Self.Es]
    comptime Params = VotingRegressorParams[*Self.Es]

    var _params: Self.Params
    var _fitted: Optional[Self.Members]
    var _fitted_names: List[String]
    var _active: List[Bool]
    var _state: FittedState

    def __init__(
        out self,
        var names: List[String],
        var estimators: Self.Members,
        *,
        var weights: Optional[List[Float64]] = None,
        var dropped: List[String] = [],
        n_jobs: Optional[Int] = None,
        verbose: Bool = False,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime for i in range(len(Self.Es)):
            comptime Member = Self.Es[i]
            comptime assert Member.Input == Self.Input, "VotingRegressor members must share the feature dtype"
            comptime assert Member.Target == Self.Target, "VotingRegressor members must accept Float64 targets"
            comptime assert Member.Prediction == Self.Prediction, "VotingRegressor members must predict Float64 values"
            estimators[i] = clone(estimators[i])
        self._params = Self.Params(names^, estimators^, weights^, dropped^, n_jobs, verbose)
        self._fitted = None
        self._fitted_names = []
        self._active = []
        self._state = FittedState()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var params = self._params.copy()
        if deep:
            comptime for i in range(len(Self.Es)):
                var member = params.estimators[i].get_params(deep=True)
                _ = params.estimators[i].set_params(member)
        return params^

    def set_params[
        origin: MutOrigin, params_origin: ImmOrigin,
    ](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        var config = params.copy()
        comptime for i in range(len(Self.Es)):
            config.estimators[i] = clone(config.estimators[i])
        self._params = config^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self._params.names.copy(),
            self._params.estimators.copy(),
            weights=self._params.weights.copy(),
            dropped=self._params.dropped.copy(),
            n_jobs=self._params.n_jobs,
            verbose=self._params.verbose,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def n_features_in_(self) raises -> Int:
        if not self._state.n_features_in_:
            raise Error("NotFittedError: call fit before inspection")
        return self._state.n_features_in_.value()

    def _active_members(self) raises -> List[Bool]:
        return _voting_members(
            len(Self.Es), self._params.names, self._params.dropped,
            self._params.weights, self._params.n_jobs,
            ["estimators", "names", "weights", "dropped", "n_jobs", "verbose"],
        )

    def _fit[weight_origin: ImmOrigin](
        mut self, X: Self.Input, y: Self.Target,
        weights: Optional[Pointer[Self.SampleWeight, weight_origin]],
    ) raises:
        if y.ndim == 2 and y.shape[1] == 1:
            self._fit(X, y.reshape(Shape(y.shape[0])), weights)
            return
        var active = self._active_members()
        if X.ndim != 2 or y.ndim != 1:
            raise Error("ValueError: expected rank-2 features and a rank-1 target")
        var state = FittedState()
        state.record_fit(X.shape[0], X.shape[1], n_targets=y.shape[0])
        if weights:
            ref sample_weight = weights.value()[]
            if sample_weight.ndim != 1 or sample_weight.size != y.size:
                raise Error("ValueError: expected one sample weight per row")
        var members = self._params.estimators.copy()
        comptime for i in range(len(Self.Es)):
            if active[i]:
                members[i] = clone(self._params.estimators[i])
                var started = perf_counter_ns() if self._params.verbose else 0
                comptime Member = Self.Es[i]
                if weights:
                    ref sample_weight = weights.value()[]
                    comptime if conforms_to(Member, WeightedSupervisedEstimator):
                        comptime if Member.SampleWeight == Self.SampleWeight:
                            _ = members[i].fit(
                                rebind[Member.Input](X), rebind[Member.Target](y),
                                sample_weight=rebind[Member.SampleWeight](sample_weight),
                            )
                        else:
                            raise Error("TypeError: voting member has an incompatible sample_weight type")
                    else:
                        raise Error("TypeError: voting member does not support sample_weight")
                else:
                    _ = members[i].fit(rebind[Member.Input](X), rebind[Member.Target](y))
                if self._params.verbose:
                    var elapsed = Float64(perf_counter_ns() - started) / 1e9
                    print(t"[Voting] ({i + 1} of {len(Self.Es)}) Processing {self._params.names[i]}, total={elapsed}s")
        self._fitted = members^
        self._fitted_names = self._params.names.copy()
        self._active = active^
        self._state = state^

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit[ImmStaticOrigin](X, y, None)
        return self

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit[sample_weight_origin](X, y, Pointer(to=sample_weight))
        return self

    def named_estimators_[index: Int](self, name: String) raises -> Optional[Self.Es[index]]:
        """Inspect a fitted slot by name and compile-time tuple index."""
        if not self._fitted:
            raise Error("NotFittedError: call fit before inspection")
        if self._fitted_names[index] != name:
            raise Error("ValueError: name does not match the estimator slot")
        return self.estimators_[index]()

    def estimators_[index: Int](self) raises -> Optional[Self.Es[index]]:
        """Return an owned fitted member or None for a dropped slot."""
        if not self._fitted:
            raise Error("NotFittedError: call fit before inspection")
        ref members = self._fitted.value()
        if not self._active[index]:
            return None
        return members[index].copy()

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        var width = self.n_features_in_()
        if input_features:
            ref features = input_features.value()
            if len(features) != width:
                raise Error("ValueError: input_features length differs from fit")
        var names = List[String]()
        for i in range(len(self._fitted_names)):
            if self._active[i]:
                names.append(String(t"votingregressor_{self._fitted_names[i]}"))
        return names^

    def _collect[transform: Bool](self, X: Self.Input) raises -> Self.Target:
        if not self._fitted:
            raise Error("NotFittedError: call fit before inference")
        ref members = self._fitted.value()
        if X.ndim != 2:
            raise Error("ValueError: expected rank-2 features")
        self._state.check_features(X.shape[1])
        var rows = X.shape[0]
        var active_count = 0
        var result: Self.Target
        comptime if transform:
            for active in self._active:
                active_count += Int(active)
            result = nm.zeros[DType.float64](Shape(rows, active_count))
        else:
            result = nm.zeros[DType.float64](Shape(rows))
        var output_column = 0
        var total: Float64 = 0
        comptime for i in range(len(Self.Es)):
            if self._active[i]:
                comptime Member = Self.Es[i]
                var response = rebind_var[Self.Prediction](
                    members[i].predict(rebind[Member.Input](X))
                )
                if response.ndim != 1 or response.size != rows:
                    raise Error("ValueError: voting member must predict one value per row")
                comptime if transform:
                    for row in range(rows):
                        result.unsafe_set(row * active_count + output_column, response.item(row))
                    output_column += 1
                else:
                    var weight: Float64 = 1
                    if self._params.weights:
                        ref weights = self._params.weights.value()
                        if len(weights) != len(Self.Es):
                            raise Error("ValueError: one weight is required per estimator")
                        weight = weights[i]
                    total += weight
                    for row in range(rows):
                        result.unsafe_set(row, result.unsafe_get(row) + response.item(row) * weight)
        comptime if not transform:
            if total == 0:
                raise Error("ZeroDivisionError: weights sum to zero")
            for row in range(rows):
                result.unsafe_set(row, result.unsafe_get(row) / total)
        return result^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self._collect[False](X)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        return self._collect[True](X)

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        if not y:
            raise Error("ValueError: VotingRegressor requires a target")
        _ = self.fit(X, y.value())
        return self.transform(X)

    def fit_transform(
        mut self, X: Self.Input, y: Self.Target, *, sample_weight: Self.SampleWeight,
    ) raises -> Self.Transformed:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def score(
        self, X: Self.Input, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight=sample_weight)


comptime _ClassCodes = NDArray[DType.int64]
comptime _VotingValues = NDArray[DType.float64]
comptime _VotingFloat32 = NDArray[DType.float32]


def _fit_voting_classifier[
    Member: ClassifierMixin, weight_origin: ImmOrigin
](
    mut member: Member,
    X: Member.Input,
    y: Member.Target,
    weights: Optional[Pointer[_VotingValues, weight_origin]],
) raises:
    if weights:
        var pointer = weights.value()
        comptime if conforms_to(Member, WeightedSupervisedEstimator):
            comptime if Member.SampleWeight == _VotingValues:
                _ = member.fit(
                    X, y, sample_weight=rebind[Member.SampleWeight](pointer[])
                )
            else:
                raise Error(
                    "TypeError: voting member has an incompatible sample_weight"
                    " type"
                )
        else:
            raise Error(
                "TypeError: voting member does not support sample_weight"
            )
    else:
        _ = member.fit(X, y)


def _member_probabilities[
    Member: ClassifierMixin
](member: Member, X: Member.Input,) raises -> _VotingValues:
    comptime if conforms_to(Member, ProbabilityPredictor):
        comptime if Member.Probabilities == _VotingValues:
            return rebind_var[_VotingValues](member.predict_proba(X))
        elif Member.Probabilities == _VotingFloat32:
            var probabilities = rebind_var[_VotingFloat32](
                member.predict_proba(X)
            )
            return probabilities.astype[DType.float64]()
        elif Member.Probabilities == List[_VotingValues]:
            # DecisionTreeClassifier uses a list even for single-output fits.
            var outputs = rebind_var[List[_VotingValues]](
                member.predict_proba(X)
            )
            if len(outputs) != 1:
                raise Error(
                    "ValueError: expected single-output voting probabilities"
                )
            return outputs.pop()
        else:
            raise Error("TypeError: incompatible voting probability type")
    else:
        raise Error(
            "AttributeError: soft voting requires predict_proba on every active"
            " member"
        )


def _argmax_replaces(candidate: Float64, best: Float64) -> Bool:
    # NumPy argmax selects the first NaN, or the first maximum when there are none.
    return candidate > best or (isnan(candidate) and not isnan(best))


@fieldwise_init
struct VotingClassifierParams[*Es: ClassifierMixin & Copyable & Deinitable](
    Copyable, Movable
):
    var names: List[String]
    var estimators: Tuple[*Self.Es]
    var voting: String
    var weights: Optional[List[Float64]]
    var dropped: List[String]
    var n_jobs: Optional[Int]
    var flatten_transform: Bool
    var verbose: Bool


struct VotingClassifier[
    dtype: DType,
    *Es: ClassifierMixin & Copyable & Deinitable,
    label_dtype: DType = DType.float64,
    string_labels: Bool = False,
](
    ClassifierClasses,
    NumericClassifierClasses where not string_labels,
    Copyable,
    FitTransformer,
    ProbabilityAvailability,
    ProbabilityPredictor,
    TransformerMixin,
    WeightedSupervisedEstimator,
):
    """Fit independent clones on encoded labels and vote over their predictions.
    """

    comptime Input = NDArray[Self.dtype]
    comptime ClassLabelDType = Self.label_dtype
    comptime Target = StringTarget if Self.string_labels else NDArray[
        Self.label_dtype
    ]
    comptime Prediction = Self.Target
    comptime Probabilities = _VotingValues
    comptime Transformed = Variant[_ClassCodes, _VotingValues]
    comptime SampleWeight = _VotingValues
    comptime Members = Tuple[*Self.Es]
    comptime Params = VotingClassifierParams[*Self.Es]

    var _params: Self.Params
    var _fitted: Optional[Self.Members]
    var _fitted_names: List[String]
    var _active: List[Bool]
    var _state: FittedState
    var _classes: Optional[Self.Target]
    var _class_count: Int

    def __init__(
        out self,
        var names: List[String],
        var estimators: Self.Members,
        *,
        var voting: String = "hard",
        var weights: Optional[List[Float64]] = None,
        var dropped: List[String] = [],
        n_jobs: Optional[Int] = None,
        flatten_transform: Bool = True,
        verbose: Bool = False,
    ) raises:
        comptime assert Self.dtype in (DType.float32, DType.float64)
        comptime for i in range(len(Self.Es)):
            comptime Member = Self.Es[i]
            comptime assert (
                Member.Input == Self.Input
            ), "VotingClassifier members must share the feature dtype"
            comptime assert (
                Member.Target == _ClassCodes or Member.Target == _VotingValues
            ), (
                "VotingClassifier members must accept Int64 or Float64 class"
                " codes"
            )
            comptime assert Member.Prediction == Member.Target, (
                "VotingClassifier members must predict class codes in their"
                " target type"
            )
            estimators[i] = clone(estimators[i])
        self._params = Self.Params(
            names^,
            estimators^,
            voting^,
            weights^,
            dropped^,
            n_jobs,
            flatten_transform,
            verbose,
        )
        self._fitted = None
        self._fitted_names = []
        self._active = []
        self._state = FittedState()
        self._classes = None
        self._class_count = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var params = self._params.copy()
        if deep:
            comptime for i in range(len(Self.Es)):
                var member = params.estimators[i].get_params(deep=True)
                _ = params.estimators[i].set_params(member)
        return params^

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[
        self
    ] Self:
        var config = params.copy()
        comptime for i in range(len(Self.Es)):
            config.estimators[i] = clone(config.estimators[i])
        self._params = config^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self._params.names.copy(),
            self._params.estimators.copy(),
            voting=self._params.voting.copy(),
            weights=self._params.weights.copy(),
            dropped=self._params.dropped.copy(),
            n_jobs=self._params.n_jobs,
            flatten_transform=self._params.flatten_transform,
            verbose=self._params.verbose,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def n_features_in_(self) raises -> Int:
        if not self._state.n_features_in_:
            raise Error("NotFittedError: call fit before inspection")
        return self._state.n_features_in_.value()

    def classes_(self) raises -> Self.Target:
        if not self._classes:
            raise Error("NotFittedError: call fit before inspection")
        return self._classes.value().copy()

    def get_classes(self) raises -> Self.Target:
        return self.classes_()

    @staticmethod
    def _encode(y: Self.Target) raises -> Tuple[_ClassCodes, Self.Target, Int]:
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            if labels.columns() != 1:
                raise Error(
                    "NotImplementedError: voting requires a single"
                    " classification target"
                )
            var encoded = encode_column(labels)
            var classes = rebind_var[Self.Target](StringTarget(encoded.classes))
            return (
                encoded.index.inverse.view(),
                classes^,
                len(encoded.classes),
            )
        else:
            ref labels = rebind[NDArray[Self.label_dtype]](y)
            if labels.ndim != 1 and (labels.ndim != 2 or labels.shape[1] != 1):
                raise Error(
                    "NotImplementedError: voting requires a single"
                    " classification target"
                )
            var encoded = encode_column(labels)
            var count = encoded.classes.size
            return (
                encoded.index.inverse.view(),
                rebind_var[Self.Target](encoded.classes.view()),
                count,
            )

    def _fit[
        weight_origin: ImmOrigin
    ](
        mut self,
        X: Self.Input,
        y: Self.Target,
        weights: Optional[Pointer[Self.SampleWeight, weight_origin]],
    ) raises:
        if self._params.voting != "hard" and self._params.voting != "soft":
            raise Error("ValueError: voting must be hard or soft")
        var active = _voting_members(
            len(Self.Es),
            self._params.names,
            self._params.dropped,
            self._params.weights,
            self._params.n_jobs,
            [
                "estimators",
                "names",
                "voting",
                "weights",
                "dropped",
                "n_jobs",
                "flatten_transform",
                "verbose",
            ],
        )
        if X.ndim != 2:
            raise Error("ValueError: expected rank-2 features")
        var encoded = Self._encode(y)
        ref codes = encoded[0]
        var state = FittedState()
        var rows = codes.size
        state.record_fit(X.shape[0], X.shape[1], n_targets=rows)
        if weights:
            var pointer = weights.value()
            if pointer[].ndim != 1 or pointer[].size != rows:
                raise Error("ValueError: expected one sample weight per row")

        var members = self._params.estimators.copy()
        var float_codes: Optional[_VotingValues] = None
        var fitted_count = 0
        var active_count = self._count_active(active)
        comptime for i in range(len(Self.Es)):
            if active[i]:
                var started = perf_counter_ns() if self._params.verbose else 0
                comptime Member = Self.Es[i]
                comptime if Member.Target == _ClassCodes:
                    _fit_voting_classifier(
                        members[i],
                        rebind[Member.Input](X),
                        rebind[Member.Target](codes),
                        weights,
                    )
                else:
                    if not float_codes:
                        float_codes = codes.astype[DType.float64]()
                    _fit_voting_classifier(
                        members[i],
                        rebind[Member.Input](X),
                        rebind[Member.Target](float_codes.value()),
                        weights,
                    )
                fitted_count += 1
                if self._params.verbose:
                    var elapsed = Float64(perf_counter_ns() - started) / 1e9
                    print(
                        t"[Voting] ({fitted_count} of {active_count})"
                        t" Processing {self._params.names[i]}, total={elapsed}s"
                    )

        self._class_count = encoded[2]
        self._classes = encoded[1].copy()
        self._fitted = members^
        self._fitted_names = self._params.names.copy()
        self._active = active^
        self._state = state^

    def fit[
        origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit[ImmStaticOrigin](X, y, None)
        return self

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
        sample_weight_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.Target,
        *,
        ref[sample_weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit[sample_weight_origin](X, y, Pointer(to=sample_weight))
        return self

    def named_estimators_[
        index: Int
    ](self, name: String) raises -> Optional[Self.Es[index]]:
        _ = self.n_features_in_()
        if self._fitted_names[index] != name:
            raise Error("ValueError: name does not match the estimator slot")
        return self.estimators_[index]()

    def estimators_[index: Int](self) raises -> Optional[Self.Es[index]]:
        if not self._fitted:
            raise Error("NotFittedError: call fit before inspection")
        if not self._active[index]:
            return None
        return self._fitted.value()[index].copy()

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None
    ) raises -> List[String]:
        var width = self.n_features_in_()
        if input_features:
            ref names = input_features.value()
            if len(names) != width:
                raise Error(
                    "ValueError: input_features length differs from fit"
                )
        var soft = self._params.voting == "soft"
        if soft and not self._params.flatten_transform:
            raise Error(
                "ValueError: feature names require a flattened soft transform"
            )
        var names = List[String]()
        for i in range(len(self._fitted_names)):
            if self._active[i]:
                var name = self._fitted_names[i]
                if soft:
                    for column in range(self._class_count):
                        names.append(String(t"votingclassifier_{name}{column}"))
                else:
                    names.append(String(t"votingclassifier_{name}"))
        return names^

    @staticmethod
    def _count_active(active: List[Bool]) -> Int:
        var count = 0
        for enabled in active:
            count += Int(enabled)
        return count

    def _check_input(self, X: Self.Input) raises:
        _ = self.n_features_in_()
        if X.ndim != 2:
            raise Error("ValueError: expected rank-2 features")
        self._state.check_features(X.shape[1])

    def _weight(self, index: Int) raises -> Float64:
        if self._params.weights:
            ref weights = self._params.weights.value()
            if len(weights) != len(Self.Es):
                raise Error("ValueError: one weight is required per estimator")
            return weights[index]
        return 1

    def _hard_transform(self, X: Self.Input) raises -> _ClassCodes:
        self._check_input(X)
        ref members = self._fitted.value()
        var rows = X.shape[0]
        var count = Self._count_active(self._active)
        var result = nm.zeros[DType.int64](Shape(rows, count))
        var column = 0
        comptime for i in range(len(Self.Es)):
            if self._active[i]:
                comptime Member = Self.Es[i]
                comptime code_dtype = DType.int64 if Member.Prediction == _ClassCodes else DType.float64
                var codes = rebind_var[NDArray[code_dtype]](
                    members[i].predict(rebind[Member.Input](X)),
                )
                if codes.ndim != 1 or codes.size != rows:
                    raise Error(
                        "ValueError: voting member must predict one class"
                        " per row"
                    )
                for row in range(rows):
                    var code = codes[Item(row)]
                    if not (
                        code >= 0
                        and code < Scalar[code_dtype](self._class_count)
                    ) or code != Scalar[code_dtype](Int(code)):
                        raise Error(
                            "ValueError: voting member predicted an invalid"
                            " class code"
                        )
                    result.unsafe_set(row * count + column, Int64(code))
                column += 1
        return result^

    def _soft[transform: Bool](self, X: Self.Input) raises -> _VotingValues:
        self._check_input(X)
        ref members = self._fitted.value()
        var rows = X.shape[0]
        var classes = self._class_count
        var count = Self._count_active(self._active)
        var flatten = self._params.flatten_transform
        var shape = Shape(rows, classes)
        comptime if transform:
            shape = Shape(rows, count * classes) if flatten else Shape(
                count, rows, classes
            )
        var result = nm.zeros[DType.float64](shape)
        var member_index = 0
        var total: Float64 = 0
        comptime for i in range(len(Self.Es)):
            if self._active[i]:
                comptime Member = Self.Es[i]
                var probabilities = _member_probabilities(
                    members[i], rebind[Member.Input](X)
                )
                if (
                    probabilities.ndim != 2
                    or probabilities.shape[0] != rows
                    or probabilities.shape[1] != classes
                ):
                    raise Error(
                        "ValueError: voting member must predict one probability"
                        " per class and row"
                    )
                var weight: Float64 = 1
                comptime if not transform:
                    weight = self._weight(i)
                    total += weight
                for row in range(rows):
                    for column in range(classes):
                        var probability = probabilities[Item(row, column)]
                        comptime if transform:
                            var offset = (
                                (row * count + member_index) if flatten else (
                                    member_index * rows + row
                                )
                            ) * classes
                            result.unsafe_set(offset + column, probability)
                        else:
                            var offset = row * classes + column
                            result.unsafe_set(
                                offset,
                                result.unsafe_get(offset)
                                + weight * probability,
                            )
                member_index += 1
        comptime if not transform:
            if total == 0:
                raise Error("ZeroDivisionError: weights sum to zero")
            for index in range(result.size):
                result.unsafe_set(index, result.unsafe_get(index) / total)
        return result^

    def _hard_vote(self, X: Self.Input) raises -> _ClassCodes:
        var predictions = self._hard_transform(X)
        var weights = List[Float64](capacity=predictions.shape[1])
        for i in range(len(self._active)):
            if self._active[i]:
                weights.append(self._weight(i))
        var counts = nm.zeros[DType.float64](Shape(self._class_count))
        var result = nm.zeros[DType.int64](Shape(predictions.shape[0]))
        for row in range(predictions.shape[0]):
            for column in range(self._class_count):
                counts.unsafe_set(column, 0)
            var largest_code = 0
            for column in range(predictions.shape[1]):
                var code = Int(
                    predictions.unsafe_get(row * predictions.shape[1] + column)
                )
                largest_code = max(largest_code, code)
                counts.unsafe_set(
                    code, counts.unsafe_get(code) + weights[column]
                )
            # sklearn uses bincount without minlength. Unvoted classes above the
            # highest predicted code must never win when weights are negative.
            var best = 0
            for code in range(1, largest_code + 1):
                if _argmax_replaces(
                    counts.unsafe_get(code), counts.unsafe_get(best)
                ):
                    best = code
            result.unsafe_set(row, Int64(best))
        return result^

    def has_predict_proba(self) -> Bool:
        return self._params.voting == "soft"

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        if not self.has_predict_proba():
            raise Error(
                "AttributeError: predict_proba is not available for hard voting"
            )
        return self._soft[False](X)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var codes: _ClassCodes
        if self._params.voting == "soft":
            var probabilities = self.predict_proba(X)
            codes = nm.zeros[DType.int64](Shape(probabilities.shape[0]))
            for row in range(probabilities.shape[0]):
                var best = 0
                for column in range(1, self._class_count):
                    if _argmax_replaces(
                        probabilities[Item(row, column)],
                        probabilities[Item(row, best)],
                    ):
                        best = column
                codes.unsafe_set(row, Int64(best))
        else:
            codes = self._hard_vote(X)
        comptime if Self.string_labels:
            ref classes = rebind[StringTarget](self._classes.value())
            var labels = List[String](capacity=codes.size)
            for row in range(codes.size):
                labels.append(classes.get(Int(codes.unsafe_get(row))))
            return rebind_var[Self.Prediction](StringTarget(labels))
        else:
            ref classes = rebind[NDArray[Self.label_dtype]](
                self._classes.value()
            )
            var labels = nm.zeros[Self.label_dtype](Shape(codes.size))
            for row in range(codes.size):
                labels.unsafe_set(
                    row, classes.unsafe_get(Int(codes.unsafe_get(row)))
                )
            return rebind_var[Self.Prediction](labels^)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        if self._params.voting == "soft":
            return Self.Transformed(self._soft[True](X))
        return Self.Transformed(self._hard_transform(X))

    def fit_transform(
        mut self,
        X: Self.Input,
        y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        if not y:
            raise Error("ValueError: VotingClassifier requires a target")
        _ = self.fit(X, y.value())
        return self.transform(X)

    def fit_transform(
        mut self,
        X: Self.Input,
        y: Self.Target,
        *,
        sample_weight: Self.SampleWeight,
    ) raises -> Self.Transformed:
        _ = self.fit(X, y, sample_weight=sample_weight)
        return self.transform(X)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        var prediction = self.predict(X)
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
