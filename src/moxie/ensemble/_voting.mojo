# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense voting over statically typed native estimators."""

from std.time import perf_counter_ns

import numojo as nm
from numojo import NDArray, Shape

from moxie.base import (
    FitTransformer,
    RegressorMixin,
    TransformerMixin,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.ensemble._plumbing import validate_names
from moxie.metrics import r2_score
from moxie.utils.validation import FittedState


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
        if len(self._params.names) != len(Self.Es):
            raise Error("ValueError: one name is required per estimator")
        if self._params.weights:
            ref weights = self._params.weights.value()
            if len(weights) != len(Self.Es):
                raise Error("ValueError: one weight is required per estimator")
        if self._params.n_jobs.or_else(1) == 0:
            raise Error("ValueError: n_jobs cannot be zero")
        var active = List[Bool](capacity=len(Self.Es))
        for name in self._params.names:
            active.append(name not in self._params.dropped)
        for name in self._params.dropped:
            if name not in self._params.names:
                raise Error(t"ValueError: unknown dropped estimator {name}")
        validate_names(
            self._params.names,
            active,
            ["estimators", "names", "weights", "dropped", "n_jobs", "verbose"],
        )
        return active^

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
