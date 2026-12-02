# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense bootstrap aggregation over typed regression estimators."""

from std.utils import Variant

import numojo as nm
from numojo import Item, NDArray, Shape

from moxie.utils._random import RandomState, check_random_state
from moxie.base import RegressorMixin, SupervisedEstimator, WeightedSupervisedEstimator, clone
from moxie.compose import ColumnTable
from moxie.metrics import r2_score
from moxie.model_selection import select_rows
from moxie.tree import DecisionTreeRegressor, ExtraTreeRegressor
from moxie.utils.validation import FittedState, check_is_fitted

from ._aggregation import ForestAggregator, constant_denominators, new_oob
from ._engine_api import SeededEstimator
from ._gb import _boosting_weights_view, _named_boosting_input
from ._plumbing import (
    additional_estimators,
    next_estimator_seed,
    validate_oob,
    validate_sampling,
    warn,
)
from ._records import Indices, SamplingPlan, SampleSelection, Values
from ._sampling import (
    BaggingSampler, MaxSamples, check_sample_weight, count_weights,
    generate_bagging_indices, get_n_samples_bootstrap, unsampled_rows,
)

comptime _Regressor = RegressorMixin & Copyable & Deinitable
comptime _FeatureCount = Variant[Int, Float64]


def _feature_count(value: _FeatureCount, width: Int) raises -> Int:
    if value.isa[Int]():
        if value[Int] < 1 or value[Int] > width:
            raise Error("ValueError: max_features must be in [1, n_features]")
        return value[Int]
    var fraction = value[Float64]
    if not (fraction > 0 and fraction <= 1):
        raise Error("ValueError: max_features fraction must be in (0, 1]")
    return max(1, Int(fraction * Float64(width)))


def _select_features[dtype: DType](
    X: NDArray[dtype], columns: Indices, rows: Optional[Indices] = None,
) raises -> NDArray[dtype]:
    # Draws are bounded by the sampling plan. Gather both axes in one allocation.
    var n = rows.value().size if rows else X.shape[0]
    var result = NDArray[dtype](Shape(n, columns.size))
    for i in range(n):
        var row = Int(rows.value()[Item(i)]) if rows else i
        for j in range(columns.size):
            result[Item(i, j)] = X[Item(row, Int(columns[Item(j)]))]
    return result^


@fieldwise_init
struct _BaggingDraws(Copyable, Movable):
    var plan: SamplingPlan
    var weights: Optional[Values]
    var seeds: List[Int]

    def selection(self, i: Int) raises -> SampleSelection:
        var rng = RandomState(self.seeds[i])
        return BaggingSampler().select(self.plan, self.weights, rng)

    def samples(self) raises -> List[Indices]:
        var result = List[Indices](capacity=len(self.seeds))
        for seed in self.seeds:
            var rng = RandomState(seed)
            var axes = generate_bagging_indices(
                rng, self.plan.bootstrap_features, self.plan.bootstrap_samples,
                self.plan.n_features, self.plan.n_samples, self.plan.max_features,
                self.plan.max_samples, self.weights,
            )
            result.append(axes[1].copy())
        return result^


def _draw_seeds(mut rng: RandomState, prior: Int, count: Int) raises -> List[Int]:
    for _ in range(prior):
        _ = next_estimator_seed(rng)
    var seeds = List[Int](capacity=count)
    for _ in range(count):
        seeds.append(next_estimator_seed(rng))
    return seeds^


def _validate_bagging_X[dtype: DType](X: NDArray[dtype]) raises:
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise Error("ValueError: X must be a nonempty feature matrix")


def _prepare_bagging_draws(
    max_samples: MaxSamples, max_features: _FeatureCount,
    bootstrap: Bool, bootstrap_features: Bool, n_jobs: Optional[Int], verbose: Int,
    n: Int, width: Int, weights: Optional[Values], name: String,
    mut warnings: List[String],
) raises -> _BaggingDraws:
    if n_jobs.or_else(1) == 0 or verbose < 0:
        raise Error("ValueError: n_jobs must be nonzero and verbose nonnegative")
    if max_samples.isa[Float64]() and max_samples[Float64] > 1:
        raise Error("ValueError: max_samples fraction must be in (0, 1]")

    var owned_weights: Optional[Values] = None
    if weights:
        ref weight = weights.value()
        check_sample_weight(weight, n)
        # Replay must see the original values even after the caller edits its weights.
        owned_weights = weight.copy()
        if not bootstrap:
            warn(
                warnings,
                String(t"UserWarning: When fitting {name} with sample_weight ")
                + "it is recommended to use bootstrap=True, got False.",
            )
    var draw_count = get_n_samples_bootstrap(n, max_samples, owned_weights, warnings)
    var columns = _feature_count(max_features, width)
    var plan = SamplingPlan(n, width, draw_count, columns, bootstrap, bootstrap_features)
    validate_sampling(plan)
    return _BaggingDraws(plan^, owned_weights^, [])


def _bagging_seeds[rng_origin: MutOrigin](
    stream: Optional[Pointer[RandomState, rng_origin]], seed: Optional[Int],
    prior: Int, count: Int,
) raises -> List[Int]:
    if stream:
        return _draw_seeds(stream.value()[], prior, count)
    with check_random_state(seed) as rng:
        return _draw_seeds(rng[], prior, count)


def _fit_weighted_bagging_member[dtype: DType, E: SupervisedEstimator](
    mut member: E, X: NDArray[dtype], y: E.Target, sample: SampleSelection, use_all: Bool,
) raises -> Bool:
    comptime assert E.Input == NDArray[dtype]
    comptime if conforms_to(E, WeightedSupervisedEstimator):
        comptime if E.SampleWeight == Values or E.SampleWeight == NDArray[DType.float32]:
            var counts = count_weights(sample.multiplicities)
            var features = (
                X.view_with_layout(X.shape, X.strides, X.offset) if use_all
                else _select_features(X, sample.features)
            )
            comptime if E.SampleWeight == Values:
                _ = member.fit(
                    rebind[E.Input](features), y,
                    sample_weight=rebind[E.SampleWeight](counts),
                )
            else:
                var narrow = counts.astype[DType.float32]()
                _ = member.fit(
                    rebind[E.Input](features), y,
                    sample_weight=rebind[E.SampleWeight](narrow),
                )
            return True
    return False


@fieldwise_init
struct BaggingRegressorParams[E: _Regressor](Copyable, Movable):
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


struct BaggingRegressor[
    feature_dtype: DType = DType.float64,
    E: _Regressor = DecisionTreeRegressor[feature_dtype],
](RegressorMixin, WeightedSupervisedEstimator, Copyable, Sized):
    """Fit regressors on independent draws of rows and features and average predictions."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = Values
    comptime Prediction = Values
    comptime SampleWeight = Values
    comptime Params = BaggingRegressorParams[Self.E]
    comptime _Tree = DecisionTreeRegressor[Self.feature_dtype]
    comptime _ExtraTree = ExtraTreeRegressor[Self.feature_dtype]

    var _params: Self.Params
    var _state: FittedState
    var _draws: Optional[_BaggingDraws]
    var _all_columns: List[Bool]
    var _n_outputs: Int
    var estimator_: Optional[Self.E]
    var estimators_: List[Self.E]
    var estimators_features_: List[Indices]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var oob_prediction_: Optional[Values]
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
        self = Self(Self.Params(
            estimator.copy(), n_estimators, max_samples, max_features, bootstrap,
            bootstrap_features, oob_score, warm_start, n_jobs, random_state, verbose,
        ))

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
            rebind_var[Self.E](Self._Tree()), n_estimators,
            max_samples=max_samples, max_features=max_features, bootstrap=bootstrap,
            bootstrap_features=bootstrap_features, oob_score=oob_score,
            warm_start=warm_start, n_jobs=n_jobs, random_state=random_state, verbose=verbose,
        )

    def __init__(out self, var params: Self.Params) raises:
        comptime assert Self.feature_dtype in (DType.float32, DType.float64)
        comptime assert Self.E.Input == Self.Input, "member features must match bagging features"
        comptime assert Self.E.Target == Values and Self.E.Prediction == Values, (
            "member target and prediction must be Float64 arrays"
        )
        params.estimator = clone(params.estimator)
        self._params = params^
        self._state = FittedState()
        self._draws = None
        self._all_columns = []
        self._n_outputs = 0
        self.estimator_ = None
        self.estimators_ = []
        self.estimators_features_ = []
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.oob_prediction_ = None
        self.oob_score_ = None
        self.warnings_ = []

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        var params = self._params.copy()
        if deep:
            _ = params.estimator.set_params(params.estimator.get_params(deep=True))
        return params^

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        var config = params.copy()
        config.estimator = clone(params.estimator)
        self._params = config^
        return self

    def set_params[origin: MutOrigin](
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
        self._params.n_estimators = n_estimators.or_else(self._params.n_estimators)
        self._params.max_samples = max_samples.or_else(self._params.max_samples)
        self._params.max_features = max_features.or_else(self._params.max_features)
        self._params.bootstrap = bootstrap.or_else(self._params.bootstrap)
        self._params.bootstrap_features = bootstrap_features.or_else(
            self._params.bootstrap_features
        )
        self._params.oob_score = oob_score.or_else(self._params.oob_score)
        self._params.warm_start = warm_start.or_else(self._params.warm_start)
        self._params.n_jobs = n_jobs.or_else(self._params.n_jobs)
        self._params.random_state = random_state.or_else(self._params.random_state)
        self._params.verbose = verbose.or_else(self._params.verbose)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def __len__(self) -> Int:
        return len(self.estimators_)

    def __getitem__(ref self, index: Int) raises -> ref[self.estimators_[0]] Self.E:
        var at = index + len(self) if index < 0 else index
        if at < 0 or at >= len(self):
            raise Error("IndexError: ensemble member index out of range")
        return self.estimators_[at]

    def estimators_samples_(self) raises -> List[Indices]:
        check_is_fitted(self)
        return self._draws.value().samples()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, y, None, None, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, y, _boosting_weights_view(sample_weight), None, None)
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target, sample_weight: Optional[Values],
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, y, sample_weight, None, None)
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        sample_weight: Optional[Values] = None,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](
            X._numeric_input(), y, sample_weight, X.schema().names.copy(), None,
        )
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        *, sample_weight: Values,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight))

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target, mut rng: RandomState,
        sample_weight: Optional[Values] = None,
    ) raises -> ref[self] Self:
        self._fit(X, y, sample_weight, None, Pointer(to=rng))
        return self

    def _fit[rng_origin: MutOrigin](
        mut self, X: Self.Input, y: Values, weights: Optional[Values],
        names: Optional[List[String]], stream: Optional[Pointer[RandomState, rng_origin]],
    ) raises:
        _validate_bagging_X(X)
        var next_state = FittedState()
        if y.ndim != 1 and y.ndim != 2:
            raise Error("ValueError: y must be a vector or matrix")
        var n = X.shape[0]
        var width = X.shape[1]
        next_state.record_fit(n, width, n_targets=y.shape[0])
        var outputs = y.shape[1] if y.ndim == 2 else 1
        if outputs == 0:
            raise Error("ValueError: y must have at least one output")
        ref p = self._params
        if p.oob_score:
            validate_oob(p.bootstrap, p.warm_start, bagging=True)
            if outputs != 1:
                raise Error("ValueError: bagging OOB requires a single regression output")
        var warnings = List[String]()
        var draws = _prepare_bagging_draws(
            p.max_samples, p.max_features, p.bootstrap, p.bootstrap_features,
            p.n_jobs, p.verbose, n, width, weights, "BaggingRegressor", warnings,
        )

        var prior = len(self) if p.warm_start else 0
        if prior > 0:
            self._state.check_features(width)
            if outputs != self._n_outputs:
                raise Error("ValueError: warm start requires the same number of outputs")
            if (
                Bool(self.feature_names_in_)
                and Bool(names)
                and self.feature_names_in_.value() != names.value()
            ):
                raise Error(
                    "ValueError: feature names must match the names and order used during fit"
                )
        var count = additional_estimators(p.n_estimators, prior, p.warm_start)
        if count == 0:
            warn(
                warnings,
                "UserWarning: Warm-start fitting without increasing n_estimators "
                "does not fit new trees.",
            )
            self.warnings_ = warnings^
            return

        draws.seeds = _bagging_seeds(stream, p.random_state, prior, count)
        var members = List[Self.E](capacity=count)
        var features = List[Indices](capacity=count)
        var use_all = not draws.plan.bootstrap_features and draws.plan.max_features == width
        var target: Values
        if y.ndim == 2 and outputs == 1:
            target = y.reshape(Shape(n))
        else:
            target = y.view_with_layout(y.shape, y.strides, y.offset)
        for i in range(count):
            if p.verbose > 1:
                print(
                    t"Building estimator {i + 1} of {count} for this parallel run (total {count})..."
                )
            var member = clone(p.estimator)
            var rng = RandomState(draws.seeds[i])
            Self._seed_member(member, rng)
            var selection = draws.selection(i)
            Self._fit_member(member, X, target, selection, use_all)
            members.append(member^)
            features.append(selection.features.copy())

        var prediction: Optional[Values] = None
        var score: Optional[Float64] = None
        if p.oob_score:
            var values = Self._oob_predictions(X, members, features, draws, use_all, warnings)
            score = r2_score(target, values)
            prediction = values^

        var template = clone(p.estimator)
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
        self._n_outputs = outputs
        self._state = next_state^
        self.n_features_in_ = width
        self.feature_names_in_ = names.copy()
        self.oob_prediction_ = prediction^
        self.oob_score_ = score
        self.warnings_ = warnings^

    @staticmethod
    def _oob_predictions(
        X: Self.Input, members: List[Self.E], features: List[Indices],
        draws: _BaggingDraws, use_all: Bool, mut warnings: List[String],
    ) raises -> Values:
        var n = X.shape[0]
        var aggregator = ForestAggregator()
        var oob = new_oob(n, 1)
        for i in range(len(members)):
            var sample = draws.selection(i)
            var rows = unsampled_rows(sample.multiplicities)
            if rows.size > 0:
                var row_view = rows.view_with_layout(rows.shape, rows.strides, rows.offset)
                var input = (
                    select_rows(X, rows) if use_all
                    else _select_features(X, features[i], row_view^)
                )
                aggregator.add_oob(rows, Self._member_prediction(members[i], input), oob)
        var denominators = count_weights(oob.counts)
        var missing = False
        for row in range(n):
            if denominators[Item(row)] == 0:
                denominators[Item(row)] = 1
                missing = True
        if missing:
            warn(
                warnings,
                "UserWarning: Some inputs do not have OOB scores. "
                "This probably means too few estimators were used "
                "to compute any reliable oob estimates.",
            )
        return aggregator.normalize(oob.sums, denominators).reshape(Shape(n))

    @staticmethod
    def _seed_member(mut member: Self.E, mut rng: RandomState) raises:
        comptime if Self.E == Self._Tree or Self.E == Self._ExtraTree:
            var params = member.get_params(deep=False)
            rebind[Self._Tree.Params](params).random_state = next_estimator_seed(rng)
            _ = member.set_params(params)
        elif conforms_to(Self.E, SeededEstimator):
            member.set_random_states(rng)

    @staticmethod
    def _fit_member(
        mut member: Self.E, X: Self.Input, y: Values, sample: SampleSelection, use_all: Bool,
    ) raises:
        if _fit_weighted_bagging_member(
            member, X, rebind[Self.E.Target](y), sample, use_all,
        ):
            return
        var row_view = sample.rows.view_with_layout(
            sample.rows.shape, sample.rows.strides, sample.rows.offset,
        )
        var X_sample = (
            select_rows(X, sample.rows) if use_all
            else _select_features(X, sample.features, row_view^)
        )
        var y_sample = select_rows(y, sample.rows)
        _ = member.fit(rebind[Self.E.Input](X_sample), rebind[Self.E.Target](y_sample))

    @staticmethod
    def _member_prediction(member: Self.E, X: Self.Input) raises -> Values:
        return rebind_var[Values](member.predict(rebind[Self.E.Input](X)))

    def predict(self, X: Self.Input) raises -> Values:
        check_is_fitted(self)
        _validate_bagging_X(X)
        self._state.check_features(X.shape[1])
        var n = X.shape[0]
        var aggregator = ForestAggregator()
        var sums = nm.zeros[DType.float64](Shape(n, self._n_outputs))
        for i in range(len(self)):
            if self._all_columns[i]:
                aggregator.add_regression(Self._member_prediction(self.estimators_[i], X), 1, sums)
            else:
                var features = _select_features(X, self.estimators_features_[i])
                aggregator.add_regression(
                    Self._member_prediction(self.estimators_[i], features), 1, sums,
                )
        var result = aggregator.normalize(sums, constant_denominators(n, len(self)))
        if self._n_outputs == 1:
            return result.reshape(Shape(n))
        return result^

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Values:
        check_is_fitted(self)
        return self.predict(_named_boosting_input(X, self.feature_names_in_))

    def score(
        self, X: Self.Input, y: Values, sample_weight: Optional[Values] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight=sample_weight)

    def score(
        self, X: ColumnTable[Self.feature_dtype], y: Values,
        sample_weight: Optional[Values] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight=sample_weight)
