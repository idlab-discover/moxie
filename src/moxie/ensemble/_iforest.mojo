# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense anomaly detection using random extra trees."""

from std.builtin.sort import sort
from std.math import ceil, log2
from std.utils import Variant

from std.math import log
from numojo import NDArray, Shape, zeros

from moxie.utils._libm import pow_float64
from moxie.utils._random import RandomState, check_random_state
from moxie.base import FitPredictor, WeightedUnsupervisedEstimator
from moxie.compose import ColumnTable
from moxie.tree import ExtraTreeRegressor, TreeInputEncoder
from moxie.tree._tree import Tree
from moxie.utils.validation import (
    check_2d,
    check_array_shape, check_feature_names, check_is_fitted, check_n_features,
)

from ._bagging import (
    _BaggingDraws, _FeatureCount, _draw_seeds, _feature_count,
    _select_features, _validate_bagging_X,
)
from ._base import IsolationDetector
from ._gb import _boosting_weights_view, _named_boosting_input
from ._plumbing import additional_estimators, next_estimator_seed, validate_sampling, warn
from ._records import Features, Indices, SamplingPlan, Values
from ._sampling import check_sample_weight, count_weights

comptime IsolationMaxSamples = Variant[String, Int, Float64]
comptime IsolationContamination = Variant[String, Float64]


def _isolation_sample_count(
    value: IsolationMaxSamples, n: Int, mut warnings: List[String],
) raises -> Int:
    if value.isa[String]():
        if value[String] != "auto":
            raise Error("ValueError: max_samples must be 'auto', an integer, or a fraction")
        return min(256, n)
    if value.isa[Int]():
        var count = value[Int]
        if count < 1:
            raise Error("ValueError: max_samples must be positive")
        if count > n:
            warn(
                warnings,
                String(t"UserWarning: max_samples ({count}) exceeds n_samples ({n}); using {n}."),
            )
        return min(count, n)
    var fraction = value[Float64]
    if not (fraction > 0 and fraction <= 1):
        raise Error("ValueError: max_samples fraction must be in (0, 1]")
    return Int(fraction * Float64(n))


def _average_path_length(count: Int) -> Float64:
    if count <= 1:
        return 0
    if count == 2:
        return 1
    var n = Float64(count)
    return 2 * (log(n - 1) + 0.5772156649015329) - 2 * (n - 1) / n


@fieldwise_init
struct IsolationForestParams(Copyable, Movable):
    var n_estimators: Int
    var max_samples: IsolationMaxSamples
    var contamination: IsolationContamination
    var max_features: _FeatureCount
    var bootstrap: Bool
    var n_jobs: Optional[Int]
    var random_state: Optional[Int]
    var verbose: Int
    var warm_start: Bool


struct IsolationForest[feature_dtype: DType = DType.float64](
    Copyable, IsolationDetector, FitPredictor, WeightedUnsupervisedEstimator, Sized,
):
    """Detect anomalies in dense data from random-tree isolation depths."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = Values
    comptime Prediction = Indices
    comptime Labels = Indices
    comptime Decision = Values
    comptime SampleScores = Values
    comptime FitWeight = Values
    comptime Params = IsolationForestParams
    comptime Member = ExtraTreeRegressor[DType.float32]

    var _params: Self.Params
    var _draws: Optional[_BaggingDraws]
    var _paths: List[Values]
    var estimator_: Optional[Self.Member]
    var estimators_: List[Self.Member]
    var estimators_features_: List[Indices]
    var max_samples_: Int
    var offset_: Float64
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var warnings_: List[String]

    def __init__(
        out self, *, n_estimators: Int = 100, max_samples: IsolationMaxSamples = "auto",
        contamination: IsolationContamination = "auto", max_features: _FeatureCount = 1.0,
        bootstrap: Bool = False, n_jobs: Optional[Int] = None,
        random_state: Optional[Int] = None, verbose: Int = 0, warm_start: Bool = False,
    ):
        self = Self(Self.Params(
            n_estimators, max_samples, contamination, max_features, bootstrap,
            n_jobs, random_state, verbose, warm_start,
        ))

    def __init__(out self, var params: Self.Params):
        comptime assert Self.feature_dtype in (DType.float32, DType.float64)
        self._params = params^
        self._draws = None
        self._paths = []
        self.estimator_ = None
        self.estimators_ = []
        self.estimators_features_ = []
        self.max_samples_ = 0
        self.offset_ = 0
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.warnings_ = []

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, n_estimators: Optional[Int] = None,
        max_samples: Optional[IsolationMaxSamples] = None,
        contamination: Optional[IsolationContamination] = None,
        max_features: Optional[_FeatureCount] = None, bootstrap: Optional[Bool] = None,
        n_jobs: Optional[Optional[Int]] = None, random_state: Optional[Optional[Int]] = None,
        verbose: Optional[Int] = None, warm_start: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        ref p = self._params
        p.n_estimators = n_estimators.or_else(p.n_estimators)
        p.max_samples = max_samples.or_else(p.max_samples)
        p.contamination = contamination.or_else(p.contamination)
        p.max_features = max_features.or_else(p.max_features)
        p.bootstrap = bootstrap.or_else(p.bootstrap)
        p.n_jobs = n_jobs.or_else(p.n_jobs)
        p.random_state = random_state.or_else(p.random_state)
        p.verbose = verbose.or_else(p.verbose)
        p.warm_start = warm_start.or_else(p.warm_start)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return len(self.estimators_) > 0

    def __len__(self) -> Int:
        return len(self.estimators_)

    def __getitem__(ref self, index: Int) raises -> ref[self.estimators_[0]] Self.Member:
        var at = index + len(self) if index < 0 else index
        if at < 0 or at >= len(self):
            raise Error("IndexError: ensemble member index out of range")
        return self.estimators_[at]

    def estimators_samples_(self) raises -> List[Indices]:
        """Replay the row selections for the latest fitted seed block."""
        check_is_fitted(self)
        return self._draws.value().samples()

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, None, None, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, *,
        ref[weight_origin] sample_weight: Self.FitWeight,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, _boosting_weights_view(sample_weight), None, None)
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Optional[Self.Target],
        sample_weight: Optional[Self.FitWeight],
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](X, sample_weight, None, None)
        return self

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype],
        y: Optional[Self.Target] = None, sample_weight: Optional[Self.FitWeight] = None,
    ) raises -> ref[self] Self:
        self._fit[MutUntrackedOrigin](
            X._numeric_input(), sample_weight, X.schema().names.copy(), None,
        )
        return self

    def fit_with_random_state[origin: MutOrigin](
        ref[origin] self, X: Self.Input, mut rng: RandomState,
        sample_weight: Optional[Self.FitWeight] = None,
    ) raises -> ref[self] Self:
        self._fit(X, sample_weight, None, Pointer(to=rng))
        return self

    def _fit[rng_origin: MutOrigin](
        mut self, X: Self.Input, weights: Optional[Values], names: Optional[List[String]],
        stream: Optional[Pointer[RandomState, rng_origin]],
    ) raises:
        _validate_bagging_X[Self](X)
        ref p = self._params
        var n = X.shape[0]
        var width = X.shape[1]
        var encoded = Self._encode(X, width)
        var warnings = List[String]()
        var sample_count = _isolation_sample_count(p.max_samples, n, warnings)
        var columns = _feature_count(p.max_features, width)
        var plan = SamplingPlan(n, width, sample_count, columns, p.bootstrap, False)
        validate_sampling(plan)
        if p.n_jobs.or_else(1) == 0 or p.verbose < 0:
            raise Error("ValueError: n_jobs must be nonzero and verbose nonnegative")

        var contamination: Optional[Float64] = None
        if p.contamination.isa[Float64]():
            var fraction = p.contamination[Float64]
            if not (fraction > 0 and fraction <= 0.5):
                raise Error("ValueError: contamination must be in (0, 0.5]")
            contamination = fraction
        elif p.contamination[String] != "auto":
            raise Error("ValueError: contamination must be 'auto' or a fraction in (0, 0.5]")

        if weights:
            check_sample_weight(weights.value(), n)
        var prior = len(self) if p.warm_start else 0
        if prior > 0:
            check_feature_names(names, self.feature_names_in_)
            check_n_features[Self](width, self.n_features_in_)
        var count = additional_estimators(p.n_estimators, prior, p.warm_start)

        # Integer seeds restart for the bagging phase. Borrowed or global streams
        # continue after drawing the uniform target, as in sklearn.
        var target = Values(Shape(n))
        var seeds = List[Int]()
        if stream:
            Self._draw_target(target, stream.value()[])
            if count > 0:
                seeds = _draw_seeds(stream.value()[], prior, count)
        else:
            with check_random_state(p.random_state) as rng:
                Self._draw_target(target, rng[])
            if count > 0:
                with check_random_state(p.random_state) as rng:
                    seeds = _draw_seeds(rng[], prior, count)

        var draws = _BaggingDraws(plan^, weights.copy(), seeds^)
        var depth = Int(ceil(log2(Float64(max(sample_count, 2)))))
        var template = Self.Member(max_depth=depth, max_features=1, random_state=p.random_state)
        var members = List[Self.Member](capacity=count)
        var feature_sets = List[Indices](capacity=count)
        var paths = List[Values](capacity=count)
        var prepared: Optional[Self.Member.Prepared] = None
        if columns == width and count > 0:
            prepared = template.prepare_fit(encoded, target)
        for i in range(count):
            if p.verbose > 1:
                print(
                    t"Building estimator {i + 1} of {count} for this parallel run (total {count})..."
                )
            var member_rng = RandomState(draws.seeds[i])
            var member = Self.Member(
                max_depth=depth, max_features=1, random_state=next_estimator_seed(member_rng),
            )
            var selection = draws.selection(i)
            var counts = count_weights(selection.multiplicities)
            if prepared:
                _ = member.fit_prepared(prepared.value(), sample_weight=counts)
            else:
                var selected = _select_features(encoded, selection.features)
                _ = member.fit(selected, target, sample_weight=counts)

            var node_depths = Tree().compute_node_depths(member.tree_)
            var path_lengths = Values(Shape(member.tree_.node_count))
            for node in range(member.tree_.node_count):
                path_lengths.unsafe_set(
                    node, Float64(node_depths.unsafe_get(node))
                    + _average_path_length(member.tree_.nodes[node].n_node_samples) - 1,
                )
            members.append(member^)
            paths.append(path_lengths^)
            feature_sets.append(selection.features.view())

        var offset: Float64 = -0.5
        if count == 0:
            warn(
                warnings,
                "UserWarning: Warm-start fitting without increasing n_estimators does not fit new trees.",
            )
        if contamination:
            var totals = zeros[DType.float64](Shape(n))
            if prior > 0:
                Self._accumulate(
                    encoded, self.estimators_, self.estimators_features_, self._paths, totals,
                )
            Self._accumulate(encoded, members, feature_sets, paths, totals)
            Self._normalize(totals, prior + count, sample_count)
            # Scores are finite and this fresh rank-one buffer is contiguous.
            sort(Span(unsafe_ptr=totals.unsafe_ptr(), length=n))
            var rank = Float64(n - 1) * ((100 * contamination.value()) / 100)
            var below = Int(rank)
            var fraction = rank - Float64(below)
            var low = totals.unsafe_get(below)
            var high = totals.unsafe_get(min(below + 1, n - 1))
            var difference = high - low
            offset = (
                high - difference * (1 - fraction) if fraction >= 0.5
                else low + difference * fraction
            )

        if prior == 0:
            self.estimators_ = []
            self.estimators_features_ = []
            self._paths = []
        if count > 0:
            self.estimators_.extend(members^)
            self.estimators_features_.extend(feature_sets^)
            self._paths.extend(paths^)
            self._draws = draws^
        else:
            # sklearn retains the latest seed block while updating the replay plan.
            draws.seeds = self._draws.value().seeds.copy()
            self._draws = draws^
        self.estimator_ = template^
        self.max_samples_ = sample_count
        self.offset_ = offset
        self.n_features_in_ = width
        self.feature_names_in_ = names.copy()
        self.warnings_ = warnings^

    @staticmethod
    def _draw_target(mut target: Values, mut rng: RandomState):
        for i in range(target.size):
            target.unsafe_set(i, rng.random_sample())

    @staticmethod
    def _encode(X: Self.Input, width: Int) raises -> Features:
        var encoder = TreeInputEncoder()
        encoder.n_features = width
        return encoder.encode(X)

    @staticmethod
    def _accumulate(
        X: Features, trees: List[Self.Member], columns: List[Indices],
        paths: List[Values], mut totals: Values,
    ) raises:
        for i in range(len(trees)):
            var leaves: Indices
            if columns[i].size == X.shape[1]:
                leaves = trees[i].apply_encoded(X)
            else:
                leaves = trees[i].apply_encoded(_select_features(X, columns[i]))
            for row in range(totals.size):
                var leaf = Int(leaves.unsafe_get(row))
                totals.unsafe_set(row, totals.unsafe_get(row) + paths[i].unsafe_get(leaf))

    @staticmethod
    def _normalize(mut totals: Values, members: Int, max_samples: Int):
        var denominator = Float64(members) * _average_path_length(max_samples)
        for i in range(totals.size):
            var exponent = -totals.unsafe_get(i) / denominator if denominator != 0 else -1.0
            totals.unsafe_set(i, -pow_float64(2, exponent))

    def score_samples(self, X: Self.Input) raises -> Values:
        check_is_fitted(self)
        check_2d[Self](X.ndim)
        check_array_shape[Self](X.shape[0], X.shape[1])
        check_n_features[Self](X.shape[1], self.n_features_in_)
        var encoded = Self._encode(X, self.n_features_in_)
        var result = zeros[DType.float64](Shape(encoded.shape[0]))
        Self._accumulate(encoded, self.estimators_, self.estimators_features_, self._paths, result)
        Self._normalize(result, len(self), self.max_samples_)
        return result^

    def decision_function(self, X: Self.Input) raises -> Values:
        var result = self.score_samples(X)
        for i in range(result.size):
            result.unsafe_set(i, result.unsafe_get(i) - self.offset_)
        return result^

    def predict(self, X: Self.Input) raises -> Indices:
        var decision = self.decision_function(X)
        var labels = Indices(Shape(decision.size))
        for i in range(decision.size):
            labels.unsafe_set(i, Int64(-1) if decision.unsafe_get(i) < 0 else Int64(1))
        return labels^

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Indices:
        _ = self.fit(X, y)
        return self.predict(X)

    def fit_predict(mut self, X: Self.Input, *, sample_weight: Self.FitWeight) raises -> Indices:
        _ = self.fit(X, sample_weight=sample_weight)
        return self.predict(X)

    def score_samples(self, X: ColumnTable[Self.feature_dtype]) raises -> Values:
        return self.score_samples(_named_boosting_input(X, self.feature_names_in_))

    def decision_function(self, X: ColumnTable[Self.feature_dtype]) raises -> Values:
        return self.decision_function(_named_boosting_input(X, self.feature_names_in_))

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Indices:
        return self.predict(_named_boosting_input(X, self.feature_names_in_))
