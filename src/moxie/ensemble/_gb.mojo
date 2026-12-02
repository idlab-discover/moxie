# Copyright the scikit-learn developers. BSD-3-Clause, see families/ensemble/LICENSES/scikit-learn.txt.
"""Stage-wise dense gradient boosting over the native regression tree builder."""

from std.math import ceil, inf, isfinite, isnan, nan
from std.utils import Variant

from numojo import NDArray, NDArrayStrides, Shape, full, zeros
from moxie.utils._random import RandomState, check_random_state
from moxie.base import (
    FeatureImportancesProvider,
    Predictor,
    SupervisedEstimator,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.compose import ColumnTable
from moxie.metrics import r2_score
from moxie.tree import DecisionTreeRegressor, TreeInputEncoder
from moxie.tree._classes import FeatureCount, SampleCount
from moxie.tree._records import Features, Indices, SPLIT_LEAF, Values
from moxie.tree._tree import Tree
from moxie.utils.validation import (
    check_2d,
    check_array_shape, check_consistent_length, check_feature_names, check_n_features,
    not_fitted_error,
)
from moxie.warnings import FitWarning

from ._base import EnsembleRegressor, StagedPredictor
from ._hist_gradient_boosting.binning import _Observation
from ._hist_gradient_boosting.common import _take_rows
from ._hist_gradient_boosting.losses import _ordered_location, _weighted_mean
from ._sampling import _at, check_sample_weight, numpy_sum

comptime _RegressionTree = DecisionTreeRegressor[DType.float32]
comptime _Init = Variant[NoneType, String]


@fieldwise_init
struct GradientBoostingStage(Copyable, Movable):
    """Metrics for a completed stage passed to a fit monitor."""

    var iteration: Int
    """Zero-based stage index, including any previously fitted stages."""

    var train_score: Float64
    """Loss on the in-bag training samples."""

    var oob_score: Optional[Float64]
    """Loss on the out-of-bag samples when subsampling is active."""

    var oob_improvement: Optional[Float64]
    """Decrease in out-of-bag loss when subsampling is active."""


comptime GradientBoostingMonitor = def(
    GradientBoostingStage, Values, List[Bool],
) raises -> Bool
"""Receive the stage metrics, raw training predictions, and in-bag mask."""


def _keep_boosting(stage: GradientBoostingStage, raw: Values, in_bag: List[Bool]) raises -> Bool:
    return False


@fieldwise_init
struct GradientBoostingRegressorParams[
    Initializer: Copyable & Deinitable & SupervisedEstimator & Predictor = _RegressionTree,
](Copyable, Movable):
    var loss: String
    var learning_rate: Float64
    var n_estimators: Int
    var subsample: Float64
    var criterion: String
    var min_samples_split: SampleCount
    var min_samples_leaf: SampleCount
    var min_weight_fraction_leaf: Float64
    var max_depth: Optional[Int]
    var min_impurity_decrease: Float64
    var init: Variant[NoneType, String, Self.Initializer]
    var random_state: Optional[Int]
    var max_features: FeatureCount
    var alpha: Float64
    var verbose: Int
    var max_leaf_nodes: Optional[Int]
    var warm_start: Bool
    var validation_fraction: Float64
    var n_iter_no_change: Optional[Int]
    var tol: Float64
    var ccp_alpha: Float64

    def _validate(self) raises:
        if self.loss not in ("squared_error", "absolute_error", "huber", "quantile"):
            raise Error("ValueError: unknown gradient boosting regression loss")
        if self.criterion not in ("deprecated", "squared_error", "friedman_mse"):
            raise Error("ValueError: unknown gradient boosting criterion")
        if self.init.isa[String]() and self.init[String] != "zero":
            raise Error("ValueError: the only supported init string is 'zero'")
        if self.n_estimators < 1 or self.verbose < 0:
            raise Error("ValueError: n_estimators must be positive and verbose nonnegative")
        if not (self.subsample > 0 and self.subsample <= 1 and self.alpha > 0 and self.alpha < 1
            and self.validation_fraction > 0 and self.validation_fraction < 1):
            raise Error("ValueError: subsample must be in (0, 1], alpha and validation_fraction in (0, 1)")
        if not (self.learning_rate >= 0 and self.tol >= 0):
            raise Error("ValueError: learning_rate and tol must be nonnegative")
        if self.n_iter_no_change and self.n_iter_no_change.value() < 1:
            raise Error("ValueError: n_iter_no_change must be positive")
        if self.random_state:
            _ = RandomState(self.random_state.value())

    def _tree(self) raises -> _RegressionTree:
        return _RegressionTree(
            max_depth=self.max_depth, max_features=self.max_features.copy(),
            min_samples_split=self.min_samples_split.copy(), min_samples_leaf=self.min_samples_leaf.copy(),
            min_weight_fraction_leaf=self.min_weight_fraction_leaf, min_impurity_decrease=self.min_impurity_decrease,
            max_leaf_nodes=self.max_leaf_nodes, ccp_alpha=self.ccp_alpha,
        )


@fieldwise_init
struct _StageLoss(Copyable, Movable):
    var name: String
    var alpha: Float64
    var delta: Float64

    def _fraction(self) -> Float64:
        return (100.0 * self.alpha) / 100.0 if self.name == "quantile" else 0.5

    def baseline(self, y: Values, weights: Optional[Values]) raises -> Float64:
        if self.name == "squared_error":
            return _weighted_mean(y, weights)
        var observations = List[_Observation](capacity=y.size)
        for i in range(y.size):
            observations.append(_Observation(_at(y, i), _at(weights.value(), i) if weights else 1.0))
        return _ordered_location(observations, self._fraction(), False, Bool(weights))

    def set_huber_delta(mut self, y: Values, raw: Values, weights: Values) raises:
        if self.name == "huber":
            var observations = List[_Observation](capacity=y.size)
            for i in range(y.size):
                observations.append(_Observation(abs(_at(y, i) - raw.unsafe_get(i)), _at(weights, i)))
            self.delta = _ordered_location(observations, (100.0 * self.alpha) / 100.0, False, True)

    def negative_gradient(self, residual: Float64) -> Float64:
        if self.name == "absolute_error":
            return 1.0 if residual >= 0 else -1.0
        if self.name == "quantile":
            return self.alpha if residual >= 0 else self.alpha - 1.0
        if self.name == "huber":
            return max(-self.delta, min(self.delta, residual))
        return residual

    def value(self, residual: Float64) -> Float64:
        if self.name == "absolute_error":
            return abs(residual)
        if self.name == "quantile":
            return self.alpha * residual if residual >= 0 else (self.alpha - 1.0) * residual
        if self.name == "huber":
            var error = abs(residual)
            return 0.5 * error * error if error <= self.delta else self.delta * (error - 0.5 * self.delta)
        # sklearn publishes twice the half-squared objective.
        return residual * residual

    def leaf_value(self, mut residuals: List[_Observation]) raises -> Float64:
        if self.name != "huber":
            return _ordered_location(residuals, self._fraction(), True, True)
        var ordered = residuals.copy()
        var location = _ordered_location(ordered, 0.5, True, True)
        var terms = Values(Shape(len(residuals)))
        var weights = Values(Shape(len(residuals)))
        for i in range(len(residuals)):
            var difference = residuals[i].value - location
            terms.unsafe_set(i, max(-self.delta, min(self.delta, difference)) * residuals[i].weight)
            weights.unsafe_set(i, residuals[i].weight)
        return location + numpy_sum(terms) / numpy_sum(weights)

    def score(
        self, y: Values, raw: Values, weights: Values, mask: List[Bool], in_bag: Bool, count: Int,
    ) raises -> Float64:
        if count == 0:
            return nan[DType.float64]()
        var weighted_losses = Values(Shape(count))
        var selected_weights = Values(Shape(count))
        var j = 0
        for i in range(y.size):
            if mask[i] == in_bag:
                var weight = _at(weights, i)
                weighted_losses.unsafe_set(j, weight * self.value(_at(y, i) - raw.unsafe_get(i)))
                selected_weights.unsafe_set(j, weight)
                j += 1
        var total = numpy_sum(selected_weights)
        if total == 0:
            raise Error("ValueError: sample weights sum to zero")
        return numpy_sum(weighted_losses) / total


def _update_leaves(
    mut tree: _RegressionTree, leaves: Indices, y: Values, raw: Values,
    weights: Values, mask: List[Bool], loss: _StageLoss,
) raises:
    var per_leaf = List[List[_Observation]](capacity=tree.tree_.node_count)
    for _ in range(tree.tree_.node_count):
        per_leaf.append(List[_Observation]())
    for i in range(y.size):
        if mask[i]:
            var leaf = Int(leaves.unsafe_get(i))
            per_leaf[leaf].append(_Observation(_at(y, i) - raw.unsafe_get(i), _at(weights, i)))
    for node in range(tree.tree_.node_count):
        if tree.tree_.nodes[node].split_kind == SPLIT_LEAF:
            tree.tree_.value.unsafe_set(node, loss.leaf_value(per_leaf[node]))


def _advance(raw: Values, tree: _RegressionTree, X: Features, rate: Float64) raises -> Values:
    var contribution = tree.predict_encoded(X)
    for i in range(raw.size):
        contribution.unsafe_set(i, raw.unsafe_get(i) + rate * contribution.unsafe_get(i))
    return contribution^


def _vector(values: List[Float64]) raises -> Values:
    var output = Values(Shape(len(values)))
    for i in range(len(values)):
        output.unsafe_set(i, values[i])
    return output^


def _boosting_weights_view(weights: Values) raises -> Optional[Values]:
    return Optional[Values](weights.view_with_layout(weights.shape, weights.strides, weights.offset))


def _named_boosting_input[dtype: DType](
    X: ColumnTable[dtype], fitted_names: Optional[List[String]],
) raises -> NDArray[dtype]:
    check_feature_names(X.schema().names.copy(), fitted_names)
    return X._numeric_input()


@fieldwise_init
struct _RegressorState[Initializer: Copyable & Deinitable](Copyable, Movable):
    var init: Float64
    var initializer: Optional[Self.Initializer]
    var rng: Optional[RandomState]
    var borrowed_rng: Bool
    var trees: List[_RegressionTree]
    var train: List[Float64]
    var oob: List[Float64]
    var improvement: List[Float64]


struct GradientBoostingRegressor[
    feature_dtype: DType = DType.float64,
    Initializer: Copyable & Deinitable & SupervisedEstimator & Predictor = _RegressionTree,
](
    Copyable, EnsembleRegressor, WeightedSupervisedEstimator, StagedPredictor, FeatureImportancesProvider, Sized,
):
    """Gradient-boosted CART for dense single-output regression."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = Values
    comptime Prediction = Values
    comptime SampleWeight = Values
    comptime Stages = List[Values]
    comptime FeatureImportances = Values
    comptime Params = GradientBoostingRegressorParams[Self.Initializer]
    comptime _State = _RegressorState[Self.Initializer]
    comptime _Init = Variant[NoneType, String, Self.Initializer]

    var _params: Self.Params
    var _state: Optional[Self._State]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var n_estimators_: Int
    var n_trees_per_iteration_: Int
    var max_features_: Int
    var train_score_: Values
    var oob_scores_: Values
    var oob_improvement_: Values
    var oob_score_: Optional[Float64]
    var fit_warnings: List[FitWarning]

    def __init__(
        out self, *, var loss: String = "squared_error", learning_rate: Float64 = 0.1,
        n_estimators: Int = 100, subsample: Float64 = 1.0, var criterion: String = "deprecated",
        var min_samples_split: SampleCount = 2, var min_samples_leaf: SampleCount = 1,
        min_weight_fraction_leaf: Float64 = 0.0, max_depth: Optional[Int] = 3,
        min_impurity_decrease: Float64 = 0.0, var init: Self._Init = NoneType(),
        random_state: Optional[Int] = None, var max_features: FeatureCount = NoneType(),
        alpha: Float64 = 0.9, verbose: Int = 0, max_leaf_nodes: Optional[Int] = None,
        warm_start: Bool = False, validation_fraction: Float64 = 0.1,
        n_iter_no_change: Optional[Int] = None, tol: Float64 = 0.0001, ccp_alpha: Float64 = 0.0,
    ) raises:
        self = Self(Self.Params(
            loss^, learning_rate, n_estimators, subsample, criterion^, min_samples_split^,
            min_samples_leaf^, min_weight_fraction_leaf, max_depth, min_impurity_decrease,
            init^, random_state, max_features^, alpha, verbose, max_leaf_nodes,
            warm_start, validation_fraction, n_iter_no_change, tol, ccp_alpha,
        ))

    def __init__(out self, var params: Self.Params) raises:
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), "features must be Float32 or Float64"
        comptime assert Self.Initializer.Input == Features or Self.Initializer.Input == Values, (
            "init must accept a dense Float32 or Float64 array"
        )
        comptime assert Self.Initializer.Target == Values and Self.Initializer.Prediction == Values, (
            "init must accept Float64 targets and predict Float64 values"
        )
        if params.init.isa[Self.Initializer]():
            params.init = Self._Init(clone(params.init[Self.Initializer]))
        self._params = params^
        self._state = None
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.n_estimators_ = 0
        self.n_trees_per_iteration_ = 0
        self.max_features_ = 0
        self.train_score_ = Values(Shape(0))
        self.oob_scores_ = Values(Shape(0))
        self.oob_improvement_ = Values(Shape(0))
        self.oob_score_ = None
        self.fit_warnings = List[FitWarning]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        var config = params.copy()
        if config.init.isa[Self.Initializer]():
            config.init = Self._Init(clone(config.init[Self.Initializer]))
        self._params = config^
        return self

    def set_params[origin: MutOrigin](ref[origin] self, *, n_estimators: Int) raises -> ref[self] Self:
        self._params.n_estimators = n_estimators
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.get_params())

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._state)

    def __len__(self) -> Int:
        return self.n_estimators_

    def _check_fitted(self) raises:
        if not self._state:
            raise not_fitted_error[Self]()

    def _check_input(self, X: Self.Input) raises:
        check_2d[Self](X.ndim)
        check_array_shape[Self](X.shape[0], X.shape[1])
        check_n_features[Self](X.shape[1], self.n_features_in_)

    @staticmethod
    def _encode(X: Self.Input, features: Int, *, allow_nan: Bool = False) raises -> Features:
        var encoder = TreeInputEncoder()
        encoder.n_features = features
        var encoded = encoder.encode(X)
        for i in range(encoded.shape[0]):
            for j in range(features):
                var value = encoded.unsafe_get(i * encoded.strides[0] + j * encoded.strides[1])
                if not isfinite(value) and not (allow_nan and isnan(value)):
                    raise Error("ValueError: gradient boosting requires finite features")
        return encoded^

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        return self.fit(X, y, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight],
    ) raises -> ref[self] Self:
        return self._fit(X, y, sample_weight^, _keep_boosting)

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        *, monitor: F,
    ) raises -> ref[self] Self:
        """Fit with a callback that returns True to stop after the current stage."""
        return self._fit(X, y, None, monitor)

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        *, sample_weight: Self.SampleWeight, monitor: F,
    ) raises -> ref[self] Self:
        return self._fit(X, y, _boosting_weights_view(sample_weight), monitor)

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight], *, monitor: F,
    ) raises -> ref[self] Self:
        return self._fit(X, y, sample_weight^, monitor)

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        return self._fit(X, y, sample_weight^, _keep_boosting)

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        *, sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight))

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None, *, monitor: F,
    ) raises -> ref[self] Self:
        return self._fit(X, y, sample_weight^, monitor)

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        *, sample_weight: Self.SampleWeight, monitor: F,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight), monitor=monitor)

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X, y, sample_weight^, _keep_boosting,
            Optional(Pointer(to=random_state)),
        )

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, mut random_state: RandomState, monitor: F,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X, y, sample_weight^, monitor,
            Optional(Pointer(to=random_state)),
        )

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X._numeric_input(), y, sample_weight^, _keep_boosting,
            Optional(Pointer(to=random_state)), X.schema().names.copy(),
        )

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, mut random_state: RandomState, monitor: F,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X._numeric_input(), y, sample_weight^, monitor,
            Optional(Pointer(to=random_state)), X.schema().names.copy(),
        )

    def fit[origin: MutOrigin](
        ref[origin] self, X: Self.Input, y: Self.Target,
        *, sample_weight: Self.SampleWeight, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight), random_state=random_state)

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        *, sample_weight: Self.SampleWeight, mut random_state: RandomState, monitor: F,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight), random_state=random_state, monitor=monitor)

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        *, sample_weight: Self.SampleWeight, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight), random_state=random_state)

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        *, sample_weight: Self.SampleWeight, mut random_state: RandomState, monitor: F,
    ) raises -> ref[self] Self:
        return self.fit(X, y, _boosting_weights_view(sample_weight), random_state=random_state, monitor=monitor)

    def _fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight], monitor: F,
    ) raises -> ref[self] Self:
        var names = X.schema().names.copy()
        return self._fit(X._numeric_input(), y, sample_weight^, monitor, names^)

    def _fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight], monitor: F,
        var names: Optional[List[String]] = None,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X, y, sample_weight^, monitor,
            Optional[MutPointer[RandomState, MutUntrackedOrigin]](), names^,
        )

    def _fit_with_rng[origin: MutOrigin, rng_origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight], monitor: F,
        rng: Optional[MutPointer[RandomState, rng_origin]],
        var names: Optional[List[String]] = None,
    ) raises -> ref[self] Self:
        ref params = self._params
        params._validate()
        check_2d[Self](X.ndim)
        check_array_shape[Self](X.shape[0], X.shape[1])
        var columns = X.shape[1]
        var features = Self._encode(X, columns)
        if y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1):
            raise Error("ValueError: y must be a vector or single-column matrix")
        check_consistent_length(features.shape[0], y.shape[0])
        var target = y.view_with_layout(Shape(y.shape[0]), NDArrayStrides(y.strides[0]), y.offset)
        for i in range(target.size):
            if not isfinite(_at(target, i)):
                raise Error("ValueError: y must be finite")
        if sample_weight:
            check_sample_weight(sample_weight.value(), target.size)
        var weighted = Bool(sample_weight)
        var weights = sample_weight.take() if weighted else full[DType.float64](Shape(target.size), 1.0)
        var borrowed_rng = Bool(rng)
        var seeded = not borrowed_rng and Bool(params.random_state)
        var continuing = params.warm_start and Bool(self._state)
        if continuing:
            ref previous = self._state.value()
            if borrowed_rng != previous.borrowed_rng:
                raise Error("ValueError: warm start requires consistent use of a borrowed random_state")
        var patience = params.n_iter_no_change.or_else(0)
        var X_val = Features(Shape(0, columns))
        var y_val = Values(Shape(0))
        var w_val = Values(Shape(0))
        if patience > 0:
            var n_val = Int(ceil(params.validation_fraction * Float64(target.size)))
            if n_val >= target.size:
                raise Error("ValueError: validation split would leave no training rows")
            var rows: Indices
            if seeded:
                var split_rng = RandomState(params.random_state.value())
                rows = split_rng.permutation(target.size)
            elif rng:
                rows = rng.value()[].permutation(target.size)
            else:
                # Release the lease before a custom initializer can use the global stream.
                with check_random_state() as stream:
                    rows = stream[].permutation(target.size)
            X_val = _take_rows(features, rows, 0, n_val)
            y_val = _take_rows(target, rows, 0, n_val)
            w_val = _take_rows(weights, rows, 0, n_val)
            features = _take_rows(features, rows, n_val, target.size)
            weights = _take_rows(weights, rows, n_val, target.size)
            target = _take_rows(target, rows, n_val, target.size)

        var loss = _StageLoss(params.loss.copy(), params.alpha, 0.5)
        var state: Self._State
        if continuing:
            if columns != self.n_features_in_ or params.n_estimators < self.n_estimators_:
                raise Error("ValueError: warm start requires the fitted feature count and at least the fitted stage count")
            state = self._state.value().copy()
        else:
            var initial = Float64(0)
            var initializer = Optional[Self.Initializer]()
            if params.init.isa[Self.Initializer]():
                initializer = self._fit_initializer(features, target, weights, weighted)
            elif not params.init.isa[String]():
                var baseline_weights = Optional[Values]()
                if weighted:
                    baseline_weights = weights.view_with_layout(weights.shape, weights.strides, weights.offset)
                initial = loss.baseline(target, baseline_weights)
            state = Self._State(initial, initializer^, None, borrowed_rng, List[_RegressionTree](),
                List[Float64](), List[Float64](), List[Float64]())

        var owned_rng = Optional[RandomState]()
        if state.rng:
            owned_rng = state.rng.take()
        if seeded and not continuing:
            owned_rng = RandomState(params.random_state.value())
        var template = params._tree()
        var begin = len(state.trees)
        if owned_rng:
            self._fit_stages(
                state, owned_rng.value(), loss^, template, features, target, weights,
                X_val, y_val, w_val, monitor,
            )
        elif rng:
            self._fit_stages(
                state, rng.value()[], loss^, template, features, target, weights,
                X_val, y_val, w_val, monitor,
            )
        else:
            with check_random_state() as stream:
                self._fit_stages(
                    state, stream[], loss^, template, features, target, weights,
                    X_val, y_val, w_val, monitor,
                )
        state.rng = owned_rng^
        var train_score = _vector(state.train)
        var oob_scores = _vector(state.oob)
        var oob_improvement = _vector(state.improvement)
        var oob_score = Optional[Float64]()
        if state.oob:
            oob_score = state.oob[len(state.oob) - 1]
            if params.subsample == 1 and len(state.trees) > begin and len(state.trees) == params.n_estimators:
                oob_score = nan[DType.float64]()
        var warnings = List[FitWarning]()
        if params.criterion != "deprecated":
            warnings.append(FitWarning("FutureWarning", "The parameter `criterion` is deprecated and has no effect."))
        if y.ndim == 2:
            warnings.append(FitWarning("DataConversionWarning", "A column-vector y was passed when a 1d array was expected."))
        var max_features = template._build_settings(target.size, columns)
        self.n_features_in_ = columns
        self.feature_names_in_ = names^
        self.n_estimators_ = len(state.trees)
        self.n_trees_per_iteration_ = 1
        self.max_features_ = max_features
        self.train_score_ = train_score^
        self.oob_scores_ = oob_scores^
        self.oob_improvement_ = oob_improvement^
        self.oob_score_ = oob_score
        self.fit_warnings = warnings^
        self._state = state^
        return self

    def _fit_initializer(
        self, features: Features, target: Values, weights: Values, weighted: Bool,
    ) raises -> Self.Initializer:
        var model = clone(self._params.init[Self.Initializer])
        comptime if Self.Initializer.Input == Features:
            Self._fit_initializer_model(model, rebind[Self.Initializer.Input](features), target, weights, weighted)
        else:
            var promoted = features.astype[DType.float64]()
            Self._fit_initializer_model(model, rebind[Self.Initializer.Input](promoted), target, weights, weighted)
        return model^

    @staticmethod
    def _fit_initializer_model(
        mut model: Self.Initializer, X: Self.Initializer.Input,
        target: Values, weights: Values, weighted: Bool,
    ) raises:
        ref y = rebind[Self.Initializer.Target](target)
        if weighted:
            comptime if conforms_to(Self.Initializer, WeightedSupervisedEstimator):
                comptime if Self.Initializer.SampleWeight == Values:
                    _ = model.fit(X, y, sample_weight=rebind[Self.Initializer.SampleWeight](weights))
                elif Self.Initializer.SampleWeight == Features:
                    var narrow = weights.astype[DType.float32]()
                    _ = model.fit(X, y, sample_weight=rebind[Self.Initializer.SampleWeight](narrow))
                else:
                    raise Error("ValueError: the initial estimator requires another sample weight representation")
            else:
                raise Error("ValueError: the initial estimator does not support sample weights")
        else:
            _ = model.fit(X, y)

    @staticmethod
    def _initial_predictions(state: Self._State, features: Features) raises -> Values:
        if state.initializer:
            ref initializer = state.initializer.value()
            var raw: Values
            comptime if Self.Initializer.Input == Features:
                raw = rebind_var[Values](initializer.predict(rebind[Self.Initializer.Input](features)))
            else:
                var promoted = features.astype[DType.float64]()
                raw = rebind_var[Values](initializer.predict(rebind[Self.Initializer.Input](promoted)))
            if raw.ndim != 1 and (raw.ndim != 2 or raw.shape[1] != 1):
                raise Error("ValueError: initial predictions must be a vector or single-column matrix")
            if raw.shape[0] != features.shape[0]:
                raise Error("ValueError: the initial estimator must predict one value per sample")
            if raw.ndim == 2:
                raw = raw.view_with_layout(Shape(raw.shape[0]), NDArrayStrides(raw.strides[0]), raw.offset)
            for i in range(raw.size):
                if not isfinite(_at(raw, i)):
                    raise Error("ValueError: initial predictions must be finite")
            if not raw.is_c_contiguous():
                return raw.contiguous()
            return raw^
        return full[DType.float64](Shape(features.shape[0]), state.init)

    def _fit_stages[F: GradientBoostingMonitor](
        self, mut state: Self._State, mut rng: RandomState,
        var loss: _StageLoss, template: _RegressionTree,
        features: Features, target: Values, weights: Values,
        X_val: Features, y_val: Values, w_val: Values, monitor: F,
    ) raises:
        ref params = self._params
        var patience = params.n_iter_no_change.or_else(0)
        var prepared = template.prepare_fit(features, target)
        var n = target.size
        var raw = Self._initial_predictions(state, features)
        for tree in state.trees:
            raw = _advance(raw, tree, features, params.learning_rate)
        var raw_val = Values(Shape(0))
        if patience > 0:
            raw_val = Self._initial_predictions(state, X_val)
        var val_mask = List[Bool](length=y_val.size, fill=True)
        var history = List[Float64](length=patience, fill=inf[DType.float64]())
        var do_oob = params.subsample < 1.0
        var n_inbag = max(1, Int(params.subsample * Float64(n)))
        var n_oob = n - n_inbag
        var mask = List[Bool](length=n, fill=True)
        var stage_weights = Values(Shape(n))
        var begin = len(state.trees)
        var old_oob_count = len(state.oob)
        for stage in range(begin, params.n_estimators):
            var in_bag = 0
            for i in range(n):
                if do_oob:
                    # Consume all n uniforms before the tree draws its splitter seed.
                    mask[i] = rng.random_sample() * Float64(n - i) < Float64(n_inbag - in_bag)
                    in_bag += Int(mask[i])
                stage_weights.unsafe_set(i, _at(weights, i) if mask[i] else 0.0)
            var previous_oob = Float64(0)
            if do_oob:
                if stage == 0:
                    previous_oob = loss.score(target, raw, weights, mask, False, n_oob)
                elif state.oob:
                    previous_oob = state.oob[stage - 1]
            loss.set_huber_delta(target, raw, weights)
            for i in range(n):
                var gradient = loss.negative_gradient(_at(target, i) - raw.unsafe_get(i))
                if not isfinite(gradient):
                    raise Error("ValueError: nonfinite stage gradient")
                prepared.y.unsafe_set(i, gradient)
            var tree = template.copy()
            _ = tree.fit_prepared_with_random_state(prepared, rng, sample_weight=stage_weights)
            if params.loss != "squared_error":
                _update_leaves(tree, tree.apply_encoded(features), target, raw, weights, mask, loss)
            raw = _advance(raw, tree, features, params.learning_rate)
            state.trees.append(tree^)
            state.train.append(loss.score(target, raw, weights, mask, True, n_inbag))
            if do_oob:
                while len(state.oob) < stage:
                    state.oob.append(0.0)
                    state.improvement.append(0.0)
                var current = loss.score(target, raw, weights, mask, False, n_oob)
                state.oob.append(current)
                state.improvement.append(previous_oob - current)
            elif old_oob_count:
                state.oob.append(state.oob[stage % old_oob_count])
                state.improvement.append(state.improvement[stage % old_oob_count])
            if params.verbose > 1 or (params.verbose == 1 and (stage < 10 or (stage + 1) % 10 == 0)):
                print("Iteration", stage + 1, "training loss", state.train[stage])
            if monitor(GradientBoostingStage(
                stage, state.train[stage],
                Optional(state.oob[stage]) if do_oob else None,
                Optional(state.improvement[stage]) if do_oob else None,
            ), raw, mask):
                break
            if patience > 0:
                # sklearn's validation generator starts at its first tree even on continuation.
                raw_val = _advance(raw_val, state.trees[stage - begin], X_val, params.learning_rate)
                var validation_loss = loss.score(y_val, raw_val, w_val, val_mask, True, y_val.size)
                var improved = False
                for prior in history:
                    improved = improved or validation_loss + params.tol < prior
                if not improved:
                    break
                history[stage % patience] = validation_loss

    def init_(self) raises -> Float64:
        """Return the fitted initializer's constant prediction."""
        self._check_fitted()
        ref state = self._state.value()
        if state.initializer:
            raise Error("ValueError: use initial_estimator_() for a custom initializer")
        return state.init

    def initial_estimator_(self) raises -> Self.Initializer:
        """Return an owned copy of the fitted custom initializer."""
        self._check_fitted()
        ref initializer = self._state.value().initializer
        if not initializer:
            raise Error("ValueError: this model was fitted with a constant initializer")
        return initializer.value().copy()

    def estimators_(self) raises -> List[_RegressionTree]:
        """Return owned stage trees in order, one per stage."""
        self._check_fitted()
        return self._state.value().trees.copy()

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        self._check_fitted()
        self._check_input(X)
        var encoded = Self._encode(X, self.n_features_in_)
        ref state = self._state.value()
        var raw = Self._initial_predictions(state, encoded)
        for tree in state.trees:
            raw = _advance(raw, tree, encoded, self._params.learning_rate)
        return raw^

    def staged_predict(self, X: Self.Input) raises -> Self.Stages:
        self._check_fitted()
        self._check_input(X)
        var encoded = Self._encode(X, self.n_features_in_)
        ref state = self._state.value()
        var stages = Self.Stages(capacity=len(state.trees))
        var raw = Self._initial_predictions(state, encoded)
        for tree in state.trees:
            raw = _advance(raw, tree, encoded, self._params.learning_rate)
            stages.append(raw.copy())
        return stages^

    def apply(self, X: Self.Input) raises -> Values:
        self._check_fitted()
        self._check_input(X)
        var encoded = Self._encode(X, self.n_features_in_, allow_nan=True)
        ref trees = self._state.value().trees
        var count = len(trees)
        var result = Values(Shape(encoded.shape[0], count))
        for stage in range(count):
            var leaves = trees[stage].apply_encoded(encoded)
            for row in range(encoded.shape[0]):
                result.unsafe_set(row * count + stage, Float64(leaves.unsafe_get(row)))
        return result^

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Values] = None) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight=sample_weight)

    def _named_input(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Input:
        self._check_fitted()
        return _named_boosting_input(X, self.feature_names_in_)

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Prediction:
        return self.predict(self._named_input(X))

    def staged_predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Stages:
        return self.staged_predict(self._named_input(X))

    def apply(self, X: ColumnTable[Self.feature_dtype]) raises -> Values:
        # The reference applies the trees to positional columns.
        self._check_fitted()
        return self.apply(X._numeric_input())

    def score(
        self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        sample_weight: Optional[Values] = None,
    ) raises -> Float64:
        return self.score(self._named_input(X), y, sample_weight)

    def get_feature_importances(self) raises -> Self.FeatureImportances:
        self._check_fitted()
        var result = zeros[DType.float64](Shape(self.n_features_in_))
        for tree in self._state.value().trees:
            if tree.tree_.node_count > 1:
                var values = Tree().compute_feature_importances(tree.tree_, normalize=False)
                for j in range(result.size):
                    result.unsafe_set(j, result.unsafe_get(j) + values.unsafe_get(j))
        var total = numpy_sum(result)
        if total > 0:
            for j in range(result.size):
                result.unsafe_set(j, result.unsafe_get(j) / total)
        return result^

    def feature_importances_(self) raises -> Values:
        return self.get_feature_importances()
