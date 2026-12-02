# Adapted from scikit-learn. Copyright the scikit-learn developers.
# BSD-3-Clause, see families/ensemble/LICENSES/scikit-learn.txt.
"""Dense binary and multiclass gradient boosting over native regression trees."""

from std.math import inf, isfinite, nan
from std.sys import llvm_intrinsic
from std.utils import Variant

from numax.core.libm import exp
from std.math import log
from numojo import NDArray, Shape, Strides, full, zeros

from moxie.utils.multiclass import StringTarget, encode_column
from moxie.utils._random import RandomState, check_random_state
from moxie.base import (
    ClassifierClasses,
    FeatureImportancesProvider,
    LogProbabilityPredictor,
    NumericClassifierClasses,
    ProbabilityPredictor,
    SupervisedEstimator,
    WeightedSupervisedEstimator,
    clone,
)
from moxie.compose import ColumnTable
from moxie.metrics import accuracy_score
from moxie.model_selection import SplitSize, StratifiedShuffleSplit
from moxie.tree._classes import DecisionTreeClassifier, FeatureCount, SampleCount
from moxie.tree._records import Features, Indices, Values
from moxie.tree._tree import Tree
from moxie.warnings import FitWarning

from ._base import DecisionEnsemble, StagedPredictor
from ._gb import (
    GradientBoostingMonitor,
    GradientBoostingRegressor,
    GradientBoostingStage,
    _RegressionTree,
    _boosting_weights_view,
    _keep_boosting,
    _named_boosting_input,
    _vector,
)
from ._hist_gradient_boosting.common import _take_rows
from ._hist_gradient_boosting.losses import _ClassificationLoss, _log1pexp
from ._sampling import _at, check_sample_weight, numpy_sum


@fieldwise_init
struct GradientBoostingClassifierParams[
    Initializer: Copyable & Deinitable & SupervisedEstimator & ProbabilityPredictor = DecisionTreeClassifier[],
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
    var verbose: Int
    var max_leaf_nodes: Optional[Int]
    var warm_start: Bool
    var validation_fraction: Float64
    var n_iter_no_change: Optional[Int]
    var tol: Float64
    var ccp_alpha: Float64

    def _validate(self) raises:
        if self.loss not in ("log_loss", "exponential"):
            raise Error("ValueError: unknown gradient boosting classification loss")
        if self.criterion not in ("deprecated", "squared_error", "friedman_mse"):
            raise Error("ValueError: unknown gradient boosting criterion")
        if self.init.isa[String]() and self.init[String] != "zero":
            raise Error("ValueError: init must be None, 'zero', or a probabilistic classifier")
        if self.n_estimators < 1 or self.verbose < 0:
            raise Error("ValueError: n_estimators must be positive and verbose nonnegative")
        if not (self.subsample > 0 and self.subsample <= 1):
            raise Error("ValueError: subsample must be in (0, 1]")
        if not (self.validation_fraction > 0 and self.validation_fraction < 1):
            raise Error("ValueError: validation_fraction must be in (0, 1)")
        if not (self.learning_rate >= 0 and self.tol >= 0):
            raise Error("ValueError: learning_rate and tol must be nonnegative")
        if self.n_iter_no_change and self.n_iter_no_change.value() < 1:
            raise Error("ValueError: n_iter_no_change must be positive")
        if self.random_state:
            _ = RandomState(self.random_state.value())

    def _tree(self) raises -> _RegressionTree:
        return _RegressionTree(
            max_depth=self.max_depth,
            max_features=self.max_features.copy(),
            min_samples_split=self.min_samples_split.copy(),
            min_samples_leaf=self.min_samples_leaf.copy(),
            min_weight_fraction_leaf=self.min_weight_fraction_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            max_leaf_nodes=self.max_leaf_nodes,
            ccp_alpha=self.ccp_alpha,
        )


def _gradient_exp(x: Float64) -> Float64:
    # The reference gradients use platform exp. A one-ULP difference can
    # change the fitted split when two CART candidates have near-equal gains.
    return llvm_intrinsic["llvm.exp", Float64, has_side_effect=False](x)


@fieldwise_init
struct _Loss(Copyable, Movable):
    var log_loss: _ClassificationLoss
    var exponential: Bool

    def baseline(self, y: Values, weights: Values, zero: Bool) raises -> Values:
        var columns = self.log_loss.raw_columns()
        var result = zeros[DType.float64](Shape(columns))
        if zero:
            return result^
        var counts = List[Float64](length=self.log_loss._n_classes, fill=0.0)
        for i in range(y.size):
            counts[Int(y.unsafe_get(i))] += _at(weights, i)
        var total = numpy_sum(_vector(counts))
        if total == 0:
            raise Error("ValueError: sample weights sum to zero")
        var probabilities = Values(Shape(self.log_loss._n_classes))
        for k in range(probabilities.size):
            probabilities.unsafe_set(k, counts[k] / total)
        var logs = Values(Shape(columns))
        _probability_link(
            probabilities, 0, 1, result, 0, columns, self.exponential, logs,
        )
        return result^

    def gradients(self, y: Values, raw: Values, mut result: Values) raises:
        var columns = raw.shape[1]
        var exps = List[Float64](length=columns, fill=0.0)
        for i in range(y.size):
            var target = y.unsafe_get(i)
            if columns > 1:
                var _, total = self.log_loss._shifted_exponentials(raw, i, exps)
                for k in range(columns):
                    var indicator = Float64(target == Float64(k))
                    result.unsafe_set(i * columns + k, indicator - exps[k] / total)
            else:
                var value = raw.unsafe_get(i)
                var gradient: Float64
                if self.exponential:
                    var tail = _gradient_exp(value)
                    gradient = target / tail - (1 - target) * tail
                elif value > -37:
                    var tail = _gradient_exp(-value)
                    gradient = (target * tail - (1 - target)) / (1 + tail)
                else:
                    gradient = target - _gradient_exp(value)
                result.unsafe_set(i, gradient)

    def score(
        self, y: Values, raw: Values, weights: Values, mask: List[Bool],
        in_bag: Bool, count: Int,
    ) raises -> Float64:
        if count == 0:
            return nan[DType.float64]()
        var columns = raw.shape[1]
        var losses = Values(Shape(count))
        var selected_weights = Values(Shape(count))
        var exps = List[Float64](length=columns, fill=0.0)
        var j = 0
        for i in range(y.size):
            if mask[i] != in_bag:
                continue
            var target = y.unsafe_get(i)
            var value = raw.unsafe_get(i * columns)
            var loss: Float64
            if columns > 1:
                var peak, total = self.log_loss._shifted_exponentials(raw, i, exps)
                loss = (log(total) + peak) - raw.unsafe_get(i * columns + Int(target))
            elif self.exponential:
                var tail = exp(value)
                loss = target / tail + (1 - target) * tail
            else:
                loss = 2 * (_log1pexp(value) - target * value)
            var weight = _at(weights, i)
            losses.unsafe_set(j, weight * loss)
            selected_weights.unsafe_set(j, weight)
            j += 1
        var total = numpy_sum(selected_weights)
        if total == 0:
            raise Error("ValueError: sample weights sum to zero")
        return numpy_sum(losses) / total

    def update_tree(
        self, mut tree: _RegressionTree, leaves: Indices, y: Values, gradient: Values,
        weights: Values, mask: List[Bool], k: Int, columns: Int,
    ) raises:
        var numerator = List[Float64](length=tree.tree_.node_count, fill=0.0)
        var denominator = List[Float64](length=tree.tree_.node_count, fill=0.0)
        for row in range(y.size):
            if not mask[row]:
                continue
            var target = Float64(y.unsafe_get(row) == Float64(k if columns > 1 else 1))
            var g = gradient.unsafe_get(row)
            var weight = _at(weights, row)
            var weighted = weight * g
            var p = target - g
            var h = p * (1 - p) * weight
            if self.exponential:
                h = weighted if target == 1 else -weighted
            var leaf = Int(leaves.unsafe_get(row))
            numerator[leaf] += weighted
            denominator[leaf] += h
        var scale = Float64(columns - 1) / Float64(columns) if columns > 1 else 1.0
        for node in range(tree.tree_.node_count):
            var update = 0.0
            if abs(denominator[node]) > 1e-150:
                update = (numerator[node] * scale) / denominator[node]
            tree.tree_.value.unsafe_set(node, update)


def _probability_link(
    probabilities: Values, start: Int, stride: Int, mut raw: Values, offset: Int,
    columns: Int, exponential: Bool, mut logs: Values,
) raises:
    comptime eps = Float64(2.220446049250313e-16)
    if columns == 1:
        var p = probabilities.unsafe_get(start + stride).clamp(eps, 1 - eps)
        raw.unsafe_set(offset, log(p / (1 - p)) * (0.5 if exponential else 1.0))
    else:
        for k in range(columns):
            var p = probabilities.unsafe_get(start + k * stride).clamp(eps, 1 - eps)
            raw.unsafe_set(offset + k, p)
            logs.unsafe_set(k, log(p))
        var geometric_mean = exp(numpy_sum(logs) / Float64(columns))
        for k in range(columns):
            raw.unsafe_set(offset + k, log(raw.unsafe_get(offset + k) / geometric_mean))


def _initial_raw(baseline: Values, rows: Int) raises -> Values:
    var result = Values(Shape(rows, baseline.size))
    for i in range(rows):
        for k in range(baseline.size):
            result.unsafe_set(i * baseline.size + k, baseline.unsafe_get(k))
    return result^


def _advance_stage(
    mut raw: Values, stage: List[_RegressionTree], X: Features, rate: Float64,
) raises:
    var columns = len(stage)
    for k in range(columns):
        var prediction = stage[k].predict_encoded(X)
        for i in range(prediction.size):
            var offset = i * columns + k
            raw.unsafe_set(offset, raw.unsafe_get(offset) + rate * prediction.unsafe_get(i))


@fieldwise_init
struct _ClassifierState[Initializer: Copyable & Deinitable](Copyable, Movable):
    var baseline: Values
    var initializer: Optional[Self.Initializer]
    var rng: Optional[RandomState]
    var borrowed_rng: Bool
    var trees: List[List[_RegressionTree]]
    var train: List[Float64]
    var oob: List[Float64]
    var improvement: List[Float64]


struct GradientBoostingClassifier[
    feature_dtype: DType = DType.float64,
    label_dtype: DType = DType.float64,
    string_labels: Bool = False,
    Initializer: Copyable & Deinitable & SupervisedEstimator & ProbabilityPredictor = DecisionTreeClassifier[],
](
    Copyable, DecisionEnsemble, LogProbabilityPredictor, StagedPredictor,
    WeightedSupervisedEstimator, FeatureImportancesProvider, Sized,
    ClassifierClasses, NumericClassifierClasses where not string_labels,
):
    """Gradient-boosted CART for dense binary and multiclass classification."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime ClassLabelDType = Self.label_dtype
    comptime Target = StringTarget if Self.string_labels else NDArray[Self.label_dtype]
    comptime Prediction = Self.Target
    comptime Classes = List[String] if Self.string_labels else NDArray[Self.label_dtype]
    comptime SampleWeight = Values
    comptime Decision = Values
    comptime Probabilities = Values
    comptime FeatureImportances = Values
    comptime Stages = List[Self.Prediction]
    comptime Params = GradientBoostingClassifierParams[Self.Initializer]
    comptime _State = _ClassifierState[Self.Initializer]
    comptime _Init = Variant[NoneType, String, Self.Initializer]

    var _params: Self.Params
    var _state: Optional[Self._State]
    var classes_: Self.Classes
    var n_classes_: Int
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
        out self, *, var loss: String = "log_loss", learning_rate: Float64 = 0.1,
        n_estimators: Int = 100, subsample: Float64 = 1.0, var criterion: String = "deprecated",
        var min_samples_split: SampleCount = 2, var min_samples_leaf: SampleCount = 1,
        min_weight_fraction_leaf: Float64 = 0.0, max_depth: Optional[Int] = 3,
        min_impurity_decrease: Float64 = 0.0, var init: Self._Init = NoneType(),
        random_state: Optional[Int] = None, var max_features: FeatureCount = NoneType(),
        verbose: Int = 0, max_leaf_nodes: Optional[Int] = None, warm_start: Bool = False,
        validation_fraction: Float64 = 0.1, n_iter_no_change: Optional[Int] = None,
        tol: Float64 = 0.0001, ccp_alpha: Float64 = 0.0,
    ) raises:
        self = Self(Self.Params(
            loss^, learning_rate, n_estimators, subsample, criterion^, min_samples_split^,
            min_samples_leaf^, min_weight_fraction_leaf, max_depth, min_impurity_decrease,
            init^, random_state, max_features^, verbose, max_leaf_nodes, warm_start,
            validation_fraction, n_iter_no_change, tol, ccp_alpha,
        ))

    def __init__(out self, var params: Self.Params) raises:
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), "features must be Float32 or Float64"
        comptime assert Self.Initializer.Input == Features or Self.Initializer.Input == Values, (
            "init must accept a dense Float32 or Float64 array"
        )
        comptime assert Self.Initializer.Target == Values, "init must accept Float64 encoded class labels"
        comptime assert Self.Initializer.Probabilities == Values or Self.Initializer.Probabilities == List[Values], (
            "init must predict a Float64 probability matrix or a single-output list of matrices"
        )
        if params.init.isa[Self.Initializer]():
            params.init = Self._Init(clone(params.init[Self.Initializer]))
        self._params = params^
        self._state = None
        comptime if Self.string_labels:
            self.classes_ = rebind_var[Self.Classes](List[String]())
        else:
            self.classes_ = rebind_var[Self.Classes](NDArray[Self.label_dtype](Shape(0)))
        self.n_classes_ = 0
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

    def set_params[origin: MutOrigin](
        ref[origin] self, *, n_estimators: Int,
    ) raises -> ref[self] Self:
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
            raise Error("NotFittedError: GradientBoostingClassifier must be fitted")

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
        var sample_weight: Optional[Values],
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
            stream=Optional(Pointer(to=random_state)),
        )

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: Self.Input, y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, mut random_state: RandomState, monitor: F,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X, y, sample_weight^, monitor,
            stream=Optional(Pointer(to=random_state)),
        )

    def fit[origin: MutOrigin](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X._numeric_input(), y, sample_weight^, _keep_boosting,
            X.schema().names.copy(), stream=Optional(Pointer(to=random_state)),
        )

    def fit[origin: MutOrigin, F: GradientBoostingMonitor](
        ref[origin] self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight] = None,
        *, mut random_state: RandomState, monitor: F,
    ) raises -> ref[self] Self:
        return self._fit_with_rng(
            X._numeric_input(), y, sample_weight^, monitor,
            X.schema().names.copy(), stream=Optional(Pointer(to=random_state)),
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
        return self._fit_with_rng(X, y, sample_weight^, monitor, names^)

    def _fit_with_rng[
        origin: MutOrigin, F: GradientBoostingMonitor, rng_origin: MutOrigin = MutUntrackedOrigin,
    ](
        ref[origin] self, X: Self.Input, y: Self.Target,
        var sample_weight: Optional[Self.SampleWeight], monitor: F,
        var names: Optional[List[String]] = None,
        *, stream: Optional[Pointer[RandomState, rng_origin]] = Optional[Pointer[RandomState, rng_origin]](),
    ) raises -> ref[self] Self:
        ref params = self._params
        params._validate()
        if X.ndim != 2 or X.shape[1] == 0:
            raise Error("ValueError: X must be a nonempty matrix")
        var columns = X.shape[1]
        var features = GradientBoostingRegressor[Self.feature_dtype]._encode(X, columns)
        var fitted_classes: Self.Classes
        var codes: Indices
        var class_count: Int
        var column_vector: Bool
        comptime if Self.string_labels:
            ref labels = rebind[StringTarget](y)
            if labels.columns() != 1 or labels.rows() != features.shape[0]:
                raise Error("ValueError: y must have one label per row")
            var encoding = encode_column(labels)
            class_count = encoding.index.counts.size
            codes = encoding.index.inverse.copy()
            fitted_classes = rebind_var[Self.Classes](encoding.classes.copy())
            column_vector = labels.rank() == 2
        else:
            ref labels = rebind[NDArray[Self.label_dtype]](y)
            var valid_rank = labels.ndim == 1 or (labels.ndim == 2 and labels.shape[1] == 1)
            if not valid_rank or labels.shape[0] != features.shape[0]:
                raise Error("ValueError: y must have one label per row")
            var encoding = encode_column(labels)
            class_count = encoding.index.counts.size
            codes = encoding.index.inverse.copy()
            fitted_classes = rebind_var[Self.Classes](encoding.classes.copy())
            column_vector = labels.ndim == 2
        var target = codes.astype[DType.float64]()
        if sample_weight:
            ref weight = sample_weight.value()
            check_sample_weight(weight, target.size)
            var totals = List[Float64](length=class_count, fill=0.0)
            for i in range(target.size):
                totals[Int(target.unsafe_get(i))] += _at(weight, i)
            var active = 0
            for total in totals:
                active += Int(total != 0)
            if active < 2:
                raise Error("ValueError: a minimum of 2 classes with nonzero weight is required")
        if class_count < 2:
            raise Error("ValueError: a minimum of 2 classes is required")
        if class_count > 2 and params.loss == "exponential":
            raise Error("ValueError: exponential loss is only supported for binary classification")
        var loss = _Loss(_ClassificationLoss(class_count), params.loss == "exponential")
        var weighted = Bool(sample_weight)
        var weights = (
            sample_weight.take() if sample_weight
            else full[DType.float64](Shape(target.size), 1.0)
        )
        var borrowed_rng = Bool(stream)
        var seeded = not borrowed_rng and Bool(params.random_state)
        var continuing = params.warm_start and Bool(self._state)
        if continuing:
            ref previous = self._state.value()
            if borrowed_rng != previous.borrowed_rng:
                raise Error("ValueError: warm start requires consistent use of a borrowed random_state")
        var owned_rng = Optional[RandomState]()
        if seeded and not continuing:
            owned_rng = RandomState(params.random_state.value())
        var patience = params.n_iter_no_change.or_else(0)
        var X_val = Features(Shape(0, columns))
        var y_val = Values(Shape(0))
        var w_val = Values(Shape(0))
        if patience > 0:
            var splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=SplitSize(params.validation_fraction),
            )
            var labels = Optional[Indices](codes^)
            var splits: StratifiedShuffleSplit.Splits
            if stream:
                splits = splitter.split(target.size, stream.value()[], labels)
            else:
                # Release the default-stream lease before fitting a component.
                with check_random_state(params.random_state) as split_rng:
                    splits = splitter.split(target.size, split_rng[], labels)
            var first = splits.next()
            var split = first.take()
            X_val = _take_rows(features, split.test, 0, split.test.size)
            y_val = _take_rows(target, split.test, 0, split.test.size)
            w_val = _take_rows(weights, split.test, 0, split.test.size)
            features = _take_rows(features, split.train, 0, split.train.size)
            target = _take_rows(target, split.train, 0, split.train.size)
            weights = _take_rows(weights, split.train, 0, split.train.size)
            var observed = List[Bool](length=class_count, fill=False)
            for i in range(target.size):
                observed[Int(target.unsafe_get(i))] = True
            for present in observed:
                if not present:
                    raise Error("ValueError: training split is missing some classes")
        var state: Self._State
        if continuing:
            if columns != self.n_features_in_ or class_count != self.n_classes_:
                raise Error("ValueError: warm-start feature or class count changed")
            if params.n_estimators < self.n_estimators_:
                raise Error("ValueError: warm start requires nondecreasing n_estimators")
            comptime if Self.string_labels:
                if rebind[List[String]](self.classes_) != rebind[List[String]](fitted_classes):
                    raise Error("ValueError: warm-start class labels changed")
            else:
                ref previous = rebind[NDArray[Self.label_dtype]](self.classes_)
                ref current = rebind[NDArray[Self.label_dtype]](fitted_classes)
                for i in range(class_count):
                    if previous.unsafe_get(i) != current.unsafe_get(i):
                        raise Error("ValueError: warm-start class labels changed")
            state = self._state.value().copy()
        else:
            var initializer = Optional[Self.Initializer]()
            if params.init.isa[Self.Initializer]():
                initializer = self._fit_initializer(features, target, weights, weighted)
            state = Self._State(
                loss.baseline(target, weights, params.init.isa[String]() or Bool(initializer)),
                initializer^, None, borrowed_rng,
                List[List[_RegressionTree]](), List[Float64](), List[Float64](), List[Float64](),
            )
        if state.rng:
            owned_rng = state.rng.take()
        var template = params._tree()
        var raw = self._initial_predictions(state, features)
        var raw_val = self._initial_predictions(state, X_val)
        if owned_rng:
            self._fit_stages(
                state, owned_rng.value(), loss, template, features, target, weights,
                X_val, y_val, w_val, monitor, raw^, raw_val^,
            )
        elif stream:
            self._fit_stages(
                state, stream.value()[], loss, template, features, target, weights,
                X_val, y_val, w_val, monitor, raw^, raw_val^,
            )
        else:
            with check_random_state() as rng:
                self._fit_stages(
                    state, rng[], loss, template, features, target, weights,
                    X_val, y_val, w_val, monitor, raw^, raw_val^,
                )
        state.rng = owned_rng^
        var max_features = template._build_settings(target.size, columns)
        var train_score = _vector(state.train)
        var oob_scores = _vector(state.oob)
        var oob_improvement = _vector(state.improvement)
        var warnings = List[FitWarning]()
        if params.criterion != "deprecated":
            warnings.append(FitWarning(
                "FutureWarning", "The parameter `criterion` is deprecated and has no effect.",
            ))
        if column_vector:
            warnings.append(FitWarning(
                "DataConversionWarning", "A column-vector y was passed when a 1d array was expected.",
            ))
        self.classes_ = fitted_classes^
        self.n_classes_ = class_count
        self.n_features_in_ = columns
        self.feature_names_in_ = names^
        self.n_estimators_ = len(state.trees)
        self.n_trees_per_iteration_ = state.baseline.size
        self.max_features_ = max_features
        self.train_score_ = train_score^
        self.oob_scores_ = oob_scores^
        self.oob_improvement_ = oob_improvement^
        self.oob_score_ = None
        if state.oob:
            self.oob_score_ = state.oob[len(state.oob) - 1]
            if params.subsample == 1 and len(state.trees) == params.n_estimators:
                self.oob_score_ = nan[DType.float64]()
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
    def _initializer_probabilities(model: Self.Initializer, X: Self.Initializer.Input) raises -> Values:
        var result = model.predict_proba(X)
        comptime if Self.Initializer.Probabilities == Values:
            return rebind_var[Values](result^)
        else:
            var matrices = rebind_var[List[Values]](result^)
            if len(matrices) != 1:
                raise Error("ValueError: the initial estimator must return single-output probabilities")
            return matrices.pop()

    def _initial_predictions(self, state: Self._State, features: Features) raises -> Values:
        var rows = features.shape[0]
        if not state.initializer or rows == 0:
            return _initial_raw(state.baseline, rows)
        ref model = state.initializer.value()
        var probabilities: Values
        comptime if Self.Initializer.Input == Features:
            probabilities = Self._initializer_probabilities(model, rebind[Self.Initializer.Input](features))
        else:
            var promoted = features.astype[DType.float64]()
            probabilities = Self._initializer_probabilities(model, rebind[Self.Initializer.Input](promoted))
        var columns = state.baseline.size
        var classes = 2 if columns == 1 else columns
        if probabilities.ndim != 2 or probabilities.shape[0] != rows or probabilities.shape[1] != classes:
            raise Error("ValueError: the initial estimator must return one probability per sample and class")
        var raw = Values(Shape(rows, columns))
        var logs = Values(Shape(columns))
        var exponential = self._params.loss == "exponential"
        var row_stride = probabilities.strides[0]
        var col_stride = probabilities.strides[1]
        for row in range(rows):
            var start = row * row_stride
            for k in range(classes):
                if not isfinite(probabilities.unsafe_get(start + k * col_stride)):
                    raise Error("ValueError: initial probabilities must be finite")
            _probability_link(probabilities, start, col_stride, raw, row * columns, columns, exponential, logs)
        return raw^

    def _fit_stages[F: GradientBoostingMonitor](
        self, mut state: Self._State, mut rng: RandomState, loss: _Loss, template: _RegressionTree,
        features: Features, target: Values, weights: Values,
        X_val: Features, y_val: Values, w_val: Values, monitor: F,
        var raw: Values, var raw_val: Values,
    ) raises:
        ref params = self._params
        var n = target.size
        var columns = state.baseline.size
        var prepared = template.prepare_fit(features, target)
        for stage in state.trees:
            _advance_stage(raw, stage, features, params.learning_rate)
        var gradients = Values(raw.shape)
        var val_mask = List[Bool](length=y_val.size, fill=True)
        var patience = params.n_iter_no_change.or_else(0)
        var history = List[Float64](length=patience, fill=inf[DType.float64]())
        var do_oob = params.subsample < 1
        var n_inbag = max(1, Int(params.subsample * Float64(n)))
        var n_oob = n - n_inbag
        var mask = List[Bool](length=n, fill=True)
        var stage_weights = Values(Shape(n))
        var begin = len(state.trees)
        var old_oob_count = len(state.oob)
        for iteration in range(begin, params.n_estimators):
            var in_bag = 0
            for i in range(n):
                if do_oob:
                    mask[i] = rng.random_sample() * Float64(n - i) < Float64(n_inbag - in_bag)
                    in_bag += Int(mask[i])
                stage_weights.unsafe_set(i, _at(weights, i) if mask[i] else 0.0)
            var previous_oob = 0.0
            if do_oob:
                if iteration == 0:
                    previous_oob = loss.score(target, raw, weights, mask, False, n_oob)
                elif state.oob:
                    previous_oob = state.oob[iteration - 1]
            # All trees in a stage use gradients from the same pre-stage margins.
            loss.gradients(target, raw, gradients)
            var stage = List[_RegressionTree](capacity=columns)
            for k in range(columns):
                for row in range(n):
                    var gradient = gradients.unsafe_get(row * columns + k)
                    if not isfinite(gradient):
                        raise Error("ValueError: nonfinite stage gradient")
                    prepared.y.unsafe_set(row, gradient)
                var tree = template.copy()
                _ = tree.fit_prepared_with_random_state(
                    prepared, rng, sample_weight=stage_weights,
                )
                var leaves = tree.apply_encoded(features)
                loss.update_tree(tree, leaves, target, prepared.y, weights, mask, k, columns)
                for row in range(n):
                    var offset = row * columns + k
                    var node = Int(leaves.unsafe_get(row))
                    var update = tree.tree_.value.unsafe_get(node)
                    raw.unsafe_set(offset, raw.unsafe_get(offset) + params.learning_rate * update)
                stage.append(tree^)
            state.trees.append(stage^)
            state.train.append(loss.score(target, raw, weights, mask, True, n_inbag))
            if do_oob:
                while len(state.oob) < iteration:
                    state.oob.append(0.0)
                    state.improvement.append(0.0)
                var current = loss.score(target, raw, weights, mask, False, n_oob)
                state.oob.append(current)
                state.improvement.append(previous_oob - current)
            elif old_oob_count:
                state.oob.append(state.oob[iteration % old_oob_count])
                state.improvement.append(state.improvement[iteration % old_oob_count])
            if params.verbose > 1 or (
                params.verbose == 1 and (iteration < 10 or (iteration + 1) % 10 == 0)
            ):
                print("Iteration", iteration + 1, "training loss", state.train[iteration])
            if monitor(GradientBoostingStage(
                iteration, state.train[iteration],
                Optional(state.oob[iteration]) if do_oob else None,
                Optional(state.improvement[iteration]) if do_oob else None,
            ), raw, mask):
                break
            if patience > 0:
                _advance_stage(raw_val, state.trees[iteration - begin], X_val, params.learning_rate)
                var validation_loss = loss.score(y_val, raw_val, w_val, val_mask, True, y_val.size)
                var improved = False
                for prior in history:
                    improved = improved or validation_loss + params.tol < prior
                if not improved:
                    break
                history[iteration % patience] = validation_loss

    def _encoded(self, X: Self.Input, *, allow_nan: Bool = False) raises -> Features:
        self._check_fitted()
        return GradientBoostingRegressor[Self.feature_dtype]._encode(
            X, self.n_features_in_, allow_nan=allow_nan,
        )

    def _raw(self, X: Self.Input) raises -> Values:
        var encoded = self._encoded(X)
        ref state = self._state.value()
        var raw = self._initial_predictions(state, encoded)
        for stage in state.trees:
            _advance_stage(raw, stage, encoded, self._params.learning_rate)
        return raw^

    def _staged[Output: Movable & Deinitable, F: def(Values) raises -> Output](
        self, X: Self.Input, convert: F,
    ) raises -> List[Output]:
        var encoded = self._encoded(X)
        ref state = self._state.value()
        var raw = self._initial_predictions(state, encoded)
        var result = List[Output](capacity=len(state.trees))
        for stage in state.trees:
            _advance_stage(raw, stage, encoded, self._params.learning_rate)
            result.append(convert(raw))
        return result^

    def _decision(self, var raw: Values) raises -> Values:
        if self.n_classes_ == 2:
            return raw.view_with_layout(Shape(raw.shape[0]), Strides(1), raw.offset)
        return raw^

    def _proba(self, raw: Values) raises -> Values:
        if self._params.loss == "exponential":
            var result = Values(Shape(raw.shape[0], 2))
            for row in range(raw.shape[0]):
                var positive = 1 / (1 + exp(-2 * raw.unsafe_get(row)))
                result.unsafe_set(2 * row, 1 - positive)
                result.unsafe_set(2 * row + 1, positive)
            return result^
        return _ClassificationLoss(self.n_classes_).predict_proba(raw)

    def _label_code(self, raw: Values, row: Int) -> Int:
        if self.n_classes_ == 2:
            return Int(raw.unsafe_get(row) >= 0)
        var best = 0
        var offset = row * self.n_classes_
        for k in range(1, self.n_classes_):
            if raw.unsafe_get(offset + k) > raw.unsafe_get(offset + best):
                best = k
        return best

    def _labels(self, raw: Values) raises -> Self.Prediction:
        var rows = raw.shape[0]
        comptime if Self.string_labels:
            ref classes = rebind[List[String]](self.classes_)
            var result = List[String](capacity=rows)
            for row in range(rows):
                result.append(classes[self._label_code(raw, row)].copy())
            return rebind_var[Self.Prediction](StringTarget(result))
        else:
            ref classes = rebind[NDArray[Self.label_dtype]](self.classes_)
            var result = NDArray[Self.label_dtype](Shape(rows))
            for row in range(rows):
                result.unsafe_set(row, classes.unsafe_get(self._label_code(raw, row)))
            return rebind_var[Self.Prediction](result^)

    def decision_function(self, X: Self.Input) raises -> Self.Decision:
        return self._decision(self._raw(X))

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self._labels(self._raw(X))

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return self._proba(self._raw(X))

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities:
        var probabilities = self.predict_proba(X)
        for i in range(probabilities.size):
            probabilities.unsafe_set(i, log(probabilities.unsafe_get(i)))
        return probabilities^

    def staged_decision_function(self, X: Self.Input) raises -> List[Values]:
        def decision(raw: Values) raises {imm self} -> Values:
            return self._decision(raw.copy())

        return self._staged(X, decision)

    def staged_predict(self, X: Self.Input) raises -> Self.Stages:
        def labels(raw: Values) raises {imm self} -> Self.Prediction:
            return self._labels(raw)

        return self._staged(X, labels)

    def staged_predict_proba(self, X: Self.Input) raises -> List[Values]:
        def probabilities(raw: Values) raises {imm self} -> Values:
            return self._proba(raw)

        return self._staged(X, probabilities)

    def get_classes(self) raises -> Self.Target:
        self._check_fitted()
        comptime if Self.string_labels:
            return rebind_var[Self.Target](StringTarget(rebind[List[String]](self.classes_)))
        else:
            return rebind_var[Self.Target](self.classes_.copy())

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Values] = None,
    ) raises -> Float64:
        var prediction = self.predict(X)
        comptime if Self.string_labels:
            return accuracy_score(
                rebind[StringTarget](y), rebind[StringTarget](prediction),
                sample_weight=sample_weight,
            )
        else:
            return accuracy_score(
                rebind[NDArray[Self.label_dtype]](y),
                rebind[NDArray[Self.label_dtype]](prediction),
                sample_weight=sample_weight,
            )

    def init_(self) raises -> Values:
        """Return the initializer's fitted raw margins in stage column order."""
        self._check_fitted()
        ref state = self._state.value()
        if state.initializer:
            raise Error("ValueError: use initial_estimator_() for a custom initializer")
        return state.baseline.copy()

    def initial_estimator_(self) raises -> Self.Initializer:
        """Return an owned copy of the fitted custom initializer."""
        self._check_fitted()
        ref state = self._state.value()
        if not state.initializer:
            raise Error("ValueError: no custom initial estimator is fitted")
        return state.initializer.value().copy()

    def estimators_(self) raises -> List[List[_RegressionTree]]:
        """Return independent tree copies in stage-major class order."""
        self._check_fitted()
        return self._state.value().trees.copy()

    def apply(self, X: Self.Input) raises -> Values:
        var encoded = self._encoded(X, allow_nan=True)
        ref stages = self._state.value().trees
        var columns = self.n_trees_per_iteration_
        var result = Values(Shape(encoded.shape[0], self.n_estimators_, columns))
        for stage in range(self.n_estimators_):
            for k in range(columns):
                var leaves = stages[stage][k].apply_encoded(encoded)
                for row in range(encoded.shape[0]):
                    var offset = (row * self.n_estimators_ + stage) * columns + k
                    result.unsafe_set(offset, Float64(leaves.unsafe_get(row)))
        return result^

    def _named_input(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Input:
        self._check_fitted()
        return _named_boosting_input(X, self.feature_names_in_)

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Prediction:
        return self.predict(self._named_input(X))

    def staged_predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Stages:
        return self.staged_predict(self._named_input(X))

    def decision_function(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Decision:
        return self.decision_function(self._named_input(X))

    def predict_proba(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Probabilities:
        return self.predict_proba(self._named_input(X))

    def predict_log_proba(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Probabilities:
        return self.predict_log_proba(self._named_input(X))

    def staged_decision_function(self, X: ColumnTable[Self.feature_dtype]) raises -> List[Values]:
        return self.staged_decision_function(self._named_input(X))

    def staged_predict_proba(self, X: ColumnTable[Self.feature_dtype]) raises -> List[Values]:
        return self.staged_predict_proba(self._named_input(X))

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
        for stage in self._state.value().trees:
            for tree in stage:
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
