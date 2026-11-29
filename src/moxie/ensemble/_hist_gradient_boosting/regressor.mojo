# scikit-learn developers, BSD-3-Clause.
# See families/ensemble/LICENSES/scikit-learn.txt.
"""Public dense histogram gradient boosting regression."""

from std.builtin.sort import sort
from std.math import ceil, isfinite, nan, sqrt
from std.memory import bitcast
from std.sys import stderr

from numax.core.libm import log
from numojo import NDArray, Shape, full

from moxie._random import RandomState
from moxie.base import WeightedSupervisedEstimator
from moxie.compose._table import ColumnTable
from moxie.metrics import explained_variance_score, max_error, median_absolute_error
from moxie.tree._classes import DecisionTreeRegressor

from .._base import EnsembleRegressor, StagedPredictor
from .._sampling import _at, numpy_sum
from .binning import _BinMapper, _Observation
from .common import (
    HistGradientBoostingCategoricalFeatures, _CategoryEncoder, _categorical_mask,
    _EarlyStopping, _FitRandomState, _Interactions, _ValidationSize, _Values,
    _check_settings, _check_warm_start, _resume_history,
    _history, _interaction_groups, _should_stop, _take_rows, _uses_early_stopping,
)
from .grower import grow_tree
from .losses import _RegressionLoss
from .predictor import _RawTree, make_raw_tree
from .splitting import _SplitOptions


@fieldwise_init
struct HistGradientBoostingRegressorParams(Copyable, Movable):
    var loss: String
    var quantile: Optional[Float64]
    var learning_rate: Float64
    var max_iter: Int
    var max_leaf_nodes: Optional[Int]
    var max_depth: Optional[Int]
    var min_samples_leaf: Int
    var l2_regularization: Float64
    var max_features: Float64
    var max_bins: Int
    var categorical_features: HistGradientBoostingCategoricalFeatures
    var monotonic_cst: Optional[List[Int]]
    var interaction_cst: Optional[_Interactions]
    var warm_start: Bool
    var early_stopping: _EarlyStopping
    var scoring: Optional[String]
    var validation_fraction: Optional[_ValidationSize]
    var n_iter_no_change: Int
    var tol: Float64
    var verbose: Int
    var random_state: Optional[Int]


def _add_prediction(mut raw: _Values, increment: _Values):
    for i in range(raw.size):
        raw.unsafe_set(i, raw.unsafe_get(i) + increment.unsafe_get(i))


def _validate_target(
    loss: _RegressionLoss, y: _Values, rows: Int, weights: Optional[_Values]
) raises:
    if y.ndim != 1 or y.size != rows:
        raise Error("ValueError: y must be a vector with one entry per sample")
    loss.validate_targets(y, weights)


def _linked(loss: _RegressionLoss, raw: _Values) raises -> _Values:
    var result = _Values(Shape(raw.size))
    for i in range(raw.size):
        result.unsafe_set(i, loss.inverse_link(raw.unsafe_get(i)))
    return result^


comptime _MEAN_ERROR_SCORERS = (
    "neg_mean_absolute_error", "neg_mean_squared_error", "neg_root_mean_squared_error",
    "neg_mean_absolute_percentage_error", "neg_mean_squared_log_error",
    "neg_root_mean_squared_log_error", "neg_mean_poisson_deviance", "neg_mean_gamma_deviance",
)


def _log1p(x: Float64) -> Float64:
    var shifted = 1.0 + x
    # First-order correction for rounding in 1 + x, including when it rounds to 1.
    return log(shifted) + (x - (shifted - 1.0)) / shifted


def _regression_error[scoring: String](target: Float64, prediction: Float64) raises -> Float64:
    comptime if scoring == "neg_mean_absolute_error":
        return abs(prediction - target)
    elif scoring == "neg_mean_absolute_percentage_error":
        comptime epsilon = 2.220446049250313e-16  # Float64 machine epsilon
        return abs(prediction - target) / max(abs(target), epsilon)
    elif scoring in ("neg_mean_squared_log_error", "neg_root_mean_squared_log_error"):
        if target <= -1.0 or prediction <= -1.0:
            raise Error("ValueError: logarithmic error requires targets and predictions greater than -1")
        var difference = _log1p(prediction) - _log1p(target)
        return difference * difference
    elif scoring == "neg_mean_poisson_deviance":
        if target < 0.0 or prediction <= 0.0:
            raise Error("ValueError: Poisson deviance requires nonnegative targets and positive predictions")
        var log_term = target * log(target / prediction) if target != 0.0 else 0.0
        return 2.0 * (log_term - target + prediction)
    elif scoring == "neg_mean_gamma_deviance":
        if target <= 0.0 or prediction <= 0.0:
            raise Error("ValueError: Gamma deviance requires positive targets and predictions")
        return 2.0 * (log(prediction / target) + target / prediction - 1.0)
    else:
        var difference = prediction - target
        return difference * difference


def _negative_mean_error[scoring: String](
    loss: _RegressionLoss, y: _Values, raw: _Values,
    weights: Optional[_Values],
) raises -> Float64:
    var total_weight = Float64(0)
    var total_error = Float64(0)
    for i in range(y.size):
        var prediction = loss.inverse_link(raw.unsafe_get(i))
        if not isfinite(prediction):
            raise Error("ValueError: nonfinite score prediction")
        var error = _regression_error[scoring](_at(y, i), prediction)
        var weight = _at(weights.value(), i) if weights else 1.0
        total_error += weight * error
        total_weight += weight
    if total_weight == 0.0:
        raise Error("ValueError: sample weights sum to zero")
    var mean_error = total_error / total_weight
    comptime if scoring in ("neg_root_mean_squared_error", "neg_root_mean_squared_log_error"):
        return -sqrt(mean_error)
    else:
        return -mean_error


def _median_baseline(mut targets: List[_Observation]) -> Float64:
    sort(Span(targets))
    var total = Float64(0)
    for target in targets:
        total += target.weight
    var rank = 0.5 * total
    if rank == 0:
        rank = bitcast[DType.float64](UInt64(1))

    var cumulative = Float64(0)
    for i in range(len(targets)):
        cumulative += targets[i].weight
        if cumulative < rank:
            continue
        var value = targets[i].value
        comptime epsilon = Float64(2.220446049250313e-16)
        if cumulative - rank > epsilon:
            return value
        # The averaged inverse CDF skips a plateau after the median.
        var next = i + 1
        if next < len(targets) and targets[next].weight == 0:
            while next < len(targets) and cumulative + targets[next].weight == cumulative:
                next += 1
        return (value + targets[next].value) / 2.0 if next < len(targets) else value
    return targets[len(targets) - 1].value


def _d2_absolute_error(
    loss: _RegressionLoss, y: _Values, raw: _Values,
    weights: Optional[_Values],
) raises -> Float64:
    if y.size < 2:
        if not isfinite(loss.inverse_link(raw.unsafe_get(0))):
            raise Error("ValueError: nonfinite score prediction")
        print(
            "UndefinedMetricWarning: D^2 score is not well-defined with less than two samples.",
            file=stderr,
        )
        return nan[DType.float64]()
    var mass = Float64(y.size)
    if weights:
        mass = numpy_sum(weights.value())
    if mass == 0:
        raise Error("ZeroDivisionError: sample weights sum to zero")

    var targets = List[_Observation](capacity=y.size)
    var terms = _Values(Shape(y.size))
    for i in range(y.size):
        var prediction = loss.inverse_link(raw.unsafe_get(i))
        if not isfinite(prediction):
            raise Error("ValueError: nonfinite score prediction")
        var target = _at(y, i)
        var weight = _at(weights.value(), i) if weights else 1.0
        targets.append(_Observation(target, weight))
        terms.unsafe_set(i, (0.5 * abs(target - prediction)) * weight)
    var numerator = numpy_sum(terms) / mass

    var baseline = _median_baseline(targets)
    for i in range(y.size):
        var weight = _at(weights.value(), i) if weights else 1.0
        terms.unsafe_set(i, (0.5 * abs(_at(y, i) - baseline)) * weight)
    var denominator = numpy_sum(terms) / mass
    if numerator == 0:
        return 1.0
    if denominator == 0:
        return 0.0
    return 1.0 - numerator / denominator


def _regression_score(
    scoring: String, loss: _RegressionLoss, y: _Values, raw: _Values,
    weights: Optional[_Values],
) raises -> Float64:
    if scoring == "loss":
        return -loss.mean_loss(y, raw, weights)
    if scoring == "explained_variance":
        return explained_variance_score(y, _linked(loss, raw), sample_weight=weights)
    if scoring == "neg_median_absolute_error":
        return -median_absolute_error(y, _linked(loss, raw), sample_weight=weights)
    if scoring == "d2_absolute_error_score":
        return _d2_absolute_error(loss, y, raw, weights)
    if scoring == "neg_max_error":
        if weights:
            raise Error("TypeError: max_error does not accept sample_weight")
        return -max_error(y, _linked(loss, raw))
    if scoring == "r2":
        var prediction = _linked(loss, raw)
        for i in range(prediction.size):
            if not isfinite(prediction.unsafe_get(i)):
                raise Error("ValueError: nonfinite score prediction")
        var scorer = DecisionTreeRegressor()
        scorer.n_outputs_ = 1
        return scorer._score(prediction, y, weights)

    comptime for index in range(len(_MEAN_ERROR_SCORERS)):
        comptime mean_scorer = _MEAN_ERROR_SCORERS[index]
        if scoring == mean_scorer:
            return _negative_mean_error[mean_scorer](loss, y, raw, weights)
    raise Error("NotImplementedError: unsupported histogram regression early-stopping scorer")


@fieldwise_init
struct _ScoringSubset(Movable):
    var indices: NDArray[DType.int64]
    var y: _Values
    var weights: Optional[_Values]

    @staticmethod
    def sample(y: _Values, weights: Optional[_Values], seed: Int) raises -> Self:
        var rng = RandomState(seed)
        var indices = rng.permutation(y.size)
        var subset_weights: Optional[_Values] = None
        if weights:
            subset_weights = _take_rows(weights.value(), indices, 0, 10_000)
        var subset_targets = _take_rows(y, indices, 0, 10_000)
        return Self(indices^, subset_targets^, subset_weights^)


def _training_score(
    scoring: String, loss: _RegressionLoss, y: _Values, raw: _Values,
    weights: Optional[_Values], subset: Optional[_ScoringSubset],
) raises -> Float64:
    if subset:
        ref sample = subset.value()
        var subset_raw = _take_rows(raw, sample.indices, 0, sample.y.size)
        return _regression_score(scoring, loss, sample.y, subset_raw, sample.weights)
    return _regression_score(scoring, loss, y, raw, weights)


@fieldwise_init
struct _Validation[dtype: DType](Copyable, Movable):
    var X: NDArray[Self.dtype]
    var y: _Values
    var weights: Optional[_Values]


@fieldwise_init
struct _FittedRegressor(Copyable, Movable):
    var loss: _RegressionLoss
    var baseline: Float64
    var trees: List[_RawTree]
    var n_features: Int
    var random: _FitRandomState
    var encoder: _CategoryEncoder


struct HistGradientBoostingRegressor[feature_dtype: DType = DType.float64](
    EnsembleRegressor, WeightedSupervisedEstimator, StagedPredictor, Copyable,
):
    """Histogram gradient boosting for dense numerical features."""

    comptime Input = NDArray[Self.feature_dtype]
    comptime Target = _Values
    comptime SampleWeight = _Values
    comptime Prediction = _Values
    comptime Stages = List[Self.Prediction]
    comptime Params = HistGradientBoostingRegressorParams

    var _params: Self.Params
    var _model: Optional[_FittedRegressor]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var n_iter_: Int
    var n_trees_per_iteration_: Int
    var do_early_stopping_: Bool
    var train_score_: _Values
    var validation_score_: _Values
    var is_categorical_: Optional[List[Bool]]

    def __init__(
        out self,
        var loss: String = "squared_error",
        *,
        quantile: Optional[Float64] = None,
        learning_rate: Float64 = 0.1,
        max_iter: Int = 100,
        max_leaf_nodes: Optional[Int] = 31,
        max_depth: Optional[Int] = None,
        min_samples_leaf: Int = 20,
        l2_regularization: Float64 = 0.0,
        max_features: Float64 = 1.0,
        max_bins: Int = 255,
        var categorical_features: HistGradientBoostingCategoricalFeatures = String("from_dtype"),
        var monotonic_cst: Optional[List[Int]] = None,
        var interaction_cst: Optional[_Interactions] = None,
        warm_start: Bool = False,
        var early_stopping: _EarlyStopping = String("auto"),
        var scoring: Optional[String] = String("loss"),
        var validation_fraction: Optional[_ValidationSize] = _ValidationSize(Float64(0.1)),
        n_iter_no_change: Int = 10,
        tol: Float64 = 1e-7,
        verbose: Int = 0,
        random_state: Optional[Int] = None,
    ) raises:
        self = Self(Self.Params(
            loss=loss^, quantile=quantile, learning_rate=learning_rate, max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization, max_features=max_features, max_bins=max_bins,
            categorical_features=categorical_features^, monotonic_cst=monotonic_cst^,
            interaction_cst=interaction_cst^, warm_start=warm_start, early_stopping=early_stopping^,
            scoring=scoring^, validation_fraction=validation_fraction^, n_iter_no_change=n_iter_no_change,
            tol=tol, verbose=verbose, random_state=random_state,
        ))

    def __init__(out self, var params: Self.Params) raises:
        comptime assert Self.feature_dtype in (DType.float32, DType.float64), "features must be Float32 or Float64"
        self._params = params^
        self._model = None
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.n_iter_ = 0
        self.n_trees_per_iteration_ = 0
        self.do_early_stopping_ = False
        self.train_score_ = _Values(Shape(0))
        self.validation_score_ = _Values(Shape(0))
        self.is_categorical_ = None

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.get_params())

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._model)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target
    ) raises -> ref[self] Self:
        return self.fit(X, y, None)

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        return self.fit(X, y, Optional[_Values](sample_weight.copy()))

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *, var X_val: Optional[Self.Input] = None, var y_val: Optional[Self.Target] = None,
        var sample_weight_val: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        _BinMapper._check_matrix(X)
        var categorical = _categorical_mask(self._params.categorical_features, X.shape[1])
        var encoder = _CategoryEncoder(X, categorical, self._params.max_bins)
        var validation: Optional[Self.Input] = None
        if X_val:
            ref features = X_val.value()
            _BinMapper._check_matrix(features)
            if features.shape[1] != X.shape[1]:
                raise Error("ValueError: validation feature count must match training")
            validation = encoder.transform(features)
        self._fit_input(
            encoder.transform(X), y, sample_weight, validation^, y_val^,
            sample_weight_val^, encoder^, None,
        )
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.feature_dtype],
        ref[y_origin] y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
        *,
        X_val: Optional[ColumnTable[Self.feature_dtype]] = None,
        var y_val: Optional[Self.Target] = None,
        var sample_weight_val: Optional[Self.SampleWeight] = None,
    ) raises -> ref[self] Self:
        var schema = X.schema()
        var width = len(schema.names)
        var names = Optional[List[String]](schema.names.copy())
        var categorical = _categorical_mask(self._params.categorical_features, width, schema.copy())
        var encoder = _CategoryEncoder(X, schema, categorical, self._params.max_bins)
        var values = encoder.transform(X, names)
        _BinMapper._check_matrix(values)
        var validation: Optional[Self.Input] = None
        if X_val:
            validation = encoder.transform(X_val.value(), names)
        self._fit_input(
            values, y, sample_weight, validation^, y_val^, sample_weight_val^, encoder^, names^,
        )
        return self

    def _fit_input(
        mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight],
        var X_val: Optional[Self.Input], var y_val: Optional[Self.Target],
        var sample_weight_val: Optional[Self.SampleWeight],
        var encoder: _CategoryEncoder,
        var names: Optional[List[String]],
    ) raises:
        ref params = self._params
        _check_settings(
            params.max_iter, params.max_depth, params.max_leaf_nodes, params.learning_rate,
            params.max_features, params.max_bins, params.n_iter_no_change, params.tol,
            params.verbose, params.validation_fraction,
        )
        if params.quantile and not (0.0 <= params.quantile.value() <= 1.0):
            raise Error("ValueError: quantile must be in [0, 1]")
        var loss = _RegressionLoss(self._params.loss, self._params.quantile)
        _validate_target(loss, y, X.shape[0], sample_weight)
        var early = _uses_early_stopping(params.early_stopping, X.shape[0])
        var scoring = params.scoring.or_else("r2")
        if early and scoring not in _MEAN_ERROR_SCORERS and scoring not in (
            "loss", "r2", "explained_variance",
            "neg_median_absolute_error", "neg_max_error", "d2_absolute_error_score",
        ):
            raise Error("NotImplementedError: unsupported histogram regression early-stopping scorer")
        if Bool(X_val) != Bool(y_val) or (sample_weight_val and not X_val):
            raise Error("ValueError: explicit validation requires both X_val and y_val")
        var validation: Optional[_Validation[Self.feature_dtype]] = None
        if X_val:
            if self._params.early_stopping.isa[Bool]() and not early:
                raise Error("ValueError: explicit validation requires early_stopping=True or auto")
            _BinMapper._check_matrix(X_val.value())
            if X_val.value().shape[1] != X.shape[1]:
                raise Error("ValueError: validation feature count must match training")
            _validate_target(loss, y_val.value(), X_val.value().shape[0], sample_weight_val)
            validation = _Validation[Self.feature_dtype](
                X_val.take(), y_val.take(), sample_weight_val^
            )

        var resume = params.warm_start and Bool(self._model)
        var random: _FitRandomState
        if resume:
            ref prior = self._model.value()
            _check_warm_start(params.max_iter, len(prior.trees), X.shape[1], prior.n_features)
            encoder.check_warm_start(prior.encoder)
            random = prior.random.copy()
        else:
            random = _FitRandomState.start(params.random_state)

        if early and self._params.validation_fraction and not validation:
            ref size = self._params.validation_fraction.value()
            var n = X.shape[0]
            var count = size[Int] if size.isa[Int]() else Int(ceil(Float64(n) * size[Float64]))
            if count >= n:
                raise Error("ValueError: validation split leaves no training samples")
            var split_rng = RandomState(random.split_seed)
            var indices = split_rng.permutation(n)
            var train_weights: Optional[_Values] = None
            var validation_weights: Optional[_Values] = None
            if sample_weight:
                train_weights = _take_rows(sample_weight.value(), indices, count, n)
                validation_weights = _take_rows(sample_weight.value(), indices, 0, count)
            validation = _Validation[Self.feature_dtype](
                _take_rows(X, indices, 0, count), _take_rows(y, indices, 0, count),
                validation_weights^,
            )
            self._fit(
                _take_rows(X, indices, count, n), _take_rows(y, indices, count, n),
                train_weights, validation, loss^, early, random^, resume, encoder^,
            )
        else:
            self._fit(X, y, sample_weight, validation, loss^, early, random^, resume, encoder^)
        self.feature_names_in_ = names^

    def _fit(
        mut self, X: Self.Input, y: Self.Target, weights: Optional[_Values],
        validation: Optional[_Validation[Self.feature_dtype]], var loss: _RegressionLoss,
        early: Bool, var random: _FitRandomState, resume: Bool,
        var encoder: _CategoryEncoder,
    ) raises:
        ref params = self._params
        var baseline: Float64
        var trees = List[_RawTree]()
        var train_scores = List[Float64]()
        var validation_scores = List[Float64]()
        if resume:
            ref prior = self._model.value()
            baseline = prior.baseline
            trees = prior.trees.copy()
            train_scores = _resume_history(self.train_score_)
            validation_scores = _resume_history(self.validation_score_)
        else:
            baseline = loss.intercept(y, weights)
        var n_features = X.shape[1]
        var monotonic = encoder.monotonic_constraints(params.monotonic_cst, n_features)
        var interactions = _interaction_groups(params.interaction_cst, n_features)
        var n_bins = params.max_bins + 1
        var mapper = _BinMapper(n_bins=n_bins, random_state=random.split_seed)
        _ = mapper.fit(X, known_categories=encoder.known_categories(), sample_weight=weights)
        var binned = mapper.transform(X)
        var raw = Self._raw_predictions(X, baseline, trees)
        var raw_val = _Values(Shape(0))
        var binned_val: Optional[NDArray[DType.uint8]] = None
        var score_validation = early and Bool(validation)
        var scoring = params.scoring.or_else("r2")
        var scoring_subset: Optional[_ScoringSubset] = None
        if early and scoring != "loss" and y.size > 10_000:
            scoring_subset = _ScoringSubset.sample(y, weights, random.split_seed)
        if early and not resume:
            train_scores.append(_training_score(scoring, loss, y, raw, weights, scoring_subset))
        if validation:
            ref val_data = validation.value()
            ref X_val = val_data.X
            if score_validation:
                binned_val = mapper.transform(X_val)
                raw_val = Self._raw_predictions(X_val, baseline, trees)
                if not resume:
                    validation_scores.append(_regression_score(scoring, loss, val_data.y, raw_val, val_data.weights))

        var gradients = List[Float32]()
        var hessians = List[Float32]()
        var options = _SplitOptions(
            min_samples_leaf=params.min_samples_leaf, l2_regularization=params.l2_regularization,
        )
        if params.verbose > 0:
            print("Fitting gradient boosted rounds:")
        for stage in range(len(trees), params.max_iter):
            loss.gradient_hessian(y, raw, weights, gradients, hessians)
            var grown = grow_tree(
                binned, n_bins, Span(gradients), Span(hessians), mapper.n_bins_non_missing_,
                mapper.is_categorical_, monotonic, feature_sampler=random.feature_sampler,
                feature_fraction_per_split=params.max_features, interaction_groups=interactions,
                max_leaf_nodes=params.max_leaf_nodes, max_depth=params.max_depth, options=options,
                shrinkage=params.learning_rate,
            )
            loss.update_leaves(grown, y, raw, weights)
            for leaf in grown.leaves:
                ref node = grown.tree.nodes[leaf]
                for position in range(node.start, node.stop):
                    var row = grown.partition[position]
                    raw.unsafe_set(row, raw.unsafe_get(row) + node.value)
            var tree = make_raw_tree(grown.tree, mapper)
            if binned_val:
                _add_prediction(raw_val, grown.tree.predict(binned_val.value()))
            trees.append(tree^)
            if params.verbose > 1:
                print("Boosting iteration", stage + 1, "of", params.max_iter)
            if early:
                train_scores.append(_training_score(scoring, loss, y, raw, weights, scoring_subset))
                if score_validation:
                    ref val_data = validation.value()
                    validation_scores.append(_regression_score(scoring, loss, val_data.y, raw_val, val_data.weights))
                ref scores = validation_scores if score_validation else train_scores
                if _should_stop(scores, params.n_iter_no_change, params.tol):
                    break

        var train_history = _history(train_scores)
        var validation_history = _history(validation_scores)
        self.n_features_in_ = n_features
        self.n_iter_ = len(trees)
        self.n_trees_per_iteration_ = 1
        self.do_early_stopping_ = early
        self.train_score_ = train_history^
        self.validation_score_ = validation_history^
        self.is_categorical_ = encoder.categorical_mask()
        self._model = _FittedRegressor(loss^, baseline, trees^, n_features, random^, encoder^)

    def _check_predict(self, X: Self.Input) raises:
        if not self._model:
            raise Error("NotFittedError: HistGradientBoostingRegressor must be fitted")
        _BinMapper._check_matrix(X)
        if X.shape[1] != self._model.value().n_features:
            raise Error("ValueError: prediction feature count must match training")

    @staticmethod
    def _raw_predictions(X: Self.Input, baseline: Float64, trees: List[_RawTree]) raises -> _Values:
        var raw = full[DType.float64](Shape(X.shape[0]), baseline)
        for tree in trees:
            _add_prediction(raw, tree.predict(X))
        return raw^

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return self._predict(self._prepare_input(X))

    def _predict(self, X: Self.Input) raises -> Self.Prediction:
        ref model = self._model.value()
        return _linked(model.loss, Self._raw_predictions(X, model.baseline, model.trees))

    def staged_predict(self, X: Self.Input) raises -> Self.Stages:
        return self._staged_predict(self._prepare_input(X))

    def _staged_predict(self, X: Self.Input) raises -> Self.Stages:
        ref model = self._model.value()
        var raw = full[DType.float64](Shape(X.shape[0]), model.baseline)
        var stages = Self.Stages(capacity=len(model.trees))
        for tree in model.trees:
            _add_prediction(raw, tree.predict(X))
            stages.append(_linked(model.loss, raw))
        return stages^

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return Self._score(self.predict(X), y, sample_weight)

    @staticmethod
    def _score(
        prediction: Self.Prediction, y: Self.Target,
        sample_weight: Optional[Self.SampleWeight],
    ) raises -> Float64:
        var scorer = DecisionTreeRegressor()
        scorer.n_outputs_ = 1
        return scorer._score(prediction, y, sample_weight)

    def _prepare_input(self, X: Self.Input) raises -> Self.Input:
        self._check_predict(X)
        return self._model.value().encoder.transform(X)

    def _prepare_input(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Input:
        if not self._model:
            raise Error("NotFittedError: HistGradientBoostingRegressor must be fitted")
        var encoded = self._model.value().encoder.transform(X, self.feature_names_in_)
        self._check_predict(encoded)
        return encoded^

    def predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Prediction:
        return self._predict(self._prepare_input(X))

    def staged_predict(self, X: ColumnTable[Self.feature_dtype]) raises -> Self.Stages:
        return self._staged_predict(self._prepare_input(X))

    def score(
        self, X: ColumnTable[Self.feature_dtype], y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return self._score(self.predict(X), y, sample_weight)
