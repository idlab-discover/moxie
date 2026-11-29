# Adapted from scikit-learn sklearn/impute/_iterative.py.
# Authors: scikit-learn developers. SPDX-License-Identifier: BSD-3-Clause
"""Dense round-robin imputation with independently owned fitted regressors."""

import numojo as nm
from std.atomic import Atomic
from std.builtin.sort import sort
from std.collections import Set
from std.math import abs, inf, isfinite, sqrt
from std.memory import ArcPointer, Pointer
from std.utils import Variant
from moxie.base import (
    ConfigurableTransformOutput,
    LabeledTransformer,
    Predictor,
    SupervisedEstimator,
    WeightedSupervisedEstimator,
)
from moxie.compose._table import ColumnTable
from moxie.metadata_routing import (
    FitMetadataRequestProvider,
    FitScoreMetadataRequestProvider,
    FitTransformProjectionWeightRouter,
    FitWeightRouter,
    SampleWeightRequest,
    UnsupervisedFitWeightRouter,
)
from moxie._feature_metadata import FeatureNamesOut
from moxie._random import RandomState, check_random_state
from moxie.linear_model._bayes import BayesianRidge
from moxie.preprocessing._special_math import ndtr, ndtri, pairwise_sum_in
from moxie.impute._base import Imputer
from moxie.impute._simple import SimpleImputer
from moxie.impute._indicator import MissingIndicator
from moxie.impute._plumbing import (
    ImputationStep,
    MissingValue,
    append_indicator,
    missing_mask,
    promote_integer_matrix,
    select_features,
)

comptime IterativeRegressor = SupervisedEstimator & Predictor & Copyable & Deinitable
comptime IterativeBound = Variant[Float64, List[Float64]]


trait IterativePosteriorRegressor(Predictor):
    """Optional uncertainty capability for a custom iterative regressor."""

    def predict_std(
        self, X: Self.Input,
    ) raises -> Tuple[Self.Prediction, Self.Prediction]:
        ...


struct _PosteriorState(Movable):
    var rng: Optional[RandomState]
    var active: Atomic[DType.int32]

    def __init__(out self, var rng: RandomState):
        self.rng = rng^
        self.active = Atomic[DType.int32](0)


struct _PosteriorLease(Movable):
    var _state: ArcPointer[_PosteriorState]

    def __init__(out self, var state: ArcPointer[_PosteriorState]):
        var expected = Int32(0)
        while not state[].active.compare_exchange(expected, Int32(1)):
            expected = Int32(0)
        self._state = state^

    def __getitem__(mut self) -> ref[self] Optional[RandomState]:
        # Only the lease holder may access the mutable RNG. The Arc keeps
        # the storage alive, and the returned borrow cannot outlive the lease.
        var state = Pointer(to=self._state[]).unsafe_mut_cast[True]()
        return Pointer(to=state[].rng).unsafe_origin_cast[origin_of(self)]()[]

    def __deinit__(deinit self):
        self._state[].active.store(Int32(0))


struct _PosteriorStream(Copyable, Movable):
    var _state: ArcPointer[_PosteriorState]

    def __init__(out self, var rng: RandomState):
        self._state = ArcPointer(_PosteriorState(rng^))

    def __init__(out self, *, copy: Self):
        self = Self(copy.snapshot())

    def lease(self) -> _PosteriorLease:
        return _PosteriorLease(self._state.copy())

    def snapshot(self) -> RandomState:
        var lease = self.lease()
        return lease[].value().copy()


def _truncated_draw(
    mean: Float64, deviation: Float64, lower: Float64, upper: Float64, uniform: Float64,
) -> Float64:
    # The caller only samples intervals containing the mean. Interpolate the
    # smaller normal tail to avoid rounding a near-one probability to one.
    var a = (lower - mean) / deviation
    var b = (upper - mean) / deviation
    if max(-a, b) <= 1e-8:
        # The Gaussian density is constant to Float64 precision on this interval.
        return (1.0 - uniform) * lower + uniform * upper
    var p = (1.0 - uniform) * ndtr(a) + uniform * ndtr(b)
    var z: Float64
    if p <= 0.5:
        z = ndtri(p)
    else:
        var q = (1.0 - uniform) * ndtr(-a) + uniform * ndtr(-b)
        z = -ndtri(q)
    return min(max(mean + deviation * z, lower), upper)


struct IterativeParams[dtype: DType, R: IterativeRegressor](Copyable, Movable):
    var estimator: Optional[Self.R]
    var missing_values: MissingValue[Self.dtype]
    var sample_posterior: Bool
    var max_iter: Int
    var tol: Float64
    var n_nearest_features: Optional[Int]
    var initial_strategy: String
    var fill_value: Optional[SIMD[Self.dtype, 1]]
    var imputation_order: String
    var skip_complete: Bool
    var min_value: IterativeBound
    var max_value: IterativeBound
    var verbose: Int
    var random_state: Optional[Int]
    var add_indicator: Bool
    var keep_empty_features: Bool
    var random_state_snapshot: Optional[RandomState]

    def __init__(
        out self, var estimator: Optional[Self.R], var missing_values: MissingValue[Self.dtype],
        sample_posterior: Bool, max_iter: Int, tol: Float64, n_nearest_features: Optional[Int],
        var initial_strategy: String, fill_value: Optional[SIMD[Self.dtype, 1]],
        var imputation_order: String, skip_complete: Bool, var min_value: IterativeBound,
        var max_value: IterativeBound, verbose: Int, random_state: Optional[Int],
        add_indicator: Bool, keep_empty_features: Bool,
        var random_state_snapshot: Optional[RandomState] = None,
    ):
        self.estimator = estimator^
        self.missing_values = missing_values^
        self.sample_posterior = sample_posterior
        self.max_iter = max_iter
        self.tol = tol
        self.n_nearest_features = n_nearest_features
        self.initial_strategy = initial_strategy^
        self.fill_value = fill_value
        self.imputation_order = imputation_order^
        self.skip_complete = skip_complete
        self.min_value = min_value^
        self.max_value = max_value^
        self.verbose = verbose
        self.random_state = random_state
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features
        self.random_state_snapshot = random_state_snapshot^


@fieldwise_init
struct _Feature(Comparable, Copyable, Movable):
    var missing: Int
    var index: Int

    def __eq__(self, other: Self) -> Bool:
        return self.missing == other.missing and self.index == other.index

    def __lt__(self, other: Self) -> Bool:
        return self.missing < other.missing or (
            self.missing == other.missing and self.index < other.index
        )


def _order(
    mask: nm.NDArray[DType.bool], order: String, skip_complete: Bool,
    mut rng: Optional[RandomState],
) raises -> List[Int]:
    var features = List[_Feature]()
    for j in range(mask.shape[1]):
        var count = 0
        for i in range(mask.shape[0]):
            count += Int(mask.unsafe_get(i * mask.shape[1] + j))
        if count > 0 or not skip_complete:
            features.append(_Feature(count, j))
    if order == "ascending" or order == "descending":
        sort(Span(features))
    var result = List[Int](capacity=len(features))
    if order == "random":
        var permutation: nm.NDArray[DType.int64]
        if rng:
            permutation = rng.value().permutation(len(features))
        else:
            var stream = check_random_state()
            permutation = stream[].permutation(len(features))
        for i in range(len(features)):
            result.append(features[Int(permutation.unsafe_get(i))].index)
    elif order == "descending" or order == "arabic":
        for i in range(len(features) - 1, -1, -1):
            result.append(features[i].index)
    else:
        for feature in features:
            result.append(feature.index)
    return result^


def _correlations[dtype: DType](
    X: nm.NDArray[dtype],
) raises -> nm.NDArray[DType.float64]:
    # Form a centered Gram matrix with the approved NuMojo rank-two product.
    # Rows of this workspace are features. Undefined correlations get the
    # reference's 1e-6 exploration weight, including constant features.
    var rows = X.shape[0]
    var width = X.shape[1]
    var centered = nm.zeros[DType.float64](nm.Shape(width, rows))
    for j in range(width):
        var mean = Float64(0)
        for i in range(rows):
            mean += Float64(X.unsafe_get(i * width + j))
        mean /= Float64(rows)
        for i in range(rows):
            centered.unsafe_set(j * rows + i, Float64(X.unsafe_get(i * width + j)) - mean)
    var gram = centered @ centered.T()
    var column_norms = List[Float64](capacity=width)
    for j in range(width):
        column_norms.append(sqrt(gram.unsafe_get(j * width + j)))
    for j in range(width):
        var total = Float64(0)
        for k in range(width):
            var offset = j * width + k
            if k == j:
                gram.unsafe_set(offset, 0)
                continue
            var scale = column_norms[j] * column_norms[k]
            var weight = Float64(1e-6)
            if scale > 0:
                var correlation = gram.unsafe_get(offset) / scale
                if isfinite(correlation):
                    weight = max(weight, min(1.0, abs(correlation)))
            gram.unsafe_set(offset, weight)
            total += weight
        for k in range(width):
            var offset = j * width + k
            gram.unsafe_set(offset, gram.unsafe_get(offset) / total)
    return gram^


def _neighbors(
    width: Int, feature: Int, count: Optional[Int],
    weights: nm.NDArray[DType.float64], mut rng: Optional[RandomState],
) raises -> List[Int]:
    var result = List[Int]()
    if count and count.value() < width:
        var p = nm.zeros[DType.float64](nm.Shape(width))
        for j in range(width):
            p.unsafe_set(j, weights.unsafe_get(feature * width + j))
        var draws: nm.NDArray[DType.int64]
        if rng:
            draws = rng.value().choice(width, p, size=count.value(), replace=False)
        else:
            var stream = check_random_state()
            draws = stream[].choice(width, p, size=count.value(), replace=False)
        for j in range(draws.size):
            result.append(Int(draws.unsafe_get(j)))
    else:
        for j in range(width):
            if j != feature:
                result.append(j)
    return result^


def _limit(
    bound: IterativeBound, n_features: Int, retained: List[Int],
) raises -> List[Float64]:
    var result = List[Float64](capacity=len(retained))
    if bound.isa[Float64]():
        for _ in retained:
            result.append(bound[Float64])
    else:
        if len(bound[List[Float64]]) != n_features:
            raise Error("ValueError: imputation bounds must match the input feature count")
        for j in retained:
            result.append(bound[List[Float64]][j])
    return result^


comptime _discrete_input_dtype[dtype: DType] = dtype.is_integral() or dtype == DType.bool


comptime _RegressorFitWeight[R: IterativeRegressor] = (
    R.FitMetadataWeight if conforms_to(R, FitWeightRouter) else (
        R.SampleWeight if conforms_to(R, WeightedSupervisedEstimator) else NoneType
    )
)


comptime _RoutesRegressorFitWeight[R: IterativeRegressor] = (
    conforms_to(_RegressorFitWeight[R], Copyable & Deinitable)
    and (conforms_to(R, FitWeightRouter) or (
        conforms_to(R, WeightedSupervisedEstimator) and (
            conforms_to(R, FitMetadataRequestProvider)
            or conforms_to(R, FitScoreMetadataRequestProvider)
        )
    ))
)


struct IterativeImputer[
    dtype: DType = DType.float64,
    R: IterativeRegressor = BayesianRidge[dtype],
](
    Imputer, FeatureNamesOut, LabeledTransformer, ConfigurableTransformOutput,
    Copyable, Movable,
    UnsupervisedFitWeightRouter where _RoutesRegressorFitWeight[R],
    FitTransformProjectionWeightRouter where _RoutesRegressorFitWeight[R],
):
    """Impute missing cells from regressions on the other features."""

    comptime Input = nm.NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Transformed = Self.Input
    comptime LabeledOutput = ColumnTable[Self.dtype]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime Params = IterativeParams[Self.dtype, Self.R]
    comptime Step = ImputationStep[Self.R]
    comptime FitMetadataWeight = _RegressorFitWeight[Self.R]
    comptime _FitRegressor = def(mut Self.R, Self.R.Input, Self.R.Target) raises -> None

    var _params: Self.Params
    var _table_output: Bool
    var initial_imputer_: SimpleImputer[Self.dtype]
    var imputation_sequence_: List[Self.Step]
    var n_iter_: Int
    var n_features_with_missing_: Int
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var indicator_: Optional[MissingIndicator[Self.dtype]]
    var random_state_: Optional[RandomState]
    var _posterior_stream: Optional[_PosteriorStream]
    var _min: List[Float64]
    var _max: List[Float64]

    def __init__(
        out self, estimator: Optional[Self.R] = None, *,
        missing_values: MissingValue[Self.dtype] = MissingValue[Self.dtype](),
        sample_posterior: Bool = False,
        max_iter: Int = 10,
        tol: Float64 = 1e-3,
        n_nearest_features: Optional[Int] = None,
        initial_strategy: String = "mean",
        fill_value: Optional[SIMD[Self.dtype, 1]] = None,
        imputation_order: String = "ascending",
        skip_complete: Bool = False,
        min_value: IterativeBound = IterativeBound(-inf[DType.float64]()),
        max_value: IterativeBound = IterativeBound(inf[DType.float64]()),
        verbose: Int = 0,
        random_state: Optional[Int] = None,
        add_indicator: Bool = False,
        keep_empty_features: Bool = False,
        var random_state_snapshot: Optional[RandomState] = None,
    ) raises:
        self = Self(Self.Params(
            estimator.copy(), missing_values.copy(), sample_posterior, max_iter, tol,
            n_nearest_features, initial_strategy, fill_value, imputation_order,
            skip_complete, min_value.copy(), max_value.copy(), verbose, random_state,
            add_indicator, keep_empty_features, random_state_snapshot^,
        ))

    def __init__(out self, var params: Self.Params) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime assert (
            Self.R.Input == Self.Input
            and Self.R.Target == Self.Target
            and Self.R.Prediction == Self.Input
        ), "regressor must use matching dense arrays"
        if params.random_state and params.random_state_snapshot:
            raise Error("ValueError: specify only one of random_state and random_state_snapshot")
        self.initial_imputer_ = SimpleImputer[Self.dtype](
            missing_values=params.missing_values, strategy=params.initial_strategy,
            fill_value=params.fill_value,
            keep_empty_features=params.keep_empty_features,
        )
        if params.estimator:
            var estimator = params.estimator.value().__sklearn_clone__()
            params.estimator = estimator^
        self._params = params^
        self._table_output = False
        self.imputation_sequence_ = List[Self.Step]()
        self.n_iter_ = 0
        self.n_features_with_missing_ = 0
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.indicator_ = None
        self.random_state_ = None
        self._posterior_stream = None
        self._min = List[Float64]()
        self._max = List[Float64]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        var replacement = Self(params.copy())
        replacement._table_output = self._table_output
        self = replacement^
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *,
        estimator: Optional[Optional[Self.R]] = None,
        missing_values: Optional[MissingValue[Self.dtype]] = None,
        sample_posterior: Optional[Bool] = None,
        max_iter: Optional[Int] = None,
        tol: Optional[Float64] = None,
        n_nearest_features: Optional[Optional[Int]] = None,
        initial_strategy: Optional[String] = None,
        fill_value: Optional[Optional[SIMD[Self.dtype, 1]]] = None,
        imputation_order: Optional[String] = None,
        skip_complete: Optional[Bool] = None,
        min_value: Optional[IterativeBound] = None,
        max_value: Optional[IterativeBound] = None,
        verbose: Optional[Int] = None,
        random_state: Optional[Optional[Int]] = None,
        add_indicator: Optional[Bool] = None,
        keep_empty_features: Optional[Bool] = None,
        random_state_snapshot: Optional[Optional[RandomState]] = None,
    ) raises -> ref[self] Self:
        var params = self.get_params()
        if estimator:
            params.estimator = estimator.value().copy()
        if missing_values:
            params.missing_values = missing_values.value().copy()
        if sample_posterior:
            params.sample_posterior = sample_posterior.value()
        if max_iter:
            params.max_iter = max_iter.value()
        if tol:
            params.tol = tol.value()
        if n_nearest_features:
            params.n_nearest_features = n_nearest_features.value()
        if initial_strategy:
            params.initial_strategy = initial_strategy.value()
        if fill_value:
            params.fill_value = fill_value.value()
        if imputation_order:
            params.imputation_order = imputation_order.value()
        if skip_complete:
            params.skip_complete = skip_complete.value()
        if min_value:
            params.min_value = min_value.value().copy()
        if max_value:
            params.max_value = max_value.value().copy()
        if verbose:
            params.verbose = verbose.value()
        if random_state:
            params.random_state = random_state.value()
        if random_state_snapshot:
            params.random_state_snapshot = random_state_snapshot.value().copy()
        if add_indicator:
            params.add_indicator = add_indicator.value()
        if keep_empty_features:
            params.keep_empty_features = keep_empty_features.value()
        return self.set_params(params)

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(self._params.copy())
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self.n_features_in_ != 0

    def get_random_state(self) raises -> RandomState:
        """Return an independent snapshot of the fitted generator's current state."""
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: IterativeImputer")
        if self._params.random_state or self._params.random_state_snapshot:
            if self._posterior_stream:
                return self._posterior_stream.value().snapshot()
            return self.random_state_.value().copy()
        var stream = check_random_state()
        return stream[].copy()

    def _validate_params(self) raises:
        comptime if Self.R != BayesianRidge[Self.dtype] and not conforms_to(
            Self.R, IterativePosteriorRegressor,
        ):
            if self._params.sample_posterior:
                raise Error(
                    "ValueError: sample_posterior requires an IterativePosteriorRegressor",
                )
        if self._params.max_iter < 0 or not isfinite(self._params.tol) or self._params.tol < 0:
            raise Error("ValueError: max_iter and finite tol must be nonnegative")
        if self._params.n_nearest_features and self._params.n_nearest_features.value() < 1:
            raise Error("ValueError: n_nearest_features must be positive")
        if self._params.verbose < 0:
            raise Error("ValueError: verbose must be nonnegative")
        var order = self._params.imputation_order
        if (
            order != "ascending" and order != "descending" and order != "roman"
            and order != "arabic" and order != "random"
        ):
            raise Error("ValueError: unknown imputation_order")
        var strategy = self._params.initial_strategy
        if (
            strategy != "mean" and strategy != "median"
            and strategy != "most_frequent" and strategy != "constant"
        ):
            raise Error("ValueError: unknown initial_strategy")
        comptime if Self.R != BayesianRidge[Self.dtype]:
            if not self._params.estimator:
                raise Error("ValueError: a custom regressor type requires an estimator")

    def _new_regressor(self) raises -> Self.R:
        if self._params.estimator:
            return self._params.estimator.value().__sklearn_clone__()
        comptime if Self.R == BayesianRidge[Self.dtype]:
            return rebind_var[Self.R](BayesianRidge[Self.dtype]())
        else:
            raise Error("ValueError: a custom regressor type requires an estimator")

    def get_metadata_routing(self) -> Optional[SampleWeightRequest]:
        """Return the configured leaf regressor's fit request."""
        if self._params.estimator:
            ref estimator = self._params.estimator.value()
            comptime if conforms_to(Self.R, WeightedSupervisedEstimator):
                comptime if conforms_to(Self.R, FitScoreMetadataRequestProvider):
                    return estimator.get_metadata_routing().fit.copy()
                elif conforms_to(Self.R, FitMetadataRequestProvider):
                    return estimator.get_metadata_routing()
        return None

    def get_fit_weight_requests(self) -> List[SampleWeightRequest]:
        """Return owned requests for all consumers in the configured regressor."""
        comptime if conforms_to(Self.R, FitWeightRouter):
            if self._params.estimator:
                return self._params.estimator.value().get_fit_weight_requests()
        var requests = List[SampleWeightRequest]()
        var request = self.get_metadata_routing()
        if request:
            requests.append(request.value().copy())
        return requests^

    def _initial_mask(
        self, original_mask: nm.NDArray[DType.bool],
    ) raises -> nm.NDArray[DType.bool]:
        ref layout = self.initial_imputer_._layout
        var mask = select_features(original_mask, layout.retained_features)
        if self._params.keep_empty_features:
            # The initial imputer supplies fills for empty fitted features.
            # Exclude their missing cells from the iterative updates.
            for j in layout.empty_features:
                for i in range(mask.shape[0]):
                    mask.unsafe_set(i * mask.shape[1] + j, False)
        return mask^

    def _finish(
        self, var filled: Self.Input, original_mask: nm.NDArray[DType.bool],
    ) raises -> Self.Transformed:
        if self._params.add_indicator:
            return append_indicator(filled, original_mask, self.initial_imputer_._layout)
        return filled^

    def _fit_step[F: Self._FitRegressor](
        self, X: Self.Input, mask: nm.NDArray[DType.bool],
        feature: Int, neighbors: List[Int], fit_regressor: F,
    ) raises -> Self.Step:
        var rows = List[Int]()
        for i in range(X.shape[0]):
            if not mask.unsafe_get(i * X.shape[1] + feature):
                rows.append(i)
        var train = Self._gather(X, rows, neighbors)
        var target = nm.zeros[Self.dtype](nm.Shape(len(rows)))
        for i in range(len(rows)):
            target.unsafe_set(i, X.unsafe_get(rows[i] * X.shape[1] + feature))
        var estimator = self._new_regressor()
        fit_regressor(estimator, rebind[Self.R.Input](train), rebind[Self.R.Target](target))
        return Self.Step(feature, neighbors, estimator^, X.shape[1])

    @staticmethod
    def _gather(X: Self.Input, rows: List[Int], columns: List[Int]) raises -> Self.Input:
        var result = nm.zeros[Self.dtype](nm.Shape(len(rows), len(columns)))
        for i in range(len(rows)):
            for j in range(len(columns)):
                result.unsafe_set(
                    i * len(columns) + j, X.unsafe_get(rows[i] * X.shape[1] + columns[j]),
                )
        return result^

    def _apply_step(
        self, mut X: Self.Input, mask: nm.NDArray[DType.bool], step: Self.Step,
        mut rng: Optional[RandomState],
    ) raises:
        var feature = step.feat_idx
        var rows = List[Int]()
        for i in range(X.shape[0]):
            if mask.unsafe_get(i * X.shape[1] + feature):
                rows.append(i)
        if len(rows) == 0:
            return
        var query = Self._gather(X, rows, step.neighbor_feat_idx)
        var prediction: Self.Input
        var deviations: Optional[Self.Input] = None
        if self._params.sample_posterior:
            var posterior = Self._predict_std(step.estimator, query)
            Self._validate_prediction(posterior[1], len(rows))
            prediction = posterior[0].view()
            deviations = posterior[1].view()
        else:
            prediction = rebind_var[Self.Input](
                step.estimator.predict(rebind[Self.R.Input](query)),
            )
        Self._validate_prediction(prediction, len(rows))
        var lower = self._min[feature]
        var upper = self._max[feature]
        for i in range(len(rows)):
            var value = Float64(prediction.unsafe_get(i * prediction.strides[0]))
            if not isfinite(value):
                raise Error("ValueError: iterative regressor predicted a nonfinite value")
            if deviations:
                ref std = deviations.value()
                var deviation = Float64(std.unsafe_get(i * std.strides[0]))
                if not isfinite(deviation):
                    raise Error("ValueError: iterative regressor predicted a nonfinite deviation")
                if deviation > 0 and value >= lower and value <= upper:
                    var uniform: Float64
                    if rng:
                        uniform = rng.value().random_sample()
                    else:
                        var stream = check_random_state()
                        uniform = stream[].random_sample()
                    value = _truncated_draw(value, deviation, lower, upper, uniform)
            value = min(max(value, lower), upper)
            X.unsafe_set(rows[i] * X.shape[1] + feature, value.cast[Self.dtype]())

    @staticmethod
    def _validate_prediction(prediction: Self.Input, rows: Int) raises:
        if prediction.ndim != 1 or prediction.shape[0] != rows:
            raise Error("ValueError: iterative regressor must predict one value per row")

    @staticmethod
    def _predict_std(estimator: Self.R, X: Self.Input) raises -> Tuple[Self.Input, Self.Input]:
        comptime if Self.R == BayesianRidge[Self.dtype]:
            return rebind[BayesianRidge[Self.dtype]](estimator).predict_std(X)
        elif conforms_to(Self.R, IterativePosteriorRegressor):
            comptime assert conforms_to(Self.R, IterativePosteriorRegressor)
            return rebind_var[Tuple[Self.Input, Self.Input]](
                estimator.predict_std(rebind[Self.R.Input](X)),
            )
        else:
            raise Error("ValueError: sample_posterior requires an IterativePosteriorRegressor")

    def _iterate[F: Self._FitRegressor](
        mut self, mut filled: Self.Input, mask: nm.NDArray[DType.bool],
        mut rng: Optional[RandomState], fit_regressor: F,
    ) raises:
        var width = filled.shape[1]
        if self._params.max_iter == 0 or width <= 1:
            return
        ref retained = self.initial_imputer_._layout.retained_features
        self._min = _limit(self._params.min_value, self.n_features_in_, retained)
        self._max = _limit(self._params.max_value, self.n_features_in_, retained)
        for j in range(width):
            if not (self._max[j] > self._min[j]):
                raise Error("ValueError: min_value must be strictly below max_value")

        var order = _order(mask, self._params.imputation_order, self._params.skip_complete, rng)
        self.n_features_with_missing_ = len(order)
        var weights = nm.zeros[DType.float64](nm.Shape(0, 0))
        if self._params.n_nearest_features and self._params.n_nearest_features.value() < width:
            weights = _correlations(filled)
        var scale = Scalar[Self.dtype](0)
        var previous = Optional[Self.Input]()
        var row_changes = Optional[Self.Input]()
        if not self._params.sample_posterior:
            for i in range(filled.size):
                if not mask.unsafe_get(i):
                    scale = max(scale, abs(filled.unsafe_get(i)))
            previous = filled.copy()
            row_changes = nm.zeros[Self.dtype](nm.Shape(width))
        var tolerance = self._params.tol.cast[Self.dtype]() * scale
        if self._params.verbose > 0:
            print("[IterativeImputer] Completing matrix with shape", filled.shape)
        for iteration in range(self._params.max_iter):
            if self._params.imputation_order == "random":
                order = _order(mask, "random", self._params.skip_complete, rng)
            for feature in order:
                var neighbors = _neighbors(
                    width, feature, self._params.n_nearest_features, weights, rng,
                )
                var step = self._fit_step(filled, mask, feature, neighbors, fit_regressor)
                self._apply_step(filled, mask, step, rng)
                self.imputation_sequence_.append(step^)
            self.n_iter_ = iteration + 1
            if self._params.verbose > 1:
                print("[IterativeImputer] Ending imputation round", self.n_iter_, "/", self._params.max_iter)
            if not previous:
                continue
            # The reference takes the matrix infinity norm of a contiguous
            # difference. Reuse one row of scratch for its pairwise sums.
            ref snapshot = previous.value()
            ref changes = row_changes.value()
            var change = Scalar[Self.dtype](0)
            for i in range(filled.shape[0]):
                for j in range(width):
                    var offset = i * width + j
                    var updated = filled.unsafe_get(offset)
                    changes.unsafe_set(j, abs(updated - snapshot.unsafe_get(offset)))
                    snapshot.unsafe_set(offset, updated)
                change = max(change, pairwise_sum_in(changes, 0, width))
            if self._params.verbose > 0:
                print("[IterativeImputer] Change:", change, "scaled tolerance:", tolerance)
            if change < tolerance:
                if self._params.verbose > 0:
                    print("[IterativeImputer] Early stopping criterion reached.")
                break

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        _ = self.fit_transform(X, y)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        _ = self.fit_transform(X, y, metadata=metadata)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.LabeledOutput,
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        """Fit from a dense table and record its column names."""
        _ = self.fit_transform(X, y)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.LabeledOutput,
        y: Optional[Self.Target] = None, *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        _ = self.fit_transform(X, y, metadata=metadata)
        return self

    def fit_named(
        mut self, X: Self.Input, feature_names: List[String], y: Optional[Self.Target] = None,
    ) raises:
        _ = self._fit_transform(X, Optional(feature_names.copy()), Self._fit_unweighted)

    def fit_named(
        mut self, X: Self.Input, feature_names: List[String], y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        _ = self._fit_transform_routed(X, Optional(feature_names.copy()), metadata)

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        return self._fit_transform(X, None, Self._fit_unweighted)

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.Transformed where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        return self._fit_transform_routed(X, None, metadata)

    def fit_transform(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        """Return the dense training result while recording the table's names."""
        return self._fit_transform(
            X._numeric_input(), Optional(X.schema().names.copy()), Self._fit_unweighted,
        )

    def fit_transform(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.Transformed where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        return self._fit_transform_routed(
            X._numeric_input(), Optional(X.schema().names.copy()), metadata,
        )

    @staticmethod
    def _fit_unweighted(mut estimator: Self.R, X: Self.R.Input, y: Self.R.Target) raises:
        _ = estimator.fit(X, y)

    def fit_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises:
        _ = self.fit_transform_with_routed_weights(X, y, metadata)

    def fit_transform_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.Transformed:
        comptime assert W == Self.FitMetadataWeight, "IterativeImputer requires matching sample-weight types"
        comptime if conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
            return self._fit_transform_routed(
                X, None, rebind[Dict[String, Self.FitMetadataWeight]](metadata), parent_validated=True,
            )
        else:
            comptime assert False, "IterativeImputer requires copyable sample weights"

    def fit_transform_output_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.TransformOutput:
        var values = self.fit_transform_with_routed_weights(X, y, metadata)
        return self._selected_output(values^)

    def fit_transform_table_with_routed_weights[W: Copyable & Deinitable](
        mut self, X: Self.Input, y: Optional[Self.Target], metadata: Dict[String, W],
    ) raises -> Self.LabeledOutput:
        var values = self.fit_transform_with_routed_weights(X, y, metadata)
        return ColumnTable(values, self.get_feature_names_out())

    def _fit_transform_routed(
        mut self, X: Self.Input, names: Optional[List[String]],
        metadata: Dict[String, Self.FitMetadataWeight], *, parent_validated: Bool = False,
    ) raises -> Self.Transformed where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        if len(metadata) == 0:
            return self._fit_transform(X, names, Self._fit_unweighted)
        if not parent_validated:
            var used = Set[String]()
            var unset = False
            for request in self.get_fit_weight_requests():
                var name = request.requested_name()
                if "sample_weight" in metadata and request.value().isa[NoneType]():
                    used.add("sample_weight")
                    unset = True
                elif name and name.value() in metadata:
                    used.add(name.value())
            if len(used) != len(metadata):
                raise Error("TypeError: IterativeImputer.fit got unexpected metadata keys")
            if unset:
                raise Error("UnsetMetadataPassedError: sample_weight was not requested")

        comptime if conforms_to(Self.R, FitWeightRouter):
            def fit_nested(mut estimator: Self.R, X: Self.R.Input, y: Self.R.Target) raises {imm metadata}:
                estimator.fit_with_routed_weights(
                    X, y, rebind[Dict[String, Self.R.FitMetadataWeight]](metadata),
                )

            return self._fit_transform(X, names, fit_nested)
        elif conforms_to(Self.R, WeightedSupervisedEstimator):
            var request = self.get_metadata_routing()
            if request:
                var weight = request.value().route(metadata)
                if weight:
                    def fit_weighted(mut estimator: Self.R, X: Self.R.Input, y: Self.R.Target) raises {imm weight}:
                        _ = estimator.fit(X, y, sample_weight=rebind[Self.R.SampleWeight](weight.value()))

                    return self._fit_transform(X, names, fit_weighted)
        return self._fit_transform(X, names, Self._fit_unweighted)

    def _fit_transform[F: Self._FitRegressor](
        mut self, X: Self.Input, names: Optional[List[String]], fit_regressor: F,
    ) raises -> Self.Transformed:
        self._validate_params()
        var next = self.__sklearn_clone__()
        if names:
            next.initial_imputer_.fit_named(X, names.value())
        else:
            _ = next.initial_imputer_.fit(X)
        next.feature_names_in_ = names.copy()
        next.n_features_in_ = X.shape[1]
        var original_mask = missing_mask(X, self._params.missing_values)
        if self._params.add_indicator:
            var indicator = MissingIndicator[Self.dtype](
                missing_values=self._params.missing_values, error_on_new=False,
            )
            indicator.fit_mask(original_mask)
            next.indicator_ = indicator^
        var filled = next.initial_imputer_.transform(X)
        var mask = next._initial_mask(original_mask)
        var rng: Optional[RandomState] = None
        if self._params.random_state or self._params.random_state_snapshot:
            if self._posterior_stream:
                rng = self._posterior_stream.value().snapshot()
            elif self.random_state_:
                rng = self.random_state_.value().copy()
            elif self._params.random_state_snapshot:
                rng = self._params.random_state_snapshot.copy()
            else:
                rng = RandomState(self._params.random_state.value())
        # Lease the default stream only around draws, so an inner estimator
        # can draw from that stream during its own fit or predict.
        next._iterate(filled, mask, rng, fit_regressor)
        if rng and self._params.sample_posterior:
            next._posterior_stream = _PosteriorStream(rng.value().copy())
        if not rng:
            var stream = check_random_state()
            rng = stream[].copy()
        next.random_state_ = rng^
        var result = next._finish(filled^, original_mask)
        self = next^
        return result^

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: IterativeImputer")
        var original_mask = missing_mask(X, self._params.missing_values)
        if X.shape[1] != self.n_features_in_:
            raise Error("ValueError: input feature count differs from fitted data")
        var filled = self.initial_imputer_.transform(X)
        var mask = self._initial_mask(original_mask)
        if self.n_iter_ > 0 and not nm.all(mask):
            if self._posterior_stream:
                var lease = self._posterior_stream.value().lease()
                self._replay(filled, mask, lease[])
            else:
                var rng: Optional[RandomState] = None
                self._replay(filled, mask, rng)
        return self._finish(filled^, original_mask)

    def transform(self, X: Self.LabeledOutput) raises -> Self.Transformed:
        """Replay on a dense table, checking any fitted names in order."""
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: IterativeImputer")
        var values = X._numeric_input()
        if self.feature_names_in_ and X.schema().names != self.feature_names_in_.value():
            raise Error("ValueError: input_features differ from fitted names")
        return self.transform(values)

    def _replay(
        self, mut filled: Self.Input, mask: nm.NDArray[DType.bool],
        mut rng: Optional[RandomState],
    ) raises:
        if self._params.verbose > 0:
            print("[IterativeImputer] Completing matrix with shape", filled.shape)
        if len(self.imputation_sequence_) == 0:
            return
        var steps_per_round = len(self.imputation_sequence_) // self.n_iter_
        var completed_steps = 0
        for step in self.imputation_sequence_:
            self._apply_step(filled, mask, step, rng)
            completed_steps += 1
            if self._params.verbose > 1 and completed_steps % steps_per_round == 0:
                print(
                    "[IterativeImputer] Ending imputation round",
                    completed_steps // steps_per_round, "/", self.n_iter_,
                )

    @staticmethod
    def _promote_discrete_input[input_dtype: DType](
        X: nm.NDArray[input_dtype],
    ) raises -> Self.Input:
        comptime assert Self.dtype == DType.float64, (
            "integer and Boolean inputs require IterativeImputer[DType.float64]"
        )
        return rebind_var[Self.Input](promote_integer_matrix(X))

    def fit[input_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: nm.NDArray[input_dtype],
        y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self where _discrete_input_dtype[input_dtype]:
        _ = self.fit_transform(X, y)
        return self

    def fit[input_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: nm.NDArray[input_dtype],
        y: Optional[Self.Target] = None, *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> ref[self] Self where (
        _discrete_input_dtype[input_dtype] and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable)
    ):
        _ = self.fit_transform(X, y, metadata=metadata)
        return self

    def fit_named[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], feature_names: List[String],
        y: Optional[Self.Target] = None,
    ) raises where _discrete_input_dtype[input_dtype]:
        self.fit_named(Self._promote_discrete_input(X), feature_names, y)

    def fit_named[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], feature_names: List[String],
        y: Optional[Self.Target] = None, *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises where (
        _discrete_input_dtype[input_dtype] and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable)
    ):
        self.fit_named(Self._promote_discrete_input(X), feature_names, y, metadata=metadata)

    def fit_transform[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed where _discrete_input_dtype[input_dtype]:
        return self.fit_transform(Self._promote_discrete_input(X), y)

    def fit_transform[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.Transformed where (
        _discrete_input_dtype[input_dtype] and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable)
    ):
        return self.fit_transform(Self._promote_discrete_input(X), y, metadata=metadata)

    def transform[input_dtype: DType](
        self, X: nm.NDArray[input_dtype],
    ) raises -> Self.Transformed where _discrete_input_dtype[input_dtype]:
        return self.transform(Self._promote_discrete_input(X))

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        """Replay imputation and label the output columns."""
        var names = self.get_feature_names_out()
        return ColumnTable(self.transform(X), names)

    def transform_table[input_dtype: DType](
        self, X: nm.NDArray[input_dtype],
    ) raises -> Self.LabeledOutput where _discrete_input_dtype[input_dtype]:
        return self.transform_table(Self._promote_discrete_input(X))

    def transform_table(self, X: Self.LabeledOutput) raises -> Self.LabeledOutput:
        """Replay on a dense table, checking any fitted feature names."""
        var values = self.transform(X)
        return ColumnTable(values, self.get_feature_names_out())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        """Label the training result with generated feature names."""
        var values = self.fit_transform(X, y)
        return ColumnTable(values, self.get_feature_names_out())

    def fit_transform_table[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput where _discrete_input_dtype[input_dtype]:
        return self.fit_transform_table(Self._promote_discrete_input(X), y)

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        """Label the training result using the dense table's feature names."""
        var values = self.fit_transform(X, y)
        return ColumnTable(values, self.get_feature_names_out())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.LabeledOutput where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Label the training result after routing regressor fit metadata."""
        var values = self.fit_transform(X, y, metadata=metadata)
        return ColumnTable(values, self.get_feature_names_out())

    def fit_transform_table[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.LabeledOutput where (
        _discrete_input_dtype[input_dtype] and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable)
    ):
        return self.fit_transform_table(
            Self._promote_discrete_input(X), y, metadata=metadata,
        )

    def fit_transform_table(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.LabeledOutput where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        """Retain table names when routing regressor fit metadata."""
        var values = self.fit_transform(X, y, metadata=metadata)
        return ColumnTable(values, self.get_feature_names_out())

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the container returned by the runtime transform methods."""
        if transform:
            var mode = transform.value()
            if mode != "default" and mode != "table":
                raise Error(t"ValueError: IterativeImputer output must be 'default' or 'table', got '{mode}'")
            self._table_output = mode == "table"
        return self

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        """Replay imputation and wrap the result in the selected container."""
        return self._selected_output(self.transform(X))

    def transform_output(self, X: Self.LabeledOutput) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def transform_output[input_dtype: DType](
        self, X: nm.NDArray[input_dtype],
    ) raises -> Self.TransformOutput where _discrete_input_dtype[input_dtype]:
        return self._selected_output(self.transform(X))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        """Fit once and wrap the training result in the selected container."""
        return self._selected_output(self.fit_transform(X, y))

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X, y))

    def fit_transform_output[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput where _discrete_input_dtype[input_dtype]:
        return self._selected_output(self.fit_transform(X, y))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.TransformOutput where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        return self._selected_output(self.fit_transform(X, y, metadata=metadata))

    def fit_transform_output(
        mut self, X: Self.LabeledOutput, y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.TransformOutput where conforms_to(Self.FitMetadataWeight, Copyable & Deinitable):
        return self._selected_output(self.fit_transform(X, y, metadata=metadata))

    def fit_transform_output[input_dtype: DType](
        mut self, X: nm.NDArray[input_dtype], y: Optional[Self.Target] = None,
        *, metadata: Dict[String, Self.FitMetadataWeight],
    ) raises -> Self.TransformOutput where (
        _discrete_input_dtype[input_dtype] and conforms_to(Self.FitMetadataWeight, Copyable & Deinitable)
    ):
        return self._selected_output(self.fit_transform(X, y, metadata=metadata))

    def _selected_output(self, var values: Self.Transformed) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(ColumnTable(values, self.get_feature_names_out()))
        return Self.TransformOutput(values^)

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        var names = self.initial_imputer_.get_feature_names_out(input_features)
        if self.indicator_:
            var source_names = input_features.copy()
            if not source_names:
                source_names = self.feature_names_in_.copy()
            var indicators = self.indicator_.value().get_feature_names_out(source_names)
            for name in indicators:
                names.append(name)
        return names^
