# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense t-SNE and neighborhood preservation diagnostics."""
from numojo import NDArray, zeros, Shape
from std.builtin.sort import sort
from std.math import abs, asin, cos, sin, sqrt, isfinite, inf, nan
from std.utils import Variant
from std.sys import num_logical_cores
from max.algorithm import parallelize
from moxie.utils._libm import exp
from std.math import log
from moxie.utils.extmath import row_squared_norms
from moxie.utils._libm import pow_float64
from moxie.utils.validation import (
    FeatureNamesOut, InputFeatureCount, check_feature_names_in, not_fitted_error,
)
from moxie._multiclass_contracts import PairwiseInput
from moxie._linalg import covariance_inverse
from moxie.utils._random import check_random_state
from moxie.decomposition._matrix import machine_epsilon
from moxie.decomposition._pca import PCA
from moxie.manifold._base import EmbeddingEstimator
from moxie.manifold._barnes_hut_tsne import _Pair, _merge_neighbor_probabilities, _barnes_hut_objective
from moxie.neighbors._contracts import DenseMetric
from moxie.neighbors._distance import Metric, at, metric_power
from moxie.neighbors._query_engine import BruteForce
from moxie.manifold._plumbing import validate_input, validate_matrix, validate_pairwise
from moxie.warnings import FitWarning


def _distance[dtype: DType](x: NDArray[dtype], i: Int, j: Int, metric: String) raises -> Float64:
    if metric == "precomputed":
        return Float64(x.unsafe_get(i * Int(x.strides[0]) + j * Int(x.strides[1])))
    var result: Float64 = 0
    var aa: Float64 = 0
    var bb: Float64 = 0
    for c in range(x.shape[1]):
        var a = Float64(x.unsafe_get(i * Int(x.strides[0]) + c * Int(x.strides[1])))
        var b = Float64(x.unsafe_get(j * Int(x.strides[0]) + c * Int(x.strides[1])))
        if metric == "cosine":
            result += a * b
            aa += a * a
            bb += b * b
        elif metric == "manhattan" or metric == "cityblock" or metric == "l1":
            result += abs(a - b)
        else:
            result += (a - b) * (a - b)
    if metric == "cosine":
        if aa == 0 or bb == 0:
            return 1
        result = max(Float64(0), min(Float64(2), 1 - result / sqrt(aa) / sqrt(bb)))
    if not isfinite(result):
        raise Error("ValueError: pairwise distance overflow")
    return result


def _neighbor_order[dtype: DType](x: NDArray[dtype], row: Int, metric: String) raises -> NDArray[DType.int64]:
    var pairs = List[Tuple[Float64, Int]]()
    for j in range(x.shape[0]):
        if j != row:
            pairs.append((_distance(x, row, j, metric), j))
    sort(Span(pairs))
    var indices = zeros[DType.int64](Shape(len(pairs)))
    for j in range(len(pairs)):
        indices.unsafe_set(j, Int64(pairs[j][1]))
    return indices^


def trustworthiness[dtype: DType, embedded_dtype: DType](
    X: NDArray[dtype], X_embedded: NDArray[embedded_dtype], *,
    n_neighbors: Int = 5, metric: String = "euclidean",
) raises -> Float64:
    """Rank penalty for unexpected embedding neighbors; fewer than n/2 neighbors."""
    validate_matrix(X)
    validate_matrix(X_embedded)
    var n = X.shape[0]
    if X_embedded.shape[0] != n:
        raise Error("ValueError: X and X_embedded must have the same sample count")
    if n_neighbors < 1 or n_neighbors >= (n + 1) // 2:
        raise Error("ValueError: n_neighbors must be positive and less than n_samples / 2")
    if metric == "precomputed":
        validate_pairwise(X, nonnegative=True, symmetric=False)
    elif metric != "euclidean" and metric != "l2" and metric != "sqeuclidean" and metric != "manhattan" and metric != "cityblock" and metric != "l1" and metric != "cosine":
        raise Error("ValueError: unsupported dense trustworthiness metric")
    var penalty: Float64 = 0
    for i in range(n):
        var original = _neighbor_order(X, i, metric)
        var embedded = _neighbor_order(X_embedded, i, "euclidean")
        var ranks = zeros[DType.int64](Shape(n))
        for j in range(n - 1):
            ranks.unsafe_set(Int(original.unsafe_get(j)), Int64(j + 1))
        for j in range(n_neighbors):
            penalty += Float64(max(0, Int(ranks.unsafe_get(Int(embedded.unsafe_get(j)))) - n_neighbors))
    return 1 - penalty * 2 / (Float64(n) * Float64(n_neighbors) * (2 * Float64(n) - 3 * Float64(n_neighbors) - 1))


comptime _EPS = 2.220446049250313e-16
comptime _EXPLORATION = 250
comptime _CHECK_INTERVAL = 50
comptime _MAX_FLOAT64 = 1.7976931348623157e308
comptime _LearningRate = Variant[String, Float64]
comptime _Init[dtype: DType] = Variant[String, NDArray[dtype]]
comptime _DistanceCallback[dtype: DType] = def(
    NDArray[dtype], Int, NDArray[dtype], Int,
) thin raises -> Float64


@fieldwise_init
struct _CallableDistance[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var callback: _DistanceCallback[Self.dtype]
    var round_distance: Bool

    def validate_features(self, n_features: Int) raises:
        pass

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var distance = self.callback(x, i, y, j)
        if not isfinite(distance) or distance < 0:
            raise Error("ValueError: TSNE metric callback must return a finite nonnegative distance")
        if self.round_distance:
            return Float64(distance.cast[Self.dtype]())
        return distance


struct _WeightedHamming[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var _weights: List[Float64]

    def __init__(out self, weights: NDArray[Self.dtype]) raises:
        if weights.ndim != 1:
            raise Error("ValueError: Hamming weights must be a vector")
        var normalized = List[Float64](capacity=weights.shape[0])
        var total: Float64 = 0
        for feature in range(weights.shape[0]):
            var weight = Float64(weights.unsafe_get(feature * Int(weights.strides[0])))
            if not isfinite(weight) or weight < 0:
                raise Error("ValueError: Hamming weights must be finite and nonnegative")
            total += weight
            normalized.append(weight)
        if not isfinite(total) or total == 0:
            raise Error("ValueError: Hamming weights must have a finite positive sum")
        for feature in range(len(normalized)):
            normalized[feature] /= total
        self._weights = normalized^

    def validate_features(self, n_features: Int) raises:
        if len(self._weights) != n_features:
            raise Error("ValueError: Hamming weights must match features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var mismatch: Float64 = 0
        for feature in range(len(self._weights)):
            if at(x, i, feature) != at(y, j, feature):
                mismatch += self._weights[feature]
        return mismatch


struct TSNEMetricParams[dtype: DType](Copyable, Movable):
    """Typed options for dense t-SNE metrics."""

    var p: Optional[Float64]
    var w: Optional[NDArray[Self.dtype]]
    var V: Optional[NDArray[Self.dtype]]
    var VI: Optional[NDArray[Self.dtype]]
    var missing_values: Optional[Float64]
    var distance: Optional[_DistanceCallback[Self.dtype]]
    var centered: Optional[Bool]
    var squared: Optional[Bool]
    var X_norm_squared: Optional[NDArray[DType.float64]]
    var Y_norm_squared: Optional[NDArray[DType.float64]]

    def __init__(out self, *, p: Optional[Float64] = None,
                 w: Optional[NDArray[Self.dtype]] = None,
                 V: Optional[NDArray[Self.dtype]] = None,
                 VI: Optional[NDArray[Self.dtype]] = None,
                 missing_values: Optional[Float64] = None,
                 distance: Optional[_DistanceCallback[Self.dtype]] = None,
                 centered: Optional[Bool] = None,
                 squared: Optional[Bool] = None,
                 X_norm_squared: Optional[NDArray[DType.float64]] = None,
                 Y_norm_squared: Optional[NDArray[DType.float64]] = None):
        self.p = p
        self.w = w.copy()
        self.V = V.copy()
        self.VI = VI.copy()
        self.missing_values = missing_values
        self.distance = distance
        self.centered = centered
        self.squared = squared
        self.X_norm_squared = X_norm_squared.copy()
        self.Y_norm_squared = Y_norm_squared.copy()

    def _has_l2_norms(self) -> Bool:
        return Bool(self.X_norm_squared) or Bool(self.Y_norm_squared)


@fieldwise_init
struct TSNEParams[dtype: DType, embedding_dtype: DType](Copyable, Movable):
    var n_components: Int
    var perplexity: Float64
    var early_exaggeration: Float64
    var learning_rate: _LearningRate
    var max_iter: Int
    var n_iter_without_progress: Int
    var min_grad_norm: Float64
    var metric: String
    var metric_params: Optional[TSNEMetricParams[Self.dtype]]
    var init: _Init[Self.embedding_dtype]
    var verbose: Int
    var random_state: Optional[Int]
    var method: String
    var angle: Float64
    var n_jobs: Optional[Int]


struct TSNE[dtype: DType = DType.float64, embedding_dtype: DType = DType.float32](
    EmbeddingEstimator, FeatureNamesOut, InputFeatureCount, PairwiseInput,
):
    """Dense t-SNE with Float32 coordinates by default."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Transformed = NDArray[Self.embedding_dtype]
    comptime Params = TSNEParams[Self.dtype, Self.embedding_dtype]

    var n_components: Int
    var perplexity: Float64
    var early_exaggeration: Float64
    var learning_rate: _LearningRate
    var max_iter: Int
    var n_iter_without_progress: Int
    var min_grad_norm: Float64
    var metric: String
    var metric_params: Optional[TSNEMetricParams[Self.dtype]]
    var init: _Init[Self.embedding_dtype]
    var verbose: Int
    var random_state: Optional[Int]
    var method: String
    var angle: Float64
    var n_jobs: Optional[Int]
    var embedding_: Optional[Self.Transformed]
    var kl_divergence_: Float64
    var n_iter_: Int
    var learning_rate_: Float64
    var n_features_in_: Int
    var fit_warnings: List[FitWarning]

    def __init__(
        out self, n_components: Int = 2, *, perplexity: Float64 = 30.0,
        early_exaggeration: Float64 = 12.0, learning_rate: _LearningRate = "auto",
        max_iter: Int = 1000, n_iter_without_progress: Int = 300,
        min_grad_norm: Float64 = 1e-7, metric: String = "euclidean",
        metric_params: Optional[TSNEMetricParams[Self.dtype]] = None,
        init: _Init[Self.embedding_dtype] = "pca", verbose: Int = 0,
        random_state: Optional[Int] = None, method: String = "barnes_hut",
        angle: Float64 = 0.5, n_jobs: Optional[Int] = None,
    ):
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime assert Self.embedding_dtype == DType.float32 or Self.embedding_dtype == DType.float64
        self.n_components = n_components
        self.perplexity = perplexity
        self.early_exaggeration = early_exaggeration
        self.learning_rate = learning_rate.copy()
        self.max_iter = max_iter
        self.n_iter_without_progress = n_iter_without_progress
        self.min_grad_norm = min_grad_norm
        self.metric = metric
        self.metric_params = metric_params.copy()
        self.init = init.copy()
        self.verbose = verbose
        self.random_state = random_state
        self.method = method
        self.angle = angle
        self.n_jobs = n_jobs
        self.embedding_ = None
        self.kl_divergence_ = 0
        self.n_iter_ = 0
        self.learning_rate_ = 0
        self.n_features_in_ = 0
        self.fit_warnings = List[FitWarning]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.n_components, self.perplexity, self.early_exaggeration,
            self.learning_rate.copy(), self.max_iter, self.n_iter_without_progress,
            self.min_grad_norm, self.metric, self.metric_params.copy(), self.init.copy(),
            self.verbose, self.random_state, self.method, self.angle, self.n_jobs,
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.n_components = params.n_components
        self.perplexity = params.perplexity
        self.early_exaggeration = params.early_exaggeration
        self.learning_rate = params.learning_rate.copy()
        self.max_iter = params.max_iter
        self.n_iter_without_progress = params.n_iter_without_progress
        self.min_grad_norm = params.min_grad_norm
        self.metric = params.metric
        self.metric_params = params.metric_params.copy()
        self.init = params.init.copy()
        self.verbose = params.verbose
        self.random_state = params.random_state
        self.method = params.method
        self.angle = params.angle
        self.n_jobs = params.n_jobs
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, n_components: Optional[Int] = None,
        perplexity: Optional[Float64] = None, early_exaggeration: Optional[Float64] = None,
        learning_rate: Optional[_LearningRate] = None, max_iter: Optional[Int] = None,
        n_iter_without_progress: Optional[Int] = None, min_grad_norm: Optional[Float64] = None,
        metric: Optional[String] = None,
        metric_params: Optional[Optional[TSNEMetricParams[Self.dtype]]] = None,
        init: Optional[_Init[Self.embedding_dtype]] = None, verbose: Optional[Int] = None,
        random_state: Optional[Optional[Int]] = None, method: Optional[String] = None,
        angle: Optional[Float64] = None, n_jobs: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        if n_components:
            self.n_components = n_components.value()
        if perplexity:
            self.perplexity = perplexity.value()
        if early_exaggeration:
            self.early_exaggeration = early_exaggeration.value()
        if learning_rate:
            self.learning_rate = learning_rate.value().copy()
        if max_iter:
            self.max_iter = max_iter.value()
        if n_iter_without_progress:
            self.n_iter_without_progress = n_iter_without_progress.value()
        if min_grad_norm:
            self.min_grad_norm = min_grad_norm.value()
        if metric:
            self.metric = metric.value()
        if metric_params:
            self.metric_params = metric_params.value().copy()
        if init:
            self.init = init.value().copy()
        if verbose:
            self.verbose = verbose.value()
        if random_state:
            self.random_state = random_state.value()
        if method:
            self.method = method.value()
        if angle:
            self.angle = angle.value()
        if n_jobs:
            self.n_jobs = n_jobs.value()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            self.n_components, perplexity=self.perplexity, early_exaggeration=self.early_exaggeration,
            learning_rate=self.learning_rate, max_iter=self.max_iter,
            n_iter_without_progress=self.n_iter_without_progress, min_grad_norm=self.min_grad_norm,
            metric=self.metric, metric_params=self.metric_params, init=self.init, verbose=self.verbose,
            random_state=self.random_state, method=self.method, angle=self.angle, n_jobs=self.n_jobs,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.embedding_)

    def pairwise_input(self) -> Bool:
        return self.metric == "precomputed"

    def get_n_features_in(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise Error("AttributeError: TSNE has no n_features_in_ before fit")
        return self.n_features_in_

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        if not self.embedding_:
            raise not_fitted_error[Self]()
        _ = check_feature_names_in(
            input_features, self.n_features_in_, None, generate_names=False,
        )
        var names = List[String]()
        for component in range(self.embedding_.value().shape[1]):
            names.append("tsne" + String(component))
        return names^

    def set_output(mut self, *, transform: Optional[String] = None) raises:
        if transform and transform.value() != "default":
            raise Error("NotImplementedError: TSNE supports native array output only")

    def get_metadata_routing(self) raises:
        raise Error("NotImplementedError: Python metadata routing is not available")

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        self._fit(X)
        return self

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        self._fit(X)
        return self.embedding_.value().copy()

    def _validate_params(self, X: Self.Input) raises -> Float64:
        if self.method != "exact" and self.method != "barnes_hut":
            raise Error("ValueError: method must be exact or barnes_hut")
        validate_input[Self](X, ensure_min_samples=2 if self.method == "barnes_hut" else 1)
        if self.n_components < 1:
            raise Error("ValueError: n_components must be positive")
        if self.method == "barnes_hut" and self.n_components > 3:
            raise Error("ValueError: n_components must be at most 3 for Barnes–Hut t-SNE")
        if not (self.perplexity > 0 and self.perplexity < Float64(X.shape[0])):
            raise Error("ValueError: perplexity must be positive and less than n_samples")
        if not isfinite(self.early_exaggeration) or self.early_exaggeration < 1:
            raise Error("ValueError: early_exaggeration must be finite and at least 1")
        if self.max_iter < 250 or self.n_iter_without_progress < -1:
            raise Error("ValueError: max_iter must be at least 250 and n_iter_without_progress at least -1")
        if not isfinite(self.min_grad_norm) or self.min_grad_norm < 0:
            raise Error("ValueError: min_grad_norm must be finite and nonnegative")
        if not (self.angle >= 0 and self.angle <= 1) or self.verbose < 0:
            raise Error("ValueError: angle must be in [0, 1] and verbose nonnegative")
        if self.random_state:
            var seed = self.random_state.value()
            if seed < 0 or UInt64(seed) > 4294967295:
                raise Error("ValueError: random_state must be a uint32 seed")
        if self.init.isa[String]():
            var name = self.init[String]
            if name != "pca" and name != "random":
                raise Error("ValueError: init must be pca, random, or a coordinate array")
            if name == "pca" and self.metric == "precomputed":
                raise Error('ValueError: init="pca" cannot be used with metric="precomputed"')
        else:
            ref coordinates = self.init[Self.Transformed]
            validate_matrix(coordinates)
            if coordinates.shape[0] != X.shape[0] or coordinates.shape[1] != self.n_components:
                raise Error("ValueError: init shape must be (n_samples, n_components)")
        if self.learning_rate.isa[String]():
            if self.learning_rate[String] != "auto":
                raise Error('ValueError: learning_rate must be positive or "auto"')
            return max(Float64(X.shape[0]) / self.early_exaggeration / 4, 50)
        var rate = self.learning_rate[Float64]
        if not isfinite(rate) or rate <= 0:
            raise Error("ValueError: learning_rate must be finite and positive")
        return rate

    def _fit(mut self, X: Self.Input) raises:
        var rate = self._validate_params(X)
        var pairs: Optional[List[_Pair]] = None
        var probabilities: NDArray[DType.float64]
        var warnings = List[FitWarning]()
        if self.method == "barnes_hut":
            pairs = _neighbor_probabilities(
                X, self.metric, self.metric_params, self.perplexity, self.verbose,
                n_jobs=self.n_jobs,
            )
            probabilities = zeros[DType.float64](Shape(0))
            if self.metric_params:
                ref params = self.metric_params.value()
                if self.metric == "sqeuclidean" and params.w:
                    warnings.append(FitWarning(
                        "UserWarning", "Barnes–Hut t-SNE ignores feature weights for metric='sqeuclidean'.",
                    ))
                elif self.metric == "minkowski" and params.p:
                    warnings.append(FitWarning(
                        "SyntaxWarning", "Parameter p is found in metric_params. "
                        "The corresponding parameter from __init__ is ignored.",
                    ))
                    if params.p.value() < 1:
                        warnings.append(FitWarning(
                            "UserWarning", "Mind that for 0 < p < 1, Minkowski metrics are not distance"
                            " metrics. Continuing the execution with `algorithm='brute'`.",
                        ))
        else:
            var distances = _squared_distances(
                X, self.metric, self.metric_params, n_jobs=self.n_jobs,
            )
            probabilities = _joint_probabilities(distances^, self.perplexity, self.verbose)
        var coordinates = self._initial_coordinates(X)
        var weights = zeros[DType.float64](Shape(probabilities.size))
        var gradient = zeros[DType.float64](coordinates.shape)
        var dof = Float64(max(self.n_components - 1, 1))
        for i in range(probabilities.size):
            probabilities.unsafe_set(i, probabilities.unsafe_get(i) * self.early_exaggeration)
        var loss, iteration = _gradient_descent(
            coordinates, probabilities, weights, gradient, dof, 0,
            _EXPLORATION, _EXPLORATION, 0.5, rate, self.min_grad_norm, self.verbose,
            pairs, Float32(self.angle), self.early_exaggeration,
        )
        if self.verbose:
            print("[t-SNE] KL divergence after", iteration + 1, "iterations with early exaggeration:", loss)
        for i in range(probabilities.size):
            probabilities.unsafe_set(i, probabilities.unsafe_get(i) / self.early_exaggeration)
        loss, iteration = _gradient_descent(
            coordinates, probabilities, weights, gradient, dof, iteration + 1,
            self.max_iter, self.n_iter_without_progress, 0.8, rate, self.min_grad_norm, self.verbose,
            pairs, Float32(self.angle),
        )
        if self.verbose:
            print("[t-SNE] KL divergence after", iteration + 1, "iterations:", loss)
        self.n_features_in_ = X.shape[1]
        self.learning_rate_ = rate
        self.kl_divergence_ = loss
        self.n_iter_ = iteration
        self.embedding_ = coordinates^
        self.fit_warnings = warnings^

    def _initial_coordinates(self, X: Self.Input) raises -> Self.Transformed:
        var count = X.shape[0]
        var components = self.n_components
        var coordinates = zeros[Self.embedding_dtype](Shape(count, components))
        if self.init.isa[Self.Transformed]():
            # Pack logical entries once so the optimizer uses contiguous indexing.
            ref init = self.init[Self.Transformed]
            for i in range(count):
                for j in range(components):
                    coordinates.unsafe_set(
                        i * components + j,
                        init.unsafe_get(i * Int(init.strides[0]) + j * Int(init.strides[1])),
                    )
        elif self.init[String] == "random":
            var rng = check_random_state(self.random_state)
            for i in range(coordinates.size):
                var draw = Float32(rng[].standard_normal()) * Float32(1e-4)
                coordinates.unsafe_set(i, draw.cast[Self.embedding_dtype]())
        else:
            var pca = PCA[Self.dtype](components, random_state=self.random_state)
            var scores = pca.fit_transform(X).astype[DType.float32]()
            var average: Float32 = 0
            for i in range(count):
                average += scores.unsafe_get(i * components)
            average /= Float32(count)
            var variance: Float32 = 0
            for i in range(count):
                var centered = scores.unsafe_get(i * components) - average
                variance += centered * centered
            var scale = sqrt(variance / Float32(count))
            if not isfinite(scale) or scale == 0:
                raise Error("ValueError: PCA initialization requires nonzero finite variance in the first component")
            for i in range(coordinates.size):
                var value = scores.unsafe_get(i) / scale * Float32(1e-4)
                coordinates.unsafe_set(i, value.cast[Self.embedding_dtype]())
        return coordinates^


def _feature_weights[dtype: DType](weights: NDArray[dtype]) raises -> List[Float64]:
    if weights.ndim != 1:
        raise Error("ValueError: TSNE feature weights must be a vector")
    var values = List[Float64](capacity=weights.shape[0])
    for feature in range(weights.shape[0]):
        var weight = Float64(weights.unsafe_get(feature * Int(weights.strides[0])))
        if not isfinite(weight) or weight < 0:
            raise Error("ValueError: TSNE feature weights must be finite and nonnegative")
        values.append(weight)
    return values^


struct _CorrelationDistance[input_dtype: DType, squared_neighbors: Bool](DenseMetric):
    comptime dtype = Self.input_dtype
    var _weights: List[Float64]
    var _first_weighted_feature: Int
    var _centered: Bool
    var _round_neighbor_distance: Bool

    def __init__(
        out self, n_features: Int, weights: Optional[NDArray[Self.dtype]],
        centered: Bool, round_neighbor_distance: Bool,
    ) raises:
        self._round_neighbor_distance = round_neighbor_distance
        if not weights:
            self._weights = List[Float64](length=n_features, fill=1 / Float64(n_features))
            self._first_weighted_feature = 0
            self._centered = True
            return
        var values = _feature_weights(weights.value())
        var total: Float64 = 0
        for weight in values:
            total += weight
        if not isfinite(total) or total == 0:
            raise Error("ValueError: correlation weights must have a finite positive sum")
        var first = -1
        for feature in range(len(values)):
            values[feature] /= total
            if first == -1 and values[feature] > 0:
                first = feature
        self._weights = values^
        self._first_weighted_feature = first
        self._centered = centered

    def validate_features(self, n_features: Int) raises:
        if len(self._weights) != n_features:
            raise Error("ValueError: TSNE weights must match features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        # Center relative to a contributing feature so constant rows have zero variance.
        var x_base: Float64 = 0
        var y_base: Float64 = 0
        var x_mean: Float64 = 0
        var y_mean: Float64 = 0
        if self._centered:
            x_base = at(x, i, self._first_weighted_feature)
            y_base = at(y, j, self._first_weighted_feature)
            for feature in range(len(self._weights)):
                var weight = self._weights[feature]
                if weight != 0:
                    x_mean += weight * (at(x, i, feature) - x_base)
                    y_mean += weight * (at(y, j, feature) - y_base)
        var xy: Float64 = 0
        var xx: Float64 = 0
        var yy: Float64 = 0
        for feature in range(len(self._weights)):
            var weight = self._weights[feature]
            if weight != 0:
                var a = (at(x, i, feature) - x_base) - x_mean
                var b = (at(y, j, feature) - y_base) - y_mean
                var wa = weight * a
                var wb = weight * b
                xy += a * wb
                xx += a * wa
                yy += b * wb
        if xx == 0 or yy == 0:
            if self._centered:
                raise Error("ValueError: centered correlation requires nonconstant rows on contributing features")
            raise Error("ValueError: uncentered weighted correlation requires nonzero rows on positively weighted features")
        var correlation = xy / (sqrt(xx) * sqrt(yy))
        if not isfinite(correlation):
            raise Error("ValueError: weighted correlation is not finite")
        var distance = min(Float64(2), max(Float64(0), 1 - correlation))
        comptime if Self.squared_neighbors:
            # Square before writing the input-dtype neighbor buffer. The
            # serial SciPy fallback preserves Float64 up to this point.
            if self._round_neighbor_distance:
                distance = Float64(distance.cast[Self.dtype]())
            return distance * distance
        return distance


def _correlation_metric[dtype: DType, //, squared_neighbors: Bool = False](
    name: String, options: Optional[TSNEMetricParams[dtype]], n_features: Int,
    *, round_neighbor_distance: Bool = False,
) raises -> Optional[_CorrelationDistance[dtype, squared_neighbors]]:
    if options:
        ref params = options.value()
        if Bool(params.centered) and (name != "correlation" or not Bool(params.w)):
            raise Error("ValueError: centered requires metric='correlation' and feature weights")
        if name == "correlation":
            if params.p or params.V or params.VI or params.missing_values:
                raise Error("ValueError: metric_params do not match the selected metric")
            return _CorrelationDistance[dtype, squared_neighbors](
                n_features, params.w, params.centered.or_else(True), round_neighbor_distance,
            )
    if name == "correlation":
        return _CorrelationDistance[dtype, squared_neighbors](
            n_features, None, True, round_neighbor_distance,
        )
    return None


struct _WeightedBooleanDistance[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var _name: String
    var _weights: List[Float64]
    var _total_weight: Float64

    def __init__(out self, name: String, weights: NDArray[Self.dtype]) raises:
        var values = _feature_weights(weights)
        var total: Float64 = 0
        for weight in values:
            total += weight
        self._name = name
        self._weights = values^
        self._total_weight = total

    def validate_features(self, n_features: Int) raises:
        if len(self._weights) != n_features:
            raise Error("ValueError: TSNE weights must match features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var both: Float64 = 0
        var neither: Float64 = 0
        var left_only: Float64 = 0
        var right_only: Float64 = 0
        var either: Float64 = 0
        var mismatch: Float64 = 0
        for feature in range(len(self._weights)):
            var weight = self._weights[feature]
            var left = at(x, i, feature) != 0
            var right = at(y, j, feature) != 0
            if left or right:
                either += weight
            if left != right:
                mismatch += weight
                if left:
                    left_only += weight
                else:
                    right_only += weight
            elif left:
                both += weight
            else:
                neither += weight
        if self._name == "jaccard":
            return Float64(0) if either == 0 else mismatch / either
        elif self._name == "dice":
            return mismatch / (2 * both + mismatch)
        elif self._name == "rogerstanimoto":
            return 2 * mismatch / (self._total_weight + mismatch)
        elif self._name == "russellrao":
            return (self._total_weight - both) / self._total_weight
        elif self._name == "sokalsneath":
            return 2 * mismatch / (2 * mismatch + both)
        elif self._name == "yule":
            var cross = left_only * right_only
            return 2 * cross / (both * neither + cross + (1.0 if cross == 0 else 0.0))
        raise Error("ValueError: unsupported weighted boolean metric")


def _weighted_boolean_distance[dtype: DType](
    name: String, options: Optional[TSNEMetricParams[dtype]],
) raises -> Optional[_WeightedBooleanDistance[dtype]]:
    if name not in ["jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule"]:
        return None
    if options:
        ref params = options.value()
        if params.w:
            if params.p or params.V or params.VI or params.missing_values:
                raise Error("ValueError: metric_params do not match the selected metric")
            return _WeightedBooleanDistance(name, params.w.value())
    return None


@fieldwise_init
struct _WeightedSquaredEuclidean[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var weights: List[Float64]

    def validate_features(self, n_features: Int) raises:
        if len(self.weights) != n_features:
            raise Error("ValueError: TSNE weights must match features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var total: Float64 = 0
        for feature in range(len(self.weights)):
            var weight = self.weights[feature]
            if weight != 0:
                var delta = at(x, i, feature) - at(y, j, feature)
                total += (weight * delta) * delta
        return total


struct _ExactRatioDistance[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var _canberra: Bool
    var _weights: Optional[List[Float64]]

    def __init__(
        out self, name: String, weights: Optional[NDArray[Self.dtype]],
    ) raises:
        self._canberra = name == "canberra"
        self._weights = None
        if weights:
            self._weights = _feature_weights(weights.value())

    def validate_features(self, n_features: Int) raises:
        if self._weights and len(self._weights.value()) != n_features:
            raise Error("ValueError: TSNE weights must match features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var total: Float64 = 0
        var denominator: Float64 = 0
        for feature in range(x.shape[1]):
            var weight = self._weights.value()[feature] if self._weights else Float64(1)
            var left = at(x, i, feature)
            var right = at(y, j, feature)
            if self._canberra:
                var divisor = abs(left) + abs(right)
                if divisor != 0:
                    total += weight * (abs(left - right) / divisor)
            else:
                total += weight * abs(left - right)
                # SciPy uses |x + y|, while the neighbors kernel uses |x| + |y|.
                denominator += weight * abs(left + right)
        return total if self._canberra else total / denominator


struct _NanEuclidean[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var missing_value: Float64
    var squared: Bool
    var norms: List[Float64]

    def __init__(
        out self, X: NDArray[Self.dtype], missing_value: Float64, squared: Bool,
    ) raises:
        self.missing_value = Float64(missing_value.cast[Self.dtype]())
        self.squared = squared
        self.norms = List[Float64](capacity=X.shape[0])
        for row in range(X.shape[0]):
            var norm: Float64 = 0
            for feature in range(X.shape[1]):
                var value = at(X, row, feature)
                if value != self.missing_value:
                    norm += value * value
            self.norms.append(norm)

    def validate_features(self, n_features: Int) raises:
        if n_features <= 0:
            raise Error("ValueError: empty feature space")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var dot: Float64 = 0
        var left_only = Scalar[Self.dtype](0)
        var right_only = Scalar[Self.dtype](0)
        var common = 0
        for feature in range(x.shape[1]):
            var left = at(x, i, feature)
            var right = at(y, j, feature)
            var left_present = left != self.missing_value
            var right_present = right != self.missing_value
            if left_present and right_present:
                dot += left * right
                common += 1
            elif left_present:
                left_only += (left * left).cast[Self.dtype]()
            elif right_present:
                right_only += (right * right).cast[Self.dtype]()
        if common == 0:
            return nan[DType.float64]()
        # Round the zero-filled Euclidean distance before removing the two
        # missing-feature contributions, in the same order as sklearn.
        var base = (-2 * dot + self.norms[i]) + self.norms[j]
        var rounded = max(Float64(0), base).cast[Self.dtype]()
        var corrected = (rounded - left_only) - right_only
        if not isfinite(base) or not isfinite(corrected):
            raise Error("ValueError: pairwise distance overflow")
        var distance = (
            max(Scalar[Self.dtype](0), corrected) / Scalar[Self.dtype](common)
            * Scalar[Self.dtype](x.shape[1])
        )
        return Float64(distance if self.squared else sqrt(distance))


def _row_dot[dtype: DType](
    x: NDArray[dtype], i: Int, y: NDArray[dtype], j: Int,
) raises -> Float64:
    var dot: Float64 = 0
    for feature in range(x.shape[1]):
        dot += at(x, i, feature) * at(y, j, feature)
    return dot


@fieldwise_init
struct _CosineDistance[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype

    def validate_features(self, n_features: Int) raises:
        pass

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var similarity = _row_dot(x, i, y, j).cast[Self.dtype]()
        return Float64(min(Scalar[Self.dtype](2), max(Scalar[Self.dtype](0), 1 - similarity)))


def _cosine_rows[dtype: DType](X: NDArray[dtype]) raises -> NDArray[dtype]:
    var norms = row_squared_norms(X)
    var normalized = zeros[dtype](X.shape)
    var threshold = Scalar[dtype](10 * machine_epsilon[dtype]())
    for i in range(X.shape[0]):
        var norm = sqrt(norms.unsafe_get(i))
        var scale = Scalar[dtype](1) if norm < threshold else norm
        for feature in range(X.shape[1]):
            normalized.unsafe_set(
                i * X.shape[1] + feature, at(X, i, feature).cast[dtype]() / scale,
            )
    return normalized^


def _l2_row_norms[dtype: DType](
    X: NDArray[dtype], cache: Optional[NDArray[DType.float64]],
) raises -> List[Float64]:
    var norms = List[Float64](capacity=X.shape[0])
    if cache:
        ref values = cache.value()
        if values.ndim != 1 or values.shape[0] != X.shape[0]:
            raise Error("ValueError: squared row norms must be a vector matching the sample count")
        for i in range(X.shape[0]):
            var norm = values.unsafe_get(i * Int(values.strides[0]))
            if not isfinite(norm) or norm < 0:
                raise Error("ValueError: squared row norms must be finite and nonnegative")
            norms.append(norm)
    else:
        for i in range(X.shape[0]):
            norms.append(_row_dot(X, i, X, i))
    return norms^


@fieldwise_init
struct _EuclideanFromNorms[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var left_norms: List[Float64]
    var right_norms: Optional[List[Float64]]
    var squared: Bool

    def validate_features(self, n_features: Int) raises:
        if n_features <= 0:
            raise Error("ValueError: empty feature space")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var right = self.right_norms.value()[j] if self.right_norms else self.left_norms[j]
        var distance = (-2 * _row_dot(x, i, y, j) + self.left_norms[i]) + right
        if not isfinite(distance):
            raise Error("ValueError: pairwise distance overflow")
        var rounded = max(Float64(0), distance).cast[Self.dtype]()
        return Float64(rounded if self.squared else sqrt(rounded))


@fieldwise_init
struct _L2NeighborSquared[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype

    def validate_features(self, n_features: Int) raises:
        pass

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        # Generic ArgKmin subtracts and rounds the reduced distance in the input dtype.
        var squared: Float64 = 0
        for feature in range(x.shape[1]):
            var left = at(x, i, feature).cast[Self.dtype]()
            var right = at(y, j, feature).cast[Self.dtype]()
            var delta = Float64(left - right)
            squared += delta * delta
        return Float64(squared.cast[Self.dtype]())


@fieldwise_init
struct _StandardizedNeighborReduced[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var variances: List[Float64]

    def validate_features(self, n_features: Int) raises:
        if len(self.variances) != n_features:
            raise Error("ValueError: V must match features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var total: Float64 = 0
        for feature in range(x.shape[1]):
            var left = at(x, i, feature).cast[Self.dtype]()
            var right = at(y, j, feature).cast[Self.dtype]()
            var delta = Float64(left - right)
            total += delta * delta / self.variances[feature]
        return Float64(total.cast[Self.dtype]())


@fieldwise_init
struct _HaversineNeighborReduced[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype

    def validate_features(self, n_features: Int) raises:
        if n_features != 2:
            raise Error("ValueError: haversine requires two features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var latitude_x = at(x, i, 0)
        var latitude_y = at(y, j, 0)
        var latitude_delta = latitude_x.cast[Self.dtype]() - latitude_y.cast[Self.dtype]()
        var longitude_delta = at(x, i, 1).cast[Self.dtype]() - at(y, j, 1).cast[Self.dtype]()
        var latitude_sine = sin(0.5 * Float64(latitude_delta))
        var longitude_sine = sin(0.5 * Float64(longitude_delta))
        var reduced = (
            latitude_sine * latitude_sine
            + cos(latitude_x) * cos(latitude_y) * longitude_sine * longitude_sine
        )
        if not isfinite(reduced):
            raise Error("ValueError: haversine requires finite reduced distances")
        # A central angle's reduced distance is in [0, 1], including antipodes.
        return Float64(min(Float64(1), max(Float64(0), reduced)).cast[Self.dtype]())


@fieldwise_init
struct _RoundedMahalanobisNeighborDistance[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var metric: Metric[Self.dtype]

    def validate_features(self, n_features: Int) raises:
        self.metric.validate_features(n_features)

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        return Float64(Float32(self.metric.distance(x, i, y, j)))


@fieldwise_init
struct _AbsoluteDifferenceNeighborDistance[input_dtype: DType, chebyshev: Bool](DenseMetric):
    comptime dtype = Self.input_dtype

    def validate_features(self, n_features: Int) raises:
        pass

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        # ArgKmin subtracts in the input dtype and rounds the reduction before ranking.
        var total: Float64 = 0
        for feature in range(x.shape[1]):
            var delta = at(x, i, feature).cast[Self.dtype]() - at(y, j, feature).cast[Self.dtype]()
            comptime if Self.chebyshev:
                total = max(total, Float64(abs(delta)))
            else:
                total += Float64(abs(delta))
        return Float64(total.cast[Self.dtype]())


@fieldwise_init
struct _MinkowskiNeighborReduced[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var p: Float64
    var weights: List[Float64]

    def validate_features(self, n_features: Int) raises:
        if self.weights and len(self.weights) != n_features:
            raise Error("ValueError: weights must match features")

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        # ArgKmin ranks the powered sum in the input dtype.
        var total: Float64 = 0
        for feature in range(x.shape[1]):
            var weight = self.weights[feature] if self.weights else Float64(1)
            if weight != 0:
                var left = at(x, i, feature).cast[Self.dtype]()
                var right = at(y, j, feature).cast[Self.dtype]()
                var delta = Float64(abs(left - right))
                total += weight * pow_float64(delta, self.p)
        return Float64(total.cast[Self.dtype]())


@fieldwise_init
struct _RatioNeighborDistance[input_dtype: DType](DenseMetric):
    comptime dtype = Self.input_dtype
    var canberra: Bool

    def validate_features(self, n_features: Int) raises:
        pass

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var total: Float64 = 0
        var denominator: Float64 = 0
        for feature in range(x.shape[1]):
            var left = at(x, i, feature)
            var right = at(y, j, feature)
            # Generic ArgKmin subtracts in the input dtype before widening.
            var delta = Float64(abs(left.cast[Self.dtype]() - right.cast[Self.dtype]()))
            var scale = abs(left) + abs(right)
            if self.canberra:
                if scale > 0:
                    total += delta / scale
            else:
                total += delta
                denominator += scale
        if not self.canberra:
            total = total / denominator if denominator > 0 else 0
        return Float64(total.cast[Self.dtype]())


def _metric[dtype: DType](
    name: String, options: Optional[TSNEMetricParams[dtype]],
    *, allow_covariance: Bool = False, neighbor_query: Bool = False,
) raises -> Metric[dtype]:
    # Use the neighbors owner's kernels where their distance conventions match
    # sklearn's dense pairwise distances.
    if name not in [
        "euclidean", "l2", "sqeuclidean", "manhattan", "l1", "cityblock",
        "cosine", "chebyshev", "minkowski", "braycurtis", "canberra", "hamming",
        "jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule",
        "seuclidean", "mahalanobis", "nan_euclidean", "haversine",
    ]:
        raise Error("ValueError: unsupported dense TSNE metric: " + name)
    var params = options.copy().or_else(TSNEMetricParams[dtype]())
    # The optimized squared Euclidean neighbor reducer ignores feature weights.
    if neighbor_query and name == "sqeuclidean":
        params.w = None
    if ((params.p or params.w) and name != "minkowski"
        or params.V and name != "seuclidean" and not (name == "mahalanobis" and allow_covariance)
        or params.VI and name != "mahalanobis"
        or params.missing_values and name != "nan_euclidean"):
        raise Error("ValueError: metric_params do not match the selected metric")
    return Metric[dtype](
        name,
        params.p.or_else(2.0), params.w, params.V, params.VI,
        params.missing_values.or_else(nan[DType.float64]()),
    )


def _metric_callback[dtype: DType](
    name: String, options: Optional[TSNEMetricParams[dtype]],
) raises -> Optional[_DistanceCallback[dtype]]:
    if options:
        ref params = options.value()
        if params.distance:
            if (name != "callable" or params.p or params.w or params.V or params.VI
                or params.missing_values or Bool(params.centered)):
                raise Error("ValueError: metric_params do not match the selected metric")
            return params.distance
    if name == "callable":
        raise Error("ValueError: metric='callable' requires metric_params.distance")
    return None


def _weighted_hamming[dtype: DType](
    name: String, options: Optional[TSNEMetricParams[dtype]],
) raises -> Optional[_WeightedHamming[dtype]]:
    if name == "hamming" and options:
        ref params = options.value()
        if params.w:
            if params.p or params.V or params.VI or params.missing_values:
                raise Error("ValueError: metric_params do not match the selected metric")
            return _WeightedHamming(params.w.value())
    return None


def _distance_jobs(n_jobs: Optional[Int]) raises -> Int:
    var jobs = n_jobs.or_else(1)
    if jobs == 0:
        raise Error("ValueError: n_jobs cannot be zero")
    if jobs < 0:
        return max(1, num_logical_cores() + 1 + jobs)
    return jobs


comptime _SQUARED_OPTION_ERROR = (
    "ValueError: squared requires metric='nan_euclidean' or method='exact' with metric='l2' or 'euclidean'"
)


comptime _NORM_OPTION_ERROR = "ValueError: squared row norms require method='exact' and metric='l2'"


def _exact_euclidean_distances[dtype: DType](
    X: NDArray[dtype], name: String, options: Optional[TSNEMetricParams[dtype]],
    jobs: Int,
) raises -> NDArray[DType.float32]:
    var left: List[Float64]
    var right: Optional[List[Float64]] = None
    var squared = name == "euclidean"
    if options:
        ref params = options.value()
        if params.p or params.w or params.V or params.VI or params.missing_values or params.distance or params.centered:
            raise Error("ValueError: metric_params do not match the selected metric")
        squared = squared or params.squared.or_else(False)
        left = _l2_row_norms(X, params.X_norm_squared)
        # A serial self-query reuses the left norms. Validate any right cache.
        if params.Y_norm_squared or (jobs > 1 and params.X_norm_squared):
            right = _l2_row_norms(X, params.Y_norm_squared)
    else:
        left = _l2_row_norms(X, None)
    if jobs == 1:
        right = None
    var kernel = _EuclideanFromNorms[dtype](left^, right^, squared)
    # Adding the two norms in opposite orders can round differently.
    return _dense_squared_distances[symmetric=False](kernel, X, name, jobs)


def _exact_sample_variances[dtype: DType](X: NDArray[dtype]) raises -> NDArray[dtype]:
    # sklearn supplies np.var(X, axis=0, ddof=1) to SciPy before computing
    # distances. Keep the mean, squared deviations and variance in the input dtype.
    var samples = X.shape[0]
    var features = X.shape[1]
    var result = zeros[dtype](Shape(features))
    var row_stride = Int(X.strides[0])
    var column_stride = Int(X.strides[1])
    for feature in range(features):
        var start = feature * column_stride
        var mean: Scalar[dtype] = 0
        for row in range(samples):
            mean += X.unsafe_get(start + row * row_stride)
        mean /= Scalar[dtype](samples)
        var squared_deviations: Scalar[dtype] = 0
        for row in range(samples):
            var deviation = X.unsafe_get(start + row * row_stride) - mean
            squared_deviations += deviation * deviation
        result.unsafe_set(feature, squared_deviations / Scalar[dtype](samples - 1))
    return result^


def _squared_distances[dtype: DType](
    X: NDArray[dtype], name: String, options: Optional[TSNEMetricParams[dtype]],
    *, n_jobs: Optional[Int] = None,
) raises -> NDArray[DType.float32]:
    if options and Bool(options.value().squared) and name not in ["l2", "euclidean", "nan_euclidean"]:
        raise Error(_SQUARED_OPTION_ERROR)
    var jobs = 1 if name in ["euclidean", "precomputed"] else _distance_jobs(n_jobs)
    if options and options.value()._has_l2_norms() and name != "l2":
        raise Error(_NORM_OPTION_ERROR)
    if name in ["euclidean", "l2"]:
        return _exact_euclidean_distances(X, name, options, jobs)
    var callback = _metric_callback(name, options)
    if callback:
        var kernel = _CallableDistance[dtype](callback.value(), False)
        # The reference's parallel cross-queries evaluate ordered pairs.
        if jobs > 1:
            return _dense_squared_distances[symmetric=False](kernel, X, name, jobs)
        return _dense_squared_distances(kernel, X, name, jobs)
    var correlation = _correlation_metric(name, options, X.shape[1])
    if correlation:
        ref kernel = correlation.value()
        kernel.validate_features(X.shape[1])
        return _dense_squared_distances(kernel, X, name, jobs)
    var boolean_distance = _weighted_boolean_distance(name, options)
    if boolean_distance:
        ref kernel = boolean_distance.value()
        kernel.validate_features(X.shape[1])
        return _dense_squared_distances(kernel, X, name, jobs)
    var n = X.shape[0]
    if name == "precomputed":
        var squared = zeros[DType.float32](Shape(n, n))
        validate_pairwise(X, nonnegative=True, symmetric=False)
        for i in range(n):
            for j in range(n):
                if i != j:
                    var value = at(X, i, j).cast[dtype]()
                    var converted = Float32(value * value)
                    if not isfinite(converted):
                        raise Error("ValueError: squared pairwise distance overflow")
                    squared.unsafe_set(i * n + j, converted)
        return squared^

    if name == "braycurtis" or (name == "canberra" and options and options.value().w):
        var ratio: _ExactRatioDistance[dtype]
        if options:
            ref params = options.value()
            if params.p or params.V or params.VI or params.missing_values:
                raise Error("ValueError: metric_params do not match the selected metric")
            ratio = _ExactRatioDistance[dtype](name, params.w)
        else:
            ratio = _ExactRatioDistance[dtype](name, None)
        ratio.validate_features(X.shape[1])
        return _dense_squared_distances(ratio, X, name, jobs)

    # SciPy's exact pairwise path accepts "matching" as an alias for Hamming.
    # NearestNeighbors does not accept the alias in the Barnes–Hut path.
    var metric_name = "hamming" if name == "matching" else name
    var hamming = _weighted_hamming(metric_name, options)
    if hamming:
        ref kernel = hamming.value()
        kernel.validate_features(X.shape[1])
        return _dense_squared_distances(kernel, X, name, jobs)
    if (name == "chebyshev" or name == "sqeuclidean") and options:
        ref params = options.value()
        if params.w:
            if params.p or params.V or params.VI or params.missing_values:
                raise Error("ValueError: metric_params do not match the selected metric")
            if name == "chebyshev":
                var chebyshev = Metric[dtype]("minkowski", p=inf[DType.float64](), w=params.w)
                chebyshev.validate_features(X.shape[1])
                return _dense_squared_distances(chebyshev, X, name, jobs)
            var squared_euclidean = _WeightedSquaredEuclidean[dtype](_feature_weights(params.w.value()))
            squared_euclidean.validate_features(X.shape[1])
            return _dense_squared_distances(squared_euclidean, X, name, jobs)
    var kernel = _metric(metric_name, options)
    kernel.validate_features(X.shape[1])
    if name == "cosine":
        var normalized = _cosine_rows(X)
        return _dense_squared_distances(_CosineDistance[dtype](), normalized, name, jobs)
    if name == "nan_euclidean":
        # TSNE has already checked finite inputs, so a NaN sentinel matches no feature.
        var squared = options.value().squared.or_else(False) if options else False
        var nan_euclidean = _NanEuclidean[dtype](X, kernel.missing_values, squared)
        return _dense_squared_distances[symmetric=False](nan_euclidean, X, name, jobs)
    comptime if dtype == DType.float32:
        if name == "seuclidean" and not kernel.V and n > 1:
            kernel.V = _exact_sample_variances(X)
            return _dense_squared_distances(kernel, X, name, jobs)
    kernel = kernel.self_query_metric(X)
    return _dense_squared_distances(kernel, X, name, jobs)


def _squared_distance_rows[M: DenseMetric, symmetric: Bool](
    kernel: M, X: NDArray[M.dtype], name: String,
    output: MutPointer[Float32, _], first: Int, step: Int,
    round_before_squaring: Bool,
) raises:
    var n = X.shape[0]
    var include_diagonal = name == "callable"
    for i in range(first, n, step):
        var start = (i if include_diagonal else i + 1) if symmetric else 0
        for j in range(start, n):
            if not symmetric and i == j and not include_diagonal:
                continue
            var distance = kernel.distance(X, i, X, j)
            var value = Float32(distance)
            if round_before_squaring:
                var rounded = distance.cast[M.dtype]()
                value = Float32(rounded * rounded)
            elif name != "euclidean":
                value = Float32(distance * distance)
            if not isfinite(value) or distance < 0:
                raise Error("ValueError: TSNE requires finite nonnegative squared distances")
            output[unsafe_offset=i * n + j] = value
            comptime if symmetric:
                output[unsafe_offset=j * n + i] = value


def _dense_squared_distances[M: DenseMetric, //, symmetric: Bool = True](
    kernel: M, X: NDArray[M.dtype], name: String, jobs: Int,
) raises -> NDArray[DType.float32]:
    var n = X.shape[0]
    var squared = zeros[DType.float32](Shape(n, n))
    var output = squared.unsafe_ptr()
    var round_before_squaring = name in ["callable", "l2", "cosine", "nan_euclidean"]
    if jobs > 1:
        # sklearn's parallel pairwise matrix uses the input float dtype.
        # Its SciPy boolean metrics first convert the inputs to bool.
        round_before_squaring = name not in [
            "dice", "jaccard", "rogerstanimoto", "russellrao", "sokalsneath", "yule",
        ]
    var workers = min(n, jobs)
    if workers <= 1:
        _squared_distance_rows[symmetric=symmetric](kernel, X, name, output, 0, 1, round_before_squaring)
        return squared^

    var errors = List[Optional[String]](length=workers, fill=None)
    var error_slots = errors.unsafe_ptr()
    # Interleaving rows balances the triangle for symmetric metrics. Each
    # worker owns its output slots without locks or per-worker matrices.
    def work(worker: Int) {kernel, X, name, output, workers, round_before_squaring, error_slots}:
        try:
            _squared_distance_rows[symmetric=symmetric](
                kernel, X, name, output, worker, workers, round_before_squaring,
            )
        except error:
            error_slots[unsafe_offset=worker] = String(error)

    parallelize(work, workers, workers)
    for error in errors:
        if error:
            raise Error(error.value())
    return squared^


def _conditional_probabilities(
    squared: NDArray[DType.float32], perplexity: Float64, verbose: Int,
) raises -> NDArray[DType.float64]:
    var n = squared.shape[0]
    var width = squared.shape[1]
    var conditional = zeros[DType.float64](squared.shape)
    var desired_entropy = log(Float64(Float32(perplexity)))
    var beta_sum: Float64 = 0
    for i in range(n):
        var beta: Float64 = 1
        var lower: Float64 = 0
        var upper = inf[DType.float64]()
        var row = i * width
        for _ in range(100):
            var total: Float64 = 0
            for j in range(width):
                if width < n or i != j:
                    var probability = exp(-beta * Float64(squared.unsafe_get(row + j)))
                    conditional.unsafe_set(row + j, probability)
                    total += probability
            if total == 0:
                total = Float64(Float32(1e-8))
            var weighted_distance: Float64 = 0
            for j in range(width):
                var probability = conditional.unsafe_get(row + j) / total
                conditional.unsafe_set(row + j, probability)
                weighted_distance += Float64(squared.unsafe_get(row + j)) * probability
            var difference = log(total) + beta * weighted_distance - desired_entropy
            if abs(difference) <= Float64(Float32(1e-5)):
                break
            if difference > 0:
                lower = beta
                beta = 2 * beta if upper == inf[DType.float64]() else (beta + upper) / 2
            else:
                upper = beta
                beta = (beta + lower) / 2
        beta_sum += beta
        if verbose and ((i + 1) % 1000 == 0 or i + 1 == n):
            print("[t-SNE] Computed conditional probabilities for sample", i + 1, "/", n)
    if verbose:
        print("[t-SNE] Mean sigma:", sqrt(Float64(n) / beta_sum))
    return conditional^


def _float64_matrix[dtype: DType](X: NDArray[dtype]) raises -> NDArray[DType.float64]:
    var wide = zeros[DType.float64](X.shape)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            wide.unsafe_set(i * X.shape[1] + j, at(X, i, j))
    return wide^


@fieldwise_init
struct _SquaredDiscreteNeighborDistance[M: DenseMetric & Deinitable](DenseMetric):
    comptime dtype = Self.M.dtype
    var metric: Self.M
    var round_distance: Bool

    def validate_features(self, n_features: Int) raises:
        self.metric.validate_features(n_features)

    def distance(
        self, x: NDArray[Self.dtype], i: Int, y: NDArray[Self.dtype], j: Int,
    ) raises -> Float64:
        var distance = self.metric.distance(x, i, y, j)
        if self.round_distance:
            distance = Float64(distance.cast[Self.dtype]())
        # The square preserves ranking and can be stored directly for perplexity.
        return distance * distance


def _neighbor_probabilities[dtype: DType](
    X: NDArray[dtype], name: String, options: Optional[TSNEMetricParams[dtype]],
    perplexity: Float64, verbose: Int = 0, *, n_jobs: Optional[Int] = None,
) raises -> List[_Pair]:
    if options and Bool(options.value().squared) and name != "nan_euclidean":
        raise Error(_SQUARED_OPTION_ERROR)
    if options and options.value()._has_l2_norms():
        raise Error(_NORM_OPTION_ERROR)
    var jobs = _distance_jobs(n_jobs)
    var workers = 1 if name == "precomputed" else jobs
    var k = min(X.shape[0] - 1, Int(3 * perplexity + 1))
    var tree_eligible = X.shape[1] <= 15 and k < X.shape[0] // 2
    var callback = _metric_callback(name, options)
    if callback:
        # Brute force rounds callback results before ranking. BallTree
        # ranks and returns Float64 distances for either input dtype.
        return _metric_neighbor_probabilities(
            _CallableDistance[dtype](callback.value(), not tree_eligible),
            X, False, perplexity, verbose, workers,
            recompute_before_squaring=dtype == DType.float32 and tree_eligible,
        )
    var correlation = _correlation_metric[squared_neighbors=True](
        name, options, X.shape[1], round_neighbor_distance=jobs > 1,
    )
    if correlation:
        return _metric_neighbor_probabilities(
            correlation.value(), X, False, perplexity, verbose, workers, distance_is_squared=True,
        )
    var boolean_distance = _weighted_boolean_distance(name, options)
    if boolean_distance:
        return _metric_neighbor_probabilities(
            _SquaredDiscreteNeighborDistance(boolean_distance.value().copy(), False),
            X, False, perplexity, verbose, workers, distance_is_squared=True,
        )
    var hamming = _weighted_hamming(name, options)
    if hamming:
        return _metric_neighbor_probabilities(
            _SquaredDiscreteNeighborDistance(hamming.value().copy(), jobs > 1),
            X, False, perplexity, verbose, workers, distance_is_squared=True,
        )
    var precomputed = name == "precomputed"
    if precomputed:
        validate_pairwise(X, nonnegative=True, symmetric=False)
    var kernel = _metric(
        "euclidean" if precomputed else name, options,
        allow_covariance=tree_eligible, neighbor_query=True,
    )
    if kernel.name == "minkowski" and kernel.w and kernel.p == inf[DType.float64]():
        raise Error("ValueError: MinkowskiDistance requires finite p. For p=inf, use ChebyshevDistance.")
    if name in ["hamming", "jaccard", "dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule"]:
        # SciPy's parallel boolean path uses Float64 after bool conversion.
        # Parallel Hamming uses the input dtype unless BallTree is selected.
        var round_distance = name == "hamming" and jobs > 1 and not tree_eligible
        var allow_nan = kernel.allows_undefined()
        return _metric_neighbor_probabilities(
            _SquaredDiscreteNeighborDistance(kernel^, round_distance), X,
            False, perplexity, verbose, workers, allow_nan=allow_nan, distance_is_squared=True,
        )
    if name == "haversine":
        comptime if dtype == DType.float32:
            if tree_eligible:
                return _metric_neighbor_probabilities(
                    _HaversineNeighborReduced[DType.float64](), _float64_matrix(X),
                    False, perplexity, verbose, workers, haversine_reduced=True,
                )
        return _metric_neighbor_probabilities(
            _HaversineNeighborReduced[dtype](), X, False, perplexity, verbose, workers,
            haversine_reduced=True,
        )
    if name == "mahalanobis":
        if tree_eligible and not kernel.V and not kernel.VI:
            raise Error("ValueError: Must provide either V or VI for Mahalanobis distance")
        if not kernel.VI and kernel.V:
            ref covariance = kernel.V.value()
            if covariance.ndim != 2 or covariance.shape[0] != X.shape[1] or covariance.shape[1] != X.shape[1]:
                raise Error("ValueError: Mahalanobis V must be a feature-square matrix")
            comptime if dtype == DType.float32:
                kernel.VI = covariance_inverse(_float64_matrix(covariance)).astype[dtype]()
            else:
                kernel.VI = covariance_inverse(covariance)
        if kernel.VI:
            kernel.validate_features(X.shape[1])
            comptime if dtype == DType.float32:
                # BallTree and the serial SciPy fallback return Float64.
                if tree_eligible or jobs == 1:
                    var wide_kernel = Metric[DType.float64](
                        "mahalanobis", VI=_float64_matrix(kernel.VI.value()),
                    )
                    return _metric_neighbor_probabilities(
                        wide_kernel, _float64_matrix(X), False, perplexity, verbose, workers,
                    )
                # The parallel SciPy fallback ranks distances from a Float32 buffer.
                return _metric_neighbor_probabilities(
                    _RoundedMahalanobisNeighborDistance[dtype](kernel^), X, False, perplexity, verbose, workers,
                )
            else:
                return _metric_neighbor_probabilities(kernel, X, False, perplexity, verbose, workers)
    # NearestNeighbors resolves unweighted Minkowski before dispatch.
    var euclidean = name == "euclidean" or (name == "minkowski" and kernel.name == "euclidean")
    var tree_euclidean = (euclidean or name == "l2") and tree_eligible
    var squared_euclidean = name == "sqeuclidean"
    var use_norms = squared_euclidean or (euclidean and not tree_euclidean)
    var finite_minkowski = kernel.name == "minkowski" and isfinite(kernel.p)
    var minkowski_weights = List[Float64]()
    if finite_minkowski:
        kernel.validate_features(X.shape[1])
        if kernel.w:
            minkowski_weights = _feature_weights(kernel.w.value())
    var variances = List[Float64]()
    if name == "seuclidean":
        if not kernel.V:
            raise Error("ValueError: Barnes–Hut standardized Euclidean distance requires V")
        kernel.validate_features(X.shape[1])
        ref V = kernel.V.value()
        for feature in range(V.shape[0]):
            variances.append(Float64(V.unsafe_get(feature * Int(V.strides[0]))))
    if name == "l2" and not tree_euclidean:
        return _metric_neighbor_probabilities(
            _L2NeighborSquared[dtype](), X, False, perplexity, verbose, workers,
            root_reduced_distance=True, round_squared_to_float32=dtype == DType.float32,
        )
    comptime if dtype == DType.float32:
        var manhattan = kernel.name == "manhattan"
        var chebyshev = kernel.name == "chebyshev"
        var ratio_metric = name == "canberra" or name == "braycurtis"
        if manhattan and not tree_eligible:
            return _metric_neighbor_probabilities(
                _AbsoluteDifferenceNeighborDistance[dtype, False](), X, False, perplexity, verbose, workers,
            )
        if chebyshev and not tree_eligible:
            return _metric_neighbor_probabilities(
                _AbsoluteDifferenceNeighborDistance[dtype, True](), X, False, perplexity, verbose, workers,
            )
        if ratio_metric and not tree_eligible:
            return _metric_neighbor_probabilities(
                _RatioNeighborDistance[dtype](name == "canberra"),
                X, False, perplexity, verbose, workers,
            )
        # The reference keeps returned neighbor distances in Float64.
        var tree_minkowski = finite_minkowski and tree_eligible and kernel.p >= 1
        var tree_standardized = variances and tree_eligible
        if use_norms or tree_euclidean or manhattan or chebyshev or ratio_metric or tree_minkowski or tree_standardized:
            var wide = _float64_matrix(X)
            if use_norms:
                return _metric_neighbor_probabilities(
                    _EuclideanFromNorms[DType.float64](_l2_row_norms(wide, None), None, True),
                    wide, False, perplexity, verbose, workers,
                    root_reduced_distance=not squared_euclidean, round_squared_to_float32=True,
                )
            if tree_minkowski:
                return _metric_neighbor_probabilities(
                    _MinkowskiNeighborReduced[DType.float64](kernel.p, minkowski_weights^),
                    wide, False, perplexity, verbose, workers, minkowski_p=kernel.p,
                )
            if tree_standardized:
                return _metric_neighbor_probabilities(
                    _StandardizedNeighborReduced[DType.float64](variances^),
                    wide, False, perplexity, verbose, workers, root_reduced_distance=True,
                )
            return _metric_neighbor_probabilities(
                Metric[DType.float64](kernel.name), wide, False, perplexity, verbose, workers,
            )
    else:
        if use_norms:
            return _metric_neighbor_probabilities(
                _EuclideanFromNorms[dtype](_l2_row_norms(X, None), None, True),
                X, False, perplexity, verbose, workers,
                root_reduced_distance=not squared_euclidean,
            )
    if name == "cosine":
        var normalized = _cosine_rows(X)
        return _metric_neighbor_probabilities(
            _CosineDistance[dtype](), normalized, False, perplexity, verbose, workers,
            rank_self_distance=jobs > 1,
        )
    if name == "nan_euclidean":
        var squared = options.value().squared.or_else(False) if options else False
        var masked = _NanEuclidean[dtype](X, kernel.missing_values, squared)
        return _metric_neighbor_probabilities(
            masked, X, False, perplexity, verbose, workers, allow_nan=True,
        )
    if finite_minkowski:
        return _metric_neighbor_probabilities(
            _MinkowskiNeighborReduced[dtype](kernel.p, minkowski_weights^),
            X, False, perplexity, verbose, workers, minkowski_p=kernel.p,
        )
    if variances:
        return _metric_neighbor_probabilities(
            _StandardizedNeighborReduced[dtype](variances^),
            X, False, perplexity, verbose, workers,
            root_reduced_distance=True, round_squared_to_float32=dtype == DType.float32,
        )
    return _metric_neighbor_probabilities(kernel, X, precomputed, perplexity, verbose, workers)


def _metric_neighbor_probabilities[M: DenseMetric & Deinitable](
    kernel: M, X: NDArray[M.dtype], precomputed: Bool, perplexity: Float64, verbose: Int, workers: Int,
    *, allow_nan: Bool = False, root_reduced_distance: Bool = False,
    round_squared_to_float32: Bool = False, minkowski_p: Optional[Float64] = None,
    haversine_reduced: Bool = False, distance_is_squared: Bool = False,
    recompute_before_squaring: Bool = False, rank_self_distance: Bool = False,
) raises -> List[_Pair]:
    var n = X.shape[0]
    var k = min(n - 1, Int(3 * perplexity + 1))
    var search = BruteForce(kernel, precomputed=precomputed, allow_nan=allow_nan)
    search.fit(X)
    if verbose:
        print("[t-SNE] Computing", k, "nearest neighbors per sample")
    # A computed diagonal only changes the result if it misses the first k+1.
    var extra_candidate = rank_self_distance and k < n - 1
    var neighborhood = search.kneighbors(X, k + 1) if precomputed else search.kneighbors_self(
        k + Int(extra_candidate), workers=workers,
    )
    ref distances = neighborhood.distances.value()
    var squared = zeros[DType.float32](Shape(n, k))
    var indices = List[Int](capacity=n * k)
    # The reference's entropy search consumes each row in sample-index order.
    var row = List[Tuple[Int, Float32]](capacity=k)
    for i in range(n):
        row.clear()
        var start = i * neighborhood.k
        var stop = start + neighborhood.k
        var excluded = -1
        if precomputed:
            # The diagonal may lie outside the candidate set. In that case
            # sklearn drops the first candidate from the distance-ordered row.
            excluded = start
            for offset in range(start, stop):
                if neighborhood.indices[offset] == i:
                    excluded = offset
                    break
        elif extra_candidate:
            var last = stop - 1
            var diagonal = kernel.distance(X, i, X, i)
            var cutoff = Float64(distances.unsafe_get(last))
            # When the diagonal misses the cutoff, sklearn drops the nearest
            # candidate. Otherwise keep the closest k other samples.
            var diagonal_selected = diagonal < cutoff or (diagonal == cutoff and i < neighborhood.indices[last])
            excluded = last if diagonal_selected else start
        for offset in range(start, stop):
            if offset == excluded:
                continue
            var distance = distances.unsafe_get(offset)
            var value: Float32
            if recompute_before_squaring:
                # Selection ranked the original Float64 callback results.
                # Recover that precision from the pure callback after top-k
                # storage rounded the selected distances to Float32.
                var wide_distance = kernel.distance(X, i, X, neighborhood.indices[offset])
                value = Float32(wide_distance * wide_distance)
            elif distance_is_squared:
                value = Float32(distance)
            elif root_reduced_distance:
                # Take the root only after ranking the reduced distances.
                var root = (
                    Float64(sqrt(Float32(distance)))
                    if round_squared_to_float32 else sqrt(Float64(distance))
                )
                value = Float32(root * root)
            elif minkowski_p:
                var root = pow_float64(Float64(distance), 1 / minkowski_p.value()).cast[M.dtype]()
                value = Float32(Float64(root) * Float64(root))
            elif haversine_reduced:
                # ArgKmin rounds the angle to the input dtype, then returns it as Float64.
                var angle = (2 * asin(sqrt(Float64(distance)))).cast[M.dtype]()
                value = Float32(Float64(angle) * Float64(angle))
            else:
                value = Float32(distance * distance)
            if not isfinite(value):
                raise Error("ValueError: TSNE requires finite squared neighbor distances")
            row.append((neighborhood.indices[offset], value))
        sort(Span(row))
        for j in range(k):
            indices.append(row[j][0])
            squared.unsafe_set(i * k + j, row[j][1])
    var conditional = _conditional_probabilities(squared, perplexity, verbose)
    var directed = List[_Pair](capacity=n * k)
    for i in range(n):
        for offset in range(i * k, (i + 1) * k):
            var j = indices[offset]
            directed.append((min(i, j), max(i, j), conditional.unsafe_get(offset)))
    return _merge_neighbor_probabilities(directed^)


def _joint_probabilities(
    var squared: NDArray[DType.float32], perplexity: Float64, verbose: Int = 0,
) raises -> NDArray[DType.float64]:
    """Symmetrize the row-wise Gaussian probabilities into condensed storage."""
    var n = squared.shape[0]
    var conditional = _conditional_probabilities(squared, perplexity, verbose)
    var joint = zeros[DType.float64](Shape(n * (n - 1) // 2))
    var k = 0
    var total: Float64 = 0
    for i in range(n):
        for j in range(i + 1, n):
            var value = conditional.unsafe_get(i * n + j) + conditional.unsafe_get(j * n + i)
            joint.unsafe_set(k, value)
            total += value
            k += 1
    var denominator = max(2 * total, _EPS)
    for index in range(joint.size):
        joint.unsafe_set(index, max(joint.unsafe_get(index) / denominator, _EPS))
    return joint^


def _kl_divergence[dtype: DType](
    coordinates: NDArray[dtype], probabilities: NDArray[DType.float64],
    mut weights: NDArray[DType.float64], mut gradient: NDArray[DType.float64],
    degrees_of_freedom: Float64, compute_error: Bool,
) raises -> Float64:
    """Evaluate the Student t objective and accumulate both ends of each pair."""
    var n = coordinates.shape[0]
    var components = coordinates.shape[1]
    var k = 0
    var weight_sum: Float64 = 0
    var exponent = -(degrees_of_freedom + 1) / 2
    for i in range(n):
        for j in range(i + 1, n):
            var squared: Float64 = 0
            for c in range(components):
                var delta = Float64(coordinates.unsafe_get(i * components + c)) - Float64(
                    coordinates.unsafe_get(j * components + c)
                )
                squared += delta * delta
            var base = 1 + squared / degrees_of_freedom
            var weight = 1 / base if degrees_of_freedom == 1 else metric_power(base, exponent)
            weights.unsafe_set(k, weight)
            weight_sum += weight
            k += 1
    if k > 0 and (not isfinite(weight_sum) or weight_sum <= 0):
        raise Error("ValueError: t-SNE Student t normalization is not finite and positive")
    for index in range(gradient.size):
        gradient.unsafe_set(index, 0)
    var normalizer = 2 * weight_sum
    var loss: Float64 = 0
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            var weight = weights.unsafe_get(k)
            var p = probabilities.unsafe_get(k)
            var q = max(weight / normalizer, _EPS)
            var coefficient = (p - q) * weight
            if compute_error:
                loss += p * log(max(p, _EPS) / q)
            for c in range(components):
                var left = i * components + c
                var right = j * components + c
                # sklearn forms the difference in the embedding dtype before
                # the Float64 dot, then rounds the gradient before scaling.
                var delta = Float64(coordinates.unsafe_get(left) - coordinates.unsafe_get(right))
                var contribution = coefficient * delta
                gradient.unsafe_set(left, gradient.unsafe_get(left) + contribution)
                gradient.unsafe_set(right, gradient.unsafe_get(right) - contribution)
            k += 1
    return 2 * loss


def _gradient_descent[dtype: DType](
    mut coordinates: NDArray[dtype], probabilities: NDArray[DType.float64],
    mut weights: NDArray[DType.float64], mut gradient: NDArray[DType.float64],
    degrees_of_freedom: Float64, start: Int, stop: Int, patience: Int,
    momentum: Float64, learning_rate: Float64, min_grad_norm: Float64, verbose: Int,
    pairs: Optional[List[_Pair]] = None, angle: Float32 = 0.5, probability_scale: Float64 = 1,
) raises -> Tuple[Float64, Int]:
    # The reference starts each phase with fresh velocity and gains.
    var update = zeros[dtype](coordinates.shape)
    var gains = zeros[dtype](coordinates.shape)
    for k in range(gains.size):
        gains.unsafe_set(k, 1)
    var best_loss: Float64 = _MAX_FLOAT64
    var loss: Float64 = _MAX_FLOAT64
    var best_iteration = start
    var last_iteration = start
    var gradient_scale = SIMD[dtype, 1](2 * (degrees_of_freedom + 1) / degrees_of_freedom)
    for iteration in range(start, stop):
        last_iteration = iteration
        var check = (iteration + 1) % _CHECK_INTERVAL == 0
        var compute_error = check or iteration == stop - 1
        if pairs:
            loss = _barnes_hut_objective(
                coordinates, pairs.value(), probability_scale, gradient, angle, compute_error,
            )
        else:
            loss = _kl_divergence(
                coordinates, probabilities, weights, gradient, degrees_of_freedom, compute_error,
            )
        var squared_norm: Float64 = 0
        for k in range(coordinates.size):
            var velocity = update.unsafe_get(k)
            var value = gradient.unsafe_get(k).cast[dtype]() * gradient_scale
            var gain = gains.unsafe_get(k)
            gain = gain + 0.2 if velocity * value < 0 else gain * 0.8
            gain = max(gain, SIMD[dtype, 1](0.01))
            gains.unsafe_set(k, gain)
            value *= gain
            velocity = SIMD[dtype, 1](momentum) * velocity - SIMD[dtype, 1](learning_rate) * value
            update.unsafe_set(k, velocity)
            var next = coordinates.unsafe_get(k) + velocity
            if not isfinite(next):
                raise Error("ValueError: t-SNE optimization produced nonfinite coordinates")
            coordinates.unsafe_set(k, next)
            if check:
                squared_norm += Float64(value) * Float64(value)
        if check:
            var norm = Float64(sqrt(squared_norm).cast[dtype]())
            if verbose >= 2:
                print("[t-SNE] Iteration", iteration + 1, "error =", loss, "gradient norm =", norm)
            if loss < best_loss:
                best_loss = loss
                best_iteration = iteration
            elif iteration - best_iteration > patience:
                if verbose >= 2:
                    print("[t-SNE] Iteration", iteration + 1, "did not make any progress")
                break
            if norm <= min_grad_norm:
                if verbose >= 2:
                    print("[t-SNE] Iteration", iteration + 1, "gradient norm", norm, "finished")
                break
    return loss, last_iteration
