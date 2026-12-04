# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Classical scaling through the shared dense symmetric eigensolver."""
from numojo import NDArray, zeros, Shape
from std.math import sqrt, abs, isfinite, isinf, isnan
from moxie.manifold._base import EmbeddingEstimator
from moxie.manifold._plumbing import validate_input, validate_matrix, validate_pairwise
from moxie.manifold._t_sne import _distance
from moxie.utils.extmath import sum_axis2d
from moxie.utils._libm import pow_float64
from moxie.utils.validation import InputFeatureCount
from moxie.multiclass._contracts import PairwiseInput
from moxie._linalg import leading_symmetric_eigenpairs


@fieldwise_init
struct ClassicalMDSParams(Copyable, Movable):
    var n_components: Int
    var metric: String
    var metric_params: Optional[Dict[String, Float64]]


struct ClassicalMDS[dtype: DType = DType.float64](
    EmbeddingEstimator, InputFeatureCount, PairwiseInput,
):
    comptime Params = ClassicalMDSParams
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Transformed = NDArray[DType.float64]
    var n_components: Int
    var metric: String
    var metric_params: Optional[Dict[String, Float64]]
    var embedding_: Optional[NDArray[DType.float64]]
    var eigenvalues_: Optional[NDArray[DType.float64]]
    var dissimilarity_matrix_: Optional[NDArray[Self.dtype]]
    var n_features_in_: Int

    def __init__(out self, n_components: Int = 2, *, metric: String = "euclidean", var metric_params: Optional[Dict[String, Float64]] = None):
        self.n_components = n_components
        self.metric = metric
        self.metric_params = metric_params^
        self.embedding_ = None
        self.eigenvalues_ = None
        self.dissimilarity_matrix_ = None
        self.n_features_in_ = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return ClassicalMDSParams(self.n_components, self.metric, self.metric_params.copy())

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](ref[origin] self, ref[params_origin] params: Self.Params) raises -> ref[self] Self:
        self.n_components = params.n_components
        self.metric = params.metric
        self.metric_params = params.metric_params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, n_components: Optional[Int] = None,
        metric: Optional[String] = None,
        metric_params: Optional[Dict[String, Float64]] = None,
    ) raises -> ref[self] Self:
        if n_components:
            self.n_components = n_components.value()
        if metric:
            self.metric = metric.value()
        if metric_params:
            self.metric_params = metric_params.copy()
        return self

    def pairwise_input(self) -> Bool:
        return self.metric == "precomputed"

    def get_n_features_in(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise Error("AttributeError: ClassicalMDS has no n_features_in_ before fit")
        return self.n_features_in_

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.n_components, metric=self.metric, metric_params=self.metric_params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.embedding_)

    def fit[origin: MutOrigin, x_origin: ImmOrigin](ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None) raises -> ref[self] Self:
        _ = self.fit_transform(X)
        return self

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        validate_input[Self](X)
        if self.n_components < 1:
            raise Error("ValueError: n_components must be positive")
        if self.metric != "precomputed" and self.metric != "euclidean" and self.metric != "l2" and self.metric != "sqeuclidean" and self.metric != "manhattan" and self.metric != "cityblock" and self.metric != "l1" and self.metric != "cosine" and self.metric != "chebyshev" and self.metric != "minkowski":
            raise Error("ValueError: unsupported ClassicalMDS metric")
        var power: Float64 = 2
        if self.metric_params:
            for entry in self.metric_params.value().items():
                if self.metric != "minkowski" or entry.key != "p":
                    raise Error("ValueError: unsupported metric_params entry")
                power = entry.value
        # SciPy accepts p=inf as the Chebyshev distance.
        if isnan(power) or power <= 0:
            raise Error("ValueError: Minkowski p must be positive")
        var n = X.shape[0]
        var distances = zeros[Self.dtype](Shape(n, n))
        if self.metric == "precomputed":
            validate_pairwise(X, symmetric=False)
            for i in range(n):
                for j in range(n):
                    var a = Float64(X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1])))
                    var b = Float64(X.unsafe_get(j * Int(X.strides[0]) + i * Int(X.strides[1])))
                    if abs(a - b) > 1e-10 + 1e-5 * abs(b):
                        raise Error("ValueError: array must be symmetric")
            distances = X.copy()
        else:
            for i in range(n):
                for j in range(i + 1, n):
                    var d: Float64 = 0
                    if self.metric == "chebyshev" or (self.metric == "minkowski" and isinf(power)):
                        for c in range(X.shape[1]):
                            var a = Float64(X.unsafe_get(i * Int(X.strides[0]) + c * Int(X.strides[1])))
                            var b = Float64(X.unsafe_get(j * Int(X.strides[0]) + c * Int(X.strides[1])))
                            d = max(d, abs(a - b))
                    elif self.metric == "minkowski" and power != 1 and power != 2:
                        for c in range(X.shape[1]):
                            var a = Float64(X.unsafe_get(i * Int(X.strides[0]) + c * Int(X.strides[1])))
                            var b = Float64(X.unsafe_get(j * Int(X.strides[0]) + c * Int(X.strides[1])))
                            d += pow_float64(abs(a - b), power)
                        d = pow_float64(d, 1 / power)
                    elif self.metric == "minkowski":
                        d = _distance(X, i, j, "manhattan" if power == 1 else "sqeuclidean")
                        if power == 2:
                            d = sqrt(d)
                    else:
                        d = _distance(X, i, j, self.metric)
                        if self.metric == "euclidean" or self.metric == "l2":
                            d = sqrt(d)
                    if not isfinite(d):
                        raise Error("ValueError: pairwise distance overflow")
                    distances.unsafe_set(i * n + j, d.cast[Self.dtype]())
                    distances.unsafe_set(j * n + i, d.cast[Self.dtype]())
        var gram = zeros[DType.float64](Shape(n, n))
        for i in range(n):
            for j in range(n):
                var d = distances.unsafe_get(i * Int(distances.strides[0]) + j * Int(distances.strides[1]))
                gram.unsafe_set(i * n + j, Float64(d * d))
        var sums = sum_axis2d(gram, 0)
        for i in range(n):
            for j in range(n):
                gram.unsafe_set(i * n + j, gram.unsafe_get(i * n + j) - sums.unsafe_get(j) / Float64(n))
        sums = sum_axis2d(gram, 1)
        for i in range(n):
            for j in range(n):
                gram.unsafe_set(i * n + j, -0.5 * (gram.unsafe_get(i * n + j) - sums.unsafe_get(i) / Float64(n)))
        # Both the native solver and SciPy read the lower triangle.
        var count = min(n, self.n_components)
        var eigen = leading_symmetric_eigenpairs(gram, count)
        var coordinates = zeros[DType.float64](Shape(n, count))
        for j in range(count):
            # Match sklearn's svd_flip using the first largest absolute entry.
            var pivot = eigen.vectors.unsafe_get(j)
            for i in range(n):
                var value = eigen.vectors.unsafe_get(i * count + j)
                if abs(value) > abs(pivot):
                    pivot = value
            var scale = sqrt(eigen.values.unsafe_get(j))
            if pivot < 0:
                scale = -scale
            for i in range(n):
                var index = i * count + j
                coordinates.unsafe_set(index, scale * eigen.vectors.unsafe_get(index))
        self.n_features_in_ = X.shape[1]
        self.dissimilarity_matrix_ = distances^
        self.eigenvalues_ = eigen.values.copy()
        self.embedding_ = coordinates.copy()
        return coordinates^
