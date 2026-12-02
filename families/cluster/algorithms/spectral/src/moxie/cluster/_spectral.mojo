# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense spectral clustering over manifold's normalized Laplacian embedding."""

from std.math import isfinite

from numojo import NDArray, Shape, empty
from moxie._feature_metadata import InputFeatureCount
from moxie._kernel_ridge._api import KernelParameters, ParameterUpdate
from moxie._kernel_ridge._kernels import RowKernel, pairwise, pairwise_callable, validate_kernel
from moxie._kernel_ridge._validation import dense_cast
from moxie._multiclass_contracts import PairwiseInput
from moxie.utils._random import RandomState, check_random_state
from moxie.cluster._base import Clusterer
from moxie.cluster._kmeans import k_means
from moxie.cluster._spectral_labels import cluster_qr, discretize
from moxie.manifold._plumbing import validate_matrix
from moxie.manifold._spectral_embedding import _spectral_coordinates, _validate_solver
from moxie.warnings import FitWarning


comptime _AffinityFunction = def(
    NDArray[DType.float64], Optional[KernelParameters],
) thin raises -> NDArray[DType.float64]

comptime _AffinityKernel = def(
    NDArray[DType.float64], Int, Int, Optional[KernelParameters],
) thin raises -> Float64


@fieldwise_init
struct _SpectralRowKernel(RowKernel):
    """Bridge the pairwise engine's same-data path to a single-matrix callback."""

    var function: _AffinityKernel

    def evaluate[dtype: DType](
        self, X: NDArray[dtype], i: Int, Y: NDArray[dtype], j: Int,
    ) raises -> Scalar[dtype]:
        return self.evaluate_with_params(X, i, Y, j, None)

    def evaluate_with_params[dtype: DType](
        self, X: NDArray[dtype], i: Int, Y: NDArray[dtype], j: Int,
        params: Optional[KernelParameters],
    ) raises -> Scalar[dtype]:
        comptime if dtype == DType.float64:
            return self.function(rebind[NDArray[DType.float64]](X), i, j, params).cast[dtype]()
        else:
            raise Error("TypeError: spectral affinity kernels require Float64 features")


struct SpectralClusteringParams(Copyable, Movable):
    """Constructor configuration for dense spectral clustering."""

    var n_clusters: Int
    var eigen_solver: Optional[String]
    var n_components: Optional[Int]
    var random_state: Optional[Int]
    var n_init: Int
    var gamma: Float64
    var affinity: String
    var n_neighbors: Int
    var eigen_tol: Optional[Float64]
    var assign_labels: String
    var degree: Float64
    var coef0: Float64
    var kernel_params: Optional[KernelParameters]
    var n_jobs: Optional[Int]
    var verbose: Bool
    var affinity_function: Optional[_AffinityFunction]
    var affinity_kernel: Optional[_AffinityKernel]

    def __init__(
        out self, n_clusters: Int, var eigen_solver: Optional[String],
        n_components: Optional[Int], random_state: Optional[Int], n_init: Int,
        gamma: Float64, var affinity: String, n_neighbors: Int,
        eigen_tol: Optional[Float64], var assign_labels: String, degree: Float64,
        coef0: Float64, var kernel_params: Optional[KernelParameters],
        n_jobs: Optional[Int], verbose: Bool,
        affinity_function: Optional[_AffinityFunction] = None,
        affinity_kernel: Optional[_AffinityKernel] = None,
    ):
        self.n_clusters = n_clusters
        self.eigen_solver = eigen_solver^
        self.n_components = n_components
        self.random_state = random_state
        self.n_init = n_init
        self.gamma = gamma
        self.affinity = affinity^
        self.n_neighbors = n_neighbors
        self.eigen_tol = eigen_tol
        self.assign_labels = assign_labels^
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params^
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.affinity_function = affinity_function
        self.affinity_kernel = affinity_kernel

    def _validate(self, seed: Optional[Int]) raises -> Bool:
        if self.n_clusters < 1 or self.n_components.or_else(1) < 1:
            raise Error("ValueError: n_clusters and n_components must be positive")
        if self.n_init < 1 or self.n_neighbors < 1:
            raise Error("ValueError: n_init and n_neighbors must be positive")
        if not isfinite(self.gamma) or self.gamma < 0:
            raise Error("ValueError: gamma must be finite and nonnegative")
        if not isfinite(self.degree) or self.degree < 0 or not isfinite(self.coef0):
            raise Error("ValueError: degree must be finite and nonnegative and coef0 finite")
        if self.assign_labels not in [String("kmeans"), "discretize", "cluster_qr"]:
            raise Error("ValueError: assign_labels must be kmeans, discretize, or cluster_qr")
        if self.affinity in [String("nearest_neighbors"), "precomputed_nearest_neighbors"]:
            raise Error(
                "NotImplementedError: spectral nearest-neighbor affinity requires sparse graphs"
            )
        if self.affinity == "callable":
            if Bool(self.affinity_function) == Bool(self.affinity_kernel):
                raise Error(
                    "ValueError: affinity='callable' requires exactly one of "
                    "affinity_function and affinity_kernel"
                )
        else:
            if self.affinity_function or self.affinity_kernel:
                raise Error("ValueError: affinity callbacks require affinity='callable'")
            validate_kernel(self.affinity)
        return _validate_solver(self.eigen_solver, self.eigen_tol, seed)


struct SpectralClustering[dtype: DType = DType.float64](
    Clusterer, InputFeatureCount, PairwiseInput, Copyable, Movable,
):
    """Cluster dense features or a precomputed affinity graph."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Labels = NDArray[DType.int64]
    comptime Params = SpectralClusteringParams

    var params: Self.Params
    var labels_: Self.Labels
    var affinity_matrix_: Optional[NDArray[DType.float64]]
    var n_features_in_: Int
    var fit_warnings: List[FitWarning]

    def __init__(
        out self, n_clusters: Int = 8, *, eigen_solver: Optional[String] = None,
        n_components: Optional[Int] = None, random_state: Optional[Int] = None,
        n_init: Int = 10, gamma: Float64 = 1, affinity: String = "rbf",
        n_neighbors: Int = 10, eigen_tol: Optional[Float64] = None,
        assign_labels: String = "kmeans", degree: Float64 = 3, coef0: Float64 = 1,
        kernel_params: Optional[KernelParameters] = None,
        n_jobs: Optional[Int] = None, verbose: Bool = False,
        affinity_function: Optional[_AffinityFunction] = None,
        affinity_kernel: Optional[_AffinityKernel] = None,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.params = Self.Params(
            n_clusters, eigen_solver.copy(), n_components, random_state, n_init,
            gamma, affinity.copy(), n_neighbors, eigen_tol, assign_labels.copy(),
            degree, coef0, kernel_params.copy(), n_jobs, verbose, affinity_function,
            affinity_kernel,
        )
        self.labels_ = empty[DType.int64](Shape(0))
        self.affinity_matrix_ = None
        self.n_features_in_ = 0
        self.fit_warnings = List[FitWarning]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *, n_clusters: Optional[Int] = None,
        eigen_solver: Optional[Optional[String]] = None,
        n_components: Optional[Optional[Int]] = None,
        random_state: Optional[Optional[Int]] = None,
        n_init: Optional[Int] = None, gamma: Optional[Float64] = None,
        affinity: Optional[String] = None, n_neighbors: Optional[Int] = None,
        eigen_tol: Optional[Optional[Float64]] = None,
        assign_labels: Optional[String] = None, degree: Optional[Float64] = None,
        coef0: Optional[Float64] = None,
        kernel_params: Optional[Optional[KernelParameters]] = None,
        n_jobs: Optional[Optional[Int]] = None, verbose: Optional[Bool] = None,
        affinity_function: ParameterUpdate[_AffinityFunction] = ParameterUpdate[_AffinityFunction](),
        affinity_kernel: ParameterUpdate[_AffinityKernel] = ParameterUpdate[_AffinityKernel](),
    ) raises -> ref[self] Self:
        self.params.n_clusters = n_clusters.or_else(self.params.n_clusters)
        self.params.n_init = n_init.or_else(self.params.n_init)
        self.params.gamma = gamma.or_else(self.params.gamma)
        self.params.n_neighbors = n_neighbors.or_else(self.params.n_neighbors)
        self.params.degree = degree.or_else(self.params.degree)
        self.params.coef0 = coef0.or_else(self.params.coef0)
        self.params.verbose = verbose.or_else(self.params.verbose)
        if eigen_solver:
            self.params.eigen_solver = eigen_solver.value().copy()
        if n_components:
            self.params.n_components = n_components.value()
        if random_state:
            self.params.random_state = random_state.value()
        if affinity:
            self.params.affinity = affinity.value().copy()
        if eigen_tol:
            self.params.eigen_tol = eigen_tol.value()
        if assign_labels:
            self.params.assign_labels = assign_labels.value().copy()
        if kernel_params:
            self.params.kernel_params = kernel_params.value().copy()
        if n_jobs:
            self.params.n_jobs = n_jobs.value()
        if affinity_function.supplied:
            self.params.affinity_function = affinity_function.value
        if affinity_kernel.supplied:
            self.params.affinity_kernel = affinity_kernel.value
        return self

    def __sklearn_clone__(self) raises -> Self:
        var result = Self()
        result.params = self.params.copy()
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self.affinity_matrix_)

    def get_n_features_in(self) raises -> Int:
        if not self.__sklearn_is_fitted__():
            raise Error("AttributeError: SpectralClustering has no n_features_in_ before fit")
        return self.n_features_in_

    def pairwise_input(self) -> Bool:
        return (
            self.params.affinity == "precomputed"
            or self.params.affinity == "precomputed_nearest_neighbors"
        )

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        var seed = self.params.random_state
        var arpack = self.params._validate(seed)
        var warnings = List[FitWarning]()
        # A callable affinity can use the process stream before the solver leases it.
        var affinity = self._build_affinity(X, warnings)
        with check_random_state(seed) as rng:
            self._fit_affinity(affinity^, X.shape[1], arpack, rng[], warnings^)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
        *, mut random_state: RandomState,
    ) raises -> ref[self] Self:
        var arpack = self.params._validate(None)
        var warnings = List[FitWarning]()
        var affinity = self._build_affinity(X, warnings)
        self._fit_affinity(affinity^, X.shape[1], arpack, random_state, warnings^)
        return self

    def _build_affinity(
        self, X: Self.Input, mut warnings: List[FitWarning],
    ) raises -> NDArray[DType.float64]:
        validate_matrix(X)
        if X.shape[0] < 2:
            raise Error("ValueError: SpectralClustering requires at least two samples")

        ref params = self.params
        if params.assign_labels == "kmeans" and params.n_clusters > X.shape[0]:
            raise Error("ValueError: n_clusters exceeds the number of samples")
        var input: NDArray[DType.float64]
        comptime if Self.dtype == DType.float64:
            var contiguous = X.contiguous()
            input = rebind_var[NDArray[DType.float64]](contiguous^)
        else:
            input = dense_cast[target=DType.float64](X)
        var affinity: NDArray[DType.float64]
        if params.affinity == "precomputed":
            affinity = input^
        else:
            if X.shape[0] == X.shape[1]:
                warnings.append(FitWarning(
                    "UserWarning",
                    "The spectral clustering API has changed. ``fit``now constructs an affinity matrix from data. To use a custom affinity matrix, set ``affinity=precomputed``.",
                ))
            if params.affinity_kernel:
                affinity = pairwise_callable(
                    input, input, _SpectralRowKernel(params.affinity_kernel.value()),
                    same_data=True, params=params.kernel_params,
                )
            elif params.affinity_function:
                var callback = params.affinity_function.value()
                var graph = callback(input, params.kernel_params)
                if (
                    graph.ndim != 2
                    or graph.shape[0] != X.shape[0]
                    or graph.shape[1] != X.shape[0]
                ):
                    raise Error(
                        "ValueError: affinity_function must return a square matrix with one row per sample"
                    )
                affinity = graph.contiguous()
            else:
                affinity = pairwise(
                    input, input, params.affinity, params.gamma,
                    degree=params.degree, coef0=params.coef0, same_data=True,
                )
        return affinity^

    def _fit_affinity(
        mut self, var affinity: NDArray[DType.float64], n_features: Int,
        arpack: Bool, mut rng: RandomState, var warnings: List[FitWarning],
    ) raises:
        ref params = self.params
        var coordinates = _spectral_coordinates(
            affinity, params.n_components.or_else(params.n_clusters), True, False,
            arpack, rng, warnings,
        )
        if params.verbose:
            print("Computing label assignment using", params.assign_labels)
        var labels: Self.Labels
        if params.assign_labels == "cluster_qr":
            labels = cluster_qr(coordinates)
        elif params.assign_labels == "discretize":
            labels = discretize(coordinates^, rng)
        else:
            var result = k_means(
                coordinates, params.n_clusters, n_init=params.n_init,
                random_state=rng, verbose=Int(params.verbose),
            )
            labels = result.labels.copy()

        self.labels_ = labels^
        self.affinity_matrix_ = affinity^
        self.n_features_in_ = n_features
        self.fit_warnings = warnings^

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Labels:
        _ = self.fit(X, y)
        return self.labels_.copy()

    def fit_predict(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
        *, mut random_state: RandomState,
    ) raises -> Self.Labels:
        """Fit with a borrowed random stream and return independent labels."""
        _ = self.fit(X, y, random_state=random_state)
        return self.labels_.copy()


def spectral_clustering[dtype: DType](
    affinity: NDArray[dtype], *, n_clusters: Int = 8,
    n_components: Optional[Int] = None, eigen_solver: Optional[String] = None,
    random_state: Optional[Int] = None, n_init: Int = 10,
    eigen_tol: Optional[Float64] = None, assign_labels: String = "kmeans",
    verbose: Bool = False,
) raises -> NDArray[DType.int64]:
    """Cluster a precomputed affinity graph and return labels in sample order."""
    var model = SpectralClustering[dtype](
        n_clusters, n_components=n_components, eigen_solver=eigen_solver,
        random_state=random_state, n_init=n_init, eigen_tol=eigen_tol,
        assign_labels=assign_labels, verbose=verbose, affinity="precomputed",
    )
    return model.fit_predict(affinity)


def spectral_clustering[dtype: DType](
    affinity: NDArray[dtype], *, n_clusters: Int = 8,
    n_components: Optional[Int] = None, eigen_solver: Optional[String] = None,
    mut random_state: RandomState, n_init: Int = 10,
    eigen_tol: Optional[Float64] = None, assign_labels: String = "kmeans",
    verbose: Bool = False,
) raises -> NDArray[DType.int64]:
    """Cluster a precomputed affinity graph with a borrowed random stream."""
    var model = SpectralClustering[dtype](
        n_clusters, n_components=n_components, eigen_solver=eigen_solver,
        n_init=n_init, eigen_tol=eigen_tol, assign_labels=assign_labels,
        verbose=verbose, affinity="precomputed",
    )
    return model.fit_predict(affinity, random_state=random_state)
