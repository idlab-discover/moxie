"""Dense family plumbing; solver implementations belong to engine children."""
import numojo as nm
from std.math import isfinite

from moxie.utils.validation import (
    check_array_shape, check_feature_names, check_n_features, not_fitted_error,
)

comptime Dense = nm.NDArray[DType.float64]
comptime Indices = nm.NDArray[DType.int64]


def validate_matrix(x: Dense, columns: Int = -1) raises:
    if x.ndim != 2:
        raise Error("ValueError: expected dense rank-2 input")
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise Error("ValueError: expected nonempty samples and features")
    if columns >= 0 and x.shape[1] != columns:
        raise Error("ValueError: incompatible feature or training-column count")
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            if not isfinite(x.unsafe_get(i * Int(x.strides[0]) + j * Int(x.strides[1]))):
                raise Error("ValueError: input must be finite")


def _kernel_float64[dtype: DType](X: nm.NDArray[dtype]) raises -> Dense:
    # NuMojo astype casts physical storage. Pack noncontiguous views first.
    if X.size == 0 or X.is_c_contiguous() or X.is_f_contiguous():
        return X.astype[DType.float64]()
    return X.contiguous().astype[DType.float64]()


def _check_feature_names_width[dtype: DType](
    X: nm.NDArray[dtype], names: List[String],
) raises:
    if X.ndim != 2 or len(names) != X.shape[1]:
        raise Error("ValueError: feature_names length must match X columns")


def _check_feature_names[dtype: DType, //, E: AnyType](
    X: nm.NDArray[dtype],
    names: List[String],
    fitted_names: Optional[List[String]],
    fitted: Bool,
) raises:
    """Fitted state, then `_check_feature_names(reset=False)` for estimator `E`."""
    if not fitted:
        raise not_fitted_error[E]()
    _check_feature_names_width(X, names)
    check_feature_names(Optional(names.copy()), fitted_names)


def validate_vector(x: Dense, length: Int) raises:
    if x.ndim != 1 or x.shape[0] != length:
        raise Error("ValueError: expected matching rank-1 vector")
    for i in range(length):
        if not isfinite(x.unsafe_get(i * Int(x.strides[0]))):
            raise Error("ValueError: vector must be finite")


def _classifier_array_labels[Label: Copyable & Deinitable, dtype: DType](
    target: nm.NDArray[dtype], rows: Int,
) raises -> List[Label]:
    """Read strided labels without converting matching discrete types to Float64."""
    comptime assert (
        Label == Float64
        or ((dtype.is_integral() or dtype == DType.bool) and Label == Scalar[dtype])
        or (Label == Bool and dtype == DType.bool)
        or (Label == Float32 and dtype == DType.float32)
        or (Label == Int and dtype == DType.int64)
    ), "Array targets require Float64 labels or a supported matching label type"
    if target.ndim != 1 or target.shape[0] != rows:
        raise Error("ValueError: expected matching rank-1 vector")
    var labels = List[Label](capacity=rows)
    for i in range(rows):
        var value = target[nm.Item(i)]
        comptime if Label == Float64:
            var label = value.cast[DType.float64]()
            if not isfinite(label):
                raise Error("ValueError: vector must be finite")
            comptime if dtype == DType.int64 or dtype == DType.uint64:
                # Maximal integer values can round past the range of the cast back.
                comptime upper = (
                    Float64(9223372036854775808.0) if dtype == DType.int64
                    else Float64(18446744073709551616.0)
                )
                if label >= upper or label.cast[dtype]() != value:
                    raise Error(
                        "ValueError: integer target is not exactly representable as Float64. "
                        "Use a classifier label type matching the target dtype."
                    )
            labels.append(rebind[Label](label).copy())
        elif Label == Int:
            labels.append(rebind[Label](Int(value)).copy())
        elif Label == Bool:
            labels.append(rebind[Label](Bool(value)).copy())
        else:
            comptime if dtype.is_floating_point():
                if not isfinite(value):
                    raise Error("ValueError: vector must be finite")
            labels.append(rebind[Label](value).copy())
    return labels^


def pair_index(classes: Int, first: Int, second: Int) raises -> Int:
    """Lexicographic one-vs-one packing: (0,1), (0,2), ..., (k-2,k-1)."""
    if classes < 2 or first < 0 or second <= first or second >= classes:
        raise Error("ValueError: invalid class pair")
    return first * (2 * classes - first - 1) // 2 + second - first - 1


@fieldwise_init
struct KernelSpec(Copyable, Movable):
    """Resolved kernel configuration, not public estimator defaults."""
    var kind: String
    var gamma: Float64
    var degree: Int
    var coef0: Float64

    def validate(self) raises:
        if self.kind != "linear" and self.kind != "poly" and self.kind != "rbf" and self.kind != "sigmoid" and self.kind != "precomputed" and self.kind != "callable":
            raise Error("ValueError: unknown kernel")
        if not isfinite(self.gamma) or self.gamma < 0 or self.degree < 0 or not isfinite(self.coef0):
            raise Error("ValueError: invalid resolved kernel parameters")


struct TrainingSnapshot(Copyable, Movable):
    """An independent fitted snapshot using NuMojo ownership, including strides."""
    var x: Dense
    var n_features: Int
    var n_train: Int
    var precomputed: Bool

    def __init__(out self, x: Dense, precomputed: Bool = False) raises:
        validate_matrix(x)
        if precomputed and x.shape[0] != x.shape[1]:
            raise Error("ValueError: training Gram matrix must be square")
        self.x = x.copy()
        self.n_features = x.shape[1]
        self.n_train = x.shape[0]
        self.precomputed = precomputed

    def validate_query[E: AnyType](self, x: Dense) raises:
        """`validate_data(reset=False)` for estimator `E`: rank, minimums, finite, width.

        A precomputed fit records `n_train` as its input width, as scikit-learn does.
        """
        if x.ndim == 2:
            check_array_shape[E](x.shape[0], x.shape[1])
        validate_matrix(x)
        check_n_features[E](x.shape[1], self.n_train if self.precomputed else self.n_features)


@fieldwise_init
struct KernelModel(Copyable, Movable):
    """Owned engine result; internal LIBSVM signs, no public binary sign flip."""
    var support: Indices
    var support_vectors: Dense
    var n_support: Indices
    var dual_coef: Dense
    var rho: Dense
    var iterations: Indices
    var fit_status: Int
    var prob_a: Dense
    var prob_b: Dense


@fieldwise_init
struct LinearModel(Movable):
    var coef: Dense
    var intercept: Dense
    var iterations: Indices
    var fit_status: Int


@fieldwise_init
struct KernelOptions(Copyable, Movable):
    var formulation: String
    var kernel: KernelSpec
    var c: Float64
    var nu: Float64
    var epsilon: Float64
    var tol: Float64
    var cache_mb: Float64
    var shrinking: Bool
    var probability: Bool
    var max_iter: Int
    var seed: Int


@fieldwise_init
struct LinearOptions(Copyable, Movable):
    var solver: Int
    var c: Float64
    var epsilon: Float64
    var tol: Float64
    var fit_intercept: Bool
    var intercept_scaling: Float64
    var max_iter: Int
    var seed: Int


trait KernelProvider(Movable):
    """A native callable supplies a full dense cross-kernel matrix."""
    def evaluate(self, x: Dense, train: Dense) raises -> Dense:
        ...


trait KernelEngine(Movable):
    """The LIBSVM owner alone supplies this numerical implementation."""
    def solve(self, x: Dense, y: Dense, sample_weight: Dense,
              class_weight: Dense, options: KernelOptions) raises -> KernelModel:
        ...

    def decision_values(self, x: Dense, model: KernelModel,
                        kernel: KernelSpec) raises -> Dense:
        ...

    def class_probabilities(self, decisions: Dense, model: KernelModel) raises -> Dense:
        ...


trait LinearEngine(Movable):
    """The LIBLINEAR owner alone supplies this numerical implementation."""
    def solve(self, x: Dense, y: Dense, sample_weight: Dense,
              class_weight: Dense, options: LinearOptions) raises -> LinearModel:
        ...

    def decision_values(self, x: Dense, model: LinearModel) raises -> Dense:
        ...


@fieldwise_init
struct ClassPacking(Movable):
    """Class-contiguous support blocks; labels themselves belong to wrappers."""
    var counts: Indices
    var offsets: Indices

    def validate(self, total_support: Int) raises:
        if total_support < 0:
            raise Error("ValueError: negative total support")
        if self.counts.ndim != 1 or self.offsets.ndim != 1:
            raise Error("ValueError: packing requires vectors")
        var classes = self.counts.shape[0]
        if classes < 1 or self.offsets.shape[0] != classes + 1:
            raise Error("ValueError: incompatible support offsets")
        var total = 0
        for i in range(classes):
            var count = Int(self.counts.unsafe_get(i * Int(self.counts.strides[0])))
            if count < 0 or count > total_support - total or Int(self.offsets.unsafe_get(i * Int(self.offsets.strides[0]))) != total:
                raise Error("ValueError: invalid support block")
            total += count
        if total != total_support or Int(self.offsets.unsafe_get(classes * Int(self.offsets.strides[0]))) != total:
            raise Error("ValueError: inconsistent total support")


@fieldwise_init
struct WorkingSetState(Movable):
    """LIBSVM-owned mutable state; swap every parallel vector together."""
    var alpha: Dense
    var gradient: Dense
    var gradient_bar: Dense
    var linear_term: Dense
    var diagonal: Dense
    var upper_bound: Dense
    var signs: Indices
    var alpha_status: Indices
    var active_set: Indices
    var active_size: Int
    var unshrunk: Bool


trait KernelColumnCache(Movable):
    """Full columns keyed by original rows; read-only leases survive eviction."""
    def column(mut self, index: Int) raises -> nm.NDArray[DType.float32]:
        ...
