# Adapted from scikit-learn sklearn/cross_decomposition/_pls.py at
# 4358542a1bd39af2e7e1cbace8b9fed067473c5b; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense two-block PLS engine and the PLSRegression, PLSCanonical, CCA estimators.

The engine (`PLSEngine`) is the single implementation of the family's
`TwoBlockEngine` contract: centering/scaling, NIPALS power iterations (modes A
and B), the SVD leading-vector solver, deflation, the PLSSVD projection weights
and pseudoinverse rotations. All fit arithmetic is Float64, as in scikit-learn.
Factorizations use mojo-linalg's economy Jacobi `svd` and its minimum-norm
`SVDFactor.solve`, which provides the pseudoinverse with an explicit cutoff.
"""
from std.builtin.sort import sort
from std.collections import Set
from std.math import sqrt, isfinite, isnan
import numojo as nm
from numojo import NDArray, Shape
from moxie._linalg import svd, SVDFactor
from moxie.base import FitTransformer, LabeledTransformer
from moxie._feature_metadata import (
    EstimatorClassName,
    FeatureNamesOut,
    InputFeatureCount,
)
from moxie.metadata_routing import (
    FitScoreMetadataRequest,
    FitScoreMetadataRequestProvider,
    MetadataRequest,
    MetadataRequestUpdate,
    MutableTransformOutputCopyRequestProvider,
    MutableTransformTableCopyRequestProvider,
    PredictCopyRequestProvider,
    SampleWeightRequest,
    SampleWeightUpdate,
)
from moxie.warnings import FitWarning
from moxie.compose._table import ColumnTable
from moxie.cross_decomposition._base import (
    CrossDecompositionTransformer,
    TableProjection,
    PairedTableScores,
    PLSPredictor,
    _PairedTransformOutput,
    _TransformOutput,
    _as_table_scores,
    _check_table_output,
    _selected_output,
    _mutable_table_workspace,
)
from moxie.cross_decomposition._contracts import (
    Matrix,
    KernelOptions,
    Loadings,
    PairedScores,
    ProjectionWeights,
    Scaling,
    TwoBlockEngine,
    WeightStep,
)

comptime EPS64: Float64 = 2.220446049250313e-16
"""NumPy `finfo(float64).eps`; every fit workspace is Float64."""

comptime _CONVERGENCE_WARNING = "ConvergenceWarning"
comptime _USER_WARNING = "UserWarning"

# ---------------------------------------------------------------------------
# Stride-aware element access. All engine inputs are valid NuMojo arrays; the
# helpers apply NuMojo strides so borrowed views are read without copying.
# ---------------------------------------------------------------------------


@always_inline
def _at(x: Matrix, i: Int, j: Int) raises -> Float64:
    return x.unsafe_get(i * Int(x.strides[0]) + j * Int(x.strides[1]))


@always_inline
def _put(mut x: Matrix, i: Int, j: Int, value: Float64) raises:
    x.unsafe_set(i * Int(x.strides[0]) + j * Int(x.strides[1]), value)


@always_inline
def _vat(v: Matrix, i: Int) raises -> Float64:
    """Element i of a vector stored as (n,) or as a single (n,1) column."""
    return v.unsafe_get(i * Int(v.strides[0]))


@always_inline
def _vput(mut v: Matrix, i: Int, value: Float64) raises:
    v.unsafe_set(i * Int(v.strides[0]), value)


def _vector(n: Int) raises -> Matrix:
    return nm.zeros[DType.float64](Shape(n))


def _matrix(rows: Int, cols: Int) raises -> Matrix:
    return nm.zeros[DType.float64](Shape(rows, cols))


def _dot(a: Matrix, b: Matrix) raises -> Float64:
    var sa = Int(a.strides[0])
    var sb = Int(b.strides[0])
    var total: Float64 = 0
    for i in range(a.shape[0]):
        total += a.unsafe_get(i * sa) * b.unsafe_get(i * sb)
    return total


def _matvec(x: Matrix, v: Matrix) raises -> Matrix:
    """x @ v for x (n,p) and v (p,)."""
    var rows = x.shape[0]
    var cols = x.shape[1]
    var s0 = Int(x.strides[0])
    var s1 = Int(x.strides[1])
    var sv = Int(v.strides[0])
    var out = _vector(rows)
    for i in range(rows):
        var total: Float64 = 0
        for j in range(cols):
            total += x.unsafe_get(i * s0 + j * s1) * v.unsafe_get(j * sv)
        out.unsafe_set(i, total)
    return out^


def _rmatvec(x: Matrix, v: Matrix) raises -> Matrix:
    """x.T @ v for x (n,p) and v (n,), accumulated row by row like BLAS."""
    var rows = x.shape[0]
    var cols = x.shape[1]
    var s0 = Int(x.strides[0])
    var s1 = Int(x.strides[1])
    var sv = Int(v.strides[0])
    var out = _vector(cols)
    for i in range(rows):
        var vi = v.unsafe_get(i * sv)
        for j in range(cols):
            out.unsafe_set(j, out.unsafe_get(j) + x.unsafe_get(i * s0 + j * s1) * vi)
    return out^


def _scale_vector(mut v: Matrix, factor: Float64) raises:
    for i in range(v.shape[0]):
        _vput(v, i, _vat(v, i) * factor)


def _divide_vector(mut v: Matrix, divisor: Float64) raises:
    for i in range(v.shape[0]):
        _vput(v, i, _vat(v, i) / divisor)


def compact_float64[
    dtype: DType
](x: NDArray[dtype]) raises -> Matrix:
    """Independent C-contiguous Float64 copy of a rank-1 or rank-2 array."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    if x.ndim == 1:
        var out = _vector(x.shape[0])
        for i in range(x.shape[0]):
            out.unsafe_set(i, Float64(x.unsafe_get(i * Int(x.strides[0]))))
        return out^
    if x.ndim != 2:
        raise Error("ValueError: expected a rank-1 or rank-2 array")
    var rows = x.shape[0]
    var cols = x.shape[1]
    var out = _matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            out.unsafe_set(
                i * cols + j,
                Float64(
                    x.unsafe_get(
                        i * Int(x.strides[0]) + j * Int(x.strides[1])
                    )
                ),
            )
    return out^


def _cross_covariance(x: Matrix, y: Matrix) raises -> Matrix:
    """x.T @ y via NuMojo's approved rank-2 product."""
    return x.T() @ y


def _svd_factor(a: Matrix, context: String) raises -> SVDFactor[DType.float64]:
    try:
        return svd(a)
    except e:
        raise Error(
            "LinAlgError: SVD failed in "
            + context
            + " for a matrix of shape ("
            + String(a.shape[0])
            + ", "
            + String(a.shape[1])
            + "): "
            + String(e)
        )


def pinv(a: Matrix, rtol: Float64, context: String) raises -> Matrix:
    """Pseudoinverse keeping singular values strictly above rtol * max(s).

    Returns `V[:, :r] diag(1/s[:r]) U[:, :r].T` from mojo-linalg's economy
    SVD, with atol = 0 (the same retained spectrum as `SVDFactor.solve`).
    The two scikit-learn cutoffs are `max(shape) * eps` (SciPy `pinv`) and
    `1e6 * eps` (`_pinv2_old`).
    """
    var factor = _svd_factor(a, context)
    var u = factor.u()
    var singular = factor.singular_values()
    var vt = factor.vt()
    var rows = a.shape[0]
    var cols = a.shape[1]
    var k = singular.shape[0]
    var threshold = rtol * (singular.unsafe_get(0) if k else 0.0)
    var rank = 0
    for r in range(k):
        if singular.unsafe_get(r) > threshold:
            rank += 1
    # scaled[r, i] = U[i, r] / s[r]; out = Vt[:rank].T @ scaled
    var scaled = _matrix(rank, rows)
    for r in range(rank):
        var inv = 1.0 / singular.unsafe_get(r)
        for i in range(rows):
            scaled.unsafe_set(r * rows + i, _at(u, i, r) * inv)
    var out = _matrix(cols, rows)
    for j in range(cols):
        for r in range(rank):
            var v = _at(vt, r, j)
            for i in range(rows):
                out.unsafe_set(j * rows + i, out.unsafe_get(j * rows + i) + v * scaled.unsafe_get(r * rows + i))
    return out^


def svd_flip_1d(mut u: Matrix, mut v: Matrix) raises:
    """In-place sign flip making the first largest-|u| entry positive.

    Matches `_svd_flip_1d` (argmax returns the first maximum; sign(0)=0).
    """
    var best = 0
    var best_abs: Float64 = -1
    for i in range(u.shape[0]):
        var value = abs(_vat(u, i))
        if value > best_abs:
            best_abs = value
            best = i
    var pivot = _vat(u, best)
    var sign: Float64 = 1.0 if pivot > 0 else (-1.0 if pivot < 0 else 0.0)
    _scale_vector(u, sign)
    _scale_vector(v, sign)


def validate_options(options: KernelOptions) raises:
    """Validate private engine controls, naming the offending value."""
    try:
        options.validate()
    except e:
        raise Error(
            String(e)
            + " (mode="
            + options.mode
            + ", deflation_mode="
            + options.deflation_mode
            + ", algorithm="
            + options.algorithm
            + ", max_iter="
            + String(options.max_iter)
            + ", tol="
            + String(options.tol)
            + ")"
        )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@fieldwise_init
struct PLSEngine(Copyable, ImplicitlyCopyable, Movable, TwoBlockEngine):
    """Stateless implementation of the family TwoBlockEngine contract."""

    def center_scale(
        self, mut x: Matrix, mut y: Matrix, scale: Bool
    ) raises -> Scaling:
        """Center columns in place and, if scale, divide by the ddof=1 std.

        Zero standard deviations become one. scale=False returns unit scales.
        Follows NumPy's `mean` and `std(ddof=1)` formulas (the std is taken of
        the centered data, including its residual mean).
        """
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise Error("ValueError: center_scale expects paired rank-2 blocks")
        if x.shape[0] < 2:
            raise Error("ValueError: center_scale needs at least two samples")
        var x_mean = _center_columns(x)
        var y_mean = _center_columns(y)
        var x_std: Matrix
        var y_std: Matrix
        if scale:
            x_std = _scale_columns(x)
            y_std = _scale_columns(y)
        else:
            x_std = nm.ones[DType.float64](Shape(x.shape[1]))
            y_std = nm.ones[DType.float64](Shape(y.shape[1]))
        return Scaling(x_mean^, y_mean^, x_std^, y_std^)

    def leading_weights(
        self, x: Matrix, y: Matrix, options: KernelOptions
    ) raises -> WeightStep:
        """First left/right singular vectors of x.T @ y, sign-flipped.

        'nipals' runs `_get_first_singular_vectors_power_method` (mode A or
        B; y weights are normalized for canonical deflation). 'svd' uses the
        full SVD of the cross-covariance and reports n_iter=0.
        """
        validate_options(options)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise Error("ValueError: leading_weights expects paired rank-2 blocks")
        if options.algorithm == "svd":
            var factor = _svd_factor(
                _cross_covariance(x, y), "PLS leading singular vectors"
            )
            var u = factor.u()
            var vt = factor.vt()
            var x_weights = _vector(u.shape[0])
            var y_weights = _vector(vt.shape[1])
            for i in range(u.shape[0]):
                _vput(x_weights, i, _at(u, i, 0))
            for j in range(vt.shape[1]):
                _vput(y_weights, j, _at(vt, 0, j))
            svd_flip_1d(x_weights, y_weights)
            return WeightStep(x_weights^, y_weights^, 0, True, False)
        var step = _power_method(
            x,
            y,
            options.mode,
            options.max_iter,
            options.tol,
            options.deflation_mode == "canonical",
        )
        if not step.constant_target:
            svd_flip_1d(step.x_weights, step.y_weights)
        return step^

    def deflate(
        self,
        mut x: Matrix,
        mut y: Matrix,
        scores: PairedScores,
        canonical: Bool,
    ) raises -> Loadings:
        """Subtract rank-one approximations and return the loadings.

        x loading is x.T @ t / (t.T @ t); canonical y regresses on its own
        score u, regression y on t. Zero denominators follow IEEE arithmetic
        (NaN/inf), as NumPy does.
        """
        var n = x.shape[0]
        if (
            scores.x_scores.shape[0] != n
            or scores.y_scores.shape[0] != n
            or y.shape[0] != n
        ):
            raise Error("ValueError: deflate score rows differ from block rows")
        var t = scores.x_scores.reshape(Shape(n)) if scores.x_scores.ndim == 2 else scores.x_scores.copy()
        var t_ss = _dot(t, t)
        var x_loadings = _rmatvec(x, t)
        _divide_vector(x_loadings, t_ss)
        _subtract_outer(x, t, x_loadings)
        var y_loadings: Matrix
        if canonical:
            var u = scores.y_scores.reshape(Shape(n)) if scores.y_scores.ndim == 2 else scores.y_scores.copy()
            var u_ss = _dot(u, u)
            y_loadings = _rmatvec(y, u)
            _divide_vector(y_loadings, u_ss)
            _subtract_outer(y, u, y_loadings)
        else:
            y_loadings = _rmatvec(y, t)
            _divide_vector(y_loadings, t_ss)
            _subtract_outer(y, t, y_loadings)
        return Loadings(x_loadings^, y_loadings^)

    def projection_weights(
        self, x: Matrix, y: Matrix, n_components: Int
    ) raises -> ProjectionWeights:
        """Return the k leading singular vectors of x.T @ y with u-based `svd_flip`."""
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise Error("ValueError: projection_weights expects paired rank-2 blocks")
        var p = x.shape[1]
        var q = y.shape[1]
        if n_components < 1 or n_components > min(p, q):
            raise Error(
                "ValueError: projection_weights n_components="
                + String(n_components)
                + " outside [1, "
                + String(min(p, q))
                + "]"
            )
        var factor = _svd_factor(_cross_covariance(x, y), "PLSSVD")
        var u = factor.u()
        var vt = factor.vt()
        var x_weights = _matrix(p, n_components)
        var y_weights = _matrix(q, n_components)
        for c in range(n_components):
            var best = 0
            var best_abs: Float64 = -1
            for i in range(p):
                var value = abs(_at(u, i, c))
                if value > best_abs:
                    best_abs = value
                    best = i
            var pivot = _at(u, best, c)
            var sign: Float64 = 1.0 if pivot > 0 else (
                -1.0 if pivot < 0 else 0.0
            )
            for i in range(p):
                _put(x_weights, i, c, _at(u, i, c) * sign)
            for j in range(q):
                _put(y_weights, j, c, _at(vt, c, j) * sign)
        return ProjectionWeights(x_weights^, y_weights^)

    def rotations(self, weights: Matrix, loadings: Matrix) raises -> Matrix:
        """Return weights @ pinv(loadings.T @ weights), SciPy's default pinv cutoff.
        """
        if weights.ndim != 2 or loadings.ndim != 2 or weights.shape[0] != loadings.shape[0] or weights.shape[1] != loadings.shape[1]:
            raise Error("ValueError: rotations expects equal (d,k) weights and loadings")
        var k = weights.shape[1]
        var inner = loadings.T() @ weights
        var inverse = pinv(inner, Float64(k) * EPS64, "PLS rotations")
        return weights @ inverse


def _center_columns(mut x: Matrix) raises -> Matrix:
    var n = x.shape[0]
    var mean = _vector(x.shape[1])
    for j in range(x.shape[1]):
        var total: Float64 = 0
        for i in range(n):
            total += _at(x, i, j)
        var m = total / Float64(n)
        _vput(mean, j, m)
        for i in range(n):
            _put(x, i, j, _at(x, i, j) - m)
    return mean^


def _scale_columns(mut x: Matrix) raises -> Matrix:
    var n = x.shape[0]
    var std = _vector(x.shape[1])
    for j in range(x.shape[1]):
        var total: Float64 = 0
        for i in range(n):
            total += _at(x, i, j)
        var residual_mean = total / Float64(n)
        var squares: Float64 = 0
        for i in range(n):
            var d = _at(x, i, j) - residual_mean
            squares += d * d
        var s = sqrt(squares / Float64(n - 1))
        if s == 0.0:
            s = 1.0
        _vput(std, j, s)
        for i in range(n):
            _put(x, i, j, _at(x, i, j) / s)
    return std^


def _subtract_outer(mut x: Matrix, left: Matrix, right: Matrix) raises:
    var s0 = Int(x.strides[0])
    var s1 = Int(x.strides[1])
    var sl = Int(left.strides[0])
    var sr = Int(right.strides[0])
    for i in range(x.shape[0]):
        var li = left.unsafe_get(i * sl)
        for j in range(x.shape[1]):
            var k = i * s0 + j * s1
            x.unsafe_set(k, x.unsafe_get(k) - li * right.unsafe_get(j * sr))


def _power_method(
    x: Matrix,
    y: Matrix,
    mode: String,
    max_iter: Int,
    tol: Float64,
    norm_y_weights: Bool,
) raises -> WeightStep:
    """`_get_first_singular_vectors_power_method` without the sign flip."""
    var n = x.shape[0]
    var p = x.shape[1]
    var q = y.shape[1]
    var y_score = _vector(n)
    var found = False
    for j in range(q):
        var nonconstant = False
        for i in range(n):
            if abs(_at(y, i, j)) > EPS64:
                nonconstant = True
                break
        if nonconstant:
            for i in range(n):
                _vput(y_score, i, _at(y, i, j))
            found = True
            break
    if not found:
        return WeightStep(_vector(p), _vector(q), 0, True, True)
    var x_pinv = _matrix(0, 0)
    var y_pinv = _matrix(0, 0)
    if mode == "B":
        # X_pinv = pinv(X) with the legacy pinv2 cutoff max(s) * 1e6 * eps.
        x_pinv = pinv(x, 1e6 * EPS64, "CCA X pseudoinverse")
        y_pinv = pinv(y, 1e6 * EPS64, "CCA y pseudoinverse")
    var x_weights = _vector(p)
    var y_weights = _vector(q)
    var x_weights_old = _vector(p)
    for i in range(p):
        _vput(x_weights_old, i, 100.0)
    var iteration = 0
    while iteration < max_iter:
        if mode == "B":
            x_weights = _matvec(x_pinv, y_score)
        else:
            x_weights = _rmatvec(x, y_score)
            _divide_vector(x_weights, _dot(y_score, y_score))
        _divide_vector(x_weights, sqrt(_dot(x_weights, x_weights)) + EPS64)
        var x_score = _matvec(x, x_weights)
        if mode == "B":
            y_weights = _matvec(y_pinv, x_score)
        else:
            y_weights = _rmatvec(y, x_score)
            _divide_vector(y_weights, _dot(x_score, x_score))
        if norm_y_weights:
            _divide_vector(y_weights, sqrt(_dot(y_weights, y_weights)) + EPS64)
        y_score = _matvec(y, y_weights)
        _divide_vector(y_score, _dot(y_weights, y_weights) + EPS64)
        var diff: Float64 = 0
        for i in range(p):
            var d = _vat(x_weights, i) - _vat(x_weights_old, i)
            diff += d * d
        if diff < tol or q == 1:
            break
        x_weights_old = x_weights.copy()
        iteration += 1
    var n_iter = min(iteration + 1, max_iter)
    return WeightStep(x_weights^, y_weights^, n_iter, n_iter != max_iter, False)


# ---------------------------------------------------------------------------
# Input validation with scikit-learn-shaped messages
# ---------------------------------------------------------------------------


def _shape_text[dtype: DType](x: NDArray[dtype]) raises -> String:
    if x.ndim == 1:
        return "(" + String(x.shape[0]) + ",)"
    var text = String("(")
    for d in range(x.ndim):
        if d:
            text += ", "
        text += String(x.shape[d])
    return text + ")"


def check_finite[dtype: DType](x: NDArray[dtype], name: String) raises:
    """Reject NaN/infinity like `check_array(ensure_all_finite=True)`."""
    var rows = x.shape[0]
    var cols = x.shape[1] if x.ndim == 2 else 1
    var s0 = Int(x.strides[0])
    var s1 = Int(x.strides[1]) if x.ndim == 2 else 0
    var input_name = "Input" if not name else "Input " + name
    var has_inf = False
    for i in range(rows):
        for j in range(cols):
            var value = x.unsafe_get(i * s0 + j * s1)
            if isnan(value):
                raise Error("ValueError: " + input_name + " contains NaN.")
            if not isfinite(value):
                has_inf = True
    if has_inf:
        raise Error(
            "ValueError: "
            + input_name
            + " contains infinity or a value too large for dtype('"
            + ("float32" if dtype == DType.float32 else "float64")
            + "')."
        )


def check_matrix[
    dtype: DType
](x: NDArray[dtype], name: String, estimator: String, min_samples: Int) raises:
    """`check_array` for a required 2-D input with sample/feature minima."""
    if x.ndim != 2:
        raise Error(
            "ValueError: Expected 2D array, got "
            + String(x.ndim)
            + "D array instead for "
            + name
            + " with shape "
            + _shape_text(x)
            + "."
        )
    if x.shape[0] < min_samples:
        raise Error(
            "ValueError: Found array with "
            + String(x.shape[0])
            + " sample(s) (shape="
            + _shape_text(x)
            + ") while a minimum of "
            + String(min_samples)
            + " is required by "
            + estimator
            + "."
        )
    if x.shape[1] < 1:
        raise Error(
            "ValueError: Found array with 0 feature(s) (shape="
            + _shape_text(x)
            + ") while a minimum of 1 is required by "
            + estimator
            + "."
        )
    check_finite(x, name)


def check_target[dtype: DType](y: NDArray[dtype], estimator: String) raises:
    """`check_array(y, ensure_2d=False)`: rank 1 or 2, finite, nonempty."""
    if y.ndim != 1 and y.ndim != 2:
        raise Error(
            "ValueError: Found array with dim "
            + String(y.ndim)
            + ", while dim <= 2 is required by "
            + estimator
            + "."
        )
    if y.shape[0] < 1:
        raise Error(
            "ValueError: Found array with 0 sample(s) (shape="
            + _shape_text(y)
            + ") while a minimum of 1 is required by "
            + estimator
            + "."
        )
    if y.ndim == 2 and y.shape[1] < 1:
        raise Error(
            "ValueError: Found array with 0 feature(s) (shape="
            + _shape_text(y)
            + ") while a minimum of 1 is required by "
            + estimator
            + "."
        )
    check_finite(y, "y")


def check_consistent_length(n_x: Int, n_y: Int, n_weights: Optional[Int] = None) raises:
    var weight_count = n_weights.or_else(n_x)
    if n_x != n_y or n_x != weight_count:
        var suffix = ", " + String(weight_count) if n_weights else ""
        raise Error(
            "ValueError: Found input variables with inconsistent numbers of"
            " samples: ["
            + String(n_x)
            + ", "
            + String(n_y)
            + suffix
            + "]"
        )


def as_target_matrix(y: Matrix) raises -> Matrix:
    """Float64 target as (n,q): rank-1 (n,) becomes an independent (n,1)."""
    if y.ndim == 1:
        return y.reshape(Shape(y.shape[0], 1))
    return y.copy()


def not_fitted_error(estimator: String) -> Error:
    return Error(
        "NotFittedError: This "
        + estimator
        + " instance is not fitted yet. Call 'fit' with appropriate arguments"
        " before using this estimator."
    )


def check_n_features(n_features: Int, expected: Int, estimator: String) raises:
    if n_features != expected:
        raise Error(
            "ValueError: X has "
            + String(n_features)
            + " features, but "
            + estimator
            + " is expecting "
            + String(expected)
            + " features as input."
        )


def check_n_components_bound(n_components: Int, bound: Int) raises:
    if n_components > bound:
        raise Error(
            "ValueError: `n_components` upper bound is "
            + String(bound)
            + ". Got "
            + String(n_components)
            + " instead. Reduce `n_components`."
        )


def check_positive_int(value: Int, name: String, estimator: String) raises:
    if value < 1:
        raise Error(
            "InvalidParameterError: The '"
            + name
            + "' parameter of "
            + estimator
            + " must be an int in the range [1, inf). Got "
            + String(value)
            + " instead."
        )


def normalized[
    dtype: DType
](x: NDArray[dtype], mean: Matrix, std: Matrix, divide: Bool) raises -> NDArray[dtype]:
    """Return (x - mean) [/ std] with input-dtype rounding, like NumPy's
    in-place `X -= mean; X /= std` on a Float32/Float64 copy."""
    var out = nm.zeros[dtype](Shape(x.shape[0], x.shape[1]))
    var cols = x.shape[1]
    for i in range(x.shape[0]):
        for j in range(cols):
            var value = x.unsafe_get(i * Int(x.strides[0]) + j * Int(x.strides[1]))
            var centered = Scalar[dtype](Float64(value) - _vat(mean, j))
            if divide:
                centered = Scalar[dtype](Float64(centered) / _vat(std, j))
            out.unsafe_set(i * cols + j, centered)
    return out^


def write_back[dtype: DType](mut target: NDArray[dtype], source: NDArray[dtype]) raises:
    """Copy source values into target's (possibly strided) logical layout."""
    if target.ndim == 1:
        for i in range(target.shape[0]):
            target.unsafe_set(
                i * Int(target.strides[0]),
                source.unsafe_get(i * Int(source.strides[0])),
            )
        return
    var cols = target.shape[1]
    var s_cols = source.shape[1] if source.ndim == 2 else 1
    for i in range(target.shape[0]):
        for j in range(cols):
            target.unsafe_set(
                i * Int(target.strides[0]) + j * Int(target.strides[1]),
                source.unsafe_get(i * Int(source.strides[0]) + (j * Int(source.strides[1]) if source.ndim == 2 else 0)),
            )
    _ = s_cols


def write_back_float64[dtype: DType](mut target: NDArray[dtype], source: Matrix) raises:
    """Store Float64 workspace values into a Float64 caller array."""
    comptime if dtype == DType.float64:
        write_back(target, rebind[NDArray[dtype]](source.copy()))


def _check_score_shape[dtype: DType](values: NDArray[dtype]) raises:
    if values.ndim > 2:
        raise Error(
            "ValueError: Found array with dim " + String(values.ndim)
            + ", while dim <= 2 is required."
        )
    if values.ndim == 2 and values.shape[1] == 0:
        raise Error(
            "ValueError: Found array with 0 feature(s) (shape=" + _shape_text(values)
            + ") while a minimum of 1 is required."
        )


def _check_score_lengths[weight_dtype: DType, weight_origin: ImmOrigin](
    n: Optional[Int],
    prediction: Matrix,
    sample_weight: Optional[Pointer[NDArray[weight_dtype], weight_origin]],
) raises:
    if not n or (sample_weight and sample_weight.value()[].ndim == 0):
        raise Error(
            "TypeError: Input should have at least 1 dimension i.e. satisfy "
            "`len(x.shape) > 0`."
        )
    var n_weights = Optional[Int]()
    if sample_weight:
        n_weights = sample_weight.value()[].shape[0]
    check_consistent_length(n.value(), prediction.shape[0], n_weights)


def _r2_score[dtype: DType, weight_dtype: DType, weight_origin: ImmOrigin](
    target: NDArray[dtype],
    prediction: Matrix,
    sample_weight: Optional[Pointer[NDArray[weight_dtype], weight_origin]],
) raises -> Float64:
    var n = Optional[Int]()
    if target.ndim > 0:
        n = target.shape[0]
    _check_score_lengths(n, prediction, sample_weight)
    return _r2_score_arrays(target, prediction, sample_weight)


def _r2_score[dtype: DType, weight_dtype: DType, weight_origin: ImmOrigin](
    target: ColumnTable[dtype],
    prediction: Matrix,
    sample_weight: Optional[Pointer[NDArray[weight_dtype], weight_origin]],
) raises -> Float64:
    """Check sample counts before accessing the table's columns."""
    _check_score_lengths(Optional(target.rows()), prediction, sample_weight)
    return _r2_score_arrays(target._numeric_input(), prediction, sample_weight)


def r2_score[dtype: DType](
    target: NDArray[dtype], prediction: Matrix, sample_weight: Optional[Matrix]
) raises -> Float64:
    if sample_weight:
        return _r2_score(target, prediction, Optional(Pointer(to=sample_weight.value())))
    return _r2_score(target, prediction, Optional[Pointer[Matrix, origin_of(sample_weight)]]())


def r2_score[dtype: DType](
    target: ColumnTable[dtype], prediction: Matrix, sample_weight: Optional[Matrix]
) raises -> Float64:
    if sample_weight:
        return _r2_score(target, prediction, Optional(Pointer(to=sample_weight.value())))
    return _r2_score(target, prediction, Optional[Pointer[Matrix, origin_of(sample_weight)]]())


def _r2_score_arrays[dtype: DType, weight_dtype: DType, weight_origin: ImmOrigin](
    target: NDArray[dtype],
    prediction: Matrix,
    sample_weight: Optional[Pointer[NDArray[weight_dtype], weight_origin]],
) raises -> Float64:
    """Compute R^2 with force_finite=True after checking sample counts."""
    var n = target.shape[0]
    _check_score_shape(target)
    var true_values = compact_float64(target)
    check_finite(true_values, "")
    check_finite(prediction, "")

    var weights = nm.ones[DType.float64](Shape(n))
    var weight_sum = Float64(n)
    if sample_weight:
        ref input_weights = sample_weight.value()[]
        _check_score_shape(input_weights)
        var w = compact_float64(input_weights)
        check_finite(w, "sample_weight")
        if w.ndim != 1:
            raise Error(
                "ValueError: Sample weights must be 1D array or scalar, got "
                + String(w.ndim) + "D array. Expected either a scalar value or a 1D array of length "
                + String(n) + "."
            )
        weight_sum = 0.0
        var has_nonzero = False
        for i in range(n):
            var weight = _vat(w, i)
            has_nonzero = has_nonzero or weight != 0.0
            weight_sum += weight
        if not has_nonzero:
            raise Error("ValueError: Sample weights must contain at least one non-zero number.")
        weights = w^

    var q = true_values.shape[1] if true_values.ndim == 2 else 1
    var predicted_outputs = prediction.shape[1] if prediction.ndim == 2 else 1
    if predicted_outputs != q:
        raise Error(
            "ValueError: y_true and y_pred have different number of output ("
            + String(q) + "!=" + String(predicted_outputs) + ")"
        )
    if n < 2:
        var zero: Float64 = 0
        return zero / zero
    if weight_sum == 0:
        raise Error(
            "ZeroDivisionError: Weights sum to zero, can't be normalized"
        )
    var y_true = as_target_matrix(true_values)
    var y_pred = as_target_matrix(prediction)
    var total: Float64 = 0
    for t in range(q):
        var mean: Float64 = 0
        for i in range(n):
            mean += _vat(weights, i) * _at(y_true, i, t)
        mean /= weight_sum
        var numerator: Float64 = 0
        var denominator: Float64 = 0
        for i in range(n):
            var w = _vat(weights, i)
            var r = _at(y_true, i, t) - _at(y_pred, i, t)
            var d = _at(y_true, i, t) - mean
            # The reference squares in Float64 before applying each weight.
            numerator += w * (r * r)
            denominator += w * (d * d)
        var score: Float64 = 1.0
        if numerator != 0:
            score = 1.0 - numerator / denominator if denominator != 0 else 0.0
        total += score
    return total / Float64(q)


def _feature_name_difference(names: List[String], reference: List[String]) -> List[String]:
    var known = Set[String]()
    for name in reference:
        known.add(name)
    var difference = List[String]()
    for name in names:
        if name not in known:
            difference.append(name)
    sort(difference)
    return difference^


def _append_feature_names(mut message: String, heading: String, names: List[String]):
    if len(names) == 0:
        return
    message += heading + "\n"
    for i in range(min(len(names), 5)):
        message += "- " + names[i] + "\n"
    if len(names) > 5:
        message += "- ...\n"


def check_named_input[dtype: DType](
    X: ColumnTable[dtype], fitted_names: Optional[List[String]]
) raises:
    if not fitted_names:
        return
    var schema = X.schema()
    ref expected = fitted_names.value()
    if schema.names == expected:
        return

    # Match the named-column diagnostics in sklearn.utils.validation.
    var unexpected = _feature_name_difference(schema.names, expected)
    var missing = _feature_name_difference(expected, schema.names)
    var message = "ValueError: The feature names should match those that were passed during fit.\n"
    if len(unexpected) == 0 and len(missing) == 0:
        message += "Feature names must be in the same order as they were in fit.\n"
    else:
        _append_feature_names(message, "Feature names unseen at fit time:", unexpected)
        _append_feature_names(message, "Feature names seen at fit time, yet now missing:", missing)
    raise Error(message^)


def prefixed_feature_names(
    class_name: String,
    n_features_out: Int,
    n_features_in: Int,
    input_features: Optional[List[String]],
    fitted_names: Optional[List[String]],
) raises -> List[String]:
    """Generate component names after validating any explicit input names."""
    if Bool(fitted_names) and Bool(input_features) and input_features.value() != fitted_names.value():
        raise Error("ValueError: input_features is not equal to feature_names_in_")
    if input_features and len(input_features.value()) != n_features_in:
        raise Error(
            "ValueError: input_features should have length equal to number of"
            " features ("
            + String(n_features_in)
            + "), got "
            + String(len(input_features.value()))
        )
    var prefix = class_name.lower()
    var names = List[String](capacity=n_features_out)
    for k in range(n_features_out):
        names.append(prefix + String(k))
    return names^


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

comptime _REGRESSION = 0
comptime _CANONICAL = 1
comptime _CCA = 2


@fieldwise_init
struct PLSMetadataRequest(Copyable, Movable):
    """Score-only view of a PLS or CCA metadata request."""

    var score: SampleWeightRequest

    @implicit
    def __init__(out self, requests: FitScoreMetadataRequest):
        self.score = requests.score.copy()


@fieldwise_init
struct PLSParams(Copyable, Movable, Writable):
    """Constructor configuration shared by PLSRegression, PLSCanonical, CCA.

    `algorithm` is a real parameter only for PLSCanonical; the other two
    estimators accept only its fixed value 'nipals'.
    """

    var n_components: Int
    var scale: Bool
    var algorithm: String
    var max_iter: Int
    var tol: Float64
    var copy_input: Bool


@fieldwise_init
struct PLSFit(Copyable, Movable):
    """Learned state of one successful `_PLS.fit` (all Float64)."""

    var x_weights: Matrix
    var y_weights: Matrix
    var x_loadings: Matrix
    var y_loadings: Matrix
    var x_scores: Matrix
    var y_scores: Matrix
    var x_rotations: Matrix
    var y_rotations: Matrix
    var coef: Matrix
    var scaling: Scaling
    var n_iter: List[Int]
    var warnings: List[FitWarning]


def fit_two_block(
    mut xk: Matrix,
    mut yk: Matrix,
    n_components: Int,
    scale: Bool,
    options: KernelOptions,
) raises -> PLSFit:
    """The `_PLS.fit` numerical core on validated Float64 (n,p)/(n,q) workspaces.

    Mutates xk/yk into the final deflated residuals (scikit-learn's copy=False
    end state). Returns the warnings in component order.
    """
    validate_options(options)
    var engine = PLSEngine()
    var n = xk.shape[0]
    var p = xk.shape[1]
    var q = yk.shape[1]
    var canonical = options.deflation_mode == "canonical"
    var scaling = engine.center_scale(xk, yk, scale)
    var x_weights = _matrix(p, n_components)
    var y_weights = _matrix(q, n_components)
    var x_scores = _matrix(n, n_components)
    var y_scores = _matrix(n, n_components)
    var x_loadings = _matrix(p, n_components)
    var y_loadings = _matrix(q, n_components)
    var n_iter = List[Int]()
    var warnings = List[FitWarning]()
    for k in range(n_components):
        var step: WeightStep
        if options.algorithm == "nipals":
            # Replace columns that are all close to zero with zeros.
            for j in range(q):
                var tiny = True
                for i in range(n):
                    if not (abs(_at(yk, i, j)) < 10 * EPS64):
                        tiny = False
                        break
                if tiny:
                    for i in range(n):
                        _put(yk, i, j, 0.0)
            step = engine.leading_weights(xk, yk, options)
            if step.constant_target:
                warnings.append(
                    FitWarning(
                        _USER_WARNING,
                        "y residual is constant at iteration " + String(k),
                    )
                )
                break
            n_iter.append(step.n_iter)
            if not step.converged:
                warnings.append(
                    FitWarning(
                        _CONVERGENCE_WARNING,
                        "Maximum number of iterations reached",
                    )
                )
        else:
            step = engine.leading_weights(xk, yk, options)
        var t = _matvec(xk, step.x_weights)
        var y_ss: Float64 = 1.0 if canonical else _dot(
            step.y_weights, step.y_weights
        )
        var u = _matvec(yk, step.y_weights)
        _divide_vector(u, y_ss)
        var loadings = engine.deflate(
            xk,
            yk,
            PairedScores(t.reshape(Shape(n, 1)), u.reshape(Shape(n, 1))),
            canonical,
        )
        for i in range(p):
            _put(x_weights, i, k, _vat(step.x_weights, i))
            _put(x_loadings, i, k, _vat(loadings.x_loadings, i))
        for j in range(q):
            _put(y_weights, j, k, _vat(step.y_weights, j))
            _put(y_loadings, j, k, _vat(loadings.y_loadings, j))
        for i in range(n):
            _put(x_scores, i, k, _vat(t, i))
            _put(y_scores, i, k, _vat(u, i))
    var x_rotations = engine.rotations(x_weights, x_loadings)
    var y_rotations = engine.rotations(y_weights, y_loadings)
    # coef_ = (x_rotations @ y_loadings.T * y_std).T / x_std, shape (q, p).
    var product = x_rotations @ y_loadings.T()
    var coef = _matrix(q, p)
    for t in range(q):
        for j in range(p):
            _put(
                coef,
                t,
                j,
                (_at(product, j, t) * _vat(scaling.y_std, t))
                / _vat(scaling.x_std, j),
            )
    return PLSFit(
        x_weights^,
        y_weights^,
        x_loadings^,
        y_loadings^,
        x_scores^,
        y_scores^,
        x_rotations^,
        y_rotations^,
        coef^,
        scaling^,
        n_iter^,
        warnings^,
    )


struct _PLS[flavor: Int, dtype: DType = DType.float64](
    Copyable,
    CrossDecompositionTransformer,
    EstimatorClassName,
    FeatureNamesOut,
    FitScoreMetadataRequestProvider,
    FitTransformer,
    InputFeatureCount,
    LabeledTransformer,
    Movable,
    MutableTransformOutputCopyRequestProvider,
    MutableTransformTableCopyRequestProvider,
    PLSPredictor,
    PredictCopyRequestProvider,
):
    """Shared implementation of scikit-learn's private `_PLS` base class.

    Use the public aliases `PLSRegression`, `PLSCanonical` and `CCA`.
    Inputs are NuMojo arrays of `dtype` (Float32 or Float64); fitting and all
    outputs are Float64, as in scikit-learn. See docs/api.md for the Mojo
    adaptations (copy=False overloads, fit warning records, feature names).
    """

    comptime Params = PLSParams
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Transformed = Matrix
    comptime LabeledOutput = ColumnTable[DType.float64]
    comptime PairedTransform = PairedScores
    comptime TransformOutput = _TransformOutput
    comptime PairedTransformOutput = _PairedTransformOutput
    comptime Prediction = Matrix
    comptime SampleWeight = Matrix

    var n_components: Int
    var scale: Bool
    var algorithm: String
    var max_iter: Int
    var tol: Float64
    var copy_input: Bool

    var x_weights_: Matrix
    """(n_features, n_components) left singular vectors per component."""
    var y_weights_: Matrix
    """(n_targets, n_components) right singular vectors per component."""
    var x_loadings_: Matrix
    var y_loadings_: Matrix
    var x_scores_: Matrix
    """Training X scores (sklearn: public on PLSRegression, `_x_scores` otherwise)."""
    var y_scores_: Matrix
    var x_rotations_: Matrix
    var y_rotations_: Matrix
    var coef_: Matrix
    """(n_targets, n_features); y ~ X @ coef_.T + intercept_."""
    var intercept_: Matrix
    var n_iter_: List[Int]
    """Power-method iterations per extracted component; empty for 'svd'."""
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var fit_warnings: List[FitWarning]
    """Warning categories and messages from the last successful fit."""

    var diagnostics_: List[String]
    """Legacy strings formatted as 'category: message'."""
    var _x_mean: Matrix
    var _y_mean: Matrix
    var _x_std: Matrix
    var _y_std: Matrix
    var _predict_1d: Bool
    var _fitted: Bool
    var _table_output: Bool
    var _score_request: SampleWeightRequest
    var _transform_request: MetadataRequest["copy"]
    var _predict_request: MetadataRequest["copy"]

    def __init__(
        out self,
        n_components: Int = 2,
        *,
        scale: Bool = True,
        max_iter: Int = 500,
        tol: Float64 = 1e-06,
        copy: Bool = True,
    ) raises where Self.flavor != _CANONICAL:
        """PLSRegression / CCA constructor (scikit-learn defaults)."""
        self = Self(
            params=PLSParams(n_components, scale, "nipals", max_iter, tol, copy)
        )

    def __init__(
        out self,
        n_components: Int = 2,
        *,
        scale: Bool = True,
        algorithm: String = "nipals",
        max_iter: Int = 500,
        tol: Float64 = 1e-06,
        copy: Bool = True,
    ) raises where Self.flavor == _CANONICAL:
        """PLSCanonical constructor; algorithm is 'nipals' or 'svd'."""
        self = Self(
            params=PLSParams(n_components, scale, algorithm, max_iter, tol, copy)
        )

    def __init__(out self, *, params: PLSParams) raises:
        """Construct from a typed parameter record (used by clone)."""
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.float64
        ), "PLS estimators accept Float32 or Float64 inputs"
        self.n_components = params.n_components
        self.scale = params.scale
        self.algorithm = params.algorithm
        self.max_iter = params.max_iter
        self.tol = params.tol
        self.copy_input = params.copy_input
        self.x_weights_ = _matrix(0, 0)
        self.y_weights_ = _matrix(0, 0)
        self.x_loadings_ = _matrix(0, 0)
        self.y_loadings_ = _matrix(0, 0)
        self.x_scores_ = _matrix(0, 0)
        self.y_scores_ = _matrix(0, 0)
        self.x_rotations_ = _matrix(0, 0)
        self.y_rotations_ = _matrix(0, 0)
        self.coef_ = _matrix(0, 0)
        self.intercept_ = _vector(0)
        self.n_iter_ = List[Int]()
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.diagnostics_ = List[String]()
        self.fit_warnings = List[FitWarning]()
        self._x_mean = _vector(0)
        self._y_mean = _vector(0)
        self._x_std = _vector(0)
        self._y_std = _vector(0)
        self._predict_1d = False
        self._fitted = False
        self._table_output = False
        self._score_request = SampleWeightRequest()
        self._transform_request = MetadataRequest["copy"]()
        self._predict_request = MetadataRequest["copy"]()
        self._check_algorithm_parameter(params.algorithm)

    @staticmethod
    def name() -> String:
        """scikit-learn class name, used in messages and feature names."""
        comptime if Self.flavor == _REGRESSION:
            return "PLSRegression"
        elif Self.flavor == _CANONICAL:
            return "PLSCanonical"
        else:
            return "CCA"

    @staticmethod
    def _deflation_mode() -> String:
        comptime if Self.flavor == _REGRESSION:
            return "regression"
        else:
            return "canonical"

    @staticmethod
    def _mode() -> String:
        comptime if Self.flavor == _CCA:
            return "B"
        else:
            return "A"

    def _check_algorithm_parameter(self, algorithm: String) raises:
        comptime if Self.flavor != _CANONICAL:
            if algorithm != "nipals":
                raise Error(
                    "ValueError: Invalid parameter 'algorithm' for estimator "
                    + Self.name()
                    + "; only PLSCanonical accepts it."
                )

    # -- parameters and cloning ------------------------------------------

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return PLSParams(
            self.n_components,
            self.scale,
            self.algorithm,
            self.max_iter,
            self.tol,
            self.copy_input,
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params
    ) raises -> ref[self] Self:
        self._check_algorithm_parameter(params.algorithm)
        self.n_components = params.n_components
        self.scale = params.scale
        self.algorithm = params.algorithm
        self.max_iter = params.max_iter
        self.tol = params.tol
        self.copy_input = params.copy_input
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        n_components: Optional[Int] = None,
        scale: Optional[Bool] = None,
        algorithm: Optional[String] = None,
        max_iter: Optional[Int] = None,
        tol: Optional[Float64] = None,
        copy: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        """Update only the supplied parameters (validated at fit, as sklearn)."""
        var params = self.get_params()
        if n_components:
            params.n_components = n_components.value()
        if scale:
            params.scale = scale.value()
        if algorithm:
            params.algorithm = algorithm.value()
        if max_iter:
            params.max_iter = max_iter.value()
        if tol:
            params.tol = tol.value()
        if copy:
            params.copy_input = copy.value()
        _ = self.set_params(params)
        return self

    def set_score_request[origin: MutOrigin](
        ref[origin] self,
        *,
        sample_weight: SampleWeightUpdate = SampleWeightUpdate(),
    ) raises -> ref[self] Self:
        """Configure how a parent supplies sample weights to score."""
        self._score_request.set(sample_weight)
        return self

    def get_metadata_routing(self) -> FitScoreMetadataRequest:
        return FitScoreMetadataRequest(
            fit=SampleWeightRequest(), score=self._score_request.copy()
        )

    def set_transform_request[origin: MutOrigin](
        ref[origin] self,
        *,
        copy: MetadataRequestUpdate = MetadataRequestUpdate(),
    ) raises -> ref[self] Self:
        """Configure how a parent supplies copy metadata to transform."""
        self._transform_request.set(copy)
        return self

    def set_predict_request[origin: MutOrigin](
        ref[origin] self,
        *,
        copy: MetadataRequestUpdate = MetadataRequestUpdate(),
    ) raises -> ref[self] Self:
        """Configure how a parent supplies copy metadata to predict."""
        self._predict_request.set(copy)
        return self

    def get_transform_request(self) -> MetadataRequest["copy"]:
        """Return an independently owned snapshot of the transform request."""
        return self._transform_request.copy()

    def get_predict_request(self) -> MetadataRequest["copy"]:
        """Return an independently owned snapshot of the predict request."""
        return self._predict_request.copy()

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the native container returned by the runtime projection methods."""
        if transform:
            self._table_output = _check_table_output(transform.value())
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(params=self.get_params())
        cloned._score_request = self._score_request.copy()
        cloned._transform_request = self._transform_request.copy()
        cloned._predict_request = self._predict_request.copy()
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def _validate_params(self) raises:
        check_positive_int(self.n_components, "n_components", Self.name())
        check_positive_int(self.max_iter, "max_iter", Self.name())
        if isnan(self.tol) or self.tol < 0:
            raise Error(
                "InvalidParameterError: The 'tol' parameter of "
                + Self.name()
                + " must be a float in the range [0.0, inf). Got "
                + String(self.tol)
                + " instead."
            )
        if self.algorithm != "nipals" and self.algorithm != "svd":
            raise Error(
                "InvalidParameterError: The 'algorithm' parameter of "
                + Self.name()
                + " must be a str among {'nipals', 'svd'}. Got '"
                + self.algorithm
                + "' instead."
            )
        self._check_algorithm_parameter(self.algorithm)

    def _options(self) -> KernelOptions:
        return KernelOptions(
            mode=Self._mode(),
            deflation_mode=Self._deflation_mode(),
            algorithm=self.algorithm,
            max_iter=self.max_iter,
            tol=self.tol,
        )

    # -- fit ---------------------------------------------------------------

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target
    ) raises -> ref[self] Self:
        """Fit on copies of X and y; the caller's arrays are never modified.

        y may be (n,) or (n,q). For copy=False mutation use `fit_inplace`.
        """
        return self.fit[Self.dtype](X, y)

    def fit[y_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: NDArray[y_dtype],
    ) raises -> ref[self] Self:
        """Fit dense blocks with independently typed Float32 or Float64 input."""
        self._validate_params()
        check_consistent_length(X.shape[0], y.shape[0])
        check_matrix(X, "X", Self.name(), 2)
        self._fit_checked_features(X, y)
        return self

    def _fit_checked_features[y_dtype: DType](
        mut self, X: Self.Input, y: NDArray[y_dtype],
    ) raises:
        self._check_fit_target(X, y)
        var xk = compact_float64(X)
        var yk = as_target_matrix(compact_float64(y))
        self._fit_workspace(xk, yk, y.ndim == 1)

    def fit[
        y_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: ColumnTable[Self.dtype],
        ref[y_origin] y: NDArray[y_dtype],
    ) raises -> ref[self] Self:
        """Fit a named numeric matrix and retain an owned list of its names."""
        _ = self._fit_named(X, y)
        return self

    def fit[y_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> ref[self] Self:
        """Fit with target columns in table order."""
        _ = self._fit_named_target(X, y)
        return self

    def fit[y_dtype: DType, origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> ref[self] Self:
        """Fit with target columns in table order."""
        _ = self._fit_named_target(X, y)
        return self

    def _fit_named[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype],
    ) raises -> Self.Input:
        self._validate_params()
        check_consistent_length(X.rows(), y.shape[0])
        var values = X._numeric_input()
        check_matrix(values, "X", Self.name(), 2)
        var names = X.schema().names.copy()
        self._fit_checked_features(values, y)
        self.feature_names_in_ = names^
        return values^

    def _fit_named_target[y_dtype: DType](
        mut self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> NDArray[y_dtype]:
        self._validate_params()
        check_consistent_length(X.shape[0], y.rows())
        check_matrix(X, "X", Self.name(), 2)
        var target = y._numeric_input()
        self._fit_checked_features(X, target)
        return target^

    def _fit_named_target[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> Tuple[Self.Input, NDArray[y_dtype]]:
        self._validate_params()
        check_consistent_length(X.rows(), y.rows())
        var values = X._numeric_input()
        check_matrix(values, "X", Self.name(), 2)
        var target = y._numeric_input()
        var names = X.schema().names.copy()
        self._fit_checked_features(values, target)
        self.feature_names_in_ = names^
        return (values^, target^)

    def fit_inplace[y_dtype: DType, origin: MutOrigin](
        ref[origin] self, mut X: Self.Input, mut y: NDArray[y_dtype]
    ) raises -> ref[self] Self:
        """scikit-learn `fit` honouring `copy`.

        With copy=False, each Float64 block receives its centered, scaled and
        deflated workspace. Float32 blocks retain their original values.
        """
        self._validate_params()
        check_consistent_length(X.shape[0], y.shape[0])
        check_matrix(X, "X", Self.name(), 2)
        self._fit_inplace_checked_features(X, y)
        return self

    def _fit_inplace_checked_features[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: NDArray[y_dtype],
    ) raises:
        self._check_fit_target(X, y)
        var xk = compact_float64(X)
        var yk = as_target_matrix(compact_float64(y))
        self._fit_workspace(xk, yk, y.ndim == 1)
        if not self.copy_input:
            write_back_float64(X, xk)
            comptime if y_dtype == DType.float64:
                write_back_float64(y, yk)

    def fit_inplace[y_dtype: DType, origin: MutOrigin](
        ref[origin] self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype]
    ) raises -> ref[self] Self:
        """Fit a named table, honoring copy with writable matrix storage."""
        self._validate_params()
        check_consistent_length(X.rows(), y.shape[0])
        var values = _mutable_table_workspace(X)
        check_matrix(values, "X", Self.name(), 2)
        var names = X.schema().names.copy()
        self._fit_inplace_checked_features(values, y)
        self.feature_names_in_ = names^
        return self

    def fit_inplace[y_dtype: DType, origin: MutOrigin](
        ref[origin] self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> ref[self] Self:
        """Fit with a writable matrix-backed target or a gathered target workspace."""
        self._validate_params()
        check_consistent_length(X.shape[0], y.rows())
        check_matrix(X, "X", Self.name(), 2)
        var target = _mutable_table_workspace(y)
        self._fit_inplace_checked_features(X, target)
        return self

    def fit_inplace[y_dtype: DType, origin: MutOrigin](
        ref[origin] self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> ref[self] Self:
        """Fit with a writable matrix-backed target or a gathered target workspace."""
        self._validate_params()
        check_consistent_length(X.rows(), y.rows())
        var values = _mutable_table_workspace(X)
        check_matrix(values, "X", Self.name(), 2)
        var target = _mutable_table_workspace(y)
        var names = X.schema().names.copy()
        self._fit_inplace_checked_features(values, target)
        self.feature_names_in_ = names^
        return self

    def _check_fit_target[y_dtype: DType](self, X: Self.Input, y: NDArray[y_dtype]) raises:
        check_target(y, Self.name())
        var n = X.shape[0]
        var p = X.shape[1]
        var q = 1 if y.ndim == 1 else y.shape[1]
        var bound = min(n, p) if Self.flavor == _REGRESSION else min(n, min(p, q))
        check_n_components_bound(self.n_components, bound)

    def _fit_workspace(mut self, mut xk: Matrix, mut yk: Matrix, was_1d: Bool) raises:
        var result = fit_two_block(
            xk, yk, self.n_components, self.scale, self._options()
        )
        # Commit only after the whole fit succeeded.
        self.x_weights_ = result.x_weights.copy()
        self.y_weights_ = result.y_weights.copy()
        self.x_loadings_ = result.x_loadings.copy()
        self.y_loadings_ = result.y_loadings.copy()
        self.x_scores_ = result.x_scores.copy()
        self.y_scores_ = result.y_scores.copy()
        self.x_rotations_ = result.x_rotations.copy()
        self.y_rotations_ = result.y_rotations.copy()
        self.coef_ = result.coef.copy()
        self.intercept_ = result.scaling.y_mean.copy()
        self._x_mean = result.scaling.x_mean.copy()
        self._y_mean = result.scaling.y_mean.copy()
        self._x_std = result.scaling.x_std.copy()
        self._y_std = result.scaling.y_std.copy()
        self.n_iter_ = result.n_iter.copy()
        self.fit_warnings = result.warnings.copy()
        self.diagnostics_ = List[String](capacity=len(self.fit_warnings))
        for warning in self.fit_warnings:
            self.diagnostics_.append(warning.category + ": " + warning.message)
        self.n_features_in_ = xk.shape[1]
        self.feature_names_in_ = None
        self._predict_1d = was_1d
        self._fitted = True

    # -- inference ---------------------------------------------------------

    def _check_inference_input(self, X: Self.Input) raises:
        if not self._fitted:
            raise not_fitted_error(Self.name())
        check_matrix(X, "X", Self.name(), 1)
        check_n_features(X.shape[1], self.n_features_in_, Self.name())

    def _normalized_y[y_dtype: DType, //, broadcast_single_target: Bool = False](
        self, y: NDArray[y_dtype],
    ) raises -> NDArray[y_dtype]:
        check_target(y, Self.name())
        var y2 = y.reshape(Shape(y.shape[0], 1)) if y.ndim == 1 else y.copy()
        comptime if broadcast_single_target:
            if self._y_mean.shape[0] == 1 and y2.shape[1] > 1:
                # NumPy can normalize a wider writable y with singleton
                # statistics even though the subsequent dot product fails.
                var width = Shape(y2.shape[1])
                var mean = nm.broadcast_to(self._y_mean, width)
                var std = nm.broadcast_to(self._y_std, width)
                return normalized(y2, mean, std, True)
        self._check_transform_target_width(y2.shape[1])
        return normalized(y2, self._y_mean, self._y_std, True)

    def _check_transform_target_width(self, width: Int) raises:
        if width != self._y_mean.shape[0]:
            raise Error(
                "ValueError: y has "
                + String(width)
                + " targets, but "
                + Self.name()
                + " was fitted with "
                + String(self._y_mean.shape[0])
            )

    def _check_named_input(self, X: ColumnTable[Self.dtype]) raises:
        _ = self.get_n_features_in()
        check_named_input(X, self.feature_names_in_)

    def _named_workspace(self, mut X: ColumnTable[Self.dtype]) raises -> Self.Input:
        """Share writable matrix storage, or gather individually stored columns."""
        self._check_named_input(X)
        return _mutable_table_workspace(X)

    def as_table_transformer(var self) -> TableProjection[Self]:
        """Move this estimator into a pipeline step with labeled X output."""
        return TableProjection(self^)

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        return _selected_output(self, self._table_output, self.transform(X))

    def transform_output[y_dtype: DType](
        self, X: Self.Input, y: NDArray[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y))

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        """Fit with y and return the selected X projection for a typed parent."""
        if not y:
            raise Error("ValueError: " + Self.name() + ".fit_transform_output requires y")
        _ = self.fit(X, y.value())
        return self.transform_output(X)

    def fit_transform_output[y_dtype: DType](
        mut self, X: Self.Input, y: NDArray[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_output_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: NDArray[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def transform_output(
        self, mut X: Self.Input, *, copy: Optional[Bool],
    ) raises -> Self.TransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, copy=copy))

    def transform_output[y_dtype: DType](
        self, mut X: Self.Input, mut y: NDArray[y_dtype], *, copy: Optional[Bool],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y, copy=copy))

    def transform_output(self, X: ColumnTable[Self.dtype]) raises -> Self.TransformOutput:
        return _selected_output(self, self._table_output, self.transform(X))

    def transform_output[y_dtype: DType](
        self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y))

    def fit_transform_output(
        mut self, X: ColumnTable[Self.dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        """Fit named features and return only the selected X projection."""
        if not y:
            raise Error("ValueError: " + Self.name() + ".fit_transform_output requires y")
        var values = self._fit_named(X, y.value())
        return self.transform_output(values)

    def fit_transform_output[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_output_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def transform_output(
        self, mut X: ColumnTable[Self.dtype], *, copy: Optional[Bool],
    ) raises -> Self.TransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, copy=copy))

    def transform_output[y_dtype: DType](
        self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype], *, copy: Optional[Bool],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y, copy=copy))

    def fit_transform_output[y_dtype: DType](
        mut self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_output[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_output_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_output_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        var scores = self.fit_transform_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def transform_output[y_dtype: DType](
        self, X: Self.Input,
        y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y))

    def transform_output[y_dtype: DType](
        self, X: ColumnTable[Self.dtype],
        y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y))

    def transform_output[y_dtype: DType](
        self, mut X: Self.Input,
        mut y: ColumnTable[y_dtype], *, copy: Optional[Bool],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y, copy=copy))

    def transform_output[y_dtype: DType](
        self, mut X: ColumnTable[Self.dtype],
        mut y: ColumnTable[y_dtype], *, copy: Optional[Bool],
    ) raises -> Self.PairedTransformOutput:
        return _selected_output(self, self._table_output, self.transform(X, y, copy=copy))

    def transform_table(self, X: Self.Input) raises -> ColumnTable[DType.float64]:
        """Transform X and label the projected columns with component names."""
        return ColumnTable(self.transform(X), self.get_feature_names_out())

    def transform_table(
        self, mut X: Self.Input, *, copy: Optional[Bool]
    ) raises -> Self.LabeledOutput:
        """Return labeled X scores with the requested input copy behavior."""
        return ColumnTable(self.transform(X, copy=copy), self.get_feature_names_out())

    def transform_table(self, X: ColumnTable[Self.dtype]) raises -> ColumnTable[DType.float64]:
        return ColumnTable(self.transform(X), self.get_feature_names_out())

    def transform_table(
        self, mut X: ColumnTable[Self.dtype], *, copy: Optional[Bool]
    ) raises -> Self.LabeledOutput:
        return ColumnTable(self.transform(X, copy=copy), self.get_feature_names_out())

    def transform_table[y_dtype: DType](self, X: Self.Input, y: NDArray[y_dtype]) raises -> PairedTableScores:
        """Return labeled X scores and dense Y scores."""
        return _as_table_scores(self.transform(X, y), self.get_feature_names_out())

    def transform_table[y_dtype: DType](
        self, mut X: Self.Input, mut y: NDArray[y_dtype], *, copy: Optional[Bool]
    ) raises -> PairedTableScores:
        """Return paired scores, labeling X and honoring the copy flag for both inputs."""
        return _as_table_scores(
            self.transform(X, y, copy=copy), self.get_feature_names_out()
        )

    def transform_table[y_dtype: DType](
        self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype]
    ) raises -> PairedTableScores:
        return _as_table_scores(self.transform(X, y), self.get_feature_names_out())

    def transform_table[y_dtype: DType](
        self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype], *, copy: Optional[Bool]
    ) raises -> PairedTableScores:
        return _as_table_scores(self.transform(X, y, copy=copy), self.get_feature_names_out())

    def transform_table[y_dtype: DType](
        self, X: Self.Input,
        y: ColumnTable[y_dtype],
    ) raises -> PairedTableScores:
        return _as_table_scores(self.transform(X, y), self.get_feature_names_out())

    def transform_table[y_dtype: DType](
        self, X: ColumnTable[Self.dtype],
        y: ColumnTable[y_dtype],
    ) raises -> PairedTableScores:
        return _as_table_scores(self.transform(X, y), self.get_feature_names_out())

    def transform_table[y_dtype: DType](
        self, mut X: Self.Input,
        mut y: ColumnTable[y_dtype], *, copy: Optional[Bool],
    ) raises -> PairedTableScores:
        return _as_table_scores(self.transform(X, y, copy=copy), self.get_feature_names_out())

    def transform_table[y_dtype: DType](
        self, mut X: ColumnTable[Self.dtype],
        mut y: ColumnTable[y_dtype], *, copy: Optional[Bool],
    ) raises -> PairedTableScores:
        return _as_table_scores(self.transform(X, y, copy=copy), self.get_feature_names_out())

    def fit_transform_table[y_dtype: DType](mut self, X: Self.Input, y: NDArray[y_dtype]) raises -> PairedTableScores:
        """Fit both blocks and return labeled X scores and dense Y scores."""
        return _as_table_scores(self.fit_transform(X, y), self.get_feature_names_out())

    def fit_transform_table_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: NDArray[y_dtype]
    ) raises -> PairedTableScores:
        """Honor the configured copy flag during fit and label the resulting X scores."""
        return _as_table_scores(self.fit_transform_inplace(X, y), self.get_feature_names_out())

    def fit_transform_table_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype]
    ) raises -> PairedTableScores:
        return _as_table_scores(self.fit_transform_inplace(X, y), self.get_feature_names_out())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None
    ) raises -> Self.LabeledOutput:
        """Fit with y and return the labeled X projection for a typed parent."""
        if not y:
            raise Error("ValueError: " + Self.name() + ".fit_transform_table requires y")
        _ = self.fit(X, y.value())
        return self.transform_table(X)

    def fit_transform_table[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype]
    ) raises -> PairedTableScores:
        return _as_table_scores(self.fit_transform(X, y), self.get_feature_names_out())

    def fit_transform_table[y_dtype: DType](
        mut self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> PairedTableScores:
        return _as_table_scores(
            self.fit_transform(X, y), self.get_feature_names_out()
        )

    def fit_transform_table[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> PairedTableScores:
        return _as_table_scores(
            self.fit_transform(X, y), self.get_feature_names_out()
        )

    def fit_transform_table_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> PairedTableScores:
        return _as_table_scores(
            self.fit_transform_inplace(X, y), self.get_feature_names_out()
        )

    def fit_transform_table_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> PairedTableScores:
        return _as_table_scores(
            self.fit_transform_inplace(X, y), self.get_feature_names_out()
        )

    def fit_transform_table(
        mut self, X: ColumnTable[Self.dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        """Fit named features and return only the labeled X projection."""
        if not y:
            raise Error("ValueError: " + Self.name() + ".fit_transform_table requires y")
        var values = self._fit_named(X, y.value())
        return self.transform_table(values)

    def transform(self, X: ColumnTable[Self.dtype]) raises -> Self.Transformed:
        self._check_named_input(X)
        return self.transform(X._numeric_input())

    def transform[y_dtype: DType](
        self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype]
    ) raises -> Self.PairedTransform:
        self._check_named_input(X)
        return self.transform(X._numeric_input(), y)

    def transform(
        self, mut X: ColumnTable[Self.dtype], *, copy: Optional[Bool]
    ) raises -> Self.Transformed:
        if copy.or_else(True):
            return self.transform(X)
        var values = self._named_workspace(X)
        return self.transform_inplace(values)

    def transform[y_dtype: DType](
        self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype], *, copy: Optional[Bool]
    ) raises -> Self.PairedTransform:
        if copy.or_else(True):
            return self.transform(X, y)
        var values = self._named_workspace(X)
        return self.transform_inplace(values, y)

    def transform[y_dtype: DType](
        self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        """Use the target columns in table order."""
        var x_scores = self.transform(X)
        var y_scores = self._transform_target(y._numeric_input())
        return PairedScores(x_scores^, y_scores^)

    def transform[y_dtype: DType](
        self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        """Use the target columns in table order."""
        self._check_named_input(X)
        return self.transform(X._numeric_input(), y)

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        """x_scores = ((X - x_mean) / x_std) @ x_rotations_, shape (n, k)."""
        self._check_inference_input(X)
        var xr = normalized(X, self._x_mean, self._x_std, True)
        return compact_float64(xr) @ self.x_rotations_

    def transform(self, X: Self.Input, y: Self.Target) raises -> Self.PairedTransform:
        return self.transform[Self.dtype](X, y)

    def transform[y_dtype: DType](
        self, X: Self.Input, y: NDArray[y_dtype],
    ) raises -> Self.PairedTransform:
        """Project each block independently, preserving its row count."""
        var x_scores = self.transform(X)
        return PairedScores(x_scores^, self._transform_target(y))

    def _transform_target[y_dtype: DType](self, y: NDArray[y_dtype]) raises -> Matrix:
        var yr = self._normalized_y(y)
        return compact_float64(yr) @ self.y_rotations_

    def transform(
        self, mut X: Self.Input, *, copy: Optional[Bool]
    ) raises -> Self.Transformed:
        """Project X, normalizing it in place only when copy is False."""
        if copy.or_else(True):
            return self.transform(X)
        return self.transform_inplace(X)

    def transform[y_dtype: DType](
        self, mut X: Self.Input, mut y: NDArray[y_dtype], *, copy: Optional[Bool]
    ) raises -> Self.PairedTransform:
        """Project both blocks with the requested input copy behavior."""
        if copy.or_else(True):
            return self.transform(X, y)
        return self.transform_inplace(X, y)

    def transform_inplace(self, mut X: Self.Input) raises -> Self.Transformed:
        """transform(X, copy=False): X is normalized in place (input dtype)."""
        self._check_inference_input(X)
        var xr = normalized(X, self._x_mean, self._x_std, True)
        write_back(X, xr)
        return compact_float64(xr) @ self.x_rotations_

    def transform_inplace[y_dtype: DType](
        self, mut X: Self.Input, mut y: NDArray[y_dtype]
    ) raises -> Self.PairedTransform:
        """transform(X, y, copy=False): X and y are normalized in place."""
        var x_scores = self.transform_inplace(X)
        return PairedScores(x_scores^, self._transform_target_inplace(y))

    def _transform_target_inplace[y_dtype: DType](self, mut y: NDArray[y_dtype]) raises -> Matrix:
        var yr = self._normalized_y[broadcast_single_target=True](y)
        write_back(y, yr)
        self._check_transform_target_width(yr.shape[1])
        return compact_float64(yr) @ self.y_rotations_

    def transform[y_dtype: DType](
        self, mut X: Self.Input, mut y: ColumnTable[y_dtype], *, copy: Optional[Bool],
    ) raises -> Self.PairedTransform:
        if copy.or_else(True):
            return self.transform(X, y)
        return self.transform_inplace(X, y)

    def transform[y_dtype: DType](
        self, mut X: ColumnTable[Self.dtype],
        mut y: ColumnTable[y_dtype], *, copy: Optional[Bool],
    ) raises -> Self.PairedTransform:
        if copy.or_else(True):
            return self.transform(X, y)
        return self.transform_inplace(X, y)

    def transform_inplace[y_dtype: DType](
        self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        """Project both blocks and normalize matrix-backed targets in place."""
        var x_scores = self.transform_inplace(X)
        var target_values = _mutable_table_workspace(y)
        return PairedScores(x_scores^, self._transform_target_inplace(target_values))

    def transform_inplace[y_dtype: DType](
        self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        """Normalize matrix-backed tables in place and gather mixed columns."""
        var feature_values = self._named_workspace(X)
        return self.transform_inplace(feature_values, y)

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        """Fit with y and return only the dense X scores."""
        if not y:
            raise Error("ValueError: " + Self.name() + ".fit_transform requires y")
        _ = self.fit(X, y.value())
        return self.transform(X)

    def fit_transform(
        mut self, X: ColumnTable[Self.dtype], y: Optional[Self.Target] = None,
    ) raises -> Self.Transformed:
        """Fit named features with y and return only the dense X scores."""
        if not y:
            raise Error("ValueError: " + Self.name() + ".fit_transform requires y")
        var values = self._fit_named(X, y.value())
        return self.transform(values)

    def fit_transform[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype]
    ) raises -> Self.PairedTransform:
        var values = self._fit_named(X, y)
        return self.transform(values, y)

    def fit_transform[y_dtype: DType](mut self, X: Self.Input, y: NDArray[y_dtype]) raises -> Self.PairedTransform:
        """fit(X, y) followed by the paired transform(X, y)."""
        _ = self.fit(X, y)
        return self.transform(X, y)

    def fit_transform[y_dtype: DType](
        mut self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        """Use the target columns in table order."""
        var target = self._fit_named_target(X, y)
        return self.transform(X, target)

    def fit_transform[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        """Use the target columns in table order."""
        var blocks = self._fit_named_target(X, y)
        return self.transform(blocks[0], blocks[1])

    def fit_transform_x[y_dtype: DType](
        mut self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> Self.Transformed:
        """Fit with a named target and return only the dense X scores."""
        _ = self.fit(X, y)
        return self.transform(X)

    def fit_transform_x[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> Self.Transformed:
        """Fit both named blocks and return only the dense X scores."""
        var blocks = self._fit_named_target(X, y)
        return self.transform(blocks[0])

    def fit_transform_x_table[y_dtype: DType](
        mut self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> Self.LabeledOutput:
        var scores = self.fit_transform_x(X, y)
        return ColumnTable(scores, self.get_feature_names_out())

    def fit_transform_x_output[y_dtype: DType](
        mut self, X: Self.Input, y: ColumnTable[y_dtype],
    ) raises -> Self.TransformOutput:
        var scores = self.fit_transform_x(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_x_table[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> Self.LabeledOutput:
        var scores = self.fit_transform_x(X, y)
        return ColumnTable(scores, self.get_feature_names_out())

    def fit_transform_x_output[y_dtype: DType](
        mut self, X: ColumnTable[Self.dtype], y: ColumnTable[y_dtype],
    ) raises -> Self.TransformOutput:
        var scores = self.fit_transform_x(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_x_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> Self.Transformed:
        _ = self.fit_inplace(X, y)
        return self.transform(X)

    def fit_transform_x_table_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> Self.LabeledOutput:
        var scores = self.fit_transform_x_inplace(X, y)
        return ColumnTable(scores, self.get_feature_names_out())

    def fit_transform_x_output_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> Self.TransformOutput:
        var scores = self.fit_transform_x_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_x_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> Self.Transformed:
        _ = self.fit_inplace(X, y)
        return self.transform(X)

    def fit_transform_x_table_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> Self.LabeledOutput:
        var scores = self.fit_transform_x_inplace(X, y)
        return ColumnTable(scores, self.get_feature_names_out())

    def fit_transform_x_output_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> Self.TransformOutput:
        var scores = self.fit_transform_x_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_x_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: NDArray[y_dtype],
    ) raises -> Self.Transformed:
        """Honor the fit copy setting and project X after fitting both blocks."""
        _ = self.fit_inplace(X, y)
        return self.transform(X)

    def fit_transform_x_table_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: NDArray[y_dtype],
    ) raises -> Self.LabeledOutput:
        """Fit in place and return only the labeled X scores."""
        var scores = self.fit_transform_x_inplace(X, y)
        return ColumnTable(scores, self.get_feature_names_out())

    def fit_transform_x_output_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: NDArray[y_dtype],
    ) raises -> Self.TransformOutput:
        """Fit in place and return X scores in the selected output container."""
        var scores = self.fit_transform_x_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_x_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype],
    ) raises -> Self.Transformed:
        """Honor the fit copy setting and project X after fitting both blocks."""
        _ = self.fit_inplace(X, y)
        return self.transform(X)

    def fit_transform_x_table_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype],
    ) raises -> Self.LabeledOutput:
        """Fit in place and return only the labeled X scores."""
        var scores = self.fit_transform_x_inplace(X, y)
        return ColumnTable(scores, self.get_feature_names_out())

    def fit_transform_x_output_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype],
    ) raises -> Self.TransformOutput:
        """Fit in place and return X scores in the selected output container."""
        var scores = self.fit_transform_x_inplace(X, y)
        return _selected_output(self, self._table_output, scores^)

    def fit_transform_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        _ = self.fit_inplace(X, y)
        return self.transform(X, y)

    def fit_transform_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: ColumnTable[y_dtype],
    ) raises -> Self.PairedTransform:
        _ = self.fit_inplace(X, y)
        return self.transform(X, y)

    def fit_transform_inplace[y_dtype: DType](
        mut self, mut X: Self.Input, mut y: NDArray[y_dtype]
    ) raises -> Self.PairedTransform:
        """Honor copy during fit, then project the resulting X and y."""
        _ = self.fit_inplace(X, y)
        return self.transform(X, y)

    def fit_transform_inplace[y_dtype: DType](
        mut self, mut X: ColumnTable[Self.dtype], mut y: NDArray[y_dtype]
    ) raises -> Self.PairedTransform:
        _ = self.fit_inplace(X, y)
        return self.transform(X, y)

    def inverse_transform[
        d: DType
    ](self, X: NDArray[d]) raises -> Matrix:
        """X_scores @ x_loadings_.T * x_std + x_mean (exact only when k = p)."""
        if not self._fitted:
            raise not_fitted_error(Self.name())
        return self._reconstruct(X, self.x_loadings_, self._x_std, self._x_mean, "X")

    def inverse_transform[d: DType](self, X: ColumnTable[d]) raises -> Matrix:
        """Reconstruct X from a score table in its column order."""
        if not self._fitted:
            raise not_fitted_error(Self.name())
        return self._reconstruct(
            X._numeric_input(), self.x_loadings_, self._x_std, self._x_mean, "X"
        )

    def inverse_transform[
        d: DType, y_dtype: DType = d
    ](self, X: NDArray[d], y: NDArray[y_dtype]) raises -> PairedScores:
        """Paired reconstruction; returned record holds (X_original, y_original)."""
        var x_back = self.inverse_transform(X)
        var y_back = self._reconstruct(y, self.y_loadings_, self._y_std, self._y_mean, "y")
        return PairedScores(x_back^, y_back^)

    def inverse_transform[
        x_dtype: DType, y_dtype: DType
    ](self, X: ColumnTable[x_dtype], y: NDArray[y_dtype]) raises -> PairedScores:
        """Reconstruct both blocks from labeled X scores and dense y scores."""
        var x_back = self.inverse_transform(X)
        var y_back = self._reconstruct(y, self.y_loadings_, self._y_std, self._y_mean, "y")
        return PairedScores(x_back^, y_back^)

    def inverse_transform[
        x_dtype: DType, y_dtype: DType
    ](self, X: NDArray[x_dtype], y: ColumnTable[y_dtype]) raises -> PairedScores:
        """Reconstruct from dense X scores and labeled y scores."""
        var x_back = self.inverse_transform(X)
        var y_back = self._reconstruct(
            y._numeric_input(), self.y_loadings_, self._y_std, self._y_mean, "y"
        )
        return PairedScores(x_back^, y_back^)

    def inverse_transform[
        x_dtype: DType, y_dtype: DType
    ](self, X: ColumnTable[x_dtype], y: ColumnTable[y_dtype]) raises -> PairedScores:
        """Reconstruct from two labeled score blocks."""
        var x_back = self.inverse_transform(X)
        var y_back = self._reconstruct(
            y._numeric_input(), self.y_loadings_, self._y_std, self._y_mean, "y"
        )
        return PairedScores(x_back^, y_back^)

    def _reconstruct[
        d: DType
    ](self, scores: NDArray[d], loadings: Matrix, std: Matrix, mean: Matrix, name: String) raises -> Matrix:
        comptime assert d == DType.float32 or d == DType.float64
        check_matrix(scores, name, Self.name(), 1)
        if scores.shape[1] != loadings.shape[1]:
            raise Error(
                "ValueError: "
                + name
                + " has "
                + String(scores.shape[1])
                + " columns, but "
                + Self.name()
                + " has "
                + String(loadings.shape[1])
                + " components."
            )
        var out = compact_float64(scores) @ loadings.T()
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                _put(out, i, j, _at(out, i, j) * _vat(std, j) + _vat(mean, j))
        return out^

    def predict(self, X: ColumnTable[Self.dtype]) raises -> Self.Prediction:
        self._check_named_input(X)
        return self.predict(X._numeric_input())

    def predict(
        self, mut X: ColumnTable[Self.dtype], *, copy: Optional[Bool]
    ) raises -> Self.Prediction:
        if copy.or_else(True):
            return self.predict(X)
        var values = self._named_workspace(X)
        return self.predict_inplace(values)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        """(X - x_mean) @ coef_.T + intercept_; rank-1 after a 1-D-target fit."""
        self._check_inference_input(X)
        var centered = normalized(X, self._x_mean, self._x_std, False)
        return self._predict_centered(centered)

    def predict(
        self, mut X: Self.Input, *, copy: Optional[Bool]
    ) raises -> Self.Prediction:
        """Predict, centering X in place only when copy is False."""
        if copy.or_else(True):
            return self.predict(X)
        return self.predict_inplace(X)

    def predict_inplace(self, mut X: Self.Input) raises -> Self.Prediction:
        """predict(X, copy=False): X is centered in place (input dtype)."""
        self._check_inference_input(X)
        var centered = normalized(X, self._x_mean, self._x_std, False)
        write_back(X, centered)
        return self._predict_centered(centered)

    def _predict_centered(self, centered: NDArray[Self.dtype]) raises -> Matrix:
        var pred = compact_float64(centered) @ self.coef_.T()
        for i in range(pred.shape[0]):
            for t in range(pred.shape[1]):
                _put(pred, i, t, _at(pred, i, t) + _vat(self.intercept_, t))
        if self._predict_1d:
            return pred.reshape(Shape(pred.shape[0]))
        return pred^

    def score[y_dtype: DType](
        self,
        X: ColumnTable[Self.dtype],
        y: NDArray[y_dtype],
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        """Uniform-average R^2 of predict(X) against y (RegressorMixin.score)."""
        return self.score[Self.dtype](X, y, sample_weight)

    def score[y_dtype: DType](
        self,
        X: Self.Input,
        y: NDArray[y_dtype],
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)

    def score[y_dtype: DType](
        self,
        X: Self.Input,
        y: ColumnTable[y_dtype],
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        """Score against targets in table order."""
        return r2_score(y, self.predict(X), sample_weight)

    def score[y_dtype: DType](
        self,
        X: ColumnTable[Self.dtype],
        y: ColumnTable[y_dtype],
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        """Score against targets in table order."""
        return r2_score(y, self.predict(X), sample_weight)

    def score[y_dtype: DType](
        self,
        X: Self.Input,
        y: NDArray[y_dtype],
        sample_weight: NDArray[DType.float32],
    ) raises -> Float64:
        return _r2_score(y, self.predict(X), Optional(Pointer(to=sample_weight)))

    def score[y_dtype: DType](
        self,
        X: Self.Input,
        y: ColumnTable[y_dtype],
        sample_weight: NDArray[DType.float32],
    ) raises -> Float64:
        return _r2_score(y, self.predict(X), Optional(Pointer(to=sample_weight)))

    def score[y_dtype: DType](
        self,
        X: ColumnTable[Self.dtype],
        y: NDArray[y_dtype],
        sample_weight: NDArray[DType.float32],
    ) raises -> Float64:
        return _r2_score(y, self.predict(X), Optional(Pointer(to=sample_weight)))

    def score[y_dtype: DType](
        self,
        X: ColumnTable[Self.dtype],
        y: ColumnTable[y_dtype],
        sample_weight: NDArray[DType.float32],
    ) raises -> Float64:
        return _r2_score(y, self.predict(X), Optional(Pointer(to=sample_weight)))

    def get_n_features_in(self) raises -> Int:
        """scikit-learn's `n_features_in_` (InputFeatureCount); raises before fit."""
        if not self._fitted:
            raise not_fitted_error(Self.name())
        return self.n_features_in_

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None
    ) raises -> List[String]:
        """['<lowercase class name>0', ...] for each output component."""
        if not self._fitted:
            raise not_fitted_error(Self.name())
        return prefixed_feature_names(
            Self.name(), self.x_rotations_.shape[1], self.n_features_in_,
            input_features, self.feature_names_in_,
        )


comptime PLSRegression[dtype: DType = DType.float64] = _PLS[_REGRESSION, dtype]
"""PLS regression (PLS1/PLS2): mode A, regression deflation, NIPALS."""

comptime PLSCanonical[dtype: DType = DType.float64] = _PLS[_CANONICAL, dtype]
"""Canonical PLS: mode A, canonical deflation, 'nipals' or 'svd'."""

comptime CCA[dtype: DType = DType.float64] = _PLS[_CCA, dtype]
"""Canonical correlation analysis: mode B, canonical deflation, NIPALS."""
