# Adapted from scikit-learn sklearn/cross_decomposition/_pls.py (PLSSVD) at
# 4358542a1bd39af2e7e1cbace8b9fed067473c5b; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense PLSSVD: one SVD of the centered/scaled cross-covariance X.T @ y.

Reuses `PLSEngine.center_scale` and `projection_weights`
(mojo-linalg economy SVD + u-based `svd_flip`); no NIPALS state, deflation,
rotations or prediction.
"""
import numojo as nm
from numojo import NDArray, Shape
from std.math import isnan
from moxie.base import (
    ConfigurableTransformOutput,
    FitTransformer,
    LabeledTransformer,
    UnsupervisedEstimator,
)
from moxie.utils.validation import (
    EstimatorClassName,
    FeatureNamesOut,
    FittedState,
    InputFeatureCount,
    check_consistent_length,
)
from moxie.compose._table import ColumnTable
from moxie.cross_decomposition._base import (
    CrossDecompositionTransformer,
    TableProjection,
    PairedTableScores,
    _PairedTransformOutput,
    _TransformOutput,
    _as_table_scores,
    _check_table_output,
    _selected_output,
    _mutable_table_workspace,
)
from moxie.cross_decomposition._contracts import Matrix, PairedScores
from moxie.cross_decomposition._pls import (
    PLSEngine,
    as_target_matrix,
    check_matrix,
    check_n_components_bound,
    check_positive_int,
    check_target,
    compact_float64,
    normalized,
    prefixed_feature_names,
    write_back_float64,
)


@fieldwise_init
struct PLSSVDParams(Copyable, Movable, Writable):
    """PLSSVD constructor configuration (`copy` is stored as `copy_input`)."""

    var n_components: Int
    var scale: Bool
    var copy_input: Bool


struct PLSSVD[dtype: DType = DType.float64](
    ConfigurableTransformOutput,
    Copyable,
    CrossDecompositionTransformer,
    EstimatorClassName,
    FeatureNamesOut,
    FitTransformer,
    InputFeatureCount,
    LabeledTransformer,
    Movable,
    UnsupervisedEstimator,
):
    """Partial Least Square SVD over NuMojo arrays of `dtype`.

    X is projected on the left and y on the right singular vectors of the
    cross-covariance. All fit and transform arithmetic is Float64; like
    scikit-learn, transform converts inputs to Float64 before centering.
    """

    comptime Params = PLSSVDParams
    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Transformed = Matrix
    comptime LabeledOutput = ColumnTable[DType.float64]
    comptime PairedTransform = PairedScores
    comptime TransformOutput = _TransformOutput
    comptime PairedTransformOutput = _PairedTransformOutput

    var n_components: Int
    var scale: Bool
    var copy_input: Bool
    var x_weights_: Matrix
    """(n_features, n_components) left singular vectors."""
    var y_weights_: Matrix
    """(n_targets, n_components) right singular vectors."""
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var _x_mean: Matrix
    var _y_mean: Matrix
    var _x_std: Matrix
    var _y_std: Matrix
    var _state: FittedState
    var _table_output: Bool

    def __init__(
        out self, n_components: Int = 2, *, scale: Bool = True, copy: Bool = True
    ) raises:
        """scikit-learn defaults: n_components=2, scale=True, copy=True."""
        self = Self(params=PLSSVDParams(n_components, scale, copy))

    def __init__(out self, *, params: PLSSVDParams) raises:
        """Construct from a typed parameter record (used by clone)."""
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.float64
        ), "PLSSVD accepts Float32 or Float64 inputs"
        self.n_components = params.n_components
        self.scale = params.scale
        self.copy_input = params.copy_input
        self.x_weights_ = nm.zeros[DType.float64](Shape(0, 0))
        self.y_weights_ = nm.zeros[DType.float64](Shape(0, 0))
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self._x_mean = nm.zeros[DType.float64](Shape(0))
        self._y_mean = nm.zeros[DType.float64](Shape(0))
        self._x_std = nm.zeros[DType.float64](Shape(0))
        self._y_std = nm.zeros[DType.float64](Shape(0))
        self._state = FittedState()
        self._table_output = False

    @staticmethod
    def name() -> String:
        return "PLSSVD"

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return PLSSVDParams(self.n_components, self.scale, self.copy_input)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params
    ) raises -> ref[self] Self:
        self.n_components = params.n_components
        self.scale = params.scale
        self.copy_input = params.copy_input
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        n_components: Optional[Int] = None,
        scale: Optional[Bool] = None,
        copy: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        """Update only the supplied parameters (validated at fit)."""
        if n_components:
            self.n_components = n_components.value()
        if scale:
            self.scale = scale.value()
        if copy:
            self.copy_input = copy.value()
        return self

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        """Select the native container returned by the runtime projection methods."""
        if transform:
            self._table_output = _check_table_output(transform.value())
        return self

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self(params=self.get_params())
        cloned._table_output = self._table_output
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._state.is_fitted()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target
    ) raises -> ref[self] Self:
        """Fit on copies; the caller's arrays are never modified."""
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
        self._fit_workspace(xk, yk)

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        """Accept the optional-target Pipeline contract while requiring y."""
        if not y:
            raise Error("ValueError: PLSSVD.fit requires y")
        _ = self.fit(X, y.value())
        return self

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
        self._record_feature_names(names^)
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
        self._record_feature_names(names^)
        return (values^, target^)

    def fit_inplace[y_dtype: DType, origin: MutOrigin](
        ref[origin] self, mut X: Self.Input, mut y: NDArray[y_dtype]
    ) raises -> ref[self] Self:
        """With copy=False, each Float64 block receives its centered and scaled
        workspace. Float32 blocks retain their original values."""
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
        self._fit_workspace(xk, yk)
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
        self._record_feature_names(names^)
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
        self._record_feature_names(names^)
        return self

    def _validate_params(self) raises:
        check_positive_int(self.n_components, "n_components", Self.name())

    def _check_fit_target[y_dtype: DType](self, X: Self.Input, y: NDArray[y_dtype]) raises:
        check_target(y, Self.name())
        var q = 1 if y.ndim == 1 else y.shape[1]
        check_n_components_bound(
            self.n_components, min(X.shape[0], min(X.shape[1], q))
        )

    def _fit_workspace(mut self, mut xk: Matrix, mut yk: Matrix) raises:
        var engine = PLSEngine()
        var scaling = engine.center_scale(xk, yk, self.scale)
        var weights = engine.projection_weights(xk, yk, self.n_components)
        self.x_weights_ = weights.x_weights.copy()
        self.y_weights_ = weights.y_weights.copy()
        self._x_mean = scaling.x_mean.copy()
        self._y_mean = scaling.y_mean.copy()
        self._x_std = scaling.x_std.copy()
        self._y_std = scaling.y_std.copy()
        self.n_features_in_ = xk.shape[1]
        self.feature_names_in_ = None
        self._state.record_fit(xk.shape[1])

    def _record_feature_names(mut self, var names: List[String]) raises:
        """Attach the fitted table's column names after a successful fit."""
        self._state.record_fit(self.n_features_in_, names.copy())
        self.feature_names_in_ = names^

    def _check_named_input(self, X: ColumnTable[Self.dtype]) raises:
        self._state.check_feature_names[Self](X.schema().names.copy())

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

    def transform_table(self, X: Self.Input) raises -> ColumnTable[DType.float64]:
        """Transform X and label the projected columns with component names."""
        return ColumnTable(self.transform(X), self.get_feature_names_out())

    def transform_table(self, X: ColumnTable[Self.dtype]) raises -> ColumnTable[DType.float64]:
        return ColumnTable(self.transform(X), self.get_feature_names_out())

    def transform_table[y_dtype: DType](self, X: Self.Input, y: NDArray[y_dtype]) raises -> PairedTableScores:
        """Return labeled X scores and dense Y scores."""
        return _as_table_scores(self.transform(X, y), self.get_feature_names_out())

    def transform_table[y_dtype: DType](
        self, X: ColumnTable[Self.dtype], y: NDArray[y_dtype]
    ) raises -> PairedTableScores:
        return _as_table_scores(self.transform(X, y), self.get_feature_names_out())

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
        """((X - x_mean) / x_std) @ x_weights_, shape (n, n_components)."""
        self._state.check_fitted[Self]()
        check_matrix(X, "X", Self.name(), 1)
        self._state.check_n_features[Self](X.shape[1])
        var xr = normalized(compact_float64(X), self._x_mean, self._x_std, divide=True)
        return xr @ self.x_weights_

    def transform(self, X: Self.Input, y: Self.Target) raises -> Self.PairedTransform:
        return self.transform[Self.dtype](X, y)

    def transform[y_dtype: DType](
        self, X: Self.Input, y: NDArray[y_dtype],
    ) raises -> Self.PairedTransform:
        """Paired scores, broadcasting a singleton y to the fitted target width."""
        var x_scores = self.transform(X)
        return PairedScores(x_scores^, self._transform_target(y))

    def _transform_target[y_dtype: DType](self, y: NDArray[y_dtype]) raises -> Matrix:
        check_target(y, Self.name())
        var y2 = as_target_matrix(compact_float64(y))
        var fitted_targets = self._y_mean.shape[0]
        if y2.shape[1] == 1 and fitted_targets > 1:
            y2 = nm.broadcast_to(y2, Shape(y2.shape[0], fitted_targets))
        elif y2.shape[1] != fitted_targets:
            raise Error(
                "ValueError: y has "
                + String(y2.shape[1])
                + " targets, but PLSSVD was fitted with "
                + String(fitted_targets)
            )
        var yr = normalized(y2, self._y_mean, self._y_std, divide=True)
        return yr @ self.y_weights_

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

    def get_n_features_in(self) raises -> Int:
        """scikit-learn's `n_features_in_` (InputFeatureCount); raises before fit."""
        self._state.check_fitted[Self]()
        return self.n_features_in_

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None
    ) raises -> List[String]:
        """['plssvd0', 'plssvd1', ...]."""
        _ = self._state.feature_names_in[Self](input_features, generate_names=False)
        return prefixed_feature_names(Self.name(), self.x_weights_.shape[1])
