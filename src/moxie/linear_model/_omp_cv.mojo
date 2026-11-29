# Adapted from sklearn/linear_model/_omp.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Cross-validated dense orthogonal matching pursuit."""

from max.algorithm import parallelize
from numojo import NDArray, Shape
from std.math import isfinite
from std.sys import num_logical_cores
from std.utils import Variant

from moxie.model_selection._indices import IndexArray, IndexSplit, SplitCursor
from moxie.model_selection._split import KFold, select_rows
from moxie.utils.validation import check_is_fitted

from ._base import LinearRegressor
from ._contracts import validate_xy
from ._linear_base import (
    canonical_coef,
    check_finite,
    check_predict_input,
    linear_decision,
    preprocess_data,
    public_prediction,
    r2_score,
    target_matrix,
)
from ._omp import orthogonal_mp
from ._omp_estimator import OrthogonalMatchingPursuit


struct OMPCV(Copyable, Movable):
    """OMP fold configuration: a fold count, KFold or explicit index pairs."""

    comptime _Pairs = List[Tuple[IndexArray, IndexArray]]
    var _value: Variant[Int, KFold, Self._Pairs]

    @implicit
    def __init__(out self, n_splits: Int):
        self._value = n_splits

    @implicit
    def __init__(out self, var splitter: KFold):
        self._value = splitter^

    @implicit
    def __init__(out self, splits: List[IndexSplit]) raises:
        var pairs = Self._Pairs()
        for i in range(len(splits)):
            ref split = splits[i]
            pairs.append((split.train.copy(), split.test.copy()))
        self._value = pairs^

    @staticmethod
    def from_cursor[C: SplitCursor & Deinitable](var cursor: C) raises -> Self:
        """Materialize folds from a native splitter with caller-supplied metadata."""
        return Self(_collect_splits(cursor^))

    def _splits(self, n_samples: Int) raises -> List[IndexSplit]:
        if self._value.isa[Self._Pairs]():
            var splits = List[IndexSplit]()
            for pair in self._value[Self._Pairs]:
                splits.append(IndexSplit(pair[0].copy(), pair[1].copy()))
            return splits^
        if self._value.isa[KFold]():
            return _collect_splits(self._value[KFold].split(n_samples))
        return _collect_splits(KFold(self._value[Int]).split(n_samples))


def _collect_splits[C: SplitCursor & Deinitable](var cursor: C) raises -> List[IndexSplit]:
    var splits = List[IndexSplit]()
    while True:
        var split = cursor.next()
        if not split:
            break
        splits.append(split.take())
    return splits^


@fieldwise_init
struct OrthogonalMatchingPursuitCVParams(Copyable, Movable):
    """Dense OMP CV constructor configuration."""

    var copy_input: Bool
    var fit_intercept: Bool
    var max_iter: Optional[Int]
    var cv: Optional[OMPCV]
    var n_jobs: Optional[Int]
    var verbose: Int


@fieldwise_init
struct _FoldResult(Copyable, Movable):
    var mse: List[Float64]
    var error: Optional[String]


def _fold_mse[dtype: DType](
    X: NDArray[dtype],
    y: NDArray[dtype],
    split: IndexSplit,
    fit_intercept: Bool,
    max_iter: Int,
) raises -> List[Float64]:
    if split.train.size == 0 or split.test.size == 0:
        raise Error("ValueError: OMP CV requires nonempty train and test folds")
    var train = preprocess_data(
        select_rows(X, split.train),
        select_rows(y, split.train),
        None,
        fit_intercept,
        owner="OrthogonalMatchingPursuitCV",
    )
    var result = orthogonal_mp(
        train.X, train.y, n_nonzero_coefs=max_iter, return_path=True
    )
    ref path = result.paths[0]
    var steps = path.shape[1]
    if steps == 0:
        raise Error("ValueError: OMP CV fold produced no nonempty active set")

    var test_X = select_rows(X, split.test)
    var test_y = select_rows(y, split.test)
    if fit_intercept:
        test_X = test_X - train.X_offset
        test_y = test_y - train.y_offset

    # The reference's direct path uses Float64 for the held-out product.
    var prediction = test_X.astype[DType.float64]() @ path.astype[DType.float64]()
    var mse = List[Float64](length=steps, fill=0.0)
    for row in range(test_y.shape[0]):
        var target = Float64(test_y.unsafe_get(row))
        for step in range(steps):
            var residual = prediction.unsafe_get(row * steps + step) - target
            mse[step] += residual * residual
    for step in range(steps):
        mse[step] /= Float64(test_y.shape[0])
    return mse^


struct OrthogonalMatchingPursuitCV[dtype: DType = DType.float64](
    Copyable, LinearRegressor
):
    """Select the OMP active-set size by mean held-out squared error."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = OrthogonalMatchingPursuitCVParams

    var _params: Self.Params
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var n_nonzero_coefs_: Int
    var n_iter_: Int
    var n_features_in_: Int

    def __init__(
        out self,
        *,
        copy: Bool = True,
        fit_intercept: Bool = True,
        max_iter: Optional[Int] = None,
        cv: Optional[OMPCV] = None,
        n_jobs: Optional[Int] = None,
        verbose: Int = 0,
    ) raises:
        comptime assert Self.dtype in (
            DType.float32, DType.float64
        ), "OrthogonalMatchingPursuitCV supports Float32 and Float64"
        self._params = Self.Params(copy, fit_intercept, max_iter, cv.copy(), n_jobs, verbose)
        self.coef_ = NDArray[Self.dtype](Shape(0))
        self.intercept_ = NDArray[Self.dtype](Shape(0))
        self.n_nonzero_coefs_ = 0
        self.n_iter_ = 0
        self.n_features_in_ = 0

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        copy: Optional[Bool] = None,
        fit_intercept: Optional[Bool] = None,
        max_iter: Optional[Int] = None,
        cv: Optional[OMPCV] = None,
        n_jobs: Optional[Int] = None,
        verbose: Optional[Int] = None,
    ) raises -> ref[self] Self:
        """Update supplied values. Use the record to reset optional settings."""
        self._params.copy_input = copy.or_else(self._params.copy_input)
        self._params.fit_intercept = fit_intercept.or_else(self._params.fit_intercept)
        if max_iter:
            self._params.max_iter = max_iter
        if cv:
            self._params.cv = cv.copy()
        if n_jobs:
            self._params.n_jobs = n_jobs
        self._params.verbose = verbose.or_else(self._params.verbose)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(
            copy=self._params.copy_input, fit_intercept=self._params.fit_intercept,
            max_iter=self._params.max_iter, cv=self._params.cv.copy(),
            n_jobs=self._params.n_jobs, verbose=self._params.verbose,
        )

    def __sklearn_is_fitted__(self) -> Bool:
        return self.n_features_in_ > 0

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target
    ) raises -> ref[self] Self:
        validate_xy(X, y)
        if X.shape[1] < 2 or (y.ndim == 2 and y.shape[1] != 1):
            raise Error("ValueError: OMP CV requires at least two features and one target")
        check_finite(X, "X", "OrthogonalMatchingPursuitCV")
        check_finite(y, "y", "OrthogonalMatchingPursuitCV")
        var max_iter = self._params.max_iter.or_else(0)
        if max_iter < 0 or max_iter > X.shape[1]:
            raise Error("ValueError: OMP CV max_iter must be between 0 and the feature count")
        if max_iter == 0:
            max_iter = min(max(X.shape[1] // 10, 5), X.shape[1])
        var jobs = self._params.n_jobs.or_else(1)
        if jobs == 0:
            raise Error("ValueError: n_jobs must be nonzero")
        if jobs < 0:
            jobs = max(1, num_logical_cores() + 1 + jobs)
        if self._params.verbose < 0:
            raise Error("ValueError: verbose must be nonnegative")

        var splits = (
            self._params.cv.value()._splits(X.shape[0])
            if self._params.cv
            else _collect_splits(KFold().split(X.shape[0]))
        )
        if len(splits) == 0:
            raise Error("ValueError: OMP CV requires at least one split")
        var targets = target_matrix(y)
        var fit_intercept = self._params.fit_intercept
        var workers = min(jobs, len(splits))
        var fold_results = List[_FoldResult](
            length=len(splits), fill=_FoldResult([], None)
        )
        if workers > 1:
            var slots = fold_results.unsafe_ptr()

            # Each worker owns one result slot. Fold reduction follows split order.
            def work(fold: Int) {X, targets, splits, fit_intercept, max_iter, slots}:
                try:
                    slots[unsafe_offset=fold].mse = _fold_mse(
                        X, targets, splits[fold], fit_intercept, max_iter
                    )
                except error:
                    slots[unsafe_offset=fold].error = String(error)

            parallelize(work, len(splits), workers)

        var mse = List[Float64](length=max_iter, fill=0.0)
        var common_steps = max_iter
        for fold in range(len(splits)):
            if workers == 1:
                fold_results[fold].mse = _fold_mse(
                    X, targets, splits[fold], fit_intercept, max_iter
                )
            ref result = fold_results[fold]
            if result.error:
                raise Error(result.error.value())
            common_steps = min(common_steps, len(result.mse))
            for step in range(common_steps):
                mse[step] += result.mse[step]
            if self._params.verbose > 0:
                print("OrthogonalMatchingPursuitCV fold", fold + 1, "of", len(splits))

        var best = 0
        for step in range(1, common_steps):
            if mse[step] < mse[best]:
                best = step
        if not isfinite(mse[best]):
            raise Error("ValueError: OMP CV could not compute finite held-out error")
        var model = OrthogonalMatchingPursuit[Self.dtype](
            n_nonzero_coefs=best + 1, fit_intercept=fit_intercept
        )
        _ = model.fit(X, targets)
        self.n_nonzero_coefs_ = best + 1
        self.n_iter_ = model.n_iter_[0]
        self.n_features_in_ = model.n_features_in_
        self.coef_ = model.coef_.copy()
        self.intercept_ = model.intercept_.copy()
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, "OrthogonalMatchingPursuitCV")
        return public_prediction(
            linear_decision(X, canonical_coef(self.coef_), self.intercept_), True
        )

    def score(
        self,
        X: Self.Input,
        y: Self.Target,
        sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)
