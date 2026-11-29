# Adapted from scikit-learn sklearn/linear_model/_logistic.py;
# authors: scikit-learn developers. SPDX-License-Identifier: BSD-3-Clause
"""Dense cross-validated logistic regression."""

from max.algorithm import parallelize
from numojo import Item, NDArray, Shape, full, zeros
from std.math import isfinite
from std.sys import num_logical_cores
from std.utils import Variant

from moxie._dense import pow_float64
from moxie._feature_metadata import InputFeatureCount
from moxie._random import check_random_state
from moxie.base import NumericClassifierClasses, WeightedSupervisedEstimator
from moxie.metrics._brier import brier_score_loss, d2_brier_score
from moxie.metrics._clustering import adjusted_rand_score, fowlkes_mallows_score, rand_score
from moxie.metrics._clustering_information import (
    adjusted_mutual_info_score, completeness_score, homogeneity_score,
    mutual_info_score, normalized_mutual_info_score, v_measure_score,
)
from moxie.metrics._confusion import balanced_accuracy_score, class_likelihood_ratios, matthews_corrcoef
from moxie.metrics._log_loss import d2_log_loss_score, log_loss
from moxie.metrics._precision_recall import f1_score, jaccard_score, precision_score, recall_score
from moxie.metrics._ranking import average_precision_score, roc_auc_score, top_k_accuracy_score
from moxie.metrics._regression import (
    d2_absolute_error_score, explained_variance_score, max_error, mean_absolute_error,
    mean_absolute_percentage_error, mean_gamma_deviance, mean_poisson_deviance,
    mean_squared_error, mean_squared_log_error, median_absolute_error, r2_score,
    root_mean_squared_error, root_mean_squared_log_error,
)
from moxie.model_selection._indices import IndexArray, IndexSplit
from moxie.model_selection._split import select_rows

from ._base import ProbabilisticLinearClassifier
from ._linear_base import (
    check_finite, check_predict_input, compact_vector, linear_decision, public_prediction,
)
from ._linear_cv import LinearCV
from ._logistic import (
    LogisticRegression, _FittedCoefficients, _check_numeric_labels, _fit_weights,
    _log_probabilities, _probabilities,
)
from ._logistic_solver import logistic_sag_norm
from ._ridge_labels import ClassWeight, LabelEncoding, _label, accuracy, fit_labels
from ._sag import _SAGMemory


trait LogisticRegressionCVScorer(Copyable, Deinitable):
    """Read-only scorer for a fitted fold candidate or the fitted CV estimator."""

    def score[E: ProbabilisticLinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        ...


struct _NoCustomScorer(LogisticRegressionCVScorer, Copyable):
    def score[E: ProbabilisticLinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[NDArray[DType.float64]],
    ) raises -> Float64:
        raise Error("ValueError: no custom LogisticRegressionCV scorer configured")


struct LogisticRegressionCVParams[Scorer: LogisticRegressionCVScorer = _NoCustomScorer](
    Copyable, Movable,
):
    comptime CGrid = Variant[Int, List[Float64]]
    var Cs: Self.CGrid
    var cv: LinearCV
    var fit_intercept: Bool
    var tol: Float64
    var max_iter: Int
    var class_weight: Optional[ClassWeight]
    var n_jobs: Optional[Int]
    var refit: Bool
    var solver: String
    var l1_ratios: Optional[List[Float64]]
    var penalty: String
    var dual: Bool
    var intercept_scaling: Float64
    var random_state: Optional[Int]
    var scoring: Optional[String]
    var scorer: Optional[Self.Scorer]

    def __init__(
        out self, var Cs: Self.CGrid, var cv: LinearCV, fit_intercept: Bool,
        tol: Float64, max_iter: Int, var class_weight: Optional[ClassWeight],
        n_jobs: Optional[Int], refit: Bool, var solver: String,
        var l1_ratios: Optional[List[Float64]] = None, var penalty: String = "deprecated",
        dual: Bool = False, intercept_scaling: Float64 = 1.0, random_state: Optional[Int] = None,
        var scoring: Optional[String] = None, var scorer: Optional[Self.Scorer] = None,
    ):
        self.Cs = Cs^
        self.cv = cv^
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.max_iter = max_iter
        self.class_weight = class_weight^
        self.n_jobs = n_jobs
        self.refit = refit
        self.solver = solver^
        self.l1_ratios = l1_ratios^
        self.penalty = penalty^
        self.dual = dual
        self.intercept_scaling = intercept_scaling
        self.random_state = random_state
        self.scoring = scoring^
        self.scorer = scorer^

    def _scoring_name(self) raises -> String:
        if self.scorer:
            if self.scoring:
                raise Error("ValueError: provide either scoring or scorer to LogisticRegressionCV")
            return ""
        if self.scoring:
            ref name = self.scoring.value()
            if (
                name in ("accuracy", "balanced_accuracy", "matthews_corrcoef")
                or _is_ranking_scorer(name)
                or _is_probability_loss_scorer(name)
                or _is_unweighted_scorer(name)
                or _is_regression_scorer(name)
                or _averaged_label_metric(name)
            ):
                return name.copy()
            if name != "warn":
                raise Error(t"ValueError: unsupported LogisticRegressionCV scorer '{name}'")
        return "accuracy"

    def _grid(self) raises -> NDArray[DType.float64]:
        var count = self.Cs[Int] if self.Cs.isa[Int]() else len(self.Cs[List[Float64]])
        if count <= 0:
            raise Error("ValueError: Cs must provide at least one candidate")
        var grid = zeros[DType.float64](Shape(count))
        for i in range(count):
            var value: Float64
            if self.Cs.isa[Int]():
                value = pow_float64(10, -4 + Float64(i) * (8 / Float64(max(1, count - 1))))
            else:
                value = self.Cs[List[Float64]][i]
            if not (value > 0):
                raise Error("ValueError: all Cs must be positive")
            grid.unsafe_set(i, value)
        return grid^

    def _ratios(self) raises -> NDArray[DType.float64]:
        if self.penalty not in ("deprecated", "l1", "l2", "elasticnet"):
            raise Error("ValueError: LogisticRegressionCV penalty must be l1, l2, or elasticnet")
        var supports_elasticnet = self.solver in ("newton-cd", "newton-cd-gram", "saga")
        var liblinear = self.solver == "liblinear"
        var supports_l1 = supports_elasticnet or (liblinear and not self.dual)
        if self.penalty == "elasticnet" and not supports_elasticnet:
            raise Error("ValueError: selected LogisticRegressionCV solver does not support elastic net")
        if self.penalty == "l1" and not supports_l1:
            raise Error("ValueError: selected LogisticRegressionCV solver requires L2")
        if not self.l1_ratios:
            if self.penalty == "elasticnet":
                raise Error("ValueError: elasticnet requires l1_ratios")
            return full[DType.float64](Shape(1), self._solver_ratio(0))
        ref ratios = self.l1_ratios.value()
        if len(ratios) == 0:
            raise Error("ValueError: l1_ratios must provide at least one candidate")
        var grid = zeros[DType.float64](Shape(len(ratios)))
        for i in range(len(ratios)):
            var ratio = ratios[i]
            if self.penalty in ("deprecated", "elasticnet") and not (ratio >= 0 and ratio <= 1):
                raise Error("ValueError: all l1_ratios must lie in [0, 1]")
            var objective_ratio = self._solver_ratio(ratio)
            if objective_ratio != 0 and not supports_l1:
                raise Error("ValueError: selected LogisticRegressionCV solver requires L2")
            if liblinear and objective_ratio != self._solver_ratio(ratios[0]):
                raise Error("ValueError: liblinear requires an all-L1 or all-L2 objective grid")
            if liblinear and objective_ratio not in (0.0, 1.0):
                raise Error("ValueError: liblinear requires L1 or L2")
            grid.unsafe_set(i, ratio)
        return grid^

    def _uses_sag(self) -> Bool:
        return self.solver in ("sag", "saga")

    def _solver_ratio(self, ratio: Float64) -> Float64:
        if self.penalty == "l2":
            return 0
        if self.penalty == "l1":
            return 1
        return ratio

    def _model[dtype: DType, label_dtype: DType](
        self, *, refitting: Bool = False,
    ) raises -> LogisticRegression[dtype, label_dtype]:
        # The pinned full-data refit passes the seed but uses primal mode and
        # unit intercept scaling, independent of the fold solver settings.
        return LogisticRegression[dtype, label_dtype](
            fit_intercept=self.fit_intercept, tol=self.tol, max_iter=self.max_iter,
            solver=self.solver, warm_start=self.solver != "liblinear",
            dual=self.dual and not refitting,
            intercept_scaling=1.0 if refitting else self.intercept_scaling,
            random_state=self.random_state,
        )


@fieldwise_init
struct LogisticRegressionCVLegacyAttributes[dtype: DType, label_dtype: DType](Movable):
    """Owned snapshot of the legacy fitted layout."""

    var C_: NDArray[DType.float64]
    var l1_ratio_: List[Optional[Float64]]
    var l1_ratios_: List[Optional[Float64]]
    var coefs_paths_: Dict[Scalar[Self.label_dtype], NDArray[Self.dtype]]
    var scores_: Dict[Scalar[Self.label_dtype], NDArray[Self.dtype]]
    var n_iter_: NDArray[DType.int32]


@fieldwise_init
struct _Fold[dtype: DType](Movable):
    var path: NDArray[Self.dtype]
    var scores: NDArray[Self.dtype]
    var iterations: NDArray[DType.int32]


@fieldwise_init
struct _FoldSlot[dtype: DType](Movable):
    var result: Optional[_Fold[Self.dtype]]
    var error: Optional[String]


def _targets(codes: IndexArray) raises -> List[Int]:
    var result = List[Int](capacity=codes.size)
    for i in range(codes.size):
        result.append(Int(codes.unsafe_get(i)))
    return result^


def _fit_path_step[dtype: DType, label_dtype: DType](
    mut model: LogisticRegression[dtype, label_dtype], X: NDArray[dtype], codes: IndexArray,
    weights: NDArray[DType.float64], encoding: LabelEncoding[label_dtype], C: Float64, ratio: Float64,
    mut memory: Optional[_SAGMemory], *, solver_seed: Optional[Int] = None,
    max_squared_norm: Optional[Float64] = None,
) raises:
    var targets = _targets(codes)
    var fitted: _FittedCoefficients[dtype]
    if model.solver == "liblinear":
        if 0 not in targets or 1 not in targets:
            raise Error("ValueError: liblinear requires both classes in each training fold")
        fitted = model._fit_liblinear(X, targets, weights, C, ratio == 1, solver_seed=solver_seed)
    else:
        fitted = model._fit_native_path(
            X, targets^, weights.copy(), encoding.n_classes(), C, ratio, memory,
            solver_seed=solver_seed, max_squared_norm=max_squared_norm,
        )
    model._install(fitted^, encoding.copy(), X.shape[1])


def _fold_path[dtype: DType, label_dtype: DType, S: LogisticRegressionCVScorer](
    X: NDArray[dtype], y: NDArray[label_dtype], codes: IndexArray, weights: NDArray[DType.float64],
    encoding: LabelEncoding[label_dtype], split: IndexSplit, grid: NDArray[DType.float64],
    ratios: NDArray[DType.float64], params: LogisticRegressionCVParams[S],
    seeds: List[Int], fold: Int, max_squared_norm: Optional[Float64],
    scoring: String, weighted: Bool,
) raises -> _Fold[dtype]:
    split.validate(X.shape[0])
    if split.train.size == 0 or split.test.size == 0:
        raise Error("ValueError: LogisticRegressionCV requires nonempty train and test indices")
    var X_train = select_rows(X, split.train)
    var X_test = select_rows(X, split.test)
    var y_test = select_rows(y, split.test)
    var codes_train = select_rows(codes, split.train)
    var train_weights = select_rows(weights, split.train)
    var ranking = _is_ranking_scorer(scoring)
    var probability_loss = _is_probability_loss_scorer(scoring)
    var regression = _is_regression_scorer(scoring)
    var regression_targets = Optional[IndexArray](None)
    if regression:
        regression_targets = select_rows(codes, split.test)
    var test_weights = Optional[NDArray[DType.float64]](None)
    if not _is_unweighted_scorer(scoring) and (weighted or not (ranking or regression or params.scorer)):
        test_weights = select_rows(weights, split.test)
    var score_labels = Optional[List[Int]](None)
    var score_targets = List[Int]()
    if probability_loss:
        score_targets = _targets(select_rows(codes, split.test))
        var labels = List[Int](capacity=encoding.n_classes())
        for label in range(encoding.n_classes()):
            labels.append(label)
        score_labels = labels^
    elif scoring == "average_precision":
        # The fold scorer's positive label is 1 in the encoded class order.
        score_targets = _targets(select_rows(codes, split.test))
    elif ranking:
        score_targets = _score_labels(y_test)
        if scoring == "top_k_accuracy" or encoding.n_classes() > 2:
            score_labels = encoding.classes.copy()
    elif _averaged_label_metric(scoring):
        score_labels = encoding.classes.copy()
    var features = X.shape[1]
    var width = features + Int(params.fit_intercept)
    var outputs = 1 if encoding.n_classes() == 2 else encoding.n_classes()
    var candidates = grid.size * ratios.size
    var path = zeros[dtype](Shape(candidates, outputs, width))
    var scores = zeros[dtype](Shape(candidates))
    var iterations = zeros[DType.int32](Shape(candidates))
    for r in range(ratios.size):
        var ratio = params._solver_ratio(ratios.unsafe_get(r))
        var model = params._model[dtype, label_dtype]()
        var memory = Optional[_SAGMemory](None)
        for c in range(grid.size):
            var candidate = r * grid.size + c
            var seed = Optional[Int](None)
            if len(seeds) != 0:
                var seed_index = c if params.random_state else fold * candidates + candidate
                seed = seeds[seed_index]
            _fit_path_step(
                model, X_train, codes_train, train_weights, encoding,
                grid.unsafe_get(c), ratio, memory, solver_seed=seed,
                max_squared_norm=max_squared_norm,
            )
            var score: Float64
            if params.scorer:
                score = params.scorer.value().score(model, X_test, y_test, test_weights)
            elif regression_targets:
                ref encoded_targets = regression_targets.value()
                var predicted = model.predict(X_test)
                var codes_predicted = NDArray[DType.int64](encoded_targets.shape)
                for i in range(codes_predicted.size):
                    codes_predicted.unsafe_set(i, Int64(encoding.index(_label(predicted, i, 0))))
                score = _regression_score(scoring, encoded_targets, codes_predicted, test_weights)
            elif probability_loss:
                score = _probability_loss_score(
                    scoring, score_targets, model.predict_proba(X_test),
                    test_weights, score_labels,
                )
            elif ranking:
                score = _ranking_score(
                    scoring, score_targets, model._decision_matrix(X_test),
                    test_weights, score_labels,
                )
            else:
                score = _label_score(
                    scoring, y_test, model.predict(X_test), test_weights, score_labels,
                )
            var stored_score = score.cast[dtype]()
            if not isfinite(stored_score):
                raise Error("ValueError: LogisticRegressionCV requires finite validation scores")
            scores.unsafe_set(candidate, stored_score)
            iterations.unsafe_set(candidate, model.n_iter_.unsafe_get(0))
            for k in range(outputs):
                var offset = (candidate * outputs + k) * width
                for j in range(features):
                    path.unsafe_set(offset + j, model.coef_.unsafe_get(k * features + j))
                if params.fit_intercept:
                    path.unsafe_set(offset + features, model.intercept_.unsafe_get(k))
    return _Fold(path^, scores^, iterations^)


struct LogisticRegressionCV[
    dtype: DType = DType.float64, label_dtype: DType = DType.int64,
    Scorer: LogisticRegressionCVScorer = _NoCustomScorer,
](
    Copyable, InputFeatureCount, NumericClassifierClasses,
    ProbabilisticLinearClassifier, WeightedSupervisedEstimator,
):
    comptime Input = NDArray[Self.dtype]
    comptime ClassLabelDType = Self.label_dtype
    comptime Target = NDArray[Self.label_dtype]
    comptime Prediction = Self.Target
    comptime Decision = Self.Input
    comptime Probabilities = Self.Input
    comptime SampleWeight = Self.Input
    comptime Params = LogisticRegressionCVParams[Self.Scorer]

    var _params: Self.Params
    var _encoding: Optional[LabelEncoding[Self.label_dtype]]
    var _fitted_with_ratio_grid: Bool
    var _legacy_selected_ratio: Optional[Float64]
    var classes_: Self.Target
    var coef_: Self.Input
    var intercept_: Self.Input
    var n_features_in_: Int
    var Cs_: Self.Input
    var C_: Float64
    var l1_ratio_: Float64
    var l1_ratios_: NDArray[DType.float64]
    var coefs_paths_: Self.Input
    var scores_: Self.Input
    var n_iter_: NDArray[DType.int32]

    def __init__(
        out self, *, Cs: Int = 10, var cv: LinearCV = LinearCV(5),
        fit_intercept: Bool = True, tol: Float64 = 1e-4, max_iter: Int = 100,
        var class_weight: Optional[ClassWeight] = None, n_jobs: Optional[Int] = None,
        refit: Bool = True, var solver: String = "lbfgs",
        var l1_ratios: Optional[List[Float64]] = None, var penalty: String = "deprecated",
        dual: Bool = False, intercept_scaling: Float64 = 1.0, random_state: Optional[Int] = None,
        var scoring: Optional[String] = None, var scorer: Optional[Self.Scorer] = None,
    ) raises:
        self = Self(Self.Params(
            Cs, cv^, fit_intercept, tol, max_iter, class_weight^, n_jobs, refit, solver^, l1_ratios^, penalty^,
            dual, intercept_scaling, random_state, scoring^, scorer^,
        ))

    def __init__(
        out self, *, var Cs: List[Float64], var cv: LinearCV = LinearCV(5),
        fit_intercept: Bool = True, tol: Float64 = 1e-4, max_iter: Int = 100,
        var class_weight: Optional[ClassWeight] = None, n_jobs: Optional[Int] = None,
        refit: Bool = True, var solver: String = "lbfgs",
        var l1_ratios: Optional[List[Float64]] = None, var penalty: String = "deprecated",
        dual: Bool = False, intercept_scaling: Float64 = 1.0, random_state: Optional[Int] = None,
        var scoring: Optional[String] = None, var scorer: Optional[Self.Scorer] = None,
    ) raises:
        self = Self(Self.Params(
            Cs^, cv^, fit_intercept, tol, max_iter, class_weight^, n_jobs, refit, solver^, l1_ratios^, penalty^,
            dual, intercept_scaling, random_state, scoring^, scorer^,
        ))

    def __init__(out self, var params: Self.Params) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime assert Self.label_dtype.is_integral() or Self.label_dtype.is_floating_point()
        self._params = params^
        self._encoding = None
        self._fitted_with_ratio_grid = False
        self._legacy_selected_ratio = None
        self.classes_ = zeros[Self.label_dtype](Shape(0))
        self.coef_ = zeros[Self.dtype](Shape(0, 0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.n_features_in_ = 0
        self.Cs_ = zeros[Self.dtype](Shape(0))
        self.C_ = 0
        self.l1_ratio_ = 0
        self.l1_ratios_ = zeros[DType.float64](Shape(0))
        self.coefs_paths_ = zeros[Self.dtype](Shape(0, 0, 0, 0, 0))
        self.scores_ = zeros[Self.dtype](Shape(0, 0, 0))
        self.n_iter_ = zeros[DType.int32](Shape(0, 0, 0))

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self._params.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self._params = params.copy()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self, *,
        Cs: Variant[NoneType, Int, List[Float64]] = NoneType(),
        cv: Variant[NoneType, Int, LinearCV] = NoneType(),
        fit_intercept: Optional[Bool] = None, tol: Optional[Float64] = None,
        max_iter: Optional[Int] = None, var class_weight: Optional[ClassWeight] = None,
        n_jobs: Optional[Int] = None, refit: Optional[Bool] = None,
        var solver: Optional[String] = None,
        var l1_ratios: Optional[List[Float64]] = None,
        var penalty: Optional[String] = None, dual: Optional[Bool] = None,
        intercept_scaling: Optional[Float64] = None, random_state: Optional[Int] = None,
        var scoring: Optional[String] = None, var scorer: Optional[Self.Scorer] = None,
    ) raises -> ref[self] Self:
        """Update supplied keywords. Use the Params record to clear optional fields."""
        self._params.fit_intercept = fit_intercept.or_else(self._params.fit_intercept)
        self._params.tol = tol.or_else(self._params.tol)
        self._params.max_iter = max_iter.or_else(self._params.max_iter)
        self._params.refit = refit.or_else(self._params.refit)
        self._params.dual = dual.or_else(self._params.dual)
        self._params.intercept_scaling = intercept_scaling.or_else(self._params.intercept_scaling)
        if Cs.isa[Int]():
            self._params.Cs = Cs[Int]
        elif Cs.isa[List[Float64]]():
            self._params.Cs = Cs[List[Float64]].copy()
        if cv.isa[Int]():
            self._params.cv = LinearCV(cv[Int])
        elif cv.isa[LinearCV]():
            self._params.cv = cv[LinearCV].copy()
        if class_weight:
            self._params.class_weight = class_weight^
        if n_jobs:
            self._params.n_jobs = n_jobs
        if solver:
            self._params.solver = solver.take()
        if l1_ratios:
            self._params.l1_ratios = l1_ratios^
        if penalty:
            self._params.penalty = penalty.take()
        if random_state:
            self._params.random_state = random_state
        if scoring:
            self._params.scoring = scoring^
        if scorer:
            self._params.scorer = scorer^
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self._params.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._encoding)

    def get_classes(self) raises -> Self.Target:
        self._check_fitted()
        return self.classes_.copy()

    def get_n_features_in(self) raises -> Int:
        self._check_fitted()
        return self.n_features_in_

    def legacy_attributes(self) raises -> LogisticRegressionCVLegacyAttributes[
        Self.dtype, Self.label_dtype
    ]:
        """Copy fitted CV results into the pinned class-keyed layout."""
        self._check_fitted()
        var folds = self.coefs_paths_.shape[0]
        var ratios = self.coefs_paths_.shape[1]
        var cs = self.coefs_paths_.shape[2]
        var outputs = self.coefs_paths_.shape[3]
        var width = self.coefs_paths_.shape[4]
        var score_shape = Shape(folds, cs)
        var path_shape = Shape(folds, cs, width)
        var iteration_shape = Shape(1, folds, cs)
        if self._fitted_with_ratio_grid:
            score_shape = Shape(folds, cs, ratios)
            path_shape = Shape(folds, cs, ratios, width)
            iteration_shape = Shape(1, folds, cs, ratios)
        var scores = zeros[Self.dtype](score_shape)
        var iterations = zeros[DType.int32](iteration_shape)
        for fold in range(folds):
            for c in range(cs):
                for ratio in range(ratios):
                    var legacy = (fold * cs + c) * ratios + ratio
                    scores.unsafe_set(legacy, self.scores_[Item(fold, ratio, c)])
                    iterations.unsafe_set(legacy, self.n_iter_[Item(fold, ratio, c)])

        var paths_by_class = Dict[Scalar[Self.label_dtype], Self.Input]()
        var scores_by_class = Dict[Scalar[Self.label_dtype], Self.Input]()
        for output in range(outputs):
            var label = self.classes_[Item(1 if outputs == 1 else output)]
            var path = zeros[Self.dtype](path_shape)
            for fold in range(folds):
                for c in range(cs):
                    for ratio in range(ratios):
                        var start = ((fold * cs + c) * ratios + ratio) * width
                        for j in range(width):
                            path.unsafe_set(
                                start + j, self.coefs_paths_[Item(fold, ratio, c, output, j)],
                            )
            paths_by_class[label] = path^
            scores_by_class[label] = scores.copy()

        var ratio_grid = List[Optional[Float64]](capacity=ratios)
        if self._fitted_with_ratio_grid:
            for ratio in range(ratios):
                ratio_grid.append(self.l1_ratios_[Item(ratio)])
        else:
            ratio_grid.append(None)
        return LogisticRegressionCVLegacyAttributes[Self.dtype, Self.label_dtype](
            full[DType.float64](Shape(outputs), self.C_),
            List[Optional[Float64]](length=outputs, fill=self._legacy_selected_ratio),
            ratio_grid^, paths_by_class^, scores_by_class^, iterations^,
        )

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, Optional(compact_vector(sample_weight)))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Float64,
    ) raises -> ref[self] Self:
        if X.ndim != 2:
            raise Error("ValueError: LogisticRegressionCV requires a feature matrix")
        self._fit(X, y, Optional(full[Self.dtype](Shape(X.shape[0]), sample_weight.cast[Self.dtype]())))
        return self

    def _fit(mut self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.Input]) raises:
        ref params = self._params
        var scoring = params._scoring_name()
        if (sample_weight or params.class_weight) and _is_unweighted_scorer(scoring):
            raise Error(t"TypeError: scorer '{scoring}' does not accept sample_weight")
        if params.solver not in ("lbfgs", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "liblinear", "sag", "saga"):
            raise Error(String("NotImplementedError: LogisticRegressionCV solver ", params.solver))
        if not (params.tol >= 0 and isfinite(params.tol)) or params.max_iter < 0:
            raise Error("ValueError: LogisticRegressionCV requires finite tol >= 0 and max_iter >= 0")
        if params.dual and params.solver != "liblinear":
            raise Error("ValueError: LogisticRegressionCV requires dual=False for the selected solver")
        if not (params.intercept_scaling > 0 and isfinite(params.intercept_scaling)):
            raise Error("ValueError: intercept_scaling must be finite and positive")
        var seed = params.random_state.or_else(0)
        if seed < 0 or seed > 4294967295:
            raise Error("ValueError: random_state must be in [0, 2**32 - 1]")
        var jobs = params.n_jobs.or_else(1)
        if jobs == 0:
            raise Error("ValueError: n_jobs must be nonzero")
        if jobs < 0:
            jobs = max(1, num_logical_cores() + 1 + jobs)
        var grid = params._grid()
        var ratios = params._ratios()
        if params.solver == "liblinear":
            for c in range(grid.size):
                if not isfinite(grid.unsafe_get(c)):
                    raise Error("ValueError: liblinear requires finite Cs")
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise Error("ValueError: LogisticRegressionCV requires a nonempty feature matrix")
        if (y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1)) or y.shape[0] != X.shape[0]:
            raise Error("ValueError: LogisticRegressionCV requires one class label per sample")
        check_finite(X, "X", "LogisticRegressionCV")
        _check_numeric_labels(y)
        var encoding = fit_labels(y, "LogisticRegressionCV")
        var classes = encoding.n_classes()
        if classes < 2:
            raise Error("ValueError: LogisticRegressionCV requires at least two classes")
        if params.solver in ("newton-cd", "liblinear") and classes != 2:
            raise Error(String("ValueError: ", params.solver, " supports binary classification only"))
        var codes = zeros[DType.int64](Shape(X.shape[0]))
        for i in range(codes.size):
            codes.unsafe_set(i, Int64(encoding.index(_label(y, i, 0))))
        var weights = full[DType.float64](Shape(codes.size), 1)
        _fit_weights(_targets(codes), encoding, sample_weight, params.class_weight, weights)
        var splits = params.cv._classification_splits(codes)
        if len(splits) == 0:
            raise Error("ValueError: LogisticRegressionCV requires at least one split")

        var n_folds = len(splits)
        var features = X.shape[1]
        var outputs = 1 if classes == 2 else classes
        var width_limit = Int.MAX // 8 // n_folds // ratios.size // grid.size // outputs
        if features > width_limit - Int(params.fit_intercept):
            raise Error("ValueError: LogisticRegressionCV coefficient path size overflows")
        var width = features + Int(params.fit_intercept)
        var max_squared_norm = Optional[Float64](None)
        if params._uses_sag():
            max_squared_norm = logistic_sag_norm(X)
        var workers = min(jobs, n_folds)
        var weighted = Bool(sample_weight) or Bool(params.class_weight)
        var folds = self._paths(
            X, y, codes, weights, encoding, splits, grid, ratios, workers,
            max_squared_norm, scoring, weighted,
        )
        var paths = zeros[Self.dtype](Shape(n_folds, ratios.size, grid.size, outputs, width))
        var scores = zeros[Self.dtype](Shape(n_folds, ratios.size, grid.size))
        var iterations = zeros[DType.int32](Shape(n_folds, ratios.size, grid.size))
        var totals = zeros[Self.dtype](Shape(grid.size * ratios.size))
        for f in range(n_folds):
            ref fold = folds[f]
            for i in range(fold.path.size):
                paths.unsafe_set(f * fold.path.size + i, fold.path.unsafe_get(i))
            for i in range(totals.size):
                var index = f * totals.size + i
                var score = fold.scores.unsafe_get(i)
                scores.unsafe_set(index, score)
                totals.unsafe_set(i, totals.unsafe_get(i) + score)
                iterations.unsafe_set(index, fold.iterations.unsafe_get(i))

        var best = _first_max(totals, grid.size, ratios.size)
        var public_grid = grid.astype[Self.dtype]()
        var selected = Float64(public_grid.unsafe_get(best % grid.size))
        var selected_ratio = ratios.unsafe_get(best // grid.size)
        var average = zeros[DType.float64](Shape(outputs, width))
        if not params.refit:
            selected = 0
            selected_ratio = 0
        for f in range(n_folds):
            ref fold = folds[f]
            var candidate = best
            if not params.refit:
                candidate = _first_max(fold.scores, grid.size, ratios.size)
                selected += Float64(public_grid.unsafe_get(candidate % grid.size)) / Float64(n_folds)
                selected_ratio += ratios.unsafe_get(candidate // grid.size) / Float64(n_folds)
            for i in range(average.size):
                var slot = candidate * average.size + i
                average.unsafe_set(i, average.unsafe_get(i) + Float64(fold.path.unsafe_get(slot)))

        var coef = zeros[Self.dtype](Shape(outputs, features))
        var intercept = zeros[Self.dtype](Shape(outputs))
        for k in range(outputs):
            for j in range(features):
                var value = average.unsafe_get(k * width + j) / Float64(n_folds)
                coef.unsafe_set(k * features + j, value.cast[Self.dtype]())
            if params.fit_intercept:
                var value = average.unsafe_get(k * width + features) / Float64(n_folds)
                intercept.unsafe_set(k, value.cast[Self.dtype]())
        if params.refit:
            var model = params._model[Self.dtype, Self.label_dtype](refitting=True)
            if model.warm_start:
                model._install(_FittedCoefficients(coef^, intercept^, 0), encoding.copy(), features)
            var memory = Optional[_SAGMemory](None)
            _fit_path_step(
                model, X, codes, weights, encoding, selected, params._solver_ratio(selected_ratio),
                memory, max_squared_norm=max_squared_norm,
            )
            coef = model.coef_.copy()
            intercept = model.intercept_.copy()

        # The reference reports zero when averaging fixed-penalty folds with
        # an explicit ratio grid, even if the objective uses L1.
        if not params.l1_ratios:
            selected_ratio = params._solver_ratio(0)
        elif not params.refit and (
            params.penalty in ("l1", "l2") or (params.penalty == "deprecated" and _all_l1(ratios))
        ):
            selected_ratio = 0
        var labels = encoding.classes_array()
        self._fitted_with_ratio_grid = Bool(params.l1_ratios)
        if self._fitted_with_ratio_grid:
            self._legacy_selected_ratio = selected_ratio
        elif params.refit:
            self._legacy_selected_ratio = None
        else:
            self._legacy_selected_ratio = 0.0
        self._encoding = encoding^
        self.classes_ = labels^
        self.coef_ = coef^
        self.intercept_ = intercept^
        self.n_features_in_ = features
        self.Cs_ = public_grid^
        self.C_ = Float64(selected.cast[Self.dtype]())
        self.l1_ratio_ = selected_ratio
        self.l1_ratios_ = ratios^
        self.coefs_paths_ = paths^
        self.scores_ = scores^
        self.n_iter_ = iterations^

    def _paths(
        self, X: Self.Input, y: Self.Target, codes: IndexArray, weights: NDArray[DType.float64],
        encoding: LabelEncoding[Self.label_dtype], splits: List[IndexSplit],
        grid: NDArray[DType.float64], ratios: NDArray[DType.float64], workers: Int,
        max_squared_norm: Optional[Float64], scoring: String, weighted: Bool,
    ) raises -> List[_Fold[Self.dtype]]:
        comptime if Self.Scorer != _NoCustomScorer:
            if self._params.scorer:
                var indices = List[Int](capacity=encoding.n_classes())
                for k in range(encoding.n_classes()):
                    indices.append(k)
                var encoded = LabelEncoding[DType.int64](indices^, False)
                return self._collect_paths(
                    X, codes, codes, weights, encoded, splits, grid, ratios, workers,
                    max_squared_norm, scoring, weighted,
                )
        return self._collect_paths(
            X, y, codes, weights, encoding, splits, grid, ratios, workers,
            max_squared_norm, scoring, weighted,
        )

    def _collect_paths[fold_label_dtype: DType](
        self, X: Self.Input, y: NDArray[fold_label_dtype], codes: IndexArray, weights: NDArray[DType.float64],
        encoding: LabelEncoding[fold_label_dtype], splits: List[IndexSplit],
        grid: NDArray[DType.float64], ratios: NDArray[DType.float64], workers: Int,
        max_squared_norm: Optional[Float64], scoring: String, weighted: Bool,
    ) raises -> List[_Fold[Self.dtype]]:
        var results = List[_Fold[Self.dtype]](capacity=len(splits))
        ref params = self._params
        var seeds = List[Int]()
        var sag = params._uses_sag()
        if params.solver == "liblinear" or sag:
            # Normalize integer seeds per path. Draw from the shared stream
            # before launching workers so they never contend for its lease.
            var count = grid.size if params.random_state else len(splits) * ratios.size * grid.size
            seeds = List[Int](capacity=count)
            with check_random_state(params.random_state) as rng:
                for _ in range(count):
                    seeds.append(rng[].randint(Int(sag), 2147483647))
        if workers == 1:
            for i in range(len(splits)):
                results.append(_fold_path(
                    X, y, codes, weights, encoding, splits[i], grid, ratios, params, seeds, i,
                    max_squared_norm, scoring, weighted,
                ))
            return results^

        var slots = List[_FoldSlot[Self.dtype]](capacity=len(splits))
        for _ in range(len(splits)):
            slots.append(_FoldSlot[Self.dtype](None, None))
        var output = slots.unsafe_ptr()

        def work(fold: Int) {X, y, codes, weights, encoding, splits, grid, ratios, params, seeds, output, max_squared_norm, scoring, weighted}:
            try:
                output[unsafe_offset=fold].result = _fold_path(
                    X, y, codes, weights, encoding, splits[fold], grid, ratios, params, seeds, fold,
                    max_squared_norm, scoring, weighted,
                )
            except error:
                output[unsafe_offset=fold].error = String(error)

        parallelize(work, len(splits), workers)
        for i in range(len(slots)):
            if slots[i].error:
                raise Error(slots[i].error.value())
            results.append(slots[i].result.take())
        return results^

    def _check_fitted(self) raises:
        if not self.__sklearn_is_fitted__():
            raise Error("NotFittedError: LogisticRegressionCV is not fitted")

    def _decision_matrix(self, X: Self.Input) raises -> Self.Decision:
        self._check_fitted()
        check_predict_input(X, self.n_features_in_, "LogisticRegressionCV")
        return linear_decision(X, self.coef_, self.intercept_)

    def decision_function(self, X: Self.Input) raises -> Self.Decision:
        var decision = self._decision_matrix(X)
        return public_prediction(decision, decision.shape[1] == 1)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var decision = self._decision_matrix(X)
        return self._encoding.value().labels_from_decision(decision)

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return _probabilities(self._decision_matrix(X))

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities:
        return _log_probabilities(self.predict_proba(X))

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        self._check_fitted()
        var scoring = self._params._scoring_name()
        if sample_weight and _is_unweighted_scorer(scoring):
            raise Error(t"TypeError: scorer '{scoring}' does not accept sample_weight")
        if y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1):
            raise Error("ValueError: LogisticRegressionCV requires one class label per sample")
        _check_numeric_labels(y)
        if scoring == "accuracy":
            return accuracy(y, self.predict(X), sample_weight)
        ref classes = self._encoding.value().classes
        var averaged = _averaged_label_metric(scoring)
        if len(classes) == 2 and averaged and averaged.value()[1] == "binary" and 1 not in classes:
            raise Error("ValueError: pos_label=1 must be one of the fitted classes")
        var weights = Optional[NDArray[DType.float64]](None)
        if sample_weight:
            ref source = sample_weight.value()
            if source.ndim != 1:
                raise Error("ValueError: sample_weight must be a vector")
            var converted = NDArray[DType.float64](source.shape)
            for i in range(source.shape[0]):
                converted[Item(i)] = Float64(source[Item(i)])
            weights = converted^
        if self._params.scorer:
            return self._params.scorer.value().score(self, X, y, weights)
        if _is_probability_loss_scorer(scoring):
            return _probability_loss_score(
                scoring, _score_labels(y), self.predict_proba(X), weights,
            )
        if _is_ranking_scorer(scoring):
            var flip_margin = False
            if scoring == "average_precision" and len(classes) == 2:
                if 1 not in classes:
                    raise Error("ValueError: pos_label=1 must be one of the fitted classes")
                flip_margin = classes[0] == 1
            return _ranking_score(
                scoring, _score_labels(y), self._decision_matrix(X), weights,
                flip_margin=flip_margin,
            )
        if _is_regression_scorer(scoring):
            var predicted = self.predict(X)
            comptime if (
                Self.label_dtype.is_integral()
                or Self.label_dtype == DType.float32 or Self.label_dtype == DType.float64
            ):
                return _regression_score(scoring, y, predicted, weights)
            else:
                # Regression metrics consume integral, Float32 and Float64 arrays.
                var truth = NDArray[DType.int64](Shape(y.shape[0]))
                var estimates = NDArray[DType.int64](Shape(predicted.shape[0]))
                for i in range(truth.size):
                    truth.unsafe_set(i, Int64(_label(y, i, 0)))
                for i in range(estimates.size):
                    estimates.unsafe_set(i, Int64(_label(predicted, i, 0)))
                return _regression_score(scoring, truth, estimates, weights)
        return _label_score(scoring, y, self.predict(X), weights)


def _is_probability_loss_scorer(scoring: String) -> Bool:
    return scoring in ("neg_log_loss", "d2_log_loss_score", "neg_brier_score", "d2_brier_score")


def _probability_loss_score[dtype: DType](
    scoring: String, y: List[Int], var probabilities: NDArray[dtype],
    weights: Optional[NDArray[DType.float64]], labels: Optional[List[Int]] = None,
) raises -> Float64:
    if scoring == "neg_log_loss":
        return -log_loss(y, probabilities, sample_weight=weights, labels=labels)
    if scoring == "d2_log_loss_score":
        return d2_log_loss_score(y, probabilities, sample_weight=weights, labels=labels)

    var positive = Optional[Int](None)
    if probabilities.shape[1] == 2:
        probabilities = probabilities[Slice(0, probabilities.shape[0]), 1]
        # Only fold scoring supplies labels, and it uses encoded targets.
        if labels:
            positive = 1
    if scoring == "neg_brier_score":
        return -brier_score_loss(
            y, probabilities, sample_weight=weights, labels=labels, pos_label=positive,
        )
    return d2_brier_score(
        y, probabilities, sample_weight=weights, labels=labels, pos_label=positive,
    )


def _is_ranking_scorer(scoring: String) -> Bool:
    return scoring in (
        "average_precision", "top_k_accuracy", "roc_auc",
        "roc_auc_ovr", "roc_auc_ovr_weighted", "roc_auc_ovo", "roc_auc_ovo_weighted",
    )


def _ranking_score[dtype: DType](
    scoring: String, y: List[Int], var decision: NDArray[dtype],
    weights: Optional[NDArray[DType.float64]], labels: Optional[List[Int]] = None,
    *, flip_margin: Bool = False,
) raises -> Float64:
    if scoring == "average_precision":
        if flip_margin:
            decision = -decision
        return average_precision_score(y, decision, sample_weight=weights)
    if scoring == "top_k_accuracy":
        return top_k_accuracy_score(y, decision, sample_weight=weights, labels=labels)

    var binary = decision.shape[1] == 1
    if scoring == "roc_auc":
        if not binary:
            raise Error("ValueError: multiclass LogisticRegressionCV requires a named OVR or OVO ROC AUC scorer")
        return roc_auc_score(y, decision, sample_weight=weights)

    var probabilities = _probabilities(decision^)
    if binary:
        var positive = probabilities[Slice(0, probabilities.shape[0]), 1]
        return roc_auc_score(y, positive, sample_weight=weights)
    var multi_class = "ovr" if scoring.startswith("roc_auc_ovr") else "ovo"
    var average = "weighted" if scoring.endswith("_weighted") else "macro"
    return roc_auc_score(
        y, probabilities, sample_weight=weights, multi_class=multi_class,
        average=average, labels=labels,
    )


def _is_unweighted_scorer(scoring: String) -> Bool:
    return scoring in (
        "positive_likelihood_ratio", "neg_negative_likelihood_ratio",
        "adjusted_rand_score", "rand_score", "fowlkes_mallows_score",
        "homogeneity_score", "completeness_score", "v_measure_score",
        "mutual_info_score", "adjusted_mutual_info_score", "normalized_mutual_info_score",
        "neg_max_error",
    )


def _is_regression_scorer(scoring: String) -> Bool:
    return scoring in (
        "d2_absolute_error_score", "explained_variance", "neg_max_error",
        "neg_mean_absolute_error", "neg_mean_absolute_percentage_error",
        "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error",
        "neg_mean_squared_log_error", "neg_median_absolute_error",
        "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "r2",
    )


def _regression_score[label_dtype: DType](
    scoring: String, y: NDArray[label_dtype], predicted: NDArray[label_dtype],
    weights: Optional[NDArray[DType.float64]],
) raises -> Float64:
    if scoring == "d2_absolute_error_score":
        return d2_absolute_error_score(y, predicted, sample_weight=weights)
    if scoring == "explained_variance":
        return explained_variance_score(y, predicted, sample_weight=weights)
    if scoring == "neg_max_error":
        return -max_error(y, predicted)
    if scoring == "neg_mean_absolute_error":
        return -mean_absolute_error(y, predicted, sample_weight=weights)
    if scoring == "neg_mean_absolute_percentage_error":
        return -mean_absolute_percentage_error(y, predicted, sample_weight=weights)
    if scoring == "neg_mean_gamma_deviance":
        return -mean_gamma_deviance(y, predicted, sample_weight=weights)
    if scoring == "neg_mean_poisson_deviance":
        return -mean_poisson_deviance(y, predicted, sample_weight=weights)
    if scoring == "neg_mean_squared_error":
        return -mean_squared_error(y, predicted, sample_weight=weights)
    if scoring == "neg_mean_squared_log_error":
        return -mean_squared_log_error(y, predicted, sample_weight=weights)
    if scoring == "neg_median_absolute_error":
        return -median_absolute_error(y, predicted, sample_weight=weights)
    if scoring == "neg_root_mean_squared_error":
        return -root_mean_squared_error(y, predicted, sample_weight=weights)
    if scoring == "neg_root_mean_squared_log_error":
        return -root_mean_squared_log_error(y, predicted, sample_weight=weights)
    if scoring == "r2":
        return r2_score(y, predicted, sample_weight=weights)
    raise Error(t"ValueError: unsupported LogisticRegressionCV scorer '{scoring}'")


def _unweighted_label_score(scoring: String, truth: List[Int], estimates: List[Int]) raises -> Float64:
    if scoring in ("positive_likelihood_ratio", "neg_negative_likelihood_ratio"):
        var positive, negative = class_likelihood_ratios(
            truth, estimates, replace_undefined_by=(Float64(1), Float64(1)),
        )
        return positive if scoring == "positive_likelihood_ratio" else -negative
    if scoring == "adjusted_rand_score":
        return adjusted_rand_score(truth, estimates)
    if scoring == "rand_score":
        return rand_score(truth, estimates)
    if scoring == "fowlkes_mallows_score":
        return fowlkes_mallows_score(truth, estimates)
    if scoring == "homogeneity_score":
        return homogeneity_score(truth, estimates)
    if scoring == "completeness_score":
        return completeness_score(truth, estimates)
    if scoring == "v_measure_score":
        return v_measure_score(truth, estimates)
    if scoring == "mutual_info_score":
        return mutual_info_score(truth, estimates)
    if scoring == "adjusted_mutual_info_score":
        return adjusted_mutual_info_score(truth, estimates)
    if scoring == "normalized_mutual_info_score":
        return normalized_mutual_info_score(truth, estimates)
    raise Error(t"ValueError: unsupported LogisticRegressionCV scorer '{scoring}'")


def _averaged_label_metric(scoring: String) -> Optional[Tuple[String, String]]:
    var parts = scoring.split("_")
    if len(parts) == 0 or len(parts) > 2:
        return None
    var metric = String(parts[0])
    if metric not in ("precision", "recall", "f1", "jaccard"):
        return None
    if len(parts) == 1:
        return (metric^, String("binary"))
    var average = String(parts[1])
    if average in ("macro", "micro", "weighted", "samples"):
        return (metric^, average^)
    return None


def _label_score[label_dtype: DType](
    scoring: String, y: NDArray[label_dtype], predicted: NDArray[label_dtype],
    weights: Optional[NDArray[DType.float64]], labels: Optional[List[Int]] = None,
) raises -> Float64:
    if scoring == "accuracy":
        return accuracy(y, predicted, weights)
    # The List overloads preserve the estimator's full signed label range
    # across label dtypes, including Int32 and integer-valued float labels.
    var truth = _score_labels(y)
    var estimates = _score_labels(predicted)
    if scoring == "balanced_accuracy":
        return balanced_accuracy_score(truth, estimates, sample_weight=weights)
    if scoring == "matthews_corrcoef":
        return matthews_corrcoef(truth, estimates, sample_weight=weights)
    if _is_unweighted_scorer(scoring):
        return _unweighted_label_score(scoring, truth, estimates)

    var averaged = _averaged_label_metric(scoring)
    var metric, average = averaged.take()
    # The reference uses encoded class 1 for fold scoring and the scorer's
    # original-label default for public score().
    var pos_label = Optional[Int](None)
    if average == "binary" and labels:
        pos_label = labels.value()[1]
    if metric == "precision":
        return precision_score(
            truth, estimates, average=average, labels=labels, pos_label=pos_label, sample_weight=weights,
        )
    if metric == "recall":
        return recall_score(
            truth, estimates, average=average, labels=labels, pos_label=pos_label, sample_weight=weights,
        )
    if metric == "f1":
        return f1_score(
            truth, estimates, average=average, labels=labels, pos_label=pos_label, sample_weight=weights,
        )
    return jaccard_score(
        truth, estimates, average=average, labels=labels, pos_label=pos_label, sample_weight=weights,
    )


def _score_labels[label_dtype: DType](y: NDArray[label_dtype]) raises -> List[Int]:
    var labels = List[Int](capacity=y.shape[0])
    for i in range(y.shape[0]):
        labels.append(_label(y, i, 0))
    return labels^


def _first_max[dtype: DType](values: NDArray[dtype], n_cs: Int, n_ratios: Int) -> Int:
    # Public storage is ratio-major. The reference breaks ties by C, then ratio.
    var best = 0
    for c in range(n_cs):
        for r in range(n_ratios):
            var candidate = r * n_cs + c
            if values.unsafe_get(candidate) > values.unsafe_get(best):
                best = candidate
    return best


def _all_l1(ratios: NDArray[DType.float64]) -> Bool:
    for i in range(ratios.size):
        if ratios.unsafe_get(i) != 1:
            return False
    return True
