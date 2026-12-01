"""Dense ridge with efficient leave-one-out selection or explicit folds.

The spectral residual formulas follow sklearn.linear_model._ridge._RidgeGCV
at 4358542a1b (BSD-3-Clause, see the linear_model family license).
"""
from std.math import isfinite
from numojo import NDArray, Shape, arange, full, zeros
from moxie.base import NumericClassifierClasses, Predictor, WeightedSupervisedEstimator
from moxie.model_selection._classification_scoring import (
    NamedScorer,
    _is_regression_metric,
    _score_regression,
    get_scorer,
)
from moxie.model_selection._evaluation import TypedScorer
from moxie.model_selection._search import DenseSupervisedAdapter, GridSearchCV
from moxie.utils.validation import check_is_fitted
from moxie._linear_linalg import svd
from moxie._linear_linalg.symmetric import symmetric_eigh

from ._base import LinearClassifier, LinearRegressor
from ._contracts import PreparedData, validate_weights, validate_xy
from ._linear_cv import LinearCV, _is_unweighted_scorer
from ._linear_base import (
    canonical_coef,
    check_finite,
    check_predict_input,
    compact_matrix,
    compact_vector,
    gram_matrix,
    linear_decision,
    outer_gram,
    preprocess_data,
    public_coef,
    public_prediction,
    r2_score,
    scalar_weights,
    set_intercept,
    transpose_product,
)
from ._ridge import Ridge, RidgeClassifier, ScalarOrVector, _column, alpha_values, fit_classifier_targets, solve_ridge
from ._ridge_labels import ClassWeight, LabelEncoding, _label, accuracy


trait RidgeCVScorer(Copyable, Deinitable):
    """Score a fitted fold model or the leave-one-out prediction proxy."""

    def score[dtype: DType, E: Predictor](
        self, estimator: E, X: E.Input, y: NDArray[dtype],
        sample_weight: Optional[NDArray[dtype]],
    ) raises -> Float64:
        ...


struct _NoRidgeCVScorer(RidgeCVScorer, Copyable):
    def score[dtype: DType, E: Predictor](
        self, estimator: E, X: E.Input, y: NDArray[dtype],
        sample_weight: Optional[NDArray[dtype]],
    ) raises -> Float64:
        raise Error("ValueError: no custom RidgeCV scorer configured")


struct _HeldOutRegressor(Copyable, Predictor):
    comptime Input = NDArray[DType.float64]
    comptime Prediction = Self.Input
    comptime Params = NoneType

    def __init__(out self):
        pass

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return True

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return X.copy()


@fieldwise_init
struct _RidgeFoldScorer[dtype: DType, S: RidgeCVScorer](Copyable, TypedScorer):
    comptime Estimator = Ridge[Self.dtype]
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Metadata = Optional[Self.Input]

    var named: NamedScorer[Self.Estimator, Self.dtype]
    var custom: Optional[Self.S]

    def score(
        self, estimator: Self.Estimator, X: Self.Input, y: Self.Target,
        metadata: Self.Metadata,
    ) raises -> Float64:
        comptime if Self.S != _NoRidgeCVScorer:
            if self.custom:
                return self.custom.value().score(estimator, X, y, metadata)
        return self.named.score(estimator, X, y, metadata)


def _score_loo_predictions[S: RidgeCVScorer](
    scoring: Optional[String], scorer: Optional[S],
    y: NDArray[DType.float64], predictions: NDArray[DType.float64],
    weights: Optional[NDArray[DType.float64]],
) raises -> Float64:
    comptime if S != _NoRidgeCVScorer:
        if scorer:
            return scorer.value().score(_HeldOutRegressor(), predictions, y, weights)
    return _score_regression(scoring.value(), y, predictions, weights)


@fieldwise_init
struct _RidgeLOOSpectrum(Movable):
    var basis: NDArray[DType.float64]
    var eigenvalues: NDArray[DType.float64]
    var full_basis: Bool
    var covariance: Bool


def _loo_spectrum(X: NDArray[DType.float64], mode: String) raises -> _RidgeLOOSpectrum:
    var wide = X.shape[0] <= X.shape[1]
    try:
        if mode == "svd":
            var factor = svd(X)
            var eigenvalues = factor.singular_values()
            for i in range(eigenvalues.size):
                var singular = eigenvalues.unsafe_get(i)
                eigenvalues.unsafe_set(i, singular * singular)
            return _RidgeLOOSpectrum(factor.u(), eigenvalues^, wide, False)
        if wide:
            var factor = symmetric_eigh(outer_gram(X))
            return _RidgeLOOSpectrum(factor.eigenvectors(), factor.eigenvalues(), True, False)
        var factor = symmetric_eigh(gram_matrix(X))
        # Keep X @ V unnormalized so rank-deficient columns need no division.
        return _RidgeLOOSpectrum(X @ factor.eigenvectors(), factor.eigenvalues(), False, True)
    except error:
        raise Error(String("LinAlgError: RidgeCV ", mode, " factorization failed: ", error))


def _select_loo_alpha[S: RidgeCVScorer](
    data: PreparedData[DType.float64],
    y: NDArray[DType.float64],
    weights: Optional[NDArray[DType.float64]],
    alphas: List[Float64],
    mode: String,
    fit_intercept: Bool,
    per_target: Bool,
    scoring: Optional[String],
    scorer: Optional[S],
    mut results: Optional[NDArray[DType.float64]],
) raises -> Tuple[List[Float64], List[Float64]]:
    var spectrum = _loo_spectrum(data.X, mode)
    var n = data.y.shape[0]
    var outputs = data.y.shape[1]
    var columns = spectrum.basis.shape[1]
    var groups = outputs if per_target else 1
    var best_alphas = List[Float64](length=groups, fill=alphas[0])
    var best_scores = List[Float64](length=groups, fill=0)
    var projected_y = transpose_product(spectrum.basis, data.y)
    var root_weights = data.sample_weight_sqrt.value().copy() if data.sample_weight_sqrt else full[DType.float64](Shape(n), 1)
    var projected_weights = transpose_product(spectrum.basis, root_weights)
    var mass: Float64 = 0
    for i in range(n):
        var root = root_weights.unsafe_get(i)
        mass += root * root

    var gains = List[Float64](length=columns, fill=0)
    var residuals = List[Float64](length=outputs, fill=0)
    var scores = List[Float64](length=groups, fill=0)
    var predictions = Optional[NDArray[DType.float64]](None)
    var target_columns = List[NDArray[DType.float64]]()
    var score_predictions = Bool(scoring) or Bool(scorer)
    if score_predictions:
        predictions = zeros[DType.float64](y.shape)
        if per_target:
            for target in range(outputs):
                target_columns.append(_column(y, target))
    for candidate in range(len(alphas)):
        var alpha = alphas[candidate]
        for j in range(columns):
            var eigenvalue = max(0.0, spectrum.eigenvalues.unsafe_get(j))
            # In the reduced basis update the identity by (alpha G^-1 - I).
            # The covariance basis already carries one sqrt(eigenvalue) per side.
            if spectrum.covariance:
                gains[j] = -1 / (eigenvalue + alpha)
            elif spectrum.full_basis:
                gains[j] = alpha / (eigenvalue + alpha)
            else:
                gains[j] = -eigenvalue / (eigenvalue + alpha)

        for group in range(groups):
            scores[group] = 0
        for i in range(n):
            var root = root_weights.unsafe_get(i)
            var diagonal: Float64 = 0 if spectrum.full_basis else 1
            var intercept_projection: Float64 = 0 if spectrum.full_basis else root
            for target in range(outputs):
                residuals[target] = 0 if spectrum.full_basis else data.y.unsafe_get(i * outputs + target)
            for j in range(columns):
                var entry = spectrum.basis.unsafe_get(i * columns + j)
                var value = gains[j] * entry
                diagonal += value * entry
                if fit_intercept:
                    intercept_projection += value * projected_weights.unsafe_get(j)
                for target in range(outputs):
                    residuals[target] += value * projected_y.unsafe_get(j * outputs + target)
            if fit_intercept:
                diagonal -= intercept_projection * root / mass
            for target in range(outputs):
                var residual = residuals[target] / diagonal
                var index = i * outputs + target
                var value: Float64
                if predictions:
                    # Undo the weighted centering to score on the original scale.
                    value = (data.y.unsafe_get(index) - residual) / root + data.y_offset.unsafe_get(target)
                    predictions.value().unsafe_set(index, value)
                else:
                    value = residual * residual
                    scores[target if per_target else 0] -= value
                if results:
                    results.value().unsafe_set(index * len(alphas) + candidate, value)
        if score_predictions:
            ref held_out = predictions.value()
            if per_target:
                for target in range(outputs):
                    scores[target] = _score_loo_predictions(
                        scoring, scorer, target_columns[target], _column(held_out, target), weights,
                    )
            else:
                scores[0] = _score_loo_predictions(scoring, scorer, y, held_out, weights)
        for group in range(groups):
            var score = scores[group]
            if not score_predictions:
                score /= Float64(n * (1 if per_target else outputs))
            if candidate == 0 or score > best_scores[group]:
                best_scores[group] = score
                best_alphas[group] = alpha
    return (best_alphas^, best_scores^)


def _default_alphas() -> ScalarOrVector:
    var values: List[Float64] = [0.1, 1.0, 10.0]
    return ScalarOrVector(values^)


def _configure_ridge_alpha[dtype: DType](
    mut model: Ridge[dtype], params: Dict[String, Float64],
) raises:
    model.alpha = ScalarOrVector(params["alpha"])


struct RidgeCVParams[Scorer: RidgeCVScorer = _NoRidgeCVScorer](Copyable, Movable):
    var alphas: ScalarOrVector
    var fit_intercept: Bool
    var scoring: Optional[String]
    var cv: Optional[LinearCV]
    var gcv_mode: Optional[String]
    var store_cv_results: Bool
    var alpha_per_target: Bool
    var scorer: Optional[Self.Scorer]

    def __init__(
        out self, var alphas: ScalarOrVector, fit_intercept: Bool,
        var scoring: Optional[String], var cv: Optional[LinearCV],
        var gcv_mode: Optional[String], store_cv_results: Bool, alpha_per_target: Bool,
        var scorer: Optional[Self.Scorer] = None,
    ):
        self.alphas = alphas^
        self.fit_intercept = fit_intercept
        self.scoring = scoring^
        self.cv = cv^
        self.gcv_mode = gcv_mode^
        self.store_cv_results = store_cv_results
        self.alpha_per_target = alpha_per_target
        self.scorer = scorer^


struct RidgeCV[dtype: DType = DType.float64, Scorer: RidgeCVScorer = _NoRidgeCVScorer](
    Copyable, LinearRegressor, WeightedSupervisedEstimator,
):
    """Dense ridge with leave-one-out or explicit cross-validation selection."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.dtype]
    comptime Prediction = NDArray[Self.dtype]
    comptime SampleWeight = NDArray[Self.dtype]
    comptime Params = RidgeCVParams[Self.Scorer]

    var alphas: ScalarOrVector
    var fit_intercept: Bool
    var scoring: Optional[String]
    var scorer: Optional[Self.Scorer]
    var cv: Optional[LinearCV]
    var gcv_mode: Optional[String]
    var store_cv_results: Bool
    var alpha_per_target: Bool
    var alpha_: ScalarOrVector
    var best_score_: ScalarOrVector
    var cv_results_: Optional[NDArray[Self.dtype]]
    var coef_: NDArray[Self.dtype]
    var intercept_: NDArray[Self.dtype]
    var n_features_in_: Int
    var _fitted: Bool

    def __init__(
        out self,
        var alphas: ScalarOrVector = _default_alphas(),
        *,
        fit_intercept: Bool = True,
        var scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        var cv: Optional[LinearCV] = None,
        var gcv_mode: Optional[String] = None,
        store_cv_results: Bool = False,
        alpha_per_target: Bool = False,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        self.alphas = alphas^
        self.fit_intercept = fit_intercept
        self.scoring = scoring^
        self.scorer = scorer^
        self.cv = cv^
        self.gcv_mode = gcv_mode^
        self.store_cv_results = store_cv_results
        self.alpha_per_target = alpha_per_target
        self.alpha_ = 0.0
        self.best_score_ = 0.0
        self.cv_results_ = None
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.n_features_in_ = 0
        self._fitted = False

    def __init__(
        out self,
        var alphas: ScalarOrVector = _default_alphas(),
        *,
        fit_intercept: Bool = True,
        var scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        cv: Int,
        var gcv_mode: Optional[String] = None,
        store_cv_results: Bool = False,
        alpha_per_target: Bool = False,
    ) raises:
        self = Self(
            alphas^, fit_intercept=fit_intercept, scoring=scoring^, scorer=scorer^, cv=LinearCV(cv),
            gcv_mode=gcv_mode^, store_cv_results=store_cv_results,
            alpha_per_target=alpha_per_target,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.alphas.copy(), self.fit_intercept, self.scoring.copy(), self.cv.copy(),
            self.gcv_mode.copy(), self.store_cv_results, self.alpha_per_target,
            self.scorer.copy(),
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.alphas = params.alphas.copy()
        self.fit_intercept = params.fit_intercept
        self.scoring = params.scoring.copy()
        self.scorer = params.scorer.copy()
        self.cv = params.cv.copy()
        self.gcv_mode = params.gcv_mode.copy()
        self.store_cv_results = params.store_cv_results
        self.alpha_per_target = params.alpha_per_target
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        alphas: Optional[ScalarOrVector] = None,
        fit_intercept: Optional[Bool] = None,
        scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        var cv: Optional[LinearCV] = None,
        gcv_mode: Optional[String] = None,
        store_cv_results: Optional[Bool] = None,
        alpha_per_target: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        if alphas:
            self.alphas = alphas.value().copy()
        if fit_intercept:
            self.fit_intercept = fit_intercept.value()
        if scoring:
            self.scoring = scoring.value().copy()
        if scorer:
            self.scorer = scorer^
        if cv:
            self.cv = cv^
        if gcv_mode:
            self.gcv_mode = gcv_mode.value().copy()
        if store_cv_results:
            self.store_cv_results = store_cv_results.value()
        if alpha_per_target:
            self.alpha_per_target = alpha_per_target.value()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        alphas: Optional[ScalarOrVector] = None,
        fit_intercept: Optional[Bool] = None,
        scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        cv: Int,
        gcv_mode: Optional[String] = None,
        store_cv_results: Optional[Bool] = None,
        alpha_per_target: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        return self.set_params(
            alphas=alphas, fit_intercept=fit_intercept, scoring=scoring, scorer=scorer^, cv=LinearCV(cv),
            gcv_mode=gcv_mode, store_cv_results=store_cv_results,
            alpha_per_target=alpha_per_target,
        )

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self()
        _ = cloned.set_params(self.get_params())
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._fitted

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, Optional(compact_vector(sample_weight).astype[DType.float64]()))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Float64,
    ) raises -> ref[self] Self:
        validate_xy(X, y)
        self._fit(X, y, Optional(full[DType.float64](Shape(X.shape[0]), sample_weight)))
        return self

    def _fit(mut self, X: Self.Input, y: Self.Target, weights: Optional[NDArray[DType.float64]]) raises:
        validate_xy(X, y)
        var mode = self.gcv_mode.or_else(String("auto"))
        if mode not in ("auto", "eigen", "svd"):
            raise Error("ValueError: RidgeCV gcv_mode must be auto, eigen or svd")
        var candidates = alpha_values(self.alphas)
        if len(candidates) == 0:
            raise Error("ValueError: RidgeCV requires at least one alpha")
        for alpha in candidates:
            if not isfinite(alpha) or alpha < 0 or (not self.cv and alpha == 0):
                if self.cv:
                    raise Error("ValueError: RidgeCV explicit-fold alphas must be finite and nonnegative")
                raise Error("ValueError: RidgeCV leave-one-out alphas must be finite and positive")
        if self.scoring:
            if self.scorer:
                raise Error("ValueError: provide either scoring or scorer to RidgeCV")
            ref metric = self.scoring.value()
            if not _is_regression_metric(metric):
                raise Error(t"ValueError: unsupported RidgeCV regression scorer '{metric}'")
        if self.cv:
            self._fit_folds(X, y, weights, candidates^, self.cv.value().copy())
            return
        var features = compact_matrix(X).astype[DType.float64]()
        var target = compact_vector(y) if y.ndim == 1 else compact_matrix(y)
        self._fit_loo(features, target.astype[DType.float64](), weights, candidates, mode)

    def _fit_folds(
        mut self, X: Self.Input, y: Self.Target,
        weights: Optional[NDArray[DType.float64]], var candidates: List[Float64],
        cv: LinearCV,
    ) raises:
        if self.store_cv_results or self.alpha_per_target:
            raise Error("ValueError: RidgeCV explicit folds require store_cv_results=False and alpha_per_target=False")
        check_finite(X, "X", "RidgeCV")
        check_finite(y, "y", "RidgeCV")
        var fit_weights = Optional[Self.SampleWeight](None)
        if weights:
            validate_weights(weights.value(), X.shape[0])
            fit_weights = weights.value().astype[Self.dtype]()
        var scoring = self.scoring.or_else(String("r2"))
        # sklearn forwards weights to fold scorers that accept them.
        var score_weights = fit_weights.copy() if scoring != "neg_max_error" else None
        var grid = Dict[String, List[Float64]]()
        grid["alpha"] = candidates^
        comptime Model = Ridge[Self.dtype]
        var scorer = _RidgeFoldScorer[Self.dtype, Self.Scorer](
            get_scorer[Model, Self.dtype](scoring), self.scorer.copy(),
        )
        comptime Adapter = DenseSupervisedAdapter[
            Model, Self.Target, Self.dtype, S=type_of(scorer),
        ]
        var adapter = Adapter(_configure_ridge_alpha[Self.dtype], scoring=scorer^)
        var search = GridSearchCV[Adapter](
            Model(fit_intercept=self.fit_intercept), grid, adapter,
            cv=Optional(cv._splits(X.shape[0])),
        )
        _ = search.fit(X, y, fit_weights, score_weights)
        ref best = search.best_estimator_()
        var score = search.best_score_()
        self.alpha_ = best.alpha.copy()
        self.best_score_ = ScalarOrVector(score)
        self.cv_results_ = None
        self.coef_ = best.coef_.copy()
        self.intercept_ = best.intercept_.copy()
        self.n_features_in_ = best.n_features_in_
        self._fitted = True

    def _fit_loo(
        mut self, X: NDArray[DType.float64], y: NDArray[DType.float64],
        weights: Optional[NDArray[DType.float64]],
        candidates: List[Float64], mode: String,
    ) raises:
        var data = preprocess_data(X, y, weights, self.fit_intercept, owner="RidgeCV")
        var outputs = data.y.shape[1]
        var per_target = self.alpha_per_target and outputs > 1
        var results = Optional[NDArray[DType.float64]](None)
        if self.store_cv_results:
            var samples = data.y.shape[0]
            var shape = Shape(samples, len(candidates)) if data.vector_target else Shape(samples, outputs, len(candidates))
            results = zeros[DType.float64](shape)
        var selection = _select_loo_alpha(
            data, y, weights, candidates, mode, self.fit_intercept, self.alpha_per_target and y.ndim == 2,
            self.scoring, self.scorer, results,
        )
        ref selected = selection[0]
        ref scores = selection[1]
        var solution = solve_ridge(
            data.X, data.y, List[Float64](length=outputs, fill=selected[0]) if not per_target else selected.copy(),
            "svd", None, 1e-4, False,
        )
        var intercept = set_intercept(
            solution.coef, data.X_offset, data.y_offset, data.X_scale, self.fit_intercept,
        )
        var learned_coef = public_coef(solution.coef, outputs == 1).astype[Self.dtype]()
        var learned_intercept = intercept.astype[Self.dtype]()
        var learned_results = Optional[NDArray[Self.dtype]](None)
        if results:
            learned_results = results.value().astype[Self.dtype]()
        self.alpha_ = ScalarOrVector(selected.copy()) if per_target else ScalarOrVector(selected[0])
        self.best_score_ = ScalarOrVector(scores.copy()) if per_target else ScalarOrVector(scores[0])
        self.cv_results_ = learned_results^
        self.coef_ = learned_coef^
        self.intercept_ = learned_intercept^
        self.n_features_in_ = data.X.shape[1]
        self._fitted = True

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, "RidgeCV")
        return public_prediction(linear_decision(X, canonical_coef(self.coef_), self.intercept_), self.coef_.ndim == 1)

    def score(self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None) raises -> Float64:
        return r2_score(y, self.predict(X), sample_weight)


def _configure_classifier_alpha[dtype: DType](
    mut model: RidgeClassifier[dtype], params: Dict[String, Float64],
) raises:
    model.alpha = ScalarOrVector(params["alpha"])


trait RidgeClassifierCVScorer(Copyable, Deinitable):
    """Score a fitted fold classifier or the leave-one-out decision proxy."""

    def score[E: LinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[E.SampleWeight],
    ) raises -> Float64:
        ...


struct _NoRidgeClassifierCVScorer(RidgeClassifierCVScorer, Copyable):
    def score[E: LinearClassifier & NumericClassifierClasses](
        self, estimator: E, X: E.Input, y: E.Target,
        sample_weight: Optional[E.SampleWeight],
    ) raises -> Float64:
        raise Error("ValueError: no custom RidgeClassifierCV scorer configured")


@fieldwise_init
struct _HeldOutClassifier(Copyable, LinearClassifier, NumericClassifierClasses):
    """Expose the spectral leave-one-out decisions as classifier responses."""

    comptime Input = NDArray[DType.float64]
    comptime ClassLabelDType = DType.int64
    comptime Target = NDArray[Self.ClassLabelDType]
    comptime Prediction = Self.Target
    comptime Decision = Self.Input
    comptime SampleWeight = Self.Input
    comptime Params = NoneType

    var n_classes: Int

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return self.copy()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        raise Error("ValueError: the leave-one-out classifier only scores held-out decisions")

    def __sklearn_is_fitted__(self) -> Bool:
        return True

    def get_classes(self) raises -> Self.Target:
        return arange[Self.ClassLabelDType](Int64(self.n_classes))

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return accuracy(y, self.predict(X), sample_weight)

    def decision_function(self, X: Self.Input) raises -> Self.Decision:
        return X.view_with_layout(X.shape, X.strides, X.offset)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        return X.argmax(1).astype[DType.int64]()


@fieldwise_init
struct _RidgeClassifierLOOScorer[S: RidgeClassifierCVScorer](RidgeCVScorer, Copyable):
    var proxy: _HeldOutClassifier
    var named: Optional[NamedScorer[_HeldOutClassifier, DType.float64]]
    var custom: Optional[Self.S]
    var labels: NDArray[DType.int64]

    def score[dtype: DType, E: Predictor](
        self, estimator: E, X: E.Input, y: NDArray[dtype],
        sample_weight: Optional[NDArray[dtype]],
    ) raises -> Float64:
        comptime if dtype == DType.float64 and E == _HeldOutRegressor:
            ref decisions = rebind[NDArray[DType.float64]](X)
            ref weights = rebind[Optional[NDArray[DType.float64]]](sample_weight)
            comptime if Self.S != _NoRidgeClassifierCVScorer:
                if self.custom:
                    return self.custom.value().score(self.proxy, decisions, self.labels, weights)
            if not self.named:
                raise Error("ValueError: no RidgeClassifierCV scorer configured")
            return self.named.value().score(self.proxy, decisions, self.labels, weights)
        else:
            raise Error("ValueError: expected Float64 leave-one-out decisions")


@fieldwise_init
struct _RidgeClassifierFoldScorer[dtype: DType, S: RidgeClassifierCVScorer](
    Copyable, TypedScorer,
):
    comptime Estimator = RidgeClassifier[Self.dtype]
    comptime Input = Self.Estimator.Input
    comptime Target = Self.Estimator.Target
    comptime Metadata = Optional[Self.Estimator.SampleWeight]

    var named: Optional[NamedScorer[Self.Estimator, Self.dtype]]
    var custom: Optional[Self.S]

    def score(
        self, estimator: Self.Estimator, X: Self.Input, y: Self.Target,
        metadata: Self.Metadata,
    ) raises -> Float64:
        comptime if Self.S != _NoRidgeClassifierCVScorer:
            if self.custom:
                return self.custom.value().score(estimator, X, y, metadata)
        if self.named:
            return self.named.value().score(estimator, X, y, metadata)
        return estimator.score(X, y, metadata)


struct RidgeClassifierCVParams[
    Scorer: RidgeClassifierCVScorer = _NoRidgeClassifierCVScorer,
](Copyable, Movable):
    var alphas: ScalarOrVector
    var fit_intercept: Bool
    var scoring: Optional[String]
    var cv: Optional[LinearCV]
    var class_weight: Optional[ClassWeight]
    var store_cv_results: Bool
    var scorer: Optional[Self.Scorer]

    def __init__(
        out self, var alphas: ScalarOrVector, fit_intercept: Bool, var scoring: Optional[String],
        var cv: Optional[LinearCV], var class_weight: Optional[ClassWeight], store_cv_results: Bool,
        var scorer: Optional[Self.Scorer] = None,
    ):
        self.alphas = alphas^
        self.fit_intercept = fit_intercept
        self.scoring = scoring^
        self.cv = cv^
        self.class_weight = class_weight^
        self.store_cv_results = store_cv_results
        self.scorer = scorer^


struct RidgeClassifierCV[
    dtype: DType = DType.float64, label_dtype: DType = DType.int64,
    Scorer: RidgeClassifierCVScorer = _NoRidgeClassifierCVScorer,
](Copyable, LinearClassifier, NumericClassifierClasses, WeightedSupervisedEstimator):
    """Dense ridge classifier with leave-one-out or explicit fold selection."""

    comptime Input = NDArray[Self.dtype]
    comptime Target = NDArray[Self.label_dtype]
    comptime Prediction = Self.Target
    comptime Decision = Self.Input
    comptime SampleWeight = Self.Input
    comptime ClassLabelDType = Self.label_dtype
    comptime Params = RidgeClassifierCVParams[Self.Scorer]

    var alphas: ScalarOrVector
    var fit_intercept: Bool
    var scoring: Optional[String]
    var cv: Optional[LinearCV]
    var class_weight: Optional[ClassWeight]
    var store_cv_results: Bool
    var scorer: Optional[Self.Scorer]
    var alpha_: Float64
    var best_score_: Float64
    var cv_results_: Optional[Self.Input]
    var classes_: Self.Target
    var coef_: Self.Input
    var intercept_: Self.Input
    var n_features_in_: Int
    var _encoding: Optional[LabelEncoding[Self.label_dtype]]

    def __init__(
        out self,
        var alphas: ScalarOrVector = _default_alphas(),
        *,
        fit_intercept: Bool = True,
        var scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        var cv: Optional[LinearCV] = None,
        var class_weight: Optional[ClassWeight] = None,
        store_cv_results: Bool = False,
    ) raises:
        comptime assert Self.dtype == DType.float32 or Self.dtype == DType.float64
        comptime assert (
            Self.label_dtype == DType.bool or Self.label_dtype.is_integral()
            or Self.label_dtype.is_floating_point()
        ), "labels must be Boolean or numeric"
        self.alphas = alphas^
        self.fit_intercept = fit_intercept
        self.scoring = scoring^
        self.scorer = scorer^
        self.cv = cv^
        self.class_weight = class_weight^
        self.store_cv_results = store_cv_results
        self.alpha_ = 0
        self.best_score_ = 0
        self.cv_results_ = None
        self.classes_ = zeros[Self.label_dtype](Shape(0))
        self.coef_ = zeros[Self.dtype](Shape(0))
        self.intercept_ = zeros[Self.dtype](Shape(0))
        self.n_features_in_ = 0
        self._encoding = None

    def __init__(
        out self,
        var alphas: ScalarOrVector = _default_alphas(),
        *,
        fit_intercept: Bool = True,
        var scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        cv: Int,
        var class_weight: Optional[ClassWeight] = None,
        store_cv_results: Bool = False,
    ) raises:
        self = Self(
            alphas^, fit_intercept=fit_intercept, scoring=scoring^, scorer=scorer^, cv=LinearCV(cv),
            class_weight=class_weight^, store_cv_results=store_cv_results,
        )

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(
            self.alphas.copy(), self.fit_intercept, self.scoring.copy(),
            self.cv.copy(), self.class_weight.copy(), self.store_cv_results,
            self.scorer.copy(),
        )

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.alphas = params.alphas.copy()
        self.fit_intercept = params.fit_intercept
        self.scoring = params.scoring.copy()
        self.scorer = params.scorer.copy()
        self.cv = params.cv.copy()
        self.class_weight = params.class_weight.copy()
        self.store_cv_results = params.store_cv_results
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        alphas: Optional[ScalarOrVector] = None,
        fit_intercept: Optional[Bool] = None,
        var scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        var cv: Optional[LinearCV] = None,
        var class_weight: Optional[ClassWeight] = None,
        store_cv_results: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        if alphas:
            self.alphas = alphas.value().copy()
        if fit_intercept:
            self.fit_intercept = fit_intercept.value()
        if scoring:
            self.scoring = scoring^
        if scorer:
            self.scorer = scorer^
        if cv:
            self.cv = cv^
        if class_weight:
            self.class_weight = class_weight^
        if store_cv_results:
            self.store_cv_results = store_cv_results.value()
        return self

    def set_params[origin: MutOrigin](
        ref[origin] self,
        *,
        alphas: Optional[ScalarOrVector] = None,
        fit_intercept: Optional[Bool] = None,
        var scoring: Optional[String] = None,
        var scorer: Optional[Self.Scorer] = None,
        cv: Int,
        var class_weight: Optional[ClassWeight] = None,
        store_cv_results: Optional[Bool] = None,
    ) raises -> ref[self] Self:
        return self.set_params(
            alphas=alphas, fit_intercept=fit_intercept, scoring=scoring^, scorer=scorer^, cv=LinearCV(cv),
            class_weight=class_weight^, store_cv_results=store_cv_results,
        )

    def __sklearn_clone__(self) raises -> Self:
        var cloned = Self()
        _ = cloned.set_params(self.get_params())
        return cloned^

    def __sklearn_is_fitted__(self) -> Bool:
        return Bool(self._encoding)

    def get_classes(self) raises -> Self.Target:
        check_is_fitted(self)
        return self.classes_.copy()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        self._fit(X, y, None)
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Self.SampleWeight,
    ) raises -> ref[self] Self:
        self._fit(X, y, Optional(sample_weight.copy()))
        return self

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin, weight_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
        *, ref[weight_origin] sample_weight: Float64,
    ) raises -> ref[self] Self:
        self._fit(X, y, Optional(scalar_weights(X, sample_weight)))
        return self

    def _fit(
        mut self, X: Self.Input, y: Self.Target, weights: Optional[Self.SampleWeight],
    ) raises:
        if self.scoring and self.scorer:
            raise Error("ValueError: provide either scoring or scorer to RidgeClassifierCV")
        # Like sklearn, combine class and sample weights on the full target
        # before either selection mode slices or rescales the weights.
        var prepared = fit_classifier_targets[weight_dtype=DType.float64](
            X, y, weights, self.class_weight, "RidgeClassifierCV",
        )
        if self.cv:
            self._fit_folds(X, y, prepared[0], prepared[2])
            return
        comptime LOOScorer = _RidgeClassifierLOOScorer[Self.Scorer]
        var scorer: Optional[LOOScorer] = None
        if self.scoring or self.scorer:
            var named: Optional[NamedScorer[_HeldOutClassifier, DType.float64]] = None
            if self.scoring:
                named = get_scorer[_HeldOutClassifier](self.scoring.value())
            # _RidgeGCV scores argmax indices of the encoded target and the
            # held-out decision matrix, even for a one-column binary fit.
            scorer = LOOScorer(
                _HeldOutClassifier(prepared[1].shape[1]), named^, self.scorer.copy(),
                prepared[1].argmax(1).astype[DType.int64](),
            )
        var regression = RidgeCV[Self.dtype, LOOScorer](
            self.alphas.copy(), fit_intercept=self.fit_intercept, store_cv_results=self.store_cv_results,
            scorer=scorer^,
        )
        regression._fit(X, prepared[1], Optional(prepared[2].copy()))

        var classes = prepared[0].classes_array()
        self.alpha_ = regression.alpha_[Float64]
        self.best_score_ = regression.best_score_[Float64]
        self.n_features_in_ = regression.n_features_in_
        swap(self.cv_results_, regression.cv_results_)
        self.classes_ = classes^
        swap(self.coef_, regression.coef_)
        swap(self.intercept_, regression.intercept_)
        self._encoding = prepared[0].copy()

    def _fit_folds(
        mut self, X: Self.Input, y: Self.Target, encoding: LabelEncoding[Self.label_dtype],
        weights: NDArray[DType.float64],
    ) raises:
        if self.store_cv_results:
            raise Error("ValueError: RidgeClassifierCV explicit folds require store_cv_results=False")
        comptime Model = RidgeClassifier[Self.dtype]
        var scoring = self.scoring.or_else(String("accuracy"))
        var named: Optional[NamedScorer[Model, Self.dtype]] = None
        if scoring != "accuracy":
            named = get_scorer[Model, Self.dtype](scoring)
        var candidates = alpha_values(self.alphas)
        if len(candidates) == 0:
            raise Error("ValueError: RidgeClassifierCV requires at least one alpha")
        for alpha in candidates:
            if not isfinite(alpha) or alpha < 0:
                raise Error("ValueError: RidgeClassifierCV explicit-fold alphas must be finite and nonnegative")
        check_finite(X, "X", "RidgeClassifierCV")
        validate_weights(weights, X.shape[0])

        # GridSearchCV's dense adapter accepts Int64 targets. Retain exact
        # integer values while gathering arbitrary input strides, and treat
        # a single target column as a vector for stratification.
        var rows = y.shape[0]
        var cols = y.shape[1] if encoding.multilabel else 1
        var labels = zeros[DType.int64](Shape(rows, cols) if encoding.multilabel else Shape(rows))
        for i in range(rows):
            for j in range(cols):
                labels.unsafe_set(i * cols + j, Int64(_label(y, i, j)))
        ref cv = self.cv.value()
        var splits = cv._splits(rows) if encoding.multilabel else cv._classification_splits(labels)
        var fit_weights = Optional(weights.astype[Self.dtype]())
        var grid = Dict[String, List[Float64]]()
        grid["alpha"] = candidates^
        comptime FoldScorer = _RidgeClassifierFoldScorer[Self.dtype, Self.Scorer]
        comptime Adapter = DenseSupervisedAdapter[Model, Model.Target, Self.dtype, S=FoldScorer]
        var search = GridSearchCV[Adapter](
            Model(fit_intercept=self.fit_intercept), grid,
            Adapter(_configure_classifier_alpha[Self.dtype], scoring=FoldScorer(named^, self.scorer.copy())),
            cv=Optional(splits^),
        )
        var score_weights = None if _is_unweighted_scorer(scoring) else fit_weights.copy()
        _ = search.fit(X, labels, fit_weights, score_weights)
        ref best = search.best_estimator_()
        var classes = encoding.classes_array()
        var score = search.best_score_()
        self.alpha_ = best.alpha[Float64]
        self.best_score_ = score
        self.n_features_in_ = best.n_features_in_
        self.cv_results_ = None
        self.classes_ = classes^
        self.coef_ = best.coef_.copy()
        self.intercept_ = best.intercept_.copy()
        self._encoding = encoding.copy()

    def _decision_matrix(self, X: Self.Input) raises -> Self.Decision:
        check_is_fitted(self)
        check_predict_input(X, self.n_features_in_, "RidgeClassifierCV")
        return linear_decision(X, canonical_coef(self.coef_), self.intercept_)

    def decision_function(self, X: Self.Input) raises -> Self.Decision:
        var decision = self._decision_matrix(X)
        return public_prediction(decision, decision.shape[1] == 1)

    def predict(self, X: Self.Input) raises -> Self.Prediction:
        var decision = self._decision_matrix(X)
        return self._encoding.value().labels_from_decision(decision)

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64:
        return accuracy(y, self.predict(X), sample_weight)
