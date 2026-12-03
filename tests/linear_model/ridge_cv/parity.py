"""UNIMPLEMENTED parity test: dense `RidgeCV` / `RidgeClassifierCV` (efficient LOO and explicit folds) vs sklearn.

Intent: agreement of Moxie `RidgeCV` (alpha_ exact, scalar-vs-array alpha_, n_features_in_, coef_, intercept_,
best_score_, predict, score, cv_results_ shape/values when store_cv_results) with `sklearn.linear_model.RidgeCV`
across gcv_mode None/auto/eigen/svd, alpha_per_target, sample weights (array/scalar), named regression scorers,
callable scorers and explicit cv (KFold / shuffled / TimeSeriesSplit); and of `RidgeClassifierCV` (alpha_, classes_,
predict, score exact; coef_, intercept_, decision_function, best_score_, cv_results_) including class_weight and
classifier scorers. Rejection contract: native error starting with the same exception type (ValueError or
TypeError) wherever sklearn raises. Independent LOO check ("brute" cases): each cv_results_ column equals explicit
leave-one-out refits of `Ridge(solver="svd")` in Float64 (weighted squared error, or raw predictions when scoring).
At least one case must pick distinct per-target alphas. Native intercept_ is always length n_targets.

Scenarios - RidgeCV (numpy default_rng(8149); Float32 and Float64; default alphas (.01,.1,1,10,100)):
- (n,p) 27x5, 9x9, 8x15; X ~ N(.5,1); y = 1.5x0 - x1 + .3 noise; Y = [y, noise, zeros]; weights uniform(.1,2) with
  weights[1] = 0; x gcv_mode None/auto/eigen/svd: vector (brute); (n,1) column, per-target, scalar weight .7;
  per-target 3 targets weighted (brute); joint no-intercept weighted; no-results (store False, scalar weight 3,
  scalar alpha .33); rank-deficient (col0 = col1, col2 = 0) weighted.
- per-target-distinct (alphas .001, 1, 1e4; brute); first-tied-candidate (zero y, alphas 7, .2, 2: first wins);
  weighted-constant-target (alpha .5; brute). Rejections: alpha 0 in LOO grid, negative alpha, gcv_mode "cholesky",
  mismatched rows, inf target.
- Folds (23x5): cv 4, shuffled KFold(4, shuffle, random_state=41), TimeSeriesSplit(3) materialised x vector;
  weighted column r2; weighted multioutput neg_mean_squared_error no-intercept; weighted default scorer; alpha 0 on 2
  features. Also alpha 0 TimeSeriesSplit (first fold amplifies Float32 rounding), neg_max_error weighted (sklearn
  warns it ignores weights), neg_mean_absolute_error scalar weight 2; d2_absolute_error_score, explained_variance,
  neg MAPE, gamma deviance, poisson deviance, MSLE, median AE, RMSE, RMSLE on y + 12; tie (zero y); 6-fold on 6 rows
  with r2 (undefined R^2 warnings ignored, NaN best_score_ must match NaN). Rejections: store_cv_results with cv,
  alpha_per_target with cv, cv=1, negative alpha, scoring "invalid".
- LOO named scorers (default_rng(3643); 21x5 and 8x12; y = 10 + x0 - .5x1 + .3 noise): every regression scorer in
  {d2_absolute_error_score, explained_variance, neg_max_error (unweighted), neg_mean_absolute_error,
  neg_mean_absolute_percentage_error, neg_mean_gamma_deviance, neg_mean_poisson_deviance, neg_mean_squared_error,
  neg_mean_squared_log_error, neg_median_absolute_error, neg_root_mean_squared_error,
  neg_root_mean_squared_log_error, r2} with eigen mode and weights uniform(.2,3) (brute); joint RMSE svd; per-target
  r2 svd; per-target neg_max_error; scalar weight 2 per-target MAE; no-intercept r2; MAE without stored results.
  Rejections: invalid scorer, weighted neg_max_error, multioutput joint neg_max_error, gamma deviance on non-positive
  y, r2 with a zero weight.
- Callable scorer score(est, X, y, sample_weight) = .25 + .01*X[0,0] + .05*y.ndim - MAE(y, pred, sw): LOO vector,
  scalar-weighted column, per-target column, per-target svd, joint eigen (all brute); zero-weight rejection; folds
  unweighted (cv 4), weighted shuffled, scalar-weighted time series. For cv or scorer cases the oracle receives a
  scalar weight expanded to a vector (native expands once).

Scenarios - RidgeClassifierCV (default_rng(52501); grid (.01,.1,1,10,100)):
- (n,p) 26x5, 9x9, 9x13 with last column = first; binary labels {-7,3}; multiclass [-7,3,42] cycled; 3-column
  multilabel; weights uniform(.1,2), weights[2]=0: binary; (n,1) column with scalar weight .75 + balanced;
  multiclass weighted with class_weight {-7:.5, 3:1.7}; multiclass unweighted no-intercept no-results; multilabel
  weighted balanced; multilabel no-intercept. first-tie (zero X, alphas 2, .1, .1). Rejections: alpha 0 in LOO grid,
  negative alpha, inf features, (n,1) weights, 2-column mixed target matrix.
- LOO named scorers (default_rng(1381); 32x4 and 16x23): binary accuracy; (n,1) binary roc_auc; multiclass f1_macro
  weighted + dict class_weight; top_k_accuracy weighted no-intercept no-results; multiclass average_precision;
  multilabel accuracy weighted balanced; binary accuracy with a zero weight. Callable (.5 + .25*decision[0] +
  .125*n_classes + score): binary column scalar weight .75, multiclass linspace weights + dict, multilabel balanced.
  Rejections: invalid scorer, binary average_precision with labels {-7,3}, adjusted_rand_score (no sample_weight).
- Folds (30x5): stratified binary cv 4; stratified column accuracy weighted balanced; stratified multiclass cv 3
  dict weights; shuffled multiclass scalar .75 no-intercept balanced; TimeSeriesSplit binary; KFold multilabel
  accuracy; balanced_accuracy; f1 on {0,1}; f1_macro; recall_weighted (shuffled); jaccard_samples; matthews_corrcoef;
  roc_auc weighted; average_precision time series; average_precision with a single-class validation fold;
  top_k_accuracy; adjusted_rand_score with weighted fit (unweighted metric); callable binary/multiclass/multilabel;
  alpha [0.0] singleton grid accepted; first tied alpha (zero X, 8, .1, 2); boolean y LOO (linspace weights,
  balanced) and boolean (n,1) y with cv 3. Rejections: invalid scorer, store_cv_results with cv, negative alpha, cv=1.
- Classifier dtypes: coef_, intercept_ (when fitted) and cv_results_ keep the input dtype.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- rtol = atol = 2e-10 (Float64), 4e-6 (Float32) for all floating outputs and the brute LOO identity.
- Float32 fold-zero-alpha-sensitive best_score_: 2e-5. alpha_, classes_, predictions and classifier score exact.

Native side: tests/linear_model/ridge_cv/parity_driver.mojo (binary passed as argv[1]; reads regression and
`classifier=1` fixture lines; the callable scorers mirror tests/linear_model/ridge_cv/callable_scorer.mojo).

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/ridge_cv/parity.py`.
"""
