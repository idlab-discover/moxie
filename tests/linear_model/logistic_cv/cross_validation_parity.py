"""UNIMPLEMENTED parity test: dense `LogisticRegressionCV` (all solvers, scorers, folds) versus scikit-learn.

Intent: agreement of Moxie `LogisticRegressionCV` with `sklearn.linear_model.LogisticRegressionCV(...,
use_legacy_attributes=False)`: Cs_, C_, l1_ratio_, l1_ratios_ (None -> [1.0 if penalty == "l1" else 0.0]),
classes_, coef_, intercept_, coefs_paths_ and scores_ (raveled), n_iter_, decision_function, predict,
predict_proba and weighted score; plus the legacy attribute layout (use_legacy_attributes=True: C_, l1_ratio_,
l1_ratios_, per-class dict coefs_paths_/scores_ with shapes, n_iter_ whose (folds, Cs, ratios) axis order is the
transpose of the new layout) for selected cases; and the rejection contract (native "ValueError:" / "TypeError:"
prefix matching sklearn; weighted fits with scorers that do not accept sample_weight raise TypeError). The old pin
(4358542a, 1.10.dev) had `use_legacy_attributes`, `l1_ratios`, a deprecated `penalty`, and solvers newton-cd /
newton-cd-gram; check what 1.9.1 has and drop or adapt the rest. Old-pin quirk: binary folds passed pos_label twice
for qualified label scorers (f1_macro etc.), worked around by dropping the scorer's pos_label=None; re-check.
Sanity: for some (dtype, classes) accuracy and neg_log_loss select different C_, and likewise accuracy vs
balanced_accuracy. Boolean y: classes_ and predict keep bool dtype. For the custom scorer only the per-fold
argmax winner over Cs is required to match in addition to values.

Scenarios (Float32 and Float64; default_rng(812); classes 2, 3, 5 with labels [-3, 8, 12, 40, 90][:classes];
73x4 with class shift .35*index; 22 probe rows; sw from {0, .2, 1, 1.3, 2.5}). Scoring grid: Cs [.1,1,10], cv 3,
refit, max_iter 120, tol 1e-5 (F32) / 1e-8 (F64), solver newton-cholesky. Fixed two-fold `splits`: one test fold
holds every other row of the last class (single-class test fold), the other is rows[37:] / rows[:37].
- Binary bool y: defaults (lbfgs, Cs [.1,1,10], cv 3, tol 1e-4); (n,1) bool y neg_log_loss nonrefit balanced weighted.
- Named scorers: accuracy, "warn" (old pin sentinel), balanced_accuracy, matthews_corrcoef, neg_log_loss,
  neg_brier_score, d2_log_loss_score, d2_brier_score; every regression scorer (d2_absolute_error_score,
  explained_variance, r2, neg_ max_error / MAE / MAPE / MSE / MSLE / median AE / RMSE / RMSLE; log-error scorers on
  y+4) plain and, unless unweighted-only (neg_max_error), weighted nonrefit balanced with (n,1) y; likelihood
  scorers (positive_likelihood_ratio, neg_negative_likelihood_ratio) binary, refit and nonrefit; partition scorers
  (adjusted_rand, rand, fowlkes_mallows, homogeneity, completeness, v_measure, mutual_info, adjusted_mutual_info,
  normalized_mutual_info) plain and, for 3 classes, nonrefit on `splits` (missing class); neg_log_loss on `splits`
  with class_weight {-3: 1.7}, no intercept, weighted; balanced_accuracy and matthews_corrcoef weighted on
  `splits`; brier / d2 scorers weighted with {-3: 1.7} on splits chosen to avoid a degenerate D^2 baseline;
  average_precision (binary labels {-3,1} in F32 / {1,8} in F64 so label 1 sits at either end) and top_k_accuracy
  plain and weighted balanced; precision/recall/f1/jaccard x macro/micro/weighted plain and weighted on splits, plus
  unqualified binary versions; roc_auc (binary), roc_auc_ovr, _ovr_weighted, _ovo, _ovo_weighted plain, weighted
  (binary or ovr), and missing-class splits for multiclass ovr_weighted/ovo/ovo_weighted.
- Custom callable scorer class_probability(est, X, y, sample_weight): weighted mean predicted probability of the true
  class + .01*classes_[0] + (.02 if sample_weight is None): unweighted, sample-weight nonrefit, class-weight
  {-3: 1.7}, both weights on splits with balanced; (n,1) y.
- lbfgs scenarios (Cs 10, max_iter 100, tol 1e-7; non-default use cv 3, Cs [1,.04,.4]): defaults (Cs 10, default
  StratifiedKFold(5), tol 1e-4), ordered, nonrefit, weighted ((n,1) y), balanced, explicit {-3: 1.7}, unpenalized
  (Cs [.1, inf]), no-intercept, short-budget (max_iter 1), tie (zero X and probes, no intercept), explicit-splits
  (one training fold omits the last class; columns still use the global sorted class domain). newton-cg and
  newton-cholesky replay defaults/nonrefit/balanced/unpenalized/no-intercept/tie. newton-cd (binary only) and
  newton-cd-gram replay nonrefit/weighted/unpenalized/no-intercept/tie with l1_ratios [.45,1,0] ([0] for
  unpenalized), tol 1e-5/1e-6, nonrefit Cs [1,.25,.4] plus an l1-only nonrefit variant.
- Explicit penalty grid (Cs [1,.25,.4], cv 3, no intercept, weighted, refit F/T): lbfgs l2 with l1_ratios
  [.45,1]; newton-cd-gram l2 [1,.45], l1 omitted ratios, l1 [.45,0], elasticnet [.45,1,0], elasticnet [1].
- Legacy-layout snapshots for: ordered, short-budget, nonrefit, scoring-accuracy, newton-cd-gram elasticnet mixed
  nonrefit, l1 omitted refit, l1 mixed refit.
- Deviance scorers (neg_mean_poisson_deviance, neg_mean_gamma_deviance): 1 feature [-5,0,5] tiled x8, labels
  [2,7,13] (rows 4/5 swapped), held-out folds {4,5,7,8} and {13,14,16,17}, Cs [1,10,100], unweighted and weights
  1 + row%4.
- liblinear (default_rng(64); 63x5 binary {-3,8}; Cs [.8,.06,2.5], cv 3, random_state 392, tol 1e-8, max_iter
  200; sw from {0,.3,1,2}): primal-l2, primal-l1 (l1_ratios [1,1]), dual-l2, explicit penalty l1 with l1_ratios
  [.25,0] x refit (intercept_scaling 2.3, balanced, weighted), nonrefit no-intercept, short-budget (max_iter 2,
  intercept_scaling .6).
- sag/saga (default_rng(316) per classes 2 and 3; 57x4 shift .8*code, row 0 scaled x4 so it is absent from some
  fold's training set but still drives the step size; Cs [.75,.06,2.5], cv 3, max_iter 2, tol 0, random_state 937;
  sw from {0,.3,1,2}): sag; saga l1_ratios [0,.35,1]; saga penalty l1; saga elasticnet [.35,.85] x short-budget,
  averaged-short-budget (nonrefit, no intercept), converged (max_iter 1600, tol 2e-5; Float32 also vs a widened
  Float64 reference); sag unpenalized Cs [inf, 2.5]; 3-class saga with a fold missing the first class.
- Rejections (Float64; X arange(24).reshape(12,2), y = arange(12)%2; Cs 3, cv 3): Cs 0, tol -1, one class, cv 13,
  sw length 11, inf X, lbfgs + l1_ratios [.5], negative ratio, newton-cd multiclass, liblinear multiclass /
  mixed ratios / elasticnet / dual+l1 / random_state -1 / one-class training fold, lbfgs dual, sag l1 and
  elasticnet, saga dual, penalty "none", unknown scorer, "f1_binary", multiclass "precision", single-label
  jaccard_samples, multiclass positive_likelihood_ratio, weighted/class-weighted likelihood-ratio,
  adjusted_rand_score and neg_max_error (TypeError), gamma deviance with zero encoded target, multiclass roc_auc,
  average_precision with a fold missing a class, weighted / class-weighted ovo, explicit lbfgs l1 and elasticnet,
  elasticnet with missing, empty or >1 l1_ratios.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1) - rtol 1e-12 unless noted:
- l1_ratio(s) atol 1e-15. Cs/C/scores/score atol 3e-7 (F32) / 3e-12 (F64); probability-type and custom scorers
  2e-6 / 2e-8. Float32 regression scorer scores rtol 2e-6; Float32 nonrefit C_ with regression/custom scorers
  rtol 1e-7 (fold-averaged C rounding).
- n_iter_: in [0, max_iter] only, except short-budget/tie (exact) and sag/saga (Float64 exact, Float32 atol 16).
- liblinear coef/intercept/path/probability 2e-6, decision 5e-6. sag/saga 2e-12 (F64) / 3e-6 (F32); converged
  Float32 vs native-dtype reference coef/intercept 2e-4, path 1.5e-3, decision 5e-4, probability 5e-5, and vs the
  widened Float64 reference path/probability 2e-7, n_iter exact.
- newton-cd(-gram): coef/intercept 2e-6, path 1e-5, decision 5e-6, probability 5e-7.
- lbfgs etc.: Float64 2e-5; Float32 coef/intercept 1e-3, path 3e-3, decision 2e-3, probability 4e-4; short-budget
  4e-5; defaults path 8e-3 (F32) / 3e-3 (F64). newton-cg/newton-cholesky non-path 3e-6 (probability 5e-7), F32
  defaults path 5e-3. Float32 "-scoring-" cases non-path: coef/intercept 6e-6, decision 2e-5, probability 3e-6.
- Float32 binary defaults: one fold score may flip on a single sample whose |decision| < 1e-3; each fold score is
  recomputed from its own path (atol 3e-7) and all other fold scores compared at atol 3e-7.

Native side: tests/linear_model/logistic_cv/cross_validation.mojo (built per Float32/Float64 via
`MOXIE_LOGISTIC_CV_TEST_BITS`, and with `MOXIE_LOGISTIC_CV_BOOLEAN_LABELS=1` for boolean y) and
tests/linear_model/logistic_cv/custom_scoring.mojo (custom-scorer fixture entry point); six binaries in all.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/logistic_cv/cross_validation_parity.py`.
"""
