"""UNIMPLEMENTED parity test: dense `LogisticRegression` across all solvers versus scikit-learn.

Intent: agreement of Moxie `LogisticRegression` (classes_, coef_, intercept_, n_iter_, decision_function, predict,
predict_proba, predict_log_proba, weighted score, n_features_in_) with `sklearn.linear_model.LogisticRegression`
for solvers lbfgs (default), newton-cholesky, newton-cg, liblinear, sag, saga and the pin's newton-cd /
newton-cd-gram (the old pin 4358542a was 1.10.dev; check which solvers, `penalty` deprecation semantics
("deprecated" default, penalty driven by `l1_ratio` + C=inf for unpenalized, explicit penalty="elasticnet"/"l1"/None)
exist in 1.9.1 and drop or adapt the rest). Contracts also checked:
- sklearn dtypes: coef_/intercept_ keep the input dtype (liblinear: always Float64); n_iter_ is int32 of shape (1,);
  classes_ keep the label dtype (int labels and boolean y).
- Rejections: native error starting "ValueError:" exactly where sklearn raises ValueError. newton-cd L1 line-search
  failure: sklearn raises ConvergenceWarning "fallback for non-zero L1"; native error mentions "newton-cd line search
  failed with a nonzero L1 penalty".
- Solver diagnostics from sklearn's verbose=2 trace: newton-cholesky backtracking reaches "line search iteration=2";
  newton-cg reports "detected a negative curvature"; exactly singular unpenalized Hessian emits LinAlgWarning.
- Float64 inference identity: given the native decision, sklearn's predict_proba reproduces native probabilities
  (rtol 2e-15, atol 2e-16); given native probabilities, predict_log_proba reproduces native log-probabilities
  (rtol 2e-15, atol 2e-15).
- Warm start: fit, then set C=refit_C with warm_start=True and refit (second fit compared).
- Float32 cases (non-liblinear) are also compared against a widened Float64 reference; for binary widened results
  log_probability is recomputed from the Float32-rounded positive-class probability (1 - p rounding).
  Float32 newton-cholesky/newton-cd-gram unpenalized multinomial may fail on the pin with "Buffer dtype mismatch"
  (Float64 zero padding); then only the widened reference is used.

Scenarios (each Float32 and Float64; labels drawn from [-3, 8, 23, 157, 201]):
- lbfgs / newton-cholesky / newton-cg (default_rng(842)): classes 2, 3, 5 x scenarios default ((n,1) y, C 1,
  tol 1e-4), no-intercept (X + 2), weighted (sw uniform(.35,2), sw[0]=0), balanced, explicit class_weight
  {-3: 2.0}, unpenalized (C inf), warm (refit_C 1.8), zero-iter, one-iter, wide (14x24), signed (sw[0] = -.05);
  87x5 otherwise, class-informative shift +.8, 13 prediction rows, C .7, tol 1e-8, max_iter 100. Binary default and
  balanced also with boolean y. Invalid (eye(4)): one class, sample_weight length 3, multilabel indicator y.
  Edge: duplicated column 6x2 unpenalized (newton-cholesky singular + LinAlgWarning; newton-cg singular; newton-cg
  single feature); newton-cg stationary (zero X, exact n_iter); newton-cholesky singular with max_iter 2;
  near-singular make_classification(10, 20, random_state=42) with C 1e30; newton-cg negative curvature
  (X [-8,-2,-1,1,2,8], sw [-1,1,1,1,1,-1], C .7, no intercept); newton-cholesky backtracking (default_rng(41):
  9x3 integers*2^k, 3 classes, sw 2^k, C .01, max_iter 7, exact n_iter).
- liblinear (default_rng(481); 53x5 binary {-3,8}; C .7, tol 1e-8, max_iter 200, random_state 42): modes l2-primal,
  l2-dual (dual=True), l1 (l1_ratio 1) x default, wide-no-intercept (X[:8].T), signed weights (sw[:2] = [0,-.5]),
  balanced, explicit class_weight + intercept_scaling 2.3, drop-class (weights zero out class 8), warm-refit (C .4,
  max_iter 3, exact n_iter), zero-iter, one-iter (seed 19); explicit penalty="l1"; feature value 1e30 with
  max_iter 0 accepted. Invalid: multiclass, one class, elasticnet ratio .5, dual + l1, C inf, penalty None, tol 0,
  feature value nextafter(1e30, inf).
- sag / saga (default_rng(731); make_classification(73, 7, n_informative 4, n_redundant 0, class_sep .85,
  random_state 313) for 2 and 3 classes; C .14, tol 2e-6, max_iter 2000, random_state 42; sw[:2] = [0,-.2]):
  sag-l2, saga-l2, saga-l1 (ratio 1), saga-elasticnet (ratio .55) x fit, signed (explicit class_weight, no
  intercept), balanced, warm-refit (max_iter 3, C .4, exact), zero-iter, one-iter (seed 19). Per solver: penalty
  None and C inf with ratio .55 (max_iter 15, exact), intercept-only (zero X, exact), zero-step budget (zero X,
  max_iter 0, no intercept, C inf); saga explicit penalty="elasticnet". L1 fits must match the exact zero pattern
  (some zero and some nonzero). Invalid: sag + l1, sag + elasticnet, saga + dual, zero X without intercept and C inf
  (invalid step size).
- newton-cd (default_rng(1042); 83x7 last column zero, binary; C .42, tol 1e-6 (F32) / 1e-8 (F64); sw[:2] =
  [0,-.05]): l1_ratio 0, .65, 1 x fit, no-intercept, balanced with clipped weights, warm (refit_C .2), zero-iter,
  one-iter; unpenalized; signed balanced; Float64 L1 line-search failure (ratio 1, balanced, signed sw); multiclass
  rejected. L1/elastic-net fits match the exact zero pattern.
- newton-cd-gram: replay of every valid newton-cd case, plus (default_rng(541); 100x5 last column zero, 3 classes
  via argmax of logits; C .32, tol 4e-6 / 1e-8; sw[0] = 0) l2, elasticnet .65, l1, unpenalized x fit, no-intercept,
  balanced, warm (refit_C .25), zero-iter, one-iter; intercept-only (zero X); signed explicit weights; explicit
  penalty="elasticnet"; dual rejected.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1) - absolute only (rtol 0):
- classes, predictions, n_features_in_ exact; n_iter_ exact when max_iter <= 1, backtracking or flagged exact, and
  for Float64 sag/saga; otherwise only 1 (0 for liblinear) <= n_iter_ <= max_iter. score 1e-7.
- liblinear: decision/log_proba 5e-6, others 2e-6.
- sag/saga: Float64 log_proba 3e-9, others 5e-10; Float32 vs native-dtype reference decision/log_proba 2e-5, others
  5e-6; Float32 vs widened reference 3e-6.
- other solvers: Float32 vs native-dtype reference decision/log_proba 3e-3, others 9e-4; otherwise
  decision/log_proba 5e-6, others 2e-6. Float32 unpenalized multiclass newton-cg vs native-dtype reference compares
  class contrasts (coef/decision centred across classes; CG drifts along the shared class offset).

Native side: tests/linear_model/logistic/parity_driver.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/linear_model/logistic/parity.py`.
"""
