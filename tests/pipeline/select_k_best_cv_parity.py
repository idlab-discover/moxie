"""UNIMPLEMENTED parity test: SelectKBest -> SVC pipeline under StratifiedKFold cross-validation.

Intent: compare a Moxie dense `SelectKBest(k=1) -> SVC` pipeline evaluated over `StratifiedKFold` folds with
sklearn `make_pipeline(SelectKBest(k=1), SVC())` + `StratifiedKFold().split`. Checks per-fold accuracy, the
feature selected in each fold, out-of-fold predictions, and full-data / `set_params(k=2)` refit supports.

Scenarios:
- Float64; `i=arange(40)`, `group=i%2`, features
  `[(7i)%17/4 + group, (11i)%13/4 + group*(i<25), (13i)%19/4 + 2*group*(i>=25), (3i)%11/4]`
  (informative feature changes across rows so folds pick different columns), `y = 9.0 if group==0 else -3.0`
- default `StratifiedKFold()` (5 folds, no shuffle); per fold `(score, selected feature index)`;
  `(test index, prediction)` pairs
- guard: at least one fold selects a different feature than the full-data `SelectKBest(k=1)`
- `full_support` (k=1) and `refit_support` (k=2) indices

Tolerances:
- exact

Native side: tests/pipeline/test_select_k_best_cv.mojo (lines `fold`, `prediction`, `full_support`,
`refit_support`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/select_k_best_cv_parity.py`.
"""
