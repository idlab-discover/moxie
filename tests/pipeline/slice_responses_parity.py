"""UNIMPLEMENTED parity test: responses, classes and `predict_proba` availability of borrowed Pipeline slices.

Intent: compare Moxie pipeline slices (flat `pipe[:]`, `pipe[1:]`, `pipe[-1:]`, `pipe[:-1]`, `pipe[:0]` and
"immediate" slices of a nested `Pipeline([("first", pipe[0]), ("tail", pipe[1:])])`) with sklearn slicing.
Checks `predict_log_proba` / `decision_function` / `score_samples` values, `classes_` before and after a
parent refit, and `hasattr(view, "predict_proba")` tracking the terminal SVC `probability` flag.

Scenarios:
- Float64; X = 9 rows `[[-6,-3],[-5,-2],[-4,-3],[-3,-2],[3,3],[4,2],[5,3],[6,2],[0,9]]`,
  query `[[-4,-2],[5,2],[0,18]]`, y = `[-2]*4 + [7]*5` (Int64)
- classifier `make_pipeline(StandardScaler(), StandardScaler(with_mean=False), LogisticRegression(tol=1e-10))`:
  before fit `pipe[:0]`, `pipe[:-1]`, `pipe[-1:]` have no `classes_`; full log-proba and decision, immediate
  log-proba, immediate tail decision (on first-step output), flat tail log-proba, leaf decision (on
  prepared input)
- classes: flat_full, immediate_full, immediate_tail, flat_tail, flat_leaf; after refit on labels
  `[13]*4 + [3]*5` the previously taken immediate/tail/leaf slices report the new classes
- outlier `StandardScaler -> StandardScaler(with_mean=False) -> LocalOutlierFactor(n_neighbors=2,
  novelty=True)`: `score_samples` for full, tail, leaf, immediate; tail after parent refit on `X + 2`
- probability availability: `make_pipeline(StandardScaler(), StandardScaler(), SVC(probability=False))`, nine
  views (`nested[:]`, `nested[-1:]`, `pipe[:]`, `pipe[1:]`, `pipe[-1:]`, `nested[:-1]`, `pipe[:-1]`,
  `nested[:0]`, `pipe[:0]`), flags recorded with `probability` = False, True, False

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes and availability flags: exact
- classifier responses: atol 1e-7; outlier scores: atol 1e-12

Native side: tests/pipeline/test_pipeline_slice_responses.mojo (sections classifier, outlier, classes,
probability_availability)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/slice_responses_parity.py`.
"""
