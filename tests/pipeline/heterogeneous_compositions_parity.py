"""UNIMPLEMENTED parity test: dense heterogeneous classifier pipelines (tree, GaussianNB) vs scikit-learn.

Intent: compare Moxie `StandardScaler -> DecisionTreeClassifier` and `StandardScaler -> GaussianNB` pipelines
with sklearn `make_pipeline`. Checks classes, held-out predictions, accuracy score, `predict_proba`, and
`set_params` + refit on shifted labels; plus nested GaussianNB with string labels. The old file also ran
`select_k_best_cv_parity.py` and `calibrated_pipeline_parity.py` as the remaining two of "four dense
heterogeneous checks"; those have their own stubs.

Scenarios:
- `i=arange(12)`, `group=i%2`, `X=[i//2 + 2*group, 10 + (7i)%19 + 3*group]`, `y = 7 if group==0 else -2`;
  query `i=arange(4)`: `[2i+0.5, 12 + (5i)%11]`, truth `7 if i even else -2`
- tree: `DecisionTreeClassifier(random_state=0, max_depth=2)` on Float32; refit with
  `decisiontreeclassifier__max_depth=1` on `y+10`
- gaussian: `GaussianNB()` on Float64; refit with `gaussiannb__var_smoothing=0.05` on `y+10`
- nested `StandardScaler -> Pipeline(StandardScaler -> GaussianNB)` with labels `"zebra"/"ant"` then refit
  `"bee"/"yak"`: class order exact

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- classes, predictions, score: exact; tree probabilities: exact
- GaussianNB probabilities: atol 1e-12

Native side: tests/pipeline/test_heterogeneous_compositions.mojo (sections tree, gaussian; lines
`gaussian_string_classes`, `gaussian_string_refit`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/heterogeneous_compositions_parity.py`.
"""
