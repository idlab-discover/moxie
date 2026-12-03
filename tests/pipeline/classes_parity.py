"""UNIMPLEMENTED parity test: `classes_` forwarding through nested pipelines vs scikit-learn.

Intent: check that Moxie nested pipelines (`StandardScaler -> Pipeline(StandardScaler -> classifier)`) expose
the same `classes_` as `sklearn.pipeline.make_pipeline` at every level (terminal estimator, inner pipeline,
outer pipeline), and that clone/refit/frozen wrappers update or preserve class order exactly. Also compares
`predict_proba` column order and string-label predictions.

Scenarios:
- `X = arange(6).reshape(-1,1)`; integer labels `[7,7,7,-2,-2,-2]`
- `LogisticRegression` (Float64/Int64): direct and nested classes, `predict_proba(X)`, `clone(pipe).fit(X,
  y+10)` classes, original classes unchanged after clone, in-place refit on `y+20`
- `MLPClassifier(hidden_layer_sizes=(3,), random_state=0, max_iter=4)` (Float32/Int32, ConvergenceWarning
  ignored): direct, nested, estimator, clone (`y+20`), original; multilabel fit with an indicator matrix
  `[y==7, y==-2, zeros]` -> `classes_` are column indices
- string labels `["zebra"]*3 + ["ant"]*3` (refit/clone with `["bee"]*3 + ["yak"]*3`):
  `SVC(kernel="linear")` (direct, nested, predict, `FrozenEstimator(svc).classes_`, clone refit),
  `LinearSVC(random_state=0)` and `NuSVC(kernel="linear", random_state=0)` (direct, nested, predict, clone,
  in-place refit)

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- all classes and predictions: exact
- LogisticRegression probabilities: atol 1e-12

Native side: tests/pipeline/test_pipeline_classes.mojo (sections logistic, mlp; plain lines `svc_*`,
`linear_svc_*`, `nu_svc_*`)

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/pipeline/classes_parity.py`.
"""
