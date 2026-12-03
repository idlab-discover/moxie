"""UNIMPLEMENTED parity test: univariate scorers/selectors with native string, exact Int64 and list targets.

Intent: Moxie `f_classif`, `chi2`, `mutual_info_classif` (functions, `BuiltinScorer`, `MutualInfoScorer`) and the
univariate selectors (`SelectKBest`, `SelectPercentile`, `SelectFpr`, `SelectFdr`, `SelectFwe`,
`GenericUnivariateSelect`) fed with `StringTarget`, strided Int64 arrays and `List[...]` targets, checked against
`sklearn.feature_selection` scores, p-values and support masks. Bounded dense parity on classification labels,
not full sklearn parity.

Scenarios:
- 12 cases from `RandomState(391)`: alternating Float32/Float64 X = randint(0,9,(18,4)) * [1,3,7,13] (separate
  chi2 cutoffs; one-to-one scaling keeps discrete MI); groups = (arange(18)*5+1) % (2 if case%3==0 else 3).
- Labels: case%4<2 -> strings ["spam","ham","é"]; else int64 [-2**63, 2**53, 2**53+1] stored in a reversed,
  offset strided view (stride -2, offset 36). case%3==1 uses a column target (18, 1).
- List targets: `List[String]`, `List[Int]`/`List[Int64]` (case%4==2), else `List[Float32]`/`List[Float64]` of
  group ids; each through `SelectKBest(scorer, k=2)` for f_classif, chi2 and continuous MI (random_state=7);
  compare scores_, pvalues_, mask.
- Array targets: function results (MI with `discrete_features=True, random_state=7`), then each selector
  variant (k=2, percentile=50, GenericUnivariateSelect k_best 2, Fpr/Fdr/Fwe alpha=0.05) in three phases:
  fit, clone (unfitted -> scores_ raises) and refit, refit on first 3 columns. MI with Fpr/Fdr/Fwe must raise
  on `get_support` (no p-values).
- Seeded continuous MI via `random_state=7` and via a `RandomState(7)` stream must match sklearn equally.
- A `--list-targets-only` mode ran just the list-target section.

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- scores/p-values: rtol 5e-5, atol 2e-12, NaN equal (Float32 inputs, kNN MI); support masks exact.

Native side: generated drivers only (builds/label-parity-source/case*.mojo, list_targets.mojo). Related checked-in
native test: tests/feature_selection/univariate/test_native_labels.mojo.
Used the univariate expectation helpers in tests/feature_selection/univariate/parity.py and the MI oracle from
tests/feature_selection/parity_mutual_info.py.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/feature_selection/parity_labels.py`.
"""
