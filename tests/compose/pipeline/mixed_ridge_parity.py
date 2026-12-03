"""UNIMPLEMENTED parity test: predictive mixed-table `Pipeline(ColumnTransformer, Ridge)` and routed targets.

Intent: Moxie `make_pipeline(ColumnTransformer, Ridge)` over a mixed table, wrapped in
`TransformedTargetRegressor`, must match scikit-learn: transform, predict, score, nested `set_params`, refit,
`n_features_in_`/`feature_names_in_` of the target wrapper, metadata routing of an aliased scaler weight through
the target wrapper, routing to a direct `IsotonicRegression` regressor, and a `RidgeCV` variant (alpha_,
best_score_, cv_results_). Native fit commits only after the whole pipeline succeeds (state kept after failure).
Previously reused the oracle handles from tests/compose/columns/mixed_parity.py.

Scenarios:
- train: age=[10,nan,30,40,20], count=int64[-4,0,7,0,13], color=Categorical[red,blue,red,amber,blue]; test
  (reordered): color=[green,blue,red], age=[35,nan,15], count=[0,-4,11]; y=[2,-1,5,7,0].
- columns = ("num", make_pipeline(SimpleImputer(median), StandardScaler().set_fit_request(sample_weight=
  "scale_weight")), [age, count]), ("cat", OneHotEncoder(dense, ignore), [color]); model = make_pipeline(columns,
  Ridge()); n_features_in_ == 3.
- outputs: transform, predict, score(test, [5,0,2]), after_failed_refit (== predict), changed_alpha (clone,
  ridge__alpha=3.0), original, refit (2*y), adapted_transform, adapted_fit.
- target: TransformedTargetRegressor(regressor=model, func=sqrt, inverse_func=square), y=[4,1,16,25,9],
  w=[1,4,2,5,1]; routing errors: unknown kwarg -> TypeError, short scale_weight -> ValueError; weighted vs
  unweighted predictions differ -> target_routed, target_after_failed_refit, target_from_parent,
  target_empty_metadata, target_n_features_in, target input names.
- direct: TransformedTargetRegressor(IsotonicRegression(), sqrt/square) on distance=[0,1,2,3], y=[1,9,4,16],
  w=[1,4,1,1]: unrequested sample_weight under routing -> UnsetMetadataPassedError; with
  set_fit_request(sample_weight="isotonic_weight") -> target_direct_weight; target_explicit_weight
  (sample_weight passed directly, routing off).
- RidgeCV: regressor__ridge=RidgeCV(store_cv_results=True) on positive y: alpha, best_score, cv_results, predict,
  score(test, [16,4,9]), after_failed_refit (short y -> ValueError), changed_candidates (alphas=[100.0]), refit
  (4*y).

Tolerances (derived against the old pin 4358542a; re-check against 1.9.1):
- one-hot block (columns 2:), names and spans exact; RidgeCV alpha exact; all numeric outputs atol=rtol=1e-12
  (Float64 reductions, Cholesky/spectral solve and inverse target transform).

Native side: tests/compose/pipeline/mixed_ridge.mojo, tests/compose/pipeline/mixed_ridge_cv.mojo.

Reimplement against the scikit-learn 1.9.1 wheel in the pixi env with plain `import sklearn`.
Previous implementation: `git show c20b35f3:tests/compose/pipeline/mixed_ridge_parity.py`.
"""
