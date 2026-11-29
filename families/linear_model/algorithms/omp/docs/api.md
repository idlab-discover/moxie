# Dense orthogonal matching pursuit

## Design matrix

`orthogonal_mp(X, y, *, n_nonzero_coefs=None, tol=None, precompute=False,
return_path=False)` accepts a nonempty `(samples, features)` design and a
`(samples,)` or `(samples, targets)` target in the same Float32 or Float64
dtype. Columns are assumed to have unit norm, as in scikit-learn. Functions
borrow inputs, including strided views, and return independently owned
coefficients and paths in the input dtype. This preserves Float32 in direct
mode, where scikit-learn's public output buffer uses Float64.

With `tol=None` the default count is `max(features // 10, 1)`. A finite,
nonnegative `tol` sets a squared residual threshold and takes precedence
over the count. The default direct mode updates the residual in sample space
and grows the Cholesky factor as features enter the active set.
`precompute=True` builds the Gram matrix and target products.
`precompute=None` selects Gram mode when samples outnumber features, matching
scikit-learn's `"auto"`. The typed result includes iteration counts in both
modes. Borrowed inputs and the typed result replace the reference's copy and
conditional iteration-return flags.

## Gram matrix

`orthogonal_mp_gram(Gram, Xy, *, n_nonzero_coefs=None, tol=None,
norms_squared=None, return_path=False)` in `moxie.linear_model` accepts
same-dtype Float32 or Float64 NuMojo arrays, including strided views.
Supply a nonempty symmetric positive semidefinite `Gram = X.T @ X` and
`Xy = X.T @ y` with shape `(features,)` or `(features, targets)`.
Inputs are borrowed and remain unchanged, so copy flags are unnecessary.

With `tol=None`, pursuit selects up to `n_nonzero_coefs` features. The
default count is `features // 10`, matching the pinned Gram function.
Supply an explicit count when there are fewer than ten features. With
`tol` set, its squared residual threshold takes precedence over the count.
Pass one finite nonnegative squared target norm per target in a vector,
including for a single target.

## OMPGramResult

- `coef` with shape `(features,)` for one target or `(features, targets)`
  for multiple targets, in input dtype.
- `n_iters` with one count per target. This field is always available in
  place of the reference's conditional return or single-target scalar.
- `premature` with one flag per target for a stopped pursuit caused by
  dependence, exhausted atoms, or numerically negligible correlations.
  This records the reference's early-stop warning locally.
- `paths` populated when `return_path=True`, with one independent
  `(features, n_iters[target])` array per target. Columns are successive
  active-set solutions in original feature order. The list preserves each
  target's full path when lengths differ. The reference uses a single
  squeezed array with a shared step axis. Mojo retains the feature and
  step axes even when either is zero or one, and final coefficients remain
  available in `coef`.

From the repository root, use the locked Mojo/MAX environment and run
`python families/linear_model/tools/check.py omp-test` followed by
`python families/linear_model/tools/check.py omp-parity-only`. The differential
suite loads the pinned sklearn `_omp.py` and exercises both functions. It compares coefficient and path
values at `atol=rtol=2e-5` for Float32 and `2e-12` for Float64 to allow
triangular solve and accumulation-order differences. Counts and premature
flags are exact on the checked cases. Very close to the requested tolerance
(including zero on non-exact systems), rounding in the residual calculations
can change whether the final step meets the threshold.

## OrthogonalMatchingPursuit

Import `OrthogonalMatchingPursuit[dtype]` from `moxie.linear_model`. The dense
regressor accepts Float32 or Float64 `X` and same-dtype vector or matrix
targets. The default dtype is Float64. Constructor defaults are
`n_nonzero_coefs=None`, `tol=None`, `fit_intercept=True`, and
`precompute=None` (scikit-learn's `"auto"`). The fit centers data when
fitting an intercept and leaves feature scales alone. With `tol=None`
the default count is `max(n_features // 10, 1)`. A finite, nonnegative
`tol` sets a squared residual threshold and overrides the count.

`fit(X, y)` borrows the inputs and returns a mutable borrow of the fitted
model. A successful refit replaces the learned state. `predict(X)` returns
a vector for one target, including a one-column target matrix, or a matrix
with one column per target. `score(X, y, sample_weight=None)` returns
uniform-average R². Sample weights apply to scoring. Clone preserves the
constructor configuration in an unfitted estimator. Change settings with
keyword `set_params` or pass an edited `OrthogonalMatchingPursuitParams`
record from `get_params()` to reset an optional setting to `None`.

`coef_` is shaped `(features,)` for one target and `(targets, features)`
otherwise. The feature axis remains present for single-feature fits, where
scikit-learn can squeeze it away. Coefficients and predictions preserve the
configured dtype, including Float32 with `precompute=False` and
`fit_intercept=False`, where the reference uses Float64. `intercept_` is
always a vector with one entry per target, with zeros when the intercept is
disabled. `n_iter_` is a list with one count per target and `premature_`
records the early-stop warning per target. `n_nonzero_coefs_` is the resolved
count, or `None` in tolerance mode. `n_features_in_` records the number of
feature columns. The array API accepts positional features.

The same focused commands above compile and exercise the estimator. Parity
checks learned state, predictions and weighted and unweighted R² against the
pinned estimator with the same tolerances as the solver checks. The native
contracts cover parameter resets, cloning, refits, singleton axes and errors.
When a residual correlation is close to the solver's machine-epsilon cutoff,
rounding can change the iteration count and premature-stop flag even when
the fitted coefficients and predictions agree within tolerance.

## OrthogonalMatchingPursuitCV

`OrthogonalMatchingPursuitCV[dtype]()` selects an active-set size by mean
held-out squared error and refits OMP on all rows. It accepts Float32 or
Float64 designs with at least two features and a same-dtype vector or
single-column target. Each fold centers its training rows and uses those
means for validation when `fit_intercept=True`. The search stops at the
shortest usable fold path, gives each fold equal weight, and takes the
smallest active-set size in a tie. A fold with no active step raises a
`ValueError`.

The default is five unshuffled folds. Use `cv=OMPCV(3)` for three folds,
`cv=OMPCV(KFold(4, shuffle=True, random_state=17))` for a configured splitter,
or `cv=OMPCV(splits)` for a `List[IndexSplit]`. For other native splitters,
call `OMPCV.from_cursor(splitter.split(...))` with the splitter's typed
metadata and pass the resulting configuration to the estimator.
`max_iter=None` and `max_iter=0` both search up to
`min(max(features // 10, 5), features)` steps.

The `copy` argument is accepted for compatibility. Fold row selection owns
its working arrays with either setting. `n_jobs=None` uses one worker,
positive counts set the worker limit, and negative counts offset the number
of logical CPUs. Fold losses are reduced in split order. `verbose` is a
nonnegative integer and positive values report fold completion in split
order. The parameter record calls the copy setting `copy_input` so the
record can retain its Mojo `copy()` operation. Use the record overload of
`set_params` to reset optional parameters.

Learned state includes input-dtype `coef_` of shape `(features,)` and
`intercept_` of shape `(1,)`, plus integer `n_features_in_`,
`n_nonzero_coefs_` and `n_iter_`. Predictions have shape `(samples,)`;
`score` computes R² and accepts optional scoring weights. A failed fit
preserves learned state and a clone starts unfitted. Fold errors are computed
in Float64, while centering, pursuit and refit preserve the input dtype.
Near rank or score ties, rounding can change the selected path length.
