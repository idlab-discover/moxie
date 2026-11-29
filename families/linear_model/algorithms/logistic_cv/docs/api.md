# Dense LogisticRegressionCV

`LogisticRegressionCV[dtype, label_dtype]` fits binary and multinomial
L2 logistic regression with `solver="lbfgs"` (the default),
`"newton-cg"`, or `"newton-cholesky"`. It accepts Float32
or Float64 features, sorted integer-valued numeric labels, array or scalar
sample weights, and the same `ClassWeight` configuration as LogisticRegression.

```mojo
from moxie.linear_model import LogisticRegressionCV

var model = LogisticRegressionCV(Cs=[0.01, 0.1, 1.0, 10.0], cv=5)
var probabilities = model.fit(X, y).predict_proba(X)
```

An integer `Cs` generates that many log-spaced strengths from 1e-4 to 1e4
and defaults to 10. Explicit strengths are evaluated in the supplied order.
Use positive infinity for an unpenalized candidate. An integer `cv`
defaults to five unshuffled stratified folds. Pass a `LinearCV` with a
`KFold` or explicit native splits to choose another partition. Use
`LinearCV.from_cursor` to supply splits from a native splitter with metadata.
`n_jobs` controls independent fold workers. A fit evaluates the candidates
sequentially within each fold and can initialize from the previous candidate.

The scorer is weighted accuracy. Fit computes class weights once over the
full training data and uses the resulting sample weights for both fold
training and validation. The default `refit=True` selects the first
maximum of summed fold scores, averages that candidate's parameters across
folds, and uses the average to initialize a full-data refit. With
`refit=False`, each fold selects its own first maximum and the final
parameters and `C_` are averages of those selections.

`get_params` and `set_params` use `LogisticRegressionCVParams`. Cloning
copies only configuration. Each successful fit installs new learned state.
A failed fit preserves the fitted model. Prediction, decision scores,
probabilities, log probabilities, and learned class/parameter shapes match
the dense LogisticRegression interface.

Moxie always uses the reference layout selected by
`use_legacy_attributes=False`. `C_` and `l1_ratio_` are Float64 scalars.
`Cs_`, `scores_`, and `coefs_paths_` use the feature dtype. `n_iter_` uses
Int32. `coefs_paths_` has shape
`(folds, 1, Cs, outputs, features + fit_intercept)`. The last parameter is
the intercept when fitted. Binary paths have one output for the second
sorted class. `scores_` and `n_iter_` have shape `(folds, 1, Cs)`.
The singleton axis represents the L2 ratio, so `l1_ratios_` is a numeric
vector containing zero.

Additional LogisticRegressionCV work includes the coordinate-descent and
stochastic solvers, binary LIBLINEAR, ratio search, scorer selection, and
the reference's legacy fitted attributes.

## Validation

With the locked environment active, run the focused checks from the repository root.

```sh
python families/linear_model/tools/check.py logistic_cv-test
python families/linear_model/tools/check.py logistic_cv-parity-only
```

The differential check loads the estimator, loss, Newton solvers, and stratified splitter
from scikit-learn revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. It
compares paths, selected strength, held-out scores and final predictions on
binary and multinomial fixtures. It covers ordered grids, a fold that lacks a
global class, weighted fits, tied scores, one-iteration budgets, and refit
versus averaging.

The default tolerance can stop L-BFGS at different points on the regularization
path. Default path comparisons use absolute bounds of 8e-3 for Float32 and
3e-3 for Float64. With the tighter test tolerance, the respective path bounds
are 3e-3 and 2e-5. The Float32 native objective in scikit-learn rounds
intermediate values. Moxie uses Float64 solver arithmetic and compares final
Float32 probabilities within 4e-4. One default Float32 fold and candidate
changes a single held-out prediction. The parity test verifies that both
decision values are within 1e-3 of zero and independently checks the accuracy
of each path at that candidate.

The Newton path checks allow a maximum absolute error of 5e-3 for default
Float32 paths and 3e-3 for default Float64 paths. The default stopping
tolerance and Float32 arithmetic can change the iteration at which a candidate
converges. The tighter test tolerance uses the same path bounds as for
L-BFGS. Final Newton coefficients, intercepts, and decision values agree within
3e-6, and probabilities within 5e-7.
