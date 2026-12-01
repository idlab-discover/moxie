# Scope: discriminant_analysis.estimators (dense only)

## 1. Supported dense estimators, methods and tested settings

- `LinearDiscriminantAnalysis`: solvers `svd`, `lsqr`, `eigen`; `shrinkage` None / `'auto'`
  (standardized Ledoit-Wolf) / float in [0, 1]; `priors` (validated, renormalized);
  `n_components`; `tol`; `store_covariance`; native `covariance_estimator`; binary and
  multiclass; `fit`, `predict`, `predict_proba`, `predict_log_proba`, `decision_function`,
  `score` (with `sample_weight`), `transform`, `fit_transform`, `get_feature_names_out`,
  `get_params`/`set_params`/clone.
- `QuadraticDiscriminantAnalysis`: solvers `svd` (with `reg_param`) and `eigen` (with
  `shrinkage` or `covariance_estimator`); `priors`; `store_covariance`; `tol` rank check;
  all prediction/decision/score methods.
- Input: dense `numojo.NDArray[DType.float32 | DType.float64]` of shape (n, p), any strides,
  or a native numeric table. Both estimators expose dense, required single-output tags.
  Labels use the [typed List and array contracts](api.md#numeric-target-arrays).
- Native model archives support built-in covariance and `Int` or `String`
  labels. Supply codecs to archive a custom covariance configuration or other
  native label types.
  See [native model persistence](api.md#native-model-persistence).
- Tested in parity (644 cases, pinned sklearn source): toy data from the sklearn test
  suite, 1-D data, 2/3/4 classes, string labels, Gaussian blobs (seeds 0-2), features
  scaled by 1..1e4, wide data (p > n), duplicated collinear features, saturated binary
  probabilities, multiclass QDA probabilities on a grid extending beyond the training data
  for both solvers, every shrinkage/solver combination, covariance estimators,
  priors, LDA prior-renormalization diagnostics, `n_components`, `tol`, and
  invalid parameter and rank cases in Float64 and Float32.

## 2. Deferred exports/branches

- Sparse input: none. sklearn's `discriminant_analysis` accepts only dense arrays
  (`validate_data` without `accept_sparse`), so no branch is deferred.
- Array-API (non-NumPy namespace/device) dispatch of the `svd` solver: not applicable to
  native Mojo arrays.
- Native numeric `ColumnTable` inputs preserve fitted `feature_names_in_` on direct
  estimator calls. LDA also returns native tables from its
  [labeled projection methods](api.md#labeled-projections). LDA and supervised
  pipelines ending in LDA support runtime selection of the final array or table
  container.
- LDA and QDA expose typed score-weight requests. The two-stage supervised
  [Pipeline score overload](../pipeline/sequential.md#scoring) routes those weights.
  The [Pipeline fit overload](../pipeline/sequential.md#prefix-sample-weight-routing)
  routes weights to StandardScaler before fitting either classifier. The
  dense and labeled training projection overloads route the same weights
  before fitting LDA. A FeatureUnion prefix can route fit weights to its
  branches alongside Boolean copy flags during training. A TargetEncoder
  prefix can route row groups for cross-fitted encoding before LDA, including
  through nested supervised prefixes. Held-out
  dense and labeled projections route the StandardScaler prefix's transform copy
  request, including through nested supervised pipelines. Pipelines ending
  in LDA or QDA route the prefixes'
  requests on prediction, probability, log-probability and decision methods.
  Broader parent-side routing, pandas integration and Python pickle integration
  remain open.
- Inherited restrictions: mojo-linalg factorizations are scalar Float64 kernels
  (see performance.md); no GPU path.

## 3. Unsupported default settings / required explicit selections

None. All sklearn defaults (`solver='svd'`, `shrinkage=None`, ...) are supported.
Differences in behavior are listed in api.md ("Mojo adaptations").

## 4. Scoped checks

For local commands and current execution results, see the
[coverage map](../../api-coverage/discriminant_analysis.md#validation).
The main estimator parity runner compares 644 cases against pinned sklearn,
including 60 expected errors. The same parity entry point checks composition,
numeric targets, named inputs, and projection outputs with separate drivers.

Negative capability checks: a covariance estimator type without `fit`/`covariance` is
rejected at compile time; `QuadraticDiscriminantAnalysis.transform` does not exist;
incremental `partial_fit` is absent, a missing `predict` cannot satisfy the
shared trait, and `transform` with `solver='lsqr'` raises `NotImplementedError`.

Parity tolerances (norm-wise, relative to each array's largest magnitude, floor 1):
Float64 1e-10 (both sides double precision, with differences due to Jacobi vs LAPACK
factorizations and summation order); Float32 5e-4 (sklearn evaluates several Float32
paths in single precision, the port in Float64). Float32 log-probabilities are compared
through `exp`, because sklearn's single-precision `1 - expit(d)` and FLT_MIN clamping make
its own log values inaccurate for tiny probabilities. Signs of singular/eigenvector columns
are aligned before comparison; only columns with separated eigenvalues are compared.

## Source ownership

The implementation, tests, example and documentation belong to Moxie.
Root validation includes this family. Builds use current Moxie assembly and
live local dependency sources, with no historical framework recovery.
See [numerical ownership](numerics.md) for reused kernels and family-specific
behavior. Inherited framework copies and standalone project manifests are not
part of the integrated source tree.
