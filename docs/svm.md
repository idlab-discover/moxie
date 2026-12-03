# Support vector machines (`moxie.svm`, mirrors `sklearn.svm`)

All eight public names of `sklearn.svm` are implemented in pure Mojo for
dense input: the five kernel estimators run on a native LIBSVM port and the
two linear estimators plus `l1_min_c` on a native LIBLINEAR port. Features are
NuMojo `NDArray[DType.float64]` or `NDArray[DType.float32]` (Float32 is
converted to Float64 internally, strided views are read in logical order);
decision values, coefficients and regression predictions are Float64.
Classifier labels are typed `List[Label]` (default `Float64`, also `String`,
`Int`, signed/unsigned integers, `Bool`, `Scalar[DType.bool]`); direct calls
also accept rank-one numeric or Boolean `NDArray` targets.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `SVC` | implemented | C-SVC; `SVC[Label]`; OvO/OvR decision shape, `break_ties`; Platt probabilities with `probability=True`. |
| `NuSVC` | implemented | nu-SVC with the same surface as `SVC`; nu feasibility checks follow the reference. |
| `SVR` | implemented | epsilon-SVR; Float64 predictions, weighted R² score. |
| `NuSVR` | implemented | nu-SVR; same surface as `SVR`. |
| `OneClassSVM` | implemented | Ignores `y`; `fit_predict`, `decision_function`, `score_samples`; Int64 predictions ±1. |
| `LinearSVC` | implemented | All valid penalty/loss/dual combinations, `dual="auto"`, OvR and Crammer–Singer. No `densify`/`sparsify`. |
| `LinearSVR` | implemented | epsilon-insensitive and squared epsilon-insensitive, primal/dual/auto. |
| `l1_min_c` | implemented | Dense only; `loss="squared_hinge"` or `"log"`; List or rank-one array labels. |

Native additions: typed parameter records (`SVCParams`, `NuSVCParams`,
`SVRParams`, `NuSVRParams`, `OneClassSVMParams`), union-valued setting types
(`Gamma`, `Probability`, `Dual`, `ClassWeight`), and capability traits
(`SupportVectorClassifier`, `ProbabilisticSVC`, `SupportVectorRegressor`,
`OneClassSupportVector`).

Constructor parameter names and defaults match the reference, including
`gamma="scale"`, `max_iter=-1` and `probability="deprecated"` for the kernel
classifiers and `dual="auto"`, `max_iter=1000` for the linear estimators.

## Usage

```mojo
from moxie.svm import SVC, LinearSVC

var model = SVC[String](kernel="rbf", probability=True, random_state=12)
_ = model.fit(X, y)                       # y: List[String]
var labels = model.predict(X_query)       # List[String]
var proba = model.predict_proba(X_query)  # columns in sorted class order

var linear = LinearSVC(penalty="l1", dual=False, random_state=42)
_ = linear.fit(X, labels_f64)
var decision = linear.decision_function(X)
_ = linear.set_params(C=2.0).fit(X, labels_f64)
```

Experimental persistence (see [serialization](serialization.md)):

```mojo
from moxie.serialization import load_model, save_model
from moxie.svm.kernel_serialization import SVCSchema

save_model[SVCSchema[String]](model, "classifier.moxie")
var restored = load_model[SVCSchema[String]]("classifier.moxie")
```

Schemas: `SVCSchema[Label]`, `NuSVCSchema[Label]`, `SVRSchema`, `NuSVRSchema`,
`OneClassSVMSchema` in `moxie.svm.kernel_serialization`; `LinearSVCSchema[Label]`,
`LinearSVRSchema` in `moxie.svm.linear_serialization`. The classifier schema's
label type must match the estimator's.

## Differences from scikit-learn

- Union-valued settings use typed values: `Gamma` (`"scale"`, `"auto"` or a
  number), `Probability` (`"deprecated"` sentinel, `True`, `False`), `Dual`
  (`Bool` or `"auto"`), `ClassWeight` (`"none"`, `"balanced"` or
  `ClassWeight[Label](labels, values)`). To change probability after
  construction: `model.set_params(probability=Probability(False))`.
- `random_state` is an `Int`; `-1` means sklearn's `None` and uses an
  estimator-owned entropy stream (not a process-global one). Integer seeds
  reset on every fit. `fit_with_random_state(X, y, rng)` borrows and advances
  a caller's `RandomState`.
- Native callable kernels: set `kernel="callable"` and pass a
  `KernelProvider` (`evaluate(X, train) -> Dense`) explicitly to
  `fit_with_kernel(...)` and again to `predict`, `decision_function`,
  probability methods, `score`, `score_samples` and `fit_predict`. Python
  callables are not supported.
- `coef_()` on kernel estimators is a method and raises unless `kernel="linear"`.
  `has_predict_proba()` replaces `hasattr(model, "predict_proba")`.
- `fit` and `set_params` mutate in place and return a mutable borrow
  (chaining). A failed fit keeps the previous fitted model.
- `shape_fit_` is a NuMojo `Shape`; `support_`, `n_support_` and classifier
  `n_iter_` are Int32; regressor and one-class `n_iter_` is a scalar. Linear
  `intercept_` is always a rank-one array, including the zero intercept with
  `fit_intercept=False`.
- Warnings are recorded in `fit_warnings: List[FitWarning]` (convergence;
  the pinned probability `FutureWarning` when `probability` is passed
  explicitly) rather than emitted through Python's warning machinery.
- Feature names: pass `feature_names=List[String]` to fit/inference methods,
  or pass a numeric `ColumnTable` (Float32/Float64/Int64/Bool columns are
  gathered in schema order; text and categorical columns raise). Names are
  stored in `feature_names_in_: Optional[List[String]]`.
- `get_n_features_in()` (shared `InputFeatureCount`) is available on all
  seven estimators. For native callable kernels it reports the training
  feature width (sklearn's Python callable path does not record it).
- Classifiers raise if sample weights remove every positive-weight row of a
  whole class (the reference produces an inconsistent class list in that case).
  Individual nonpositive-weight rows are masked as in the reference.
- Default Float64 classifiers raise if an integer array label would change
  value on conversion; use e.g. `SVC[Int64]()` with an Int64 target to keep
  wide integer labels exact. Column-vector targets must be reshaped to rank one.
- Sample-weight requests: `set_fit_request` on all seven estimators,
  `set_score_request` on the supervised ones; `get_metadata_routing()` returns
  the typed request snapshot. Parents (Pipeline, multioutput) forward weights
  from typed metadata dictionaries.

## Known gaps and numerical limits

- No sparse input, sparse coefficients, `LinearSVC.densify()`/`sparsify()` or
  sparse `l1_min_c` branch; there is no implicit densification.
- No Python callable kernels, pickle, reflection or Python warning filters.
- Callable-kernel estimators do not support named-table inference.
- Precomputed kernels: training input is square; inference takes one column
  per original training row. No symmetry or PSD check.
- The kernel cache stores Float32 kernel columns (as LIBSVM does); results
  match the reference within solver tolerance, not bit-for-bit. Solver
  stopping and reduction order can move predictions at near-tied decision
  boundaries. Exact ties in LinearSVC pick the first sorted class.
- Crammer–Singer ignores the supplied `max_iter` during optimization (as the
  reference does); `fit_status_` still reports reaching the limit.
- No warm start or partial fit.
- Threshold wrappers (`FixedThresholdClassifier`, tuned thresholds) support a
  narrower set of label dtypes than `make_numeric_calibrator` (no UInt64).
- Coefficient-based feature selection needs an explicit `LinearSVCImportance`
  adapter or a typed `coef_()` accessor; there is no automatic discovery.

## Internal structure

`src/moxie/svm/` holds the whole family in one package: the LIBSVM engine,
kernels and cache in `{_libsvm,_kernels,_cache}.mojo`; the LIBLINEAR engine in
`_liblinear.mojo`; estimators in `{_c_svm,_classification,_nu_svm,_one_class,
_linear,_bounds}.mojo`; shared records and traits in `{_contracts,_base}.mojo`;
kernel and linear model schemas in `kernel_serialization.mojo` and
`linear_serialization.mojo`. The LIBSVM and LIBLINEAR licences are
`LICENSES/svm-LIBSVM.txt` and `LICENSES/svm-LIBLINEAR.txt`.

## Notebooks

- [plot_rbf_parameters.ipynb](../notebooks/svm/plot_rbf_parameters.ipynb)
- [plot_svm_anova.ipynb](../notebooks/svm/plot_svm_anova.ipynb)
- [plot_svm_regression.ipynb](../notebooks/svm/plot_svm_regression.ipynb)
- [plot_svm_scale_c.ipynb](../notebooks/svm/plot_svm_scale_c.ipynb)
- [plot_svm_tie_breaking.ipynb](../notebooks/svm/plot_svm_tie_breaking.ipynb)
- [plot_weighted_samples.ipynb](../notebooks/svm/plot_weighted_samples.ipynb)
