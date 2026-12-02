# Discriminant analysis (`moxie.discriminant_analysis`, mirrors `sklearn.discriminant_analysis`)

`LinearDiscriminantAnalysis` (solvers `svd`, `lsqr`, `eigen`; shrinkage;
supervised projection) and `QuadraticDiscriminantAnalysis` (solvers `svd`,
`eigen`; `reg_param`) are implemented for dense input. Features are NuMojo
`NDArray[dtype]` of shape `(n, p)` with any strides, or a numeric
`ColumnTable[dtype]`; `dtype` is a compile-time `DType.float32` or
`DType.float64` (default). Type parameters are `[dtype, L, C]`: `L` is the
class-label type (any `ClassLabel`, default `Int`, e.g. `String`), and `C` is
the optional native covariance-estimator type.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `LinearDiscriminantAnalysis` | implemented | `solver="svd"`, `shrinkage=None`, `priors=None`, `n_components=None`, `store_covariance=False`, `tol=1e-4`, `covariance_estimator=None`. `transform` needs a model fitted with `svd` or `eigen`. |
| `QuadraticDiscriminantAnalysis` | implemented | Keyword-only; `solver="svd"`, `shrinkage=None`, `priors=None`, `reg_param=0.0`, `store_covariance=False`, `tol=1e-4`, `covariance_estimator=None`. Shrinkage and covariance estimators with `eigen` only. |

Both classifiers provide `fit`, `predict`, `decision_function`,
`predict_proba`, `predict_log_proba`, `score(X, y, sample_weight=None)`,
`get_params`, `set_params`, `copy`, `get_classes`, `get_n_features_in`,
`set_score_request`, `get_metadata_routing`. LDA adds `transform`,
`fit_transform`, `get_feature_names_out`, `set_output`, `transform_table`,
`fit_transform_table`, `transform_output`, `fit_transform_output`.

Learned attributes: LDA `coef_`, `intercept_`, `means_`, `priors_`,
`classes_`, `n_features_in_`, optional `covariance_`,
`explained_variance_ratio_`, `scalings_`, `xbar_`, `feature_names_in_`,
`fit_warnings`. QDA `means_`, `priors_`, `rotations_` (list of `(p, n_k)`),
`scalings_` (list), `classes_`, `n_features_in_`, optional `covariance_`
(list), `feature_names_in_`.

Native additions: `Shrinkage`, `CovarianceEstimator` (trait),
`CovarianceEstimatorAdapter`, `NoCovarianceEstimator`, `ClassLabel`,
`LinearDiscriminantAnalysisParams`, `QuadraticDiscriminantAnalysisParams`,
`DiscriminantClassifier`, `LinearDiscriminantTransformer`.

## Usage

```mojo
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# X: NDArray[DType.float64] (6, 2)
var y: List[Int] = [1, 1, 1, 2, 2, 2]
var lda = LinearDiscriminantAnalysis()
lda.fit(X, y)
print(lda.predict(query)[0], lda.transform(X).shape)

var shrunk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
shrunk.fit(X, y)

var names: List[String] = ["left", "left", "left", "right", "right", "right"]
var qda = QuadraticDiscriminantAnalysis[DType.float64, String]()
qda.fit(X, names)
```

Covariance-family estimators plug in through the adapter:

```mojo
from moxie.covariance import OAS
from moxie.discriminant_analysis import CovarianceEstimatorAdapter, LinearDiscriminantAnalysis

var covariance = CovarianceEstimatorAdapter(OAS(store_precision=False))
var lda = LinearDiscriminantAnalysis[DType.float64, Int, type_of(covariance)](
    solver="lsqr", covariance_estimator=covariance^
)
```

## Differences from scikit-learn

- Targets: `List[L]`, or an integer, Float32/Float64 or Bool `NDArray` of shape
  `(n,)` or `(n, 1)`. Float targets (array or List) must be finite whole
  numbers in signed 64-bit range; fractional values raise as continuous
  targets. Set `L` to the array's scalar type (e.g. `UInt64`, `Float32`,
  `Bool`) to keep it in `classes_` and predictions. Single-column targets
  are accepted without a warning.
- `shrinkage` is a `Shrinkage` value (implicit from `None`, `"auto"`, float,
  int). `priors` is `Optional[List[Float64]]`; bind the list to a variable
  first. A wrong `priors` length raises immediately.
- `covariance_estimator` is a typed trait (`fit(X: NDArray[float64])`,
  `covariance()`); a type without them fails to compile. The estimator is
  cloned privately (sklearn mutates the passed object).
- `fit` and `set_params` return a mutable borrow. A failed fit leaves the
  estimator unfitted (LDA keeps its previous `fit_warnings`).
- `set_params` takes the typed record or `Optional` keywords; nullable
  parameters use `Optional[Optional[...]]`, e.g. `n_components=Optional[Int](1)`.
- LDA `transform` centers according to the solver used at fit, not the current
  one; a current `lsqr` setting still raises. QDA has no `transform` (compile
  error).
- LDA records prior renormalization (sum off by more than `1e-5`) as a
  `FitWarning` in `fit_warnings`.
- Single-class LDA predicts the sole class; probability methods raise a
  `ValueError` (pinned sklearn raises `IndexError`/`AxisError`).
- `ColumnTable` input records `feature_names_in_` and checks names at named
  inference; switching between named and positional input is silent.
- `set_output` supports `"default"` and native `"table"`; pandas/Polars raise.
- Typed score-weight requests (no fit weights, as in sklearn). Inside a
  supervised Pipeline, prefixes such as StandardScaler, FeatureUnion,
  ColumnTransformer, frozen PLSRegression and TargetEncoder can receive routed
  fit weights (`metadata`), copy flags (`copy_metadata`) and groups
  (`groups_metadata`).
- Default `Int` labels also implement `NumericClassifierClasses`, so LDA/QDA
  work with calibration and the multiclass `BinaryAdapter`.
- Errors are Mojo `Error`s prefixed with the sklearn exception name.

## Known gaps and numerical limits

- No sparse input (sklearn also rejects it), no Array API dispatch, GPU path,
  pickle, Python warning filters or pandas containers.
- All statistics and factorizations run in Float64 and are rounded to `dtype`;
  Float32 results agree with sklearn to about `1e-5` relative (sklearn computes
  some Float32 paths in single precision).
- Empirical-covariance `lsqr` uses a wider rank cutoff
  (`n_features * eps * s_max` instead of `eps * s_max`) to absorb Jacobi SVD
  roundoff; it can drop a genuine direction near sklearn's threshold.
- `eigen` reduces `Sb v = λ Sw v` by Cholesky; a singular `Sw` raises
  `LinAlgError`, as in sklearn. QDA raises `LinAlgError` on rank-deficient
  classes.
- Signs of singular/eigenvector columns (`scalings_`, `rotations_`,
  `transform`) are unspecified.
- `log`/`exp` use Numax `core.libm` for accuracy.
- Factorizations are scalar Float64 kernels from `moxie._linalg` (see
  [linalg](linalg.md)).

## Persistence

`LinearDiscriminantAnalysisSchema[dtype, L, Codec, CovarianceCodec]` and
`QuadraticDiscriminantAnalysisSchema` (same parameters) in
`moxie.discriminant_analysis_serialization`, used with `save_model` /
`load_model` (see [serialization](serialization.md)). Built-in covariance
choices and `Int`/`String` labels need no codec. Other label types need a
`DiscriminantLabelCodec`; a native covariance estimator needs a
`DiscriminantCovarianceCodec`. Archives keep feature names, the score request,
the output mode and LDA fit warnings; older versions still load.

## Notebooks

- [plot_lda.ipynb](../notebooks/discriminant_analysis/plot_lda.ipynb)
- [plot_lda_qda.ipynb](../notebooks/discriminant_analysis/plot_lda_qda.ipynb)
- [plot_pca_vs_lda.ipynb](../notebooks/discriminant_analysis/plot_pca_vs_lda.ipynb)
