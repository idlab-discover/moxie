# Isotonic regression (`moxie.isotonic`, mirrors `sklearn.isotonic`)

`IsotonicRegression`, `isotonic_regression` and `check_increasing` are
implemented natively: weighted PAVA, increasing/decreasing/automatic
direction, tie consolidation, threshold compression, linear interpolation,
bounds and all three out-of-bounds modes. The estimator takes a compile-time
`dtype` (`DType.float64` default, or `DType.float32`). X is a NuMojo
`NDArray[dtype]` of shape `(n,)` or `(n, 1)`; y and weights are `(n,)`.
Concrete `List[Scalar[dtype]]` overloads (and one-column nested Lists for X)
return Lists. Strided views are read in logical order. Inputs are never
retained by reference.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `IsotonicRegression` | implemented | `y_min`, `y_max`, `increasing` (Bool or `"auto"`), `out_of_bounds` (`"nan"`, `"clip"`, `"raise"`). |
| `isotonic_regression` | implemented | Fits an already ordered target; Lists or rank-one NDArrays, Float32/Float64. |
| `check_increasing` | implemented | Spearman sign; flat Lists or `(n,)`/`(n, 1)` arrays. |

Learned attributes: `X_min_`, `X_max_`, `X_thresholds_`, `y_thresholds_`
(Lists), `increasing_`, plus the native method `f_(T)` for the fitted
interpolator. Native additions: `Increasing` (`Variant[Bool, String]`),
`IsotonicRegressionParams`, `IsotonicRegressorAPI`, `IsotonicCVAdapter`,
`IsotonicScorer`, `IsotonicSearchValue`, `IsotonicRoutedMetadata`, the
labeled-output methods `transform_table` / `fit_transform_table` /
`transform_output` / `fit_transform_output`, and `fit_warnings`.

## Usage

```mojo
from moxie.base import clone
from moxie.isotonic import IsotonicRegression, isotonic_regression

var X: List[Float64] = [0.0, 1.0, 2.0, 3.0]
var y: List[Float64] = [0.0, 3.0, 1.0, 4.0]
var weights: List[Float64] = [1.0, 1.0, 3.0, 1.0]
var model = IsotonicRegression(out_of_bounds="clip")
_ = model.fit(X, y, sample_weight=weights)
print(model.predict([0.5, 1.5, 2.5]))
print(model.score(X, y, weights.copy()))
print(isotonic_regression(y, sample_weight=weights.copy()))
var fresh = clone(model)  # unfitted copy of the configuration
```

## Differences from scikit-learn

- Integer and mixed-dtype inputs must be converted explicitly; weights use the
  same dtype and container as y. Use float literals for bounds (`0.0`).
- Fit is fluent and in place. A failed fit preserves the previous fitted
  state. Nonpositive weights are dropped; at least one positive weight must
  remain. Fit, predict, transform and score require finite, nonempty inputs.
- Learned fields exist before fit (fixed Mojo struct fields); fittedness is a
  flag and inference raises a `NotFittedError`-prefixed `Error`.
- Named `set_params` treats an empty Optional as "omitted". To clear a bound,
  set it to `None` on the `IsotonicRegressionParams` record and pass the
  record back. Named direction updates use `Increasing(False)` or
  `Increasing(String("auto"))`.
- `fit_transform` requires y. `get_feature_names_out` ignores its input and
  returns `["isotonicregression0"]`.
- `set_output(transform=...)` supports `"default"` and native `"table"`
  (returns a positional `ColumnTable`); pandas/Polars raise. Use
  `transform_output` / `fit_transform_output` for runtime selection or the
  `*_table` methods for a static table type.
- Warnings: automatic-direction diagnostics (`ConstantInputWarning`, the
  Spearman confidence-interval `UserWarning`) are stored in `fit_warnings`.
  Direct `check_increasing` and singleton-`score` diagnostics are written to
  stderr as `Category: message`.
- The raise behavior of `out_of_bounds` is bound when the interpolator is built
  (at fit or load), as in sklearn; switching to `"clip"` takes effect
  immediately.
- Float32 PAVA runs the Float64 solver and rounds before clipping; Float32
  interpolation follows SciPy's normalized blend, Float64 follows NumPy.
- Typed fit/score sample-weight requests (aliases, decline, unset) work with
  supervised Pipeline (as a final step or an intermediate supervised
  transformer) and with `cross_val_score`, `cross_validate`,
  `cross_val_predict`, `GridSearchCV` and `RandomizedSearchCV` through
  `IsotonicCVAdapter`. Set `list_inputs=True` or `column_inputs=True` on the
  adapter for List data. Search grids use `IsotonicSearchValue`. Moxie checks
  full weight-vector length before slicing folds, and resolves a multimetric
  refit scorer's alias to weights (the pinned sklearn can raise there).
- `get_tags` reports `one_d_array=True`, `two_d_array=False`, required
  single-output target.

## Known gaps and numerical limits

- No sparse input (sklearn also rejects it), no Python binding, reflection,
  pickle, HTML repr or Python warning filters.
- `check_increasing` takes one variable per input, not general `spearmanr`
  matrices. Empty, NaN and constant input return `False`.
- `isotonic_regression` follows SciPy's weight check (rejects `<= 0`), but NaN
  and +inf weights pass through the arithmetic and can produce NaN.
- Float32 R² can underflow or overflow in squared residuals even with finite
  data. At extreme Float32 feature ranges the interpolation interval width can
  overflow and give zero or NaN.
- Persistence rejects nonfinite fitted thresholds, which extreme inputs can
  produce.
- Complexity: O(n) PAVA, O(n log n) sorting and ranking, binary search at
  prediction.

## Persistence

`IsotonicRegressionSchema[dtype]` in `moxie.isotonic_serialization`, used with
`save_model` / `load_model` (see [serialization](serialization.md)). Version 3
stores configuration, fitted thresholds, both sample-weight requests and the
output mode; versions 1 and 2 still load. `fit_warnings` start empty after
loading.

## Notebooks

- [plot_isotonic_regression.ipynb](../notebooks/isotonic/plot_isotonic_regression.ipynb)
