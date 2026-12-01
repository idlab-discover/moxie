# TransformedTargetRegressor

`moxie.compose.TransformedTargetRegressor` regresses on a transformed target:
`fit` computes `regressor.fit(X, transformer.transform(y))` (or `func(y)`),
`predict` computes `transformer.inverse_transform(regressor.predict(X))` (or
`inverse_func(...)`) and `score` is R² in the original target space. Reference:
`sklearn/compose/_target.py` at the revision in `../../interfaces.md`.

```mojo
from moxie.compose import TransformedTargetRegressor

def log_y(y: NDArray[DType.float64]) raises -> NDArray[DType.float64]: ...
def exp_y(y: NDArray[DType.float64]) raises -> NDArray[DType.float64]: ...

var model = TransformedTargetRegressor(func=log_y, inverse_func=exp_y)  # LinearRegression
model.fit(X, y)                     # y: (n,) or (n, k)
var y_hat = model.predict(X_new)    # same rank as the training y
var r2 = model.score(X, y)

var ridge_like = TransformedTargetRegressor(MyRegressor(...), transformer=MyScaler())
```

## Type parameters and constructor

`TransformedTargetRegressor[dtype=float64, R=LinearRegression[dtype], T=TargetFunctionTransformer[dtype]]`;
`R` and `T` are inferred from the constructor arguments.

| Parameter | Default | Meaning (as sklearn) |
| --- | --- | --- |
| `regressor` | `None` | Regressor configuration, cloned at every fit. `None` = `LinearRegression()` |
| `transformer` | `None` | Target transformer, cloned at every fit; exclusive with `func`/`inverse_func` |
| `func`, `inverse_func` | `None` | `TargetFunction[dtype]`: `def(NDArray[dtype]) raises -> NDArray[dtype]`; both or neither |
| `check_inverse` | `True` | Warn when the sampled round trip `inverse(transform(y[::max(1, n // 10)]))` is not `allclose` |

Learned: `regressor_`, `transformer_` (`Optional`, set together by a successful
fit), `n_features_in_`, optional `feature_names_in_`, `warnings_`. Methods: `fit(X, y)`, `fit(X, y, sample_weight=...)`
(only when `R` is a `WeightedSupervisedEstimator`; weights reach the regressor),
`fit(X, y, metadata=...)` for routing-capable regressors, `predict(X)`, `score(X, y, sample_weight=None)`,
`get_params`, `set_params`, `__sklearn_clone__`.

## Mojo differences

- Component types are static. `regressor=None` requires `R` to be the default
  `LinearRegression[dtype]` and `transformer=None` (identity or functions)
  requires `T` to be the default `TargetFunctionTransformer[dtype]`; any other
  combination raises `ValueError` at fit. `R.Target`/`R.Prediction` and
  `T.Input`/`T.Transformed` must be `NDArray[dtype]` (compile-time check);
  `X` is passed through unchanged as `R.Input`.
- `transformer_` built from functions is a `TargetFunctionTransformer`: the
  compose-local equivalent of `FunctionTransformer(func, inverse_func,
  validate=True, check_inverse=check_inverse)` (2-D, nonempty, finite input;
  fitted feature count; its own round-trip warning with rtol=1e-7, atol=1e-9 on
  `X[::max(1, n // 100)]`). It has no `kw_args`, `feature_names_out`,
  `accept_sparse` or `set_output`.
- Parameters: `get_params()` returns a `TransformedTargetRegressorParams`
  record holding copies of the component configurations; nested parameters are
  `params.regressor.value().get_params()`. Keyword `set_params` updates only
  supplied values; `regressor_params=`/`transformer_params=` take the nested
  records and are applied after component replacement (sklearn's ordering).
  Reset a value to `None` through the record overload.
- Warnings (`UserWarning`, `UndefinedMetricWarning`) are printed to stderr with
  their category prefix; a successful fit keeps its warnings in `warnings_`.
  Errors are Mojo `Error`s whose text starts with the sklearn exception type and
  message (`ValueError: Input y contains NaN.`).
- `n_features_in_` is recorded from `X.shape[1]` when `R.Input` is a dense
  matrix (sklearn reads `regressor_.n_features_in_`). For matrix regressors,
  `fit`, weighted `fit`, `predict` and `score` also accept native `ColumnTable`.
  These overloads retain `feature_names_in_` and require matching names/order
  at prediction. An array refit clears names. The shared `get_n_features_in()`
  capability lets dense meta-estimators such as `GridSearchCV` expose the
  fitted width. The Mojo getter raises `NotFittedError` before fit. Pandas
  and Polars integration is excluded. Sparse `X` remains unavailable.
- A regressor whose input is `ColumnTable[dtype]` receives the original table.
  The wrapper records the input width and owns a snapshot of the training
  column names. The regressor's input contract controls inference alignment.
  For example, a pipeline with a ColumnTransformer prefix handles reordered
  input columns by name.
- `score` takes a rank-one array of weights and accumulates R² in Float64
  (sklearn uses the input floating dtype). All-zero weights raise
  `ValueError`. Nonzero signed weights that sum to zero raise
  `ZeroDivisionError` when R² requires normalization. With one sample,
  valid weights still produce the usual undefined-score warning and NaN.
- A failed fit leaves the previous learned state untouched (sklearn may leave
  a new `transformer_` behind).

## Fit sample-weight requests

The explicit `metadata` dictionary opts into fit routing for that call. It
uses the configured regressor's request aliases. Use `"sample_weight"` when
the request is `True`. Unknown keys and unset requests raise, and the target
transformer receives only `y`. A direct weighted regressor can participate
through the shared fit-only or fit/score request provider and an
`NDArray[dtype]` weight type. A regressor implementing `FitWeightRouter`
supplies its own metadata weight type and can route to several children.
The wrapper exposes the same router to enclosing estimators.

For example, configure a scaler with
`set_fit_request(sample_weight="scale_weight")` in a ColumnTransformer's
numeric branch. Use the mixed-table adapter as the prefix of a pipeline
ending in Ridge, then construct
`TransformedTargetRegressor[DType.float64, type_of(pipe)](pipe, func=..., inverse_func=...)`.
Call `model.fit(table, y, metadata={"scale_weight": weights})` to weight the
scaler in the regressor pipeline. See the
[mixed-table contract](../../../tests/compose/pipeline/mixed_ridge.mojo).

## Cross-validation and search

For dense Float64 features and targets, construct a
`DenseSupervisedAdapter[type_of(model)]` for `cross_val_score` and
`GridSearchCV`. The adapter slices dense matrices and arrays automatically.
Each fold fits its own clone, and default R² scoring uses predictions after
the inverse target transform.

For a Ridge grid, pass the adapter a typed parameter callback that reads the
configured Ridge's parameter record, updates `alpha` and calls
`model.set_params(regressor_params=config^)`. A grid key such as
`"regressor__alpha"` is interpreted by this callback. The
[native example](../../../tests/compose/target/ridge_search.mojo) shows the
complete adapter, grid and refitted prediction calls.

## Evidence

`pixi run test` runs `tests/compose/target/contracts.mojo` (lifecycle, shapes, functions,
warnings, configuration and target errors, cloning, parameters, custom
components, weights, Float32) and the example. `pixi run parity` compares
Float32/Float64 cases with the pinned target regressor, function transformer,
linear regression and R² scoring code. Tolerances and the documented warning/message
exemptions are stated in `tests/compose/target/parity.py`.
The [Ridge search comparison](../../../tests/compose/target/ridge_search_parity.py)
checks fold scores, grid selection and refitted predictions against the same
revision with Float64 absolute and relative tolerances of `1e-12`.
