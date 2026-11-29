# Categorical features in dense histogram boosting

Both histogram boosters accept `categorical_features=List[Int]([1, 3])`
for zero-based column indices or a `List[Bool]` with one flag per input
column. The typed parameter record uses
`moxie.ensemble.HistGradientBoostingCategoricalFeatures` for the selector.
`None`, an empty selection, and the default `"from_dtype"` treat numerical
inputs as numerical. Use a `List[String]` to select columns by name from a
numeric [`ColumnTable`](../../../docs/compose/named-columns.md).

```mojo
from moxie.compose import ColumnTable
from moxie.ensemble import HistGradientBoostingRegressor

var table = ColumnTable(X, ["temperature", "station_id"])
var categories: List[String] = ["station_id"]
var model = HistGradientBoostingRegressor(categorical_features=categories^)
_ = model.fit(table, y)
var predictions = model.predict(table)
```

The table's dtype matches the booster's `feature_dtype`. Added numeric and
Boolean columns follow the compose owner's conversion to that dtype. Stored
categorical and raw text columns require additional support. Categorical
selection by name applies to numeric values, including numeric codes.

Successful table fits record the input order in `feature_names_in_`, an
`Optional[List[String]]`. Clones and successful array fits have no learned
names. Failed fits preserve the prior names and model. Table prediction,
scoring, staged methods, and explicit validation check the fitted names.
A wholly numerical fit requires the same names in the same order. When an
input feature is selected as categorical, a named input can reorder or add
columns and must supply every fitted column. Arrays remain positional.
For explicit validation, pass `X_val` in the same representation as training.
An optional table argument can take ownership with `^` or an independent
snapshot with `.copy()`.

Selected Float32 or Float64 columns can contain any finite category values,
including negative and fractional values. The estimator owns sorted category
domains learned from the full training input before holdout selection, with
at most `max_bins` distinct nonmissing values per column. NaNs and unseen
categories use the tree's missing-value route. Infinities in categorical
columns raise `ValueError`. The fitted `is_categorical_` mask follows input
column order and is `None` if no columns were selected.

Monotonic constraints follow input column order, with a zero required on
categorical columns. The pinned scikit-learn implementation interprets explicit
interaction groups in the preprocessed order, where categorical columns come
first and each group of columns retains its relative input order. Warm starts
require the same fitted categorical columns and domains so the retained trees'
ordinal codes keep their meaning. Ordinary refits learn a new encoding.

The encoder collects distinct categories in a bounded map and reuses
`NumericCategories.find` for lookup in owned sorted domains. Numax
`core.sorting.unique` sorts a full materialized column and its scalar
`searchsorted` copies the values to the host per lookup. The bounded map and
direct stride-aware writes into NuMojo storage avoid these intermediates.
Category encoding materializes one matrix per input being encoded, which all
stages in that fit or prediction reuse. Purely numerical input is borrowed
through a layout-preserving view.

The focused `hgb-classifier` and `hgb-regressor` checks compare fitted masks,
all staged predictions, final predictions, and early-stopping histories with
the pinned scikit-learn build. Fixtures cover unseen and missing values,
categorical columns interleaved with numerical columns, weighted training,
explicit and internal validation, feature subsampling, and warm starts.
The native contracts also exercise Float32 strided input, invalid selectors
and cardinality, and fitted state after failed warm starts.

The named-input check uses pandas 3.0.6 with the pinned scikit-learn oracle.
Run from the Moxie root with the locked toolchain active. If the oracle
environment needs pandas, install the comparison dependency in the family
build directory.

```sh
families/ensemble/builds/oracle-env/bin/python -m pip install --no-deps \
  --target families/ensemble/builds/hgb-named-oracle \
  pandas==3.0.6 python-dateutil==2.9.0.post0 six==1.17.0
PYTHONPATH="$PWD/families/ensemble/builds/hgb-named-oracle" PYTHONDONTWRITEBYTECODE=1 \
  python families/ensemble/tools/check.py hgb-named
```

The comparison covers exact feature names, iteration counts and labels, and
uses `atol=rtol=1e-12` for predictions, margins, probabilities and score histories
to allow Float64 rounding differences. It exercises weighted explicit
validation with both numerical and name-selected categorical inputs, including
a reordered holdout with an extra column and an unseen category.
