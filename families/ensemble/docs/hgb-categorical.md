# Categorical features in dense histogram boosting

Both histogram boosters accept a `List[Int]`
for zero-based column indices or a `List[Bool]` with one flag per input
column. The typed parameter record uses
`moxie.ensemble.HistGradientBoostingCategoricalFeatures` for the selector.
The default `"from_dtype"` selects stored categorical columns in a
[`ColumnTable`](../../../docs/compose/named-columns.md). Use a
`List[String]` to select columns by name. `None` and empty selections
select no categorical columns. Arrays have no categorical dtype metadata.

```mojo
from moxie.compose import ColumnTable
from moxie.ensemble import HistGradientBoostingRegressor

var table = ColumnTable(X, ["temperature", "station_id"])
var categories: List[String] = ["station_id"]
var model = HistGradientBoostingRegressor(categorical_features=categories^)
_ = model.fit(table, y)
var predictions = model.predict(table)
```

The table's dtype matches the booster's `feature_dtype`. Add typed categories
with `table.add_categorical(name, column)`. String, Boolean, Int64, Float32,
and Float64 category identities retain their domain independently of the
table dtype. Add raw string columns to an explicit categorical selection using
`table.add_strings(name, values)`. Empty strings are category values. Use
nullable categorical storage for missing text. Select stored categorical and
text columns in the categorical branch. Other added numeric and Boolean
columns follow the compose owner's conversion to the table dtype.

The fitted dictionaries use sorted, observed values. Unused dictionary
entries do not count toward `max_bins`. Tables supplied for validation or
prediction can use different dictionary orders or include unseen values.
Match the fitted domain of each stored categorical column. String categories
can also receive raw text, and numeric categories can receive raw numeric
columns of the same dtype.

Successful table fits record the input order in `feature_names_in_`, an
`Optional[List[String]]`. Clones and successful array fits have no learned
names. Failed fits preserve the prior names and model. Table prediction,
scoring, staged methods, and explicit validation check the fitted names.
A wholly numerical fit requires the same names in the same order. When an
input feature is selected as categorical, a named input can reorder or add
columns and must supply every fitted column. Models fitted with stored
categorical columns or raw text require tables at inference. Models fitted
with only numeric storage also accept positional arrays. For explicit
validation, pass `X_val` in the same representation as training.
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

The encoder collects distinct categories in a bounded map. For stored
columns it gathers observed category codes and matches each incoming
dictionary value through the shared domain's `find` method. Numax
`core.sorting.unique` sorts a full materialized column and its scalar
`searchsorted` copies the values to the host per lookup. The bounded map and
direct stride-aware writes into NuMojo storage avoid these intermediates.
Category encoding materializes a matrix that all stages in a fit or prediction
reuse. Named tables also gather selected numeric columns and remap categorical
codes through their fitted dictionaries. Purely numerical array input is
borrowed through a layout-preserving view.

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
validation with numeric, name-selected, and inferred categorical inputs,
including reordered holdouts with an extra column and unseen categories.
Stored-category cases cover missing strings, differing dictionary orders,
unused categories, and Int64 identities above Float64's exact integer range.
Native tests also cover typed Boolean and floating categories, raw text,
Float32 tables, cardinality errors and failed warm starts.
