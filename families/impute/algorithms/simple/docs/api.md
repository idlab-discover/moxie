# Dense simple imputation

Import `SimpleImputer`, `IntegerSimpleImputer`, `StringSimpleImputer`,
`StringMissingIndicator`, and `MissingIndicator` from `moxie.impute` in the generated namespace. The family root and this algorithm
both support `pixi run build`, `pixi run test`, and `pixi run parity` with the
same verified family modules. Dense integers and strings use the
`IntegerSimpleImputer` and `StringSimpleImputer` specializations below.
Use the categorical adapters for typed selections from a `ColumnTable`.

`SimpleImputer[DType.float64]` (the default) and `[DType.float32]` accept NuMojo
rank-2 arrays. Constructor keywords are `missing_values=MissingValue[dtype]()`,
`strategy="mean"`, `fill_value=None`, `copy=True`, `add_indicator=False`, and
`keep_empty_features=False`. Use `MissingValue[dtype](value)` for a finite
sentinel; the default denotes NaN. Strategies mean, median, most_frequent and
constant use observed values only. Ties choose the smallest value. Empty columns
are dropped, including constant strategy; keep_empty_features fills empty columns
with zero, or with the constant fill value. Default numeric constant is zero.

Native callbacks implement `_simple.ColumnStrategy`: a default-constructible,
copyable object with `__call__(values: NDArray[float64]) raises -> Float64`.
Instantiate `SimpleImputer[dtype, YourStrategy](strategy="callable",
callback=YourStrategy(...))`. The callback receives a compact owned vector of
observed values, including zero-length vectors. Callback results control
statistics and feature removal exactly as numeric statistics do. A callback
error aborts fit without publishing partially learned state.

The Float64 specialization also accepts contiguous and strided Boolean
NDArrays for `fit`, `fit_named`, `fit_transform`, `transform`, and the labeled
and runtime-selected output methods. Mean, median, and callable strategies
promote `False` to zero and `True` to one before applying the missing-value
mask. Use a Float64 marker of zero or one to select either Boolean value as
missing. With the default NaN marker both values are observed. Constant and
most-frequent strategies reject raw Boolean arrays, as in the pinned reference.
The transformed values use owned Float64 storage, including with `copy=False`.
Generic pipelines take the estimator's Float64 `Input` type. The pinned parity
runner checks both marker values, dropped features, input ownership, and the
names and values returned through each output method.

`MissingIndicator[dtype](features="missing-only", sparse="auto",
error_on_new=True)` returns an owned Boolean NDArray. `features="all"` includes
all original features. Numeric signed/unsigned integer indicator inputs use exact
sentinel comparison. Both sparse="auto" and sparse=False return dense Boolean
arrays. Selecting sparse=True raises because sparse output is deferred; strings
other than "auto" also raise at fit. The typed parameter record stores sparse as
`Variant[Bool, String]`, preserving the selected value through parameter updates
and cloning. Standalone MissingIndicator accepts floating and integer NDArrays
in the supported dtypes. Its categorical and numeric table inputs are described
below.

Learned attributes are `statistics_` (Float64 vector), `indicator_` (optional
MissingIndicator), `features_` (indicator's List[Int]), `n_features_in_`, and
`feature_names_in_` (optional owned List[String]). Unfitted dimensions are zero;
methods still raise NotFittedError-prefixed Error. `fit_named(X, names)` retains
owned name metadata; ordinary fit clears it. `get_feature_names_out` validates
explicit names against fitted names and otherwise generates x0, x1, etc.

`get_statistics()` returns an owned snapshot for both `SimpleImputer` and
`IntegerSimpleImputer`. The result is the estimator's
`Statistics` variant. Float32 median uses `NDArray[DType.float32]`. Other
non-constant strategies use `NDArray[DType.float64]`. Constant strategy uses
`ConstantStatistics`, a list of optional scalars in the input dtype, with
`None` for a dropped feature. This represents sklearn's numeric object
statistics with typed native values, including exact integer fills. Each arm
has one entry per original input feature. The method raises before fit and
after parameter updates until the next fit.

`fit` and `set_params` mutate in place. `fit_transform` returns the transformation.
`get_params` returns the typed record; `set_params(record)` replaces configuration
and clears fitted state. Named updates cover missing_values/strategy/fill_value/copy/add_indicator/
keep_empty_features/callback for SimpleImputer and missing_values/features/
sparse/error_on_new for MissingIndicator. Omitting fill_value preserves the
previous setting; `set_params(fill_value=None)` restores its default. Markers
use `MissingValue[dtype]`, and callbacks retain the estimator's compile-time
callback type. Updates clear fitted state, so refit before transformation.
The record's `copy_input` represents constructor `copy`, because Mojo's Copyable
trait already reserves `copy()`. `moxie.clone(model)` copies configuration only.

Fit and ordinary transform borrow input. Their outputs own independent storage,
including with `copy=False`. For the in-place behavior available with sklearn's
`copy=False`, call `model.transform_inplace(X)` with a mutable Float32 or
Float64 array of the fitted dtype. This method replaces missing cells in the
original buffer regardless of the constructor's `copy` value. It checks the
input shape, write access, and values before changing any cells. All fitted
features must be retained and `add_indicator` must be False. Writable views
can have negative strides and offsets. Callers must supply storage whose
elements do not overlap.
`transform[DType.float32](X)` explicitly selects cross-dtype floating
output when the estimator was fitted as Float64 (and conversely). Stored
statistics are cast only at assignment. Callbacks see Float64 values.

Inverse requires add_indicator=True and returns Float64, following sklearn.
Only fitted indicators can restore missingness. The pinned reference infers
all-empty original columns from whole indicator columns during inverse. Retained
columns that are entirely flagged can exhaust its traversal. Both floating and
integer imputers raise a Mojo `Error` with the pinned reference's `IndexError`
prefix and bounds message when that happens. Feature names follow statistics
validity, including NaN callback statistics even with keep_empty_features=True.

Errors use Mojo `Error` with `ValueError`, `NotFittedError`, or `IndexError` prefixes.
`SimpleImputer`, `IntegerSimpleImputer` and `StringSimpleImputer` record a `UserWarning` in
`fit_warnings` when the fitted statistics cause columns to be dropped.
The record lists the original zero-based indices or the names passed to
`fit_named`, in column order. The native list uses comma-separated labels.
scikit-learn emits this diagnostic on transform. Moxie records it once per
fit so callers can inspect it after either `fit` or `fit_transform`.
String imputation exposes retained columns through `get_feature_names_out()`.
Python metadata routing is unavailable.

The [floating parity runner](../tests/parity.py) checks `copy=False` against
writable NumPy inputs in both dtypes, including independent native outputs
from `fit_transform` and `transform` and explicit in-place mutation through
`transform_inplace`. It verifies the constant statistics
dtype on each side and compares the recorded warning with the reference's
transform warning. It checks the exact inverse bounds error on an entirely
flagged retained column. The [integer parity runner](../tests/integer_parity.py)
also exercises that error through both integer and Float64 imputed results. The
[string parity runner](../tests/string_parity.py) checks retained empty
most-frequent columns and the reference's numeric-zero fill.

## Labeled output

Floating `SimpleImputer` implements the shared `LabeledTransformer` trait.
Call `fit_transform_table(X)` or `transform_table(X)` to receive an owned
`ColumnTable` in the model's dtype. For runtime selection, floating
`SimpleImputer` also implements `ConfigurableTransformOutput`. Call
`set_output(transform="table")` or `set_output(transform="default")`, then
call `fit_transform_output(X)` or `transform_output(X)`. Both methods return
a `Variant[NDArray[dtype], ColumnTable[dtype]]` with an owned payload.
`"default"` selects the array. A call to `set_output()` preserves the
current selection, as do refits, clones and parameter updates. Invalid mode
strings raise `ValueError` in `set_output`. The typed
`fit_transform` and `transform` methods always return arrays for floating
models, including when called by a typed pipeline.

The floating estimator accepts a numeric `ColumnTable[dtype]` in `fit`,
`transform`, and `fit_transform`, as well as in the labeled and runtime
output methods. The table can hold a dense floating block and separately
stored Float32, Float64, Int64, or Boolean columns. The shared table
conversion gathers these columns in schema order and converts them to the
estimator's floating dtype before missing-value masking. Scikit-learn can
infer a different dtype from a dataframe's original columns. The native
table overloads use the estimator's explicit dtype. String and categorical
columns require the categorical adapters.

Fitting with a table records its names in `feature_names_in_`. Later table
inputs must match those names in order in either runtime mode. Array inputs
are positional, and an array refit clears the fitted names. With array
input, table output uses the names from `fit_named` or generates `x0`, `x1`,
and so on.
Dropped features are omitted and indicator columns follow the imputed values
in fitted order.

Native tables have positional rows and require unique output names. An
indicator name that collides with a retained feature name raises `ValueError`.

`StringSimpleImputer` implements `LabeledTransformer` for `StringMatrix` input.
`fit_transform_table(X)` uses generated feature names. Call
`fit_named(X, names)` followed by `transform_table(X)` to use supplied names.
The owned `ColumnTable[DType.float64]` stores retained values as raw UTF-8
columns and appends fitted indicator columns as Boolean arrays. The Float64
type parameter describes the empty dense backing block. The table preserves
positional rows even when every feature is dropped. Names must be unique.

`StringSimpleImputer` also implements `ConfigurableTransformOutput`.
Call `set_output(transform="table")` to select the native table or
`set_output(transform="default")` to select the owned `StringImputationResult`.
`fit_transform_output(X)` and `transform_output(X)` return a
`Variant[StringImputationResult, ColumnTable[DType.float64]]`. The default
result keeps text values and Boolean indicators in separate typed blocks.
Calling `set_output()` keeps the current selection, and other mode names raise
`ValueError`. Cloning, refitting, and parameter updates preserve the selection.
Typed compositions continue to use the result of `fit_transform` and
`transform`.

`MixedStringSimpleImputer` implements both output traits for the same
`StringMatrix` input. Its `LabeledOutput` has a `result` field of type
`MixedStringSimpleImputer.Transformed` and an owned `names` list. This
native named result keeps the original tagged string or integer cells and
the Boolean indicator block, including when a single column contains both
`"0"` and integer `0`. Names follow the value columns and then the
indicators, and must be unique. Rows are positional.

Call `transform_table` or `fit_transform_table` to obtain that result directly.
For runtime selection, use `set_output(transform="table")` with
`transform_output` or `fit_transform_output`. The variant arms are
`MixedStringSimpleImputer.Transformed` (the `"default"` mode) and
`MixedStringSimpleImputer.LabeledOutput` (the `"table"` mode). The
selection follows the same lifecycle as for `StringSimpleImputer`.

### Named string input

`StringSimpleImputer`, `MixedStringSimpleImputer`, and
`StringMissingIndicator` accept `ColumnTable[dtype]` directly in `fit`,
`fit_transform`, `transform`, and their labeled and runtime-selected transform
methods. Every input column must use raw string storage or the
`StringCategories` domain. Both storage forms can appear in one table. An
empty raw string is an observed value. A missing category code maps to
the native missing tag, which a string-valued sentinel rejects. To use
such a sentinel, supply it as an ordinary string value.

Table fits record names in schema order. Table replay checks the fitted names
and order. A subsequent `StringMatrix` fit clears those names. Generic
estimator traits still use `StringMatrix` as their associated input type.
Use the categorical adapter for selected columns inside a
`ColumnTransformer`.

The [labeled string parity runner](../tests/integration/labeled_string_parity.py)
compares the matching Mojo driver with the pinned scikit-learn default and
pandas outputs. It checks exact shapes, output names, string values, integer
zeros and Boolean indicators. Named input comparisons include pandas
categorical and object columns, an all-missing retained column, and a string
sentinel.
The [floating output runner](../tests/integration/labeled_output_parity.py)
compares numeric table fit and replay with pinned scikit-learn on dataframes
cast to the selected native dtype. It checks exact shapes, dtypes, values
and labeled column names in both floating dtypes.

With the locked toolchain and pandas installed for the reference check, run
from the repository root:

```sh
simple=families/impute/algorithms/simple
mkdir -p builds/impute-labeled
python shared/assembly/tools/assemble_family.py --consumer "$simple" --lock "$simple/DEPENDENCIES.json" --output "$simple/builds/deps"
for test in labeled_output labeled_string; do
    mojo build -O3 --fp-mode=contract=off -I "$simple/builds/deps" "$simple/tests/integration/$test.mojo" -o "builds/impute-labeled/$test"
    python "$simple/tests/integration/${test}_parity.py" "builds/impute-labeled/$test"
done
```

## Labeled missing indicators

`MissingIndicator` and `StringMissingIndicator` implement
`LabeledTransformer` through `fit_transform_table` and `transform_table`.
These methods return an owned `ColumnTable[.float64]` whose columns have
Boolean storage and the names returned by `get_feature_names_out()`. The
Float64 block has zero columns and records the row count, including when
there are no indicators. Rows are positional and output names must be unique.
Use `fit_transform` or `transform` when you need the Boolean matrix directly.

Float32 and Float64 `MissingIndicator` accept a same-dtype `ColumnTable`
in `fit`, `transform`, `fit_transform`, and the labeled and runtime output
methods. One table can combine dense or separately stored Float32, Float64,
Int64 and Boolean arrays, raw strings, and categorical columns from any of
the shared string and numeric domains. Like floating `SimpleImputer`, the
indicator casts raw numeric columns to the estimator's selected dtype before
comparing with the marker. Use an integer `MissingIndicator` on an integer
array for exact wide-integer comparisons. Raw strings, including empty strings
and literal `"nan"`, are always observed with this numeric marker interface.
Use `StringMissingIndicator` for a string-valued marker.

For a table with categorical columns, use the default NaN marker. Native
categorical missing tags and raw numeric NaNs then contribute to the same
mask. A finite marker raises for tables containing categorical columns, as
it does for typed categorical lists. The shared categorical storage has one
missing tag per column and one scalar domain per column. Table fits record
names in schema order, and table transforms validate any fitted names.
Arrays, `StringMatrix`, and lists of typed categorical columns use generated
names on `fit_transform_table`. To keep custom names for those inputs, use
`fit_named` followed by `transform_table`.

Both indicators implement `ConfigurableTransformOutput`. Use
`set_output(transform="table")` or `set_output(transform="default")` to
select the result of `fit_transform_output(X)` and `transform_output(X)`.
These methods return an owned `Variant[NDArray[DType.bool], ColumnTable[DType.float64]]`.
The default mode selects the Boolean array. Table mode preserves the Boolean
column dtype and positional rows, including when there are zero columns.
Named tables and typed categorical input lists are accepted by the numeric
indicator's runtime methods. Refit, clone, parameter updates, and a call
to `set_output()` preserve the selected mode. Unsupported mode names raise
`ValueError`. Typed `fit_transform` and `transform` still return Boolean
arrays in either mode.

With the locked toolchain active, run the focused parity check from the
repository root. It compares array output with the reference default and
native tables with the reference pandas output by position, including mixed
tables whose categorical missing tags correspond to pandas categorical NaNs:

```sh
simple=families/impute/algorithms/simple
mkdir -p builds/impute-labeled
python shared/assembly/tools/assemble_family.py --consumer "$simple" --lock "$simple/DEPENDENCIES.json" --output "$simple/builds/deps"
mojo build -O3 --fp-mode=contract=off -I "$simple/builds/deps" "$simple/tests/integration/labeled_indicator.mojo" -o builds/impute-labeled/labeled_indicator
python "$simple/tests/integration/labeled_indicator_parity.py" builds/impute-labeled/labeled_indicator
```

## Indicators for typed categorical columns

`MissingIndicator` also accepts the `List[CategoricalColumn[Domain]]` returned
by `ColumnTable.categorical_columns`. Select a single domain per call and pass
columns in the same order at fit and transform. With named tables, resolve the
same names in both schemas before selecting, since column positions can change.
Use `fit_named(columns, names)` to record the selected names. The concrete
overloads take no target and return a dense Boolean array. The associated types
for generic estimator composition remain numeric.

Missingness comes from the categorical storage tag. A finite `missing_values`
marker raises for these overloads. Category dictionaries can differ between
fit and transform, since the fitted state records only the feature layout.
`features`, `sparse` and `error_on_new` have the same behavior as for numeric
input.

With the locked toolchain active, run the focused ColumnTable contract and
comparison against pinned sklearn from the repository root:

```sh
mkdir -p builds/impute-categorical
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps families/impute/algorithms/simple/tests/integration/categorical_indicator.mojo -o builds/impute-categorical/indicator
python families/impute/algorithms/simple/tests/integration/categorical_indicator_parity.py builds/impute-categorical/indicator
```

## Integer specialization

Import `IntegerSimpleImputer` from `moxie.impute`. It specializes the same
implementation as `SimpleImputer`, with signed/unsigned 8-, 16-, 32- and 64-bit
NuMojo arrays. Specify the dtype explicitly: `IntegerSimpleImputer[DType.int64]`.
Constructor defaults, typed parameters, callbacks, lifecycle, feature names,
indicators and inverse behavior follow the floating estimator above.

Because strategy is a runtime parameter, `transform` and `fit_transform` return
`Variant[NDArray[dtype], NDArray[DType.float64]]`. Constant and most_frequent
produce the integer arm; mean, median and callable produce the Float64 arm.
This explicit alias avoids changing the return type of existing floating
`SimpleImputer` callers. The implementation's result type parameters are internal;
use the public names and their documented dtype/callback parameters.

`IntegerSimpleImputer` implements `LabeledTransformer` and
`ConfigurableTransformOutput` for array inputs. Its `LabeledOutput` pairs the
original typed array variant (`values`) with owned feature names (`names`).
This representation preserves all eight integer dtypes, including UInt64
values beyond the exact Float64 range. The names follow the transformed
column order, with indicators at the end, and must be unique. Rows are
positional. Use `fit_named(X, names)` for explicit input names, or
`fit_transform_table(X)` to fit and generate names.

Call `set_output(transform="table")` to select the labeled result from
`fit_transform_output(X)` and `transform_output(X)`. Their return type is
`Variant[Transformed, LabeledOutput]`, where `"default"` selects the original
array variant. A call to `set_output()` keeps the selection. Refits, clones
and parameter updates preserve it. Typed `fit_transform` and `transform`
continue to return the array variant. The labeled result uses a named array
because `ColumnTable` supports Int64 as its only integer column dtype.

```mojo
import numojo as nm
from moxie.impute import IntegerSimpleImputer
from moxie.impute._plumbing import MissingValue

var X = nm.zeros[DType.int64](nm.Shape(3, 1))
X.unsafe_set(0, 1)
X.unsafe_set(1, 4)
var model = IntegerSimpleImputer[DType.int64](
    missing_values=MissingValue[DType.int64](0))
var output = model.fit_transform(X)
print(output[nm.NDArray[DType.float64]])  # [[1], [4], [2.5]]
```

A runnable example is in [examples/integer.mojo](../examples/integer.mojo).

With the locked toolchain, run the [integer output parity probe](../tests/integration/labeled_integer_parity.py)
from the repository root. It compares shapes, dtypes, column names and exact
values against the pinned scikit-learn array and pandas outputs.

```sh
simple=families/impute/algorithms/simple
mkdir -p builds/impute-labeled
python shared/assembly/tools/assemble_family.py --consumer "$simple" --lock "$simple/DEPENDENCIES.json" --output "$simple/builds/deps"
mojo build -O3 --fp-mode=contract=off -I "$simple/builds/deps" "$simple/tests/integration/labeled_integer.mojo" -o builds/impute-labeled/labeled_integer
python "$simple/tests/integration/labeled_integer_parity.py" builds/impute-labeled/labeled_integer
```

For constant/most_frequent, sentinel comparison and observed values stay exact
in the input dtype. Mean/median/callable convert to Float64 before masking, as
scikit-learn does; adjacent integers beyond 2**53 may therefore compare equal.
The default NaN marker finds no missing integer entries. Integer transforms
accept the same input dtype used for fitting; cross-dtype overloads remain
limited to floating estimators. Integer `inverse_transform` takes the returned
Variant and produces Float64, with the same possible 64-bit rounding as sklearn.

Constant fills remain exact across the entire integer range. `statistics_`
is a Float64 vector, so its displayed constant can round even when the actual
fill is exact. Use the `ConstantStatistics` arm of `get_statistics()` to
read exact constants. Most-frequent follows sklearn's Float64 statistics and
their rounding.
If a modal Int64/UInt64 value rounds beyond its representable range, replacing
missing entries raises a ValueError instead of performing an undefined native
cast; NumPy may warn and produce a wrapped value in this case.

`pixi run parity` includes integer differential checks against the pinned sklearn
source. Integer outputs are compared exactly; Float64 results use rtol/atol
3e-13 for reduction-order differences on the tested cases.

## String specialization

`StringSimpleImputer` supports owned UTF-8 strings with `strategy="most_frequent"`
or `strategy="constant"`. Mode ties choose the lexicographically smallest string,
without case folding or Unicode normalization. Constant uses `fill_value`, or
`"missing_value"` when it is None. The constructor retains sklearn's default
`strategy="mean"`, so select a supported strategy explicitly; this specialization
does not parse numeric-looking strings or accept numeric/callable strategies.

`StringMatrix(cells, rows, columns)` copies a row-major
`List[Optional[String]]`. Each None is a missing tag, distinct from the empty
string. The default `missing_values=None` selects those tags (the equivalent of
NaN cells in sklearn object arrays). Set `missing_values="NA"`, for example,
to select an exact string sentinel instead; a tagged missing cell with a string
sentinel is rejected. Python None as an observed category is outside this type.
`StringMatrix.from_strings(values, rows, columns)` accepts a `List[String]`.
Checked `get(row, column)`/`set(row, column, value)`, `rows()`, `columns()` and
`values()` provide access. Construction, copying and `values()` own their data;
there is no strided or aliased string view API. Shape mismatches raise ValueError.
Zero dimensions can represent outputs, but fitting/transforming require positive
input dimensions.

```mojo
var cells: List[Optional[String]] = ["blue", None, "red"]
var X = StringMatrix(cells, 3, 1)
var model = StringSimpleImputer(strategy="most_frequent", add_indicator=True)
var output = model.fit_transform(X)
print(output.values.get(1, 0).value())  # blue
print(output.indicators)              # Boolean, shape (3, 1)
```

Import all three public types from `moxie.impute`: `StringSimpleImputer`,
`StringMatrix`, and `StringImputationResult`. See the runnable
[string example](../examples/string.mojo).

`fit_transform`/`transform` return `StringImputationResult`: `values` holds the
retained StringMatrix columns and `indicators` holds a Boolean NDArray. These are
separate typed components because a string matrix cannot contain Boolean cells.
Their logical column order matches sklearn: retained values followed by fitted
indicator columns. `shape` records `(rows, values.columns() + indicators.shape[1])`;
without indicators, the Boolean component has zero columns. No indicator is added
for missingness first encountered during transform. Both components own their
storage even with `copy=False`.

`StringSimpleImputer(...).as_categorical()` creates an unfitted
`CategoricalStringImputer` with the same configuration. Use it before an encoder
in a [mixed column pipeline](../../../../../docs/compose/named-columns.md).
It accepts equal-length lists of `CategoricalColumn[StringCategories]` as
features and returns owned categorical columns in retained feature order.
The output dictionaries are inferred from the imputed values for each call.
The adapter takes an optional Float64 array target and ignores it.
An all-missing training column dropped by the string imputer is reflected in
the output width and feature names. Read the fit diagnostic with
`get_fit_warnings()`, which returns an owned snapshot with original column indices.
`add_indicator=True` raises at fit because this output type can only carry string
categories. Use `StringSimpleImputer` with `StringMatrix` for separate Boolean
indicators. The stage appears as `simpleimputer` in `make_pipeline`.

For standalone named input, pass a `ColumnTable` with raw string columns,
string categorical columns, or both. Table fit records the names, and table
replay checks their order. Fitting a list of categorical columns clears the
names. Ordinary `fit_transform` and `transform` return categorical lists that
can feed an encoder. Use `fit_transform_table` or `transform_table` to keep
the retained names and categorical types in an owned table. The output
preserves the input table's backing dtype and its row count, even when it has
no retained columns. Typed compositions continue to exchange categorical
lists. The labeled string parity runner compares the adapter's table values
and feature names against pinned scikit-learn.

`statistics_` is `List[Optional[String]]`, with None for an empty dropped feature;
`n_features_in_`, `feature_names_in_`, feature naming, optional ignored `y`, cloning,
repeat fits and parameter resets follow the existing estimators. `indicator_`
contains the existing MissingIndicator fitted on the original Boolean mask;
its `features_` records original indices. Raw-string standalone MissingIndicator
is not added by this specialization. `get_params` returns `StringSimpleParams`
(from `_string`); named updates accept all constructor fields. Omitted nullable
parameters stay unchanged; explicit `fill_value=None` or `missing_values=None`
restores their defaults. Failed fits preserve the previous fitted state.

Empty features are dropped by both strategies unless `keep_empty_features=True`.
Constant can retain them using its string fill. For most-frequent imputation
with retained empty features, import `MixedStringSimpleImputer` from
`moxie.impute`. It accepts the same `StringMatrix` input and configuration.
Its `statistics_` and result cells are `Optional[Variant[String, Int]]`.
Use `MixedStringSimpleImputer.Transformed` to name the result type.
A retained empty column learns the integer `0`. During transform, missing
cells in that column receive `0` and observed strings pass through, including
the string `"0"`. Dropped columns still have a `None` statistic. The indicators
and feature names use the same layout as `StringSimpleImputer`.

```mojo
from moxie.impute import MixedStringSimpleImputer, StringMatrix

var X = StringMatrix(["red", None, "blue", None], 2, 2)
var model = MixedStringSimpleImputer(
    strategy="most_frequent", keep_empty_features=True
)
var output = model.fit_transform(X)
print(output.values.get(0, 1).value()[Int])  # 0
```

`StringSimpleImputer` and its categorical pipeline adapter raise on retained
empty most-frequent columns because they return string-only values.
`inverse_transform` raises an explicit unsupported error for string results;
the pinned sklearn inverse allocates Float64 and cannot restore arbitrary strings.

Both estimators accept string inputs with missing tags. Exact differential checks
compare values, integer zeros, missing statistics, Boolean indicators and feature
names with sklearn's object-string implementation.

## Numeric categorical imputation

Use `CategoricalNumericImputer[dtype]` from `moxie.impute` on a list of
`CategoricalColumn[NumericCategories[dtype]]` values. The default dtype is Int64.
Boolean, Float32 and Float64 are also supported. Select columns with
`ColumnTable.categorical_columns[NumericCategories[dtype]](indices)` and use
the same selection order at transform. A [ColumnTransformer](../../../../../docs/compose/named-columns.md)
can select the columns by name and pass them to an imputer and encoder pipeline.

For a standalone named fit, pass a `ColumnTable` with categorical columns in
the estimator's domain, raw numeric columns of the exact estimator dtype,
or both. Raw columns use the same conversion as a categorical
`ColumnTransformer` branch. Floating NaNs become missing tags, and raw Int64
and Boolean values are preserved exactly. The table's floating dtype is
independent of the category dtype. `fit(table)` and `fit_transform(table)`
record `feature_names_in_` and later table calls require the same names in the
same order. `transform(table)` and `fit_transform(table)` return the usual
list of categorical columns. Use `transform_table(table)` or
`fit_transform_table(table)` for an owned table with retained names and the
input table's floating dtype. If every feature is dropped, the table still
records the input row count. A successful list fit clears the fitted names.
Generic pipelines exchange lists of categorical columns.

```mojo
from moxie.impute import CategoricalNumericImputer
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OrdinalEncoder
from moxie.preprocessing._vocabulary import NumericKind

var stage = make_pipeline(
    CategoricalNumericImputer[DType.int64](strategy="most_frequent"),
    OrdinalEncoder[NumericKind[DType.int64]](),
)
```

The stage defaults to `most_frequent`, with ties resolved by the smallest
observed value. `constant` uses a same-dtype `fill_value`, defaulting to zero
(`False` for Boolean columns). Floating fill values must be finite. Both
strategies drop features that were entirely missing during fit unless
`keep_empty_features=True`. A retained empty feature uses zero for
`most_frequent` and the fill value for `constant`. The only missing marker is
the column's missing tag. Use a separate `MissingIndicator` on the original
columns for a Boolean output.

`statistics_` is a list of nullable scalars in the input dtype and order.
`None` marks a dropped column. In particular, Int64 values are preserved
exactly through fitting and replay. Each output column is owned and retains
its input dictionary, including unused categories. A fill category is added
in sorted order when a missing cell needs it. A query dictionary may differ
from the training dictionary. `get_feature_names_out(input_features)` selects
the retained names in order. It defaults to the fitted names, then to
`x0`, `x1`, etc., if the fit was positional. Supplied names must agree
with fitted names when present.
Named `set_params` updates supplied values. Omit `fill_value` to keep it or
pass `fill_value=None` to restore the default. Changing parameters resets
fitted state.

Read `fit_warnings` after fit or fit-transform for a `UserWarning` record if
features were dropped. The record uses fitted names for tables and original
indices for positional input. The reference emits the corresponding warning
on each transform. A successful refit replaces the record.

The [integration parity runner](../tests/integration/categorical_numeric_parity.py)
compares values, statistics, output shape, names and an ordinal encoder
composition exactly against the pinned scikit-learn implementations. It also
compares named training and replay tables containing explicit categorical and
raw numeric storage with the reference pandas output.
The reference uses object cells to preserve large Int64 categories alongside
a missing sentinel.

## Standalone string missing indicators

`StringMissingIndicator` is the native string specialization of sklearn's
`MissingIndicator`. It accepts `StringMatrix` and returns an owned Boolean
NuMojo NDArray. Constructor parameters are `missing_values=None`,
`features="missing-only"`, `sparse="auto"`, and `error_on_new=True`.
Here `None` denotes the matrix's explicit missing tags, corresponding to NaN
in the reference object arrays. A string sentinel uses exact UTF-8 equality;
missing tags with a string sentinel raise a ValueError.

`fit`, `transform`, `fit_transform`, `fit_named`, `get_feature_names_out`,
`get_params`, `set_params`, and cloning follow the numeric indicator contract.
Learned attributes are `features_`, `n_features_in_`, and optional owned
`feature_names_in_`. Output names retain the `missingindicator_` prefix.
Both `sparse=False` and `sparse="auto"` produce dense output; `sparse=True`
raises. Named parameter updates clear fitted state. Omitting `missing_values`
preserves the marker; passing `missing_values=None` resets it to missing tags.

The contract test also consumes the estimator through shared generic traits.
The string parity runner compares standalone masks, feature names, and errors
exactly against the pinned sklearn estimator, including Unicode sentinels,
all-missing columns, complete training data, and new transform missingness.
