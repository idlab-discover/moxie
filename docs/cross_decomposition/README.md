# Cross decomposition

Moxie owns four dense estimators under `moxie.cross_decomposition`:
`PLSRegression`, `PLSCanonical`, `CCA`, and `PLSSVD`. Import them from that
public namespace. The implementation, contracts, tests, and examples live in
Moxie; the former family checkout is not a dependency.

```mojo
from moxie.cross_decomposition import PLSRegression

var model = PLSRegression(n_components=2)
var predictions = model.fit(X, y).predict(X)
```

Inputs are NuMojo Float32 or Float64 arrays. Computation and learned arrays use
Float64. X is `(samples, features)` and y is either `(samples,)` or
`(samples, targets)`. Predictions preserve the target rank. Single-block
transform returns a matrix; paired transform and fit-transform return
`PairedScores`. See [PLS/CCA API](pls/api.md) and [PLSSVD API](plssvd/api.md).

`fit`, typed and keyword `set_params`, and `fit_inplace` return a mutable borrow
of the estimator. Clone copies configuration into an unfitted estimator;
ordinary copies own independent learned arrays. Refit replaces learned state.
The estimators satisfy current Moxie supervised and transformer contracts;
the three PLS variants also satisfy regression contracts. Tests exercise real
`FrozenEstimator` composition and, in `tests/cross_decomposition/composition.mojo`,
`make_pipeline(StandardScaler(), PLSRegression|PLSCanonical|CCA)`, cloned
pipelines with typed nested `set_params`, and PLS regression with
`cross_val_score` and `GridSearchCV`. PLSSVD has no predict, score, or inverse
transform.

`fit` borrows inputs and always works on copies. Use `fit_inplace` to honor
`copy=False`: Float64 inputs receive the centered/scaled workspaces, plus
residual deflation for the three PLS variants. Float32 conversion allocates,
so Float32 inputs remain unchanged. Overlapping mutable X/y storage and
concurrent input mutation are unsupported.

Use `fit_transform_inplace(X, y)` to honor `copy=False` when fitting and
projecting in one call. It returns paired scores by projecting the blocks that
exist after fitting, including the mutated Float64 workspaces when applicable.
The borrowing `fit_transform(X, y)` projects the original inputs. Both pinned
parity suites compare the paired scores and caller-visible input values from the
combined in-place call.

PLSRegression uses mode A and regression deflation. PLSCanonical uses mode A
and canonical deflation, with NIPALS or SVD. CCA uses mode B and canonical
deflation. PLSSVD takes one SVD of centered/scaled cross covariance. All four
share centering/scaling and the PLS engine. PLSRegression, PLSCanonical and
CCA expose structured `fit_warnings` and typed requests for score weights
and inference `copy` metadata.
All four retain feature names from [named dense inputs](#named-dense-inputs).
Supervised Pipeline and FrozenEstimator can route prediction copy requests.
Direct calls and supervised Pipelines ending in PLSRegression, PLSCanonical,
or CCA can [select a native projection container at runtime](#runtime-output-selection).
Pipeline routes terminal transform copy requests for `transform` and
`transform_output` when the prefix supplies the mutable intermediate.
Pandas output requires shared support.
The native estimators accept dense inputs and use
the native model container for persistence.

Examples cover [PLS/CCA](../../examples/cross_decomposition.mojo),
[PLSSVD](../../examples/cross_decomposition_svd.mojo), and
[owned blocks](../../examples/cross_decomposition_blocks.mojo).

## Native persistence

Use the experimental [Moxie model container](../serialization.md) with
`PLSRegressionSchema`, `PLSCanonicalSchema`, `CCASchema`, or `PLSSVDSchema`
from `moxie.cross_decomposition`. Choose the estimator's input dtype on the
schema. Use empty brackets such as `PLSRegressionSchema[]` to select the
Float64 default. Learned arrays are stored as Float64 for both input dtypes.

```mojo
from moxie.cross_decomposition import PLSRegression, PLSRegressionSchema
from moxie.serialization import load_model, save_model

var model = PLSRegression[DType.float32](n_components=2)
_ = model.fit(X, y)
save_model[PLSRegressionSchema[DType.float32]](model, "regression.moxie")
var restored = load_model[PLSRegressionSchema[DType.float32]]("regression.moxie")
var predictions = restored.predict(X)
```

The schemas round-trip both fitted and unfitted estimators. Loading reconstructs
independent learned arrays without fitting or requiring the original inputs.
Parameters changed after fit are saved separately from the learned dimensions,
projection state, and prediction rank. Learned arrays are saved in logical row
order, so strided arrays load as contiguous arrays. PLS and CCA model files
store the formatted diagnostics and reconstruct the warning records on load.
Positional PLS and CCA archives with an explicit score-weight request use
schema version 2. Positional archives with the default unset request use version
1, as does positional PLSSVD. Fitted names use schema version 3 for PLS and CCA
and version 2 for PLSSVD. With default output, PLS and CCA archives with a
transform or predict copy request use version 4, including when fitted names
or a score request are also present. Loading versions 1–3 leaves both copy
requests unset.
Archives with runtime table output use version 5 for PLS and CCA and
version 3 for PLSSVD. Earlier versions restore the default dense output.

## Mixed dense array dtypes

The estimator's dtype parameter is the X dtype. Direct `fit`, `fit_inplace`,
paired `fit_transform` and paired `transform` accept Float32 or Float64 y
independently, with an array or numeric `ColumnTable` for either block. The
same rule applies to labeled and runtime-selected results, and to the named
target methods for X-only training projections. The optional-array target
overloads and generic composition traits use the estimator's declared target
dtype. Direct `score` on PLSRegression, PLSCanonical and CCA accepts either
target dtype and one-dimensional Float32 or Float64 score weights. Score
arithmetic and generic composition score weights use Float64.

```mojo
# X is NDArray[DType.float32] and y is NDArray[DType.float64].
var model = PLSRegression[DType.float32](n_components=2, copy=False)
var scores = model.fit_inplace(X, y).transform(X, y)
```

With `copy=False`, in-place fitting writes the Float64 workspace back to
each Float64 block independently. Float32 blocks retain their original values
because fitting converts them to Float64. Ordinary `fit` borrows both
inputs. All projections return Float64 scores. PLSRegression, PLSCanonical
and CCA normalize each block in its input dtype during inference and
write both normalized blocks back with `transform(X, y, copy=False)`.
PLSSVD projects in Float64 and borrows both inputs during inference.

The mixed-dtype parity check covers both dtype orders, rank-one and rank-two
targets, copy settings, labeled results and failed fit preservation. The
oracle uses scikit-learn's copying fit for Mojo's borrowing fit path and
writable NumPy arrays for the matrix-backed in-place table path.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/mixed_dtypes.mojo -o builds/cross_decomposition_mixed_dtypes
python tests/cross_decomposition/mixed_dtypes_parity.py builds/cross_decomposition_mixed_dtypes
```

## Named dense inputs

```mojo
from moxie.compose import ColumnTable
from moxie.cross_decomposition import PLSRegression

var names: List[String] = ["mass", "age", "rate"]
var table = ColumnTable(X, names)
var model = PLSRegression(n_components=2)
var scores = model.fit(table, y).transform(table, y)
var learned_names = model.feature_names_in_.copy()
```

All four estimators accept a `ColumnTable` with the estimator's input dtype
in `fit`, `fit_transform` and both `transform` forms. PLSRegression,
PLSCanonical and CCA also accept it in `predict` and `score`. Table column
names are unique strings under the
[named table contract](../compose/named-columns.md).

A named fit stores an owned `Optional[List[String]]` in `feature_names_in_`.
Failed fits preserve the prior names and successful positional fits clear them,
including `fit_inplace`. An unfitted clone has no learned names. When both the
fit and inference input carry names, inference requires the same names in the
same order. The error identifies reordered columns or lists unexpected and
missing names, with up to five names per list. When one side has no names,
inference validates positional width and proceeds without emitting Python's
name-presence warning. Supplying `input_features` to `get_feature_names_out`
requires equality with learned names when present and the fitted width
otherwise. Component names still use the estimator class prefix.

Named overloads borrow their inputs by default. A table backed by its
constructor matrix is read directly. For tables with added columns, Float32,
Float64, Int64 and Bool columns are gathered in schema order and converted to
the table's configured dtype. Select Float64 when Float32 conversion would
lose precision. String and categorical columns raise a type error. Generic
compositions use the estimator's NDArray-associated traits.

All four estimators accept a mutable table and target in `fit_inplace`,
`fit_transform_inplace`, and `fit_transform_table_inplace`. These calls learn
the table's feature names. With `copy=False`, fitting writes back to a
Float64 backing matrix and to a writable Float64 target independently. If
the feature table has added columns, fitting gathers X and preserves its
columns and storage dtypes. Float32 inputs undergo Float64 conversion during
fit and retain their values. With `copy=True`, both inputs retain their
values. Both fit-transform methods project the caller-visible table and
target after fitting.

PLSRegression, PLSCanonical and CCA accept `copy=` on named `transform`,
`transform_table` and `predict` calls. The keyword overloads require a mutable
table and, for paired projection, a mutable target. With `copy=False`, transform
normalizes the table's constructor matrix in place, and predict centers it.
A table with individually added columns uses a gathered workspace and preserves
its column storage and dtypes. Paired projection still normalizes the target
in place. `True` and `None` preserve both inputs. The table keeps its column names.

### Named targets

Pass a Float32 or Float64 numeric `ColumnTable` as `y` to
`fit(X, y)`, paired `fit_transform(X, y)`, or paired `transform(X, y)`.
PLSRegression, PLSCanonical and CCA also accept a target table in
`score(X, y, sample_weight=...)`. These overloads accept either a dense array
or a table for X and borrow both inputs.

Targets are read in table column order, and their names serve as labels for
the caller. Only X contributes to `feature_names_in_`. A one-column target
table is a two-dimensional target, so PLS predictions keep the column
dimension. Paired scores are Float64 arrays, with one row per row of the
respective input block.

Fit checks parameters and sample counts before converting the blocks, then
checks X before reading the target columns. Native tables require numeric
columns and report a `TypeError` for text columns. A fit that fails these
checks preserves the previous fitted state and both inputs.

For paired training with a target table, `fit_transform_table(X, y)` labels
the X scores with the fitted component names. `fit_transform_output(X, y)`
uses the current `set_output` choice. Both retain dense Y scores and borrow
both inputs even when the estimator is configured with `copy=False`.

For paired inference with a target table, `transform_table(X, y)` labels the
X scores with the fitted component names, and `transform_output(X, y)` uses
the current `set_output` choice. Both retain dense Y scores. PLSRegression,
PLSCanonical and CCA also accept `copy=` on these methods and on
`transform(X, y)`. With `copy=False` or `transform_inplace(X, y)`,
arrays and matrix-backed tables are normalized in their input dtype.
Tables with individually stored columns use a gathered workspace and
retain their values and storage dtypes. Passing `copy=True` or `copy=None`
preserves both inputs. PLSSVD borrows both inputs for paired inference.
Paired inference checks and projects X before reading the target columns.
For PLSRegression, PLSCanonical and CCA, `copy=False` can therefore leave a
writable X normalized even if target validation fails.
If the model was fitted with one target and inference supplies several target
columns, `copy=False` also normalizes writable Y with the single fitted
mean and scale before reporting a target-width error. This applies to arrays
and writable matrix-backed native tables.

`fit_inplace(X, y)` and the paired in-place training projections accept a
mutable target table with either feature input. Use `fit_transform_inplace`
for dense paired scores, `fit_transform_table_inplace` for labeled X and
dense Y scores, or `fit_transform_output_inplace` for runtime output selection.
Use `fit_transform_x_inplace` for the X scores alone.
With `copy=False` and Float64 input, a matrix-backed target table receives
the fit workspace. Tables with added columns are gathered for fitting and
preserve their original columns and storage dtypes.
Float32 target tables and targets fitted with `copy=True` retain their values.
The training projections read the caller-visible inputs after fitting.

For X-only training with a target table, use `fit_transform_x(X, y)`.
This borrows both inputs even with `copy=False` and accepts either an array or
a table for X. Use `fit_transform_x_table(X, y)` for a labeled Float64 table
or `fit_transform_x_output(X, y)` to use the current `set_output` choice.
These are native one-result methods. Scikit-learn returns a pair when y is
supplied, with the X projection as its first element.

## X-only training projections

All four estimators implement `FitTransformer` for dense inputs.
Use `fit_transform(X, Optional(y.copy()))` to fit both blocks and return
only the Float64 X scores. This overload also accepts a named `ColumnTable`
and records its column names. The optional argument must contain a target.
Passing y directly selects the paired projection. Both overloads borrow X
and preserve its values, including with `copy=False`.

For writable inputs, use `fit_transform_x_inplace(X, y)` to honor the
estimator's fit `copy` setting and return only X scores. Both the dense
array and named table overloads project the values visible in X after fit.
With `copy=False`, Float64 arrays and matrix-backed Float64 tables can be
updated during fit, along with the Float64 target. Float32 inputs are
converted for fitting, and tables with separately stored columns gather
an independent X workspace. The named overloads retain the input feature
names. `fit_transform_x_table_inplace(X, y)` labels the X scores with the
component names, and `fit_transform_x_output_inplace(X, y)` uses the current
`set_output` choice. All three methods accept arrays and numeric
`ColumnTable` inputs for either block. A matrix-backed Float64 target can
be updated with `copy=False`. A target with separately stored columns
uses a gathered workspace and preserves its values and storage dtypes.

A Float64 `ColumnTransformer` can use these estimators directly. It passes
the selected feature block and the supplied target to the X-only overload.
For named inputs, the parent resolves column names before passing a dense
block to each child.

```mojo
from moxie.compose import ColumnEntry, make_column_transformer
from moxie.cross_decomposition import PLSRegression

var pls = PLSRegression(n_components=1)
_ = pls.set_transform_request(copy="pls_copy")
var features: List[String] = ["taux", "mass"]
var columns = make_column_transformer(ColumnEntry(pls^, features^))
var training = columns.fit_transform_table(X, Optional(y.copy()))
var validation = columns.transform(X_validation, metadata={"pls_copy": False})
```

The inference flag applies to the selected block. ColumnTransformer
preserves the caller's input when it forwards `copy=False`.
Float64 `FeatureUnion` branches also use the X-only training overload.
A PLS branch's copy request applies to the union's `transform` call.

PLSSVD can also be a Pipeline step directly. Use the pipeline's optional
target argument to supply y. PLSSVD still requires a target for fitting.
The pipeline returns X scores from its dense, labeled and runtime-selected
projection methods.

```mojo
from moxie.cross_decomposition import PLSSVD
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var pipeline = make_pipeline(StandardScaler(), PLSSVD(n_components=2))
var training = pipeline.fit_transform_table(X, Optional(y.copy()))
var validation = pipeline.transform_table(X_validation)
```

## Labeled projections

All four estimators accept an NDArray or a same-dtype named input in
`transform_table(X)`, `transform_table(X, y)` and `fit_transform_table(X, y)`.
The single-block call returns an owned Float64 `ColumnTable`. The paired
calls return `PairedTableScores` with a Float64 `ColumnTable` in `x_scores`
and a Float64 NDArray in `y_scores`. The X columns use the fitted component
names from `get_feature_names_out()` and keep the input row order.
During inference, `transform(X, y)` and `transform_table(X, y)` preserve the
row count of each block independently. Fit and fit-transform require the
same number of X and y rows.

On PLSRegression, PLSCanonical and CCA, pass `copy=False` to
`transform_table(X, y, copy=...)` to normalize both dense inputs in place
before projecting them. An explicit `True` or `None` preserves the inputs.
All four estimators provide `fit_transform_table_inplace(X, y)` for paired
labeled scores that honor the estimator's configured fit copy behavior.
It projects the blocks after fit, including any modified Float64 workspaces.
Pass mutable NDArrays or a [mutable named table and target](#named-dense-inputs).

```mojo
var model = PLSRegression(n_components=2)
var training = model.fit_transform_table(X, y)
var validation = model.transform_table(X_validation)
var component_names = validation.schema().names
```

PLSRegression, PLSCanonical and CCA accept labeled scores directly in
`inverse_transform`. Pass just X scores to reconstruct X as a Float64 NDArray.
Pass both blocks to reconstruct them as dense Float64 arrays in a
`PairedScores` record. Each score block can independently be a Float32 or
Float64 NDArray or `ColumnTable`.

```mojo
var rebuilt = model.inverse_transform(training.x_scores, training.y_scores)
```

Reconstruction reads score columns by position and checks their count against
the fitted component count. A table with individually added numeric columns
is gathered in schema order using its configured dtype. Each reconstructed
block keeps its own row count.

Select the output type by calling the corresponding method. This keeps
return types statically known and allows typed pipelines to use the dense
`transform` method. Native tables carry column labels and implicit row
positions. The table constructor copies the X score matrix into owned
storage, and the paired result moves the Y score array.

All four estimators accept `fit_transform_table(X, Optional(y.copy()))`
with an NDArray or a named table to fit both blocks and return just the
labeled X scores. The optional target must contain a value. Pass `Optional(y^)`
to transfer ownership of y instead of copying it. Named calls retain the input
column names and work with either a backing matrix or individually stored
numeric columns. This overload borrows X even when the estimator was
constructed with `copy=False`. Passing y directly as an NDArray selects the
paired overload.
The NDArray-input method implements the shared `LabeledTransformer` contract.
A supervised pipeline ending in PLSRegression, PLSCanonical or CCA can use the
labeled methods directly and still predict with the fitted estimator.

```mojo
from moxie.cross_decomposition import PLSRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var pipeline = make_pipeline(StandardScaler(), PLSRegression(2))
var training = pipeline.fit_transform_table(X, y.copy())
var validation = pipeline.transform_table(X_validation)
var predictions = pipeline.predict(X_validation)
```

Use `as_table_transformer()` on any of the four estimators to move it into a
typed pipeline step whose standard transform output is the labeled X
projection. This also lets an intermediate step feed labeled scores into a
downstream column selector.

```mojo
var pipeline = make_pipeline(StandardScaler(), PLSRegression(2).as_table_transformer())
var training = pipeline.fit_transform(X, y.copy())
var validation = pipeline.transform(X_validation)
```

The step takes the underlying estimator's dense input and target dtype.
Fitting requires y. The pipeline's optional target takes ownership, so pass
`y.copy()` to keep the array or `y^` to transfer it. Both pipeline projection
calls return a Float64 `ColumnTable` of X scores. Use the direct
`fit_transform_table` method when both score blocks are needed. The wrapper
forwards typed parameters and feature names, and cloning it clones the
underlying estimator into an unfitted state. A downstream step that accepts a
Float64 `ColumnTable` can select the projected features by component name.

## Runtime output selection

All four estimators support `set_output(transform="table")` for direct
calls to `transform_output`, `fit_transform_output`, and
`fit_transform_output_inplace`. These methods accept positional arrays
and named tables. The default mode returns `Matrix` for X-only projection
or `PairedScores` for a projection with y. Table mode returns
`ColumnTable[DType.float64]` or `PairedTableScores` respectively. Each
method returns a Mojo `Variant` to represent its two possible types. Both
modes return dense Float64 Y scores, and table rows are positional.

```mojo
from moxie.compose import ColumnTable
from moxie.cross_decomposition import PLSRegression

var model = PLSRegression(n_components=2)
var training = model.set_output(transform="table").fit_transform_output(X, y)
var validation = model.transform_output(X_validation)
if validation.isa[ColumnTable[DType.float64]]():
    var component_names = validation[ColumnTable[DType.float64]].schema().names
```

Use `set_output(transform="default")` to switch back to dense output.
`set_output()` retains the selection. The selection survives cloning,
refitting, and archive round trips. PLSRegression, PLSCanonical and CCA
also accept the inference `copy=` argument on `transform_output`.
In a supervised Pipeline ending in PLSRegression, PLSCanonical, or CCA,
`set_output` selects the final projection container. Both runtime projection
methods on Pipeline return X scores.

```mojo
from moxie.cross_decomposition import PLSRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

var pipe = make_pipeline(StandardScaler(), PLSRegression(n_components=2))
var training = pipe.set_output(transform="table").fit_transform_output(X, y)
var validation = pipe.transform_output(X_validation)
```

When a fitted PLS model wrapped in `FrozenEstimator` is the pipeline's first
step, use `transform_output_inplace` or `transform_table_inplace` to permit
normalization of the caller's mutable query array. Set the PLS transform
request before freezing it and pass the requested key with value `False`
in the pipeline's `metadata` dictionary. The ordinary projection methods
preserve the caller's query by using an independent workspace for that flag.

For a direct X-only training projection, pass `Optional(y.copy())` to
`fit_transform_output` with either an array or a named `ColumnTable`. A target
is required. The array overload implements `ConfigurableTransformOutput` on all
four estimators. The named overload also records `feature_names_in_` for later
inference. Passing `y` directly to the estimator selects the paired overload.
Use `transform` and `fit_transform` for statically typed dense results,
or `transform_table` and `fit_transform_table` for statically typed
labeled results. This native API accepts `"default"` and `"table"`.

## Cross-validation and search

Use the shared [dense adapter](../../families/model_selection/algorithms/search/docs/search.md)
with `PLSRegression` to get its default R² scorer and five unshuffled KFold
splits. Cross-validation only needs the adapter type and an instance. For a
nonempty search grid, give the adapter a noncapturing parameter applier.
`n_components` is an integer, so this grid uses `Int` as its value type and
applies each candidate through the estimator's named `set_params` overload.

```mojo
from moxie.cross_decomposition import PLSRegression
from moxie.model_selection import DenseSupervisedAdapter, GridSearchCV, cross_val_score
from numojo import NDArray

comptime Regression = PLSRegression[]
comptime Adapter = DenseSupervisedAdapter[Regression, NDArray[DType.float64], DType.float64, Int]

def set_components(mut estimator: Regression, params: Dict[String, Int]) raises:
    for name in params.keys():
        if name != "n_components":
            raise Error("Unexpected PLS parameter: " + name)
        _ = estimator.set_params(n_components=params[name])

# With dense Float64 X and y:
var model = Regression(n_components=2)
var scores = cross_val_score[Adapter](model, X, y, Adapter())
var grid = Dict[String, List[Int]]()
grid["n_components"] = [1, 2, 3]
var search = GridSearchCV[Adapter](model, grid, Adapter(set_components))
_ = search.fit(X, y)
var best_components = search.best_params_()["n_components"]
```

For Float32 inputs, select the Float32 estimator, target and input dtype on the
adapter and pass `weight_dtype=DType.float64` to match PLS's score weight type.
The default unweighted calls accept rank-one and rank-two targets and preserve
their rank through search and refit.

## Validation

From Moxie, run:

```sh
pixi run python tools/cross_decomposition_checks.py build
pixi run python tools/cross_decomposition_checks.py test
pixi run python tools/cross_decomposition_checks.py parity
pixi run build
pixi run test
pixi run parity
```

The focused commands compile the complete migrated family. Root commands include
these sources and checks. Tests retain PLS estimator and engine contracts,
PLSSVD contracts, family block validation, Float32/Float64, owned learned state,
cloning/refit, and copy semantics. Two isolated assemblies exercise all public
estimators and check Moxie ownership. Negative compilation rejects PLSSVD
regression and inverse-transform methods; assembly tests reject conflicting
module and export ownership. The serialization contract checks on-disk
round trips, exact learned and inference values, and malformed archives.
It also checks the lifecycle of fitted names, named inference and the typed
table return paths. The focused oracle compares the paired result with
`set_output(transform="pandas")` on the pinned estimators, including component
labels, Float64 dtype and both score matrices. It also compares mutable named
fit-transform results and post-fit inputs with both copy settings.

```sh
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/serialization.mojo -o builds/cross_decomposition_serialization
python tests/cross_decomposition/named_input_parity.py builds/cross_decomposition_serialization
```

The inverse score-block check compares dense and labeled inputs with pinned
scikit-learn. It covers both Float32/Float64 input orders, distinct block row
counts, Float64 outputs and validation of unfitted, wrong-width and nonfinite
inputs.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/pls/inverse_blocks.mojo -o builds/inverse_blocks
python tests/cross_decomposition/pls/inverse_blocks_parity.py builds/inverse_blocks
```

The named-target check compares training and paired inference with pinned
scikit-learn. It covers mixed numeric columns in table order, different X and
y row counts at inference, weighted scores, the prediction shape after a
one-column target fit, and in-place workspaces. For borrowing X-only training,
it compares the X scores and component names with the first element and feature
names of the reference's paired fit-transform. For paired PLS and CCA
inference it compares scores and caller-visible input buffers with the
reference's `copy=False` transform. The paired training checks compare both
blocks with the reference, including runtime table output. The in-place
X-only checks compare labeled X scores, component names, and post-fit input
values with the reference and exercise both native runtime output modes.
The fit validation cases compare error precedence and verify input and model
state after a failed fit.
Native checks cover component names and output types, input preservation on
borrowing calls, and in-place workspaces with both fit copy settings. Float64
comparisons use `1e-10` tolerances. Float32 workspaces and scores use `1e-7`
to account for normalization in the input dtype.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/named_target.mojo -o builds/cross_decomposition_named_target
python tests/cross_decomposition/named_target_parity.py builds/cross_decomposition_named_target
```

The paired-width check compares the input values after rejected paired
transforms for Float32 and Float64.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/pls/paired_width.mojo -o builds/paired_width
python tests/cross_decomposition/pls/paired_width_parity.py builds/paired_width
```

The X-only training check compares component names and scores against the
pinned estimators. It checks both runtime output modes and the statically typed
dense and table paths for matrix-backed and individually stored columns,
along with exact named-schema errors against the pinned validation code.
The same runner checks ColumnTransformer training with a PLSRegression branch,
reordered inference columns, and transform copy metadata. A FeatureUnion
contract checks training and inference with the same estimator. The direct
PLSSVD Pipeline check compares its X scores and component names with pinned
scikit-learn's X block from the paired training result. It checks dense,
labeled and runtime-selected projections, target validation and cloning.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/named_output.mojo -o builds/cross_decomposition_named_output
python tests/cross_decomposition/named_output_parity.py builds/cross_decomposition_named_output
```

The in-place X-only check compares scores, component names and post-fit
inputs with pinned scikit-learn for both copy settings on all four estimators.
It also checks matrix-backed and mixed-column tables, Float32 conversion,
and both native runtime output modes.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/x_only_inplace.mojo -o builds/cross_decomposition_x_only_inplace
python tests/cross_decomposition/x_only_inplace_parity.py builds/cross_decomposition_x_only_inplace
```

The parity suites cover 133 PLS/CCA and 101 PLSSVD cases against scikit-learn
revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b`. The runners evaluate
inference after a native serialization round trip and use a fresh clone for
each combined in-place fit and projection. Weighted PLS/CCA cases
route the weights through a score request alias on both sides. Reports under
`builds/cross_decomposition/{pls,plssvd}/parity/` record current results and
runner hashes. The suites retain conditioning-aware tolerances, reference
perturbation checks, component objectives, score spectra, and null-space
orthonormality comparisons.

The PLS and CCA score contract checks mixed target dtypes on array and table
inputs, validation order and array shapes, signed weights, all-zero and
cancelling weights, one-sample scores, non-finite inputs, and underflow or
overflow when squaring residuals before weighting. It uses the pinned
scikit-learn R² implementation and sample-weight validator.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/pls/score_edges.mojo -o builds/cross_decomposition_score_edges
python tests/cross_decomposition/pls/score_edges_parity.py builds/cross_decomposition_score_edges
```

To validate only the PLS composition, assemble live sources and run the
following with the locked environment. The composition binary checks the search
against independent native fits. The Python runner also compares candidate
ordering, fold scores, the refit selection and predictions with the pinned PLS,
search and splitter sources. It compares statically labeled and runtime-selected
X projections with the pinned estimators' pandas output. It also verifies that
a downstream column transformer selects a component by its forwarded name.

```sh
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mkdir -p builds/tests/cross_decomposition
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/composition.mojo \
  -o builds/tests/cross_decomposition/composition
python tests/cross_decomposition/composition_parity.py builds/tests/cross_decomposition/composition
```

The [multilabel classification notebook](../../notebooks/cross_decomposition/plot_multilabel.ipynb)
replays the scikit-learn gallery example with native CCA, PCA and
`OneVsRestClassifier(BinaryAdapter(SVC(kernel="linear")))`. It compares the
signed projections, label indicators, decision values and fitted boundaries on
both gallery datasets. Run this notebook on its own with the pinned
scikit-learn checkout beside Moxie.

```sh
pixi run -e notebooks notebooks notebooks/cross_decomposition/plot_multilabel.ipynb
```

## Dense fit benchmark

The pyperf benchmark compares repeated Float64 `fit` calls for PLSRegression,
both PLSCanonical algorithms, CCA and PLSSVD against the pinned scikit-learn
source. Both backends use the same parity datasets and a seed-42 synthetic
dataset with 10,000 samples, 100 features and three targets. Each timing
batch starts with a fresh estimator. Input creation and loading, estimator
construction and process startup are outside the timed region. The native
benchmark also compares the fitted weights on the synthetic dataset using
the parity suite's Float64 tolerance.

Component counts respect the sample rank bound after centering. On the
constant-target dataset, the pinned PLSCanonical SVD fit reaches a zero
denominator. The benchmark times the successful fits on that dataset, and
the parity suite covers the SVD error path.

After the focused parity checks pass, run the following in the locked
environment. On a shared machine, add pyperf's `--affinity` with the same
idle CPU for both backends. Use `--dataset NAME` to select one dataset.
The large workload measures one fit per worker because native CCA fits
take substantially longer at that size.

```sh
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mkdir -p builds/tests/cross_decomposition benchmarks/cross_decomposition
mojo build -O3 --fp-mode=contract=off -I builds/deps tests/cross_decomposition/benchmark.mojo \
  -o builds/tests/cross_decomposition/benchmark
out=$(mktemp -d benchmarks/cross_decomposition/run.XXXXXX)
for backend in sklearn mojo; do
  python tools/cross_decomposition_benchmark.py --backend "$backend" --parity-datasets \
    --processes 3 --values 3 --warmups 1 --min-time 0.05 -o "$out/$backend-parity.json"
  python tools/cross_decomposition_benchmark.py --backend "$backend" --dataset large-10000x100 \
    --processes 3 --values 1 --warmups 0 --loops 1 -o "$out/$backend-large.json"
done
for workload in parity large; do
  python -m pyperf compare_to "$out/sklearn-$workload.json" "$out/mojo-$workload.json" --table
done
```

The benchmark sets OpenBLAS, OpenMP and MKL thread limits to one. Keep the
raw pyperf JSON and the compiler command alongside each run under ignored
`benchmarks/`.

## Numerical dependencies

See [plumbing](plumbing.md). NuMojo remains at the external `../../NuMojo`
checkout. The assembled `moxie._linalg` SVD comes from
`../.worktrees/mojo-linalg-covariance`, already used by Moxie. Its SVD source
matches the family's `../mojo-linalg` source at integration. This migration
preserves the SVD implementation, signs, cutoff rules, reductions and stopping
semantics. It does not consume or integrate decomposition's SVD engine.
Mojo 1.0.0 and MAX 26.5.0 remain locked. Scikit-learn is a validation dependency,
not an estimator runtime dependency. License notices are in `LICENSES/`.
