# Dense IterativeImputer

`IterativeImputer[DType.float64]()` fits a Bayesian ridge model per feature
and round. `transform` replays the saved sequence in order on new missing
cells. For floating inputs, it preserves dtype and observed values. Output
rows follow input order.
Pass `DType.float32` for Float32 inputs. Input arrays must be nonempty rank-two
NuMojo arrays and can include strided views. The output owns its storage.

The Float64 specialization also accepts signed integer, unsigned integer and
Boolean NDArrays through its concrete `fit`, `fit_named`, `fit_transform` and
`transform` overloads. Values are promoted in logical row order before
missing-value masking and initial imputation. Boolean values become zero
and one. The default NaN marker treats both as observed. Use a Float64 marker
of zero or one to treat the corresponding Boolean value as missing. Finite
markers use Float64 equality after rounding, including for integers beyond
exact Float64 precision. Results use Float64 storage. Trait-based composition
uses the Float64 input type, so cast integer or Boolean data before passing it
through a generic pipeline.

```mojo
from moxie.impute import IterativeImputer

var imputer = IterativeImputer(random_state=17, add_indicator=True)
var filled_train = imputer.fit_transform(X_train)
var filled_test = imputer.transform(X_test)
```

The default marker is NaN. Pass `MissingValue[dtype](value)` for a finite
marker, which requires finite input. The initial `SimpleImputer` supports
`"mean"`, `"median"`, `"most_frequent"` and `"constant"`. Use `fill_value`
with the constant strategy. Columns entirely missing at fit are dropped by
default. With `keep_empty_features=True`, their missing cells use the initial
fill and newly observed values are preserved. `add_indicator=True` appends
the original missing mask columns selected at fit. `fit_named(X, names)`
records feature names explicitly.

## Named input

Pass a numeric `ColumnTable[dtype]` to ordinary
`fit`, `fit_transform`, and `transform` to work with named input and receive
arrays from the transformation methods. Column names are recorded on fit and
checked in order on table replay. Both fitting methods accept `metadata=`
when the regressor supports fit metadata. A subsequent array fit clears the
fitted names.

A table may combine a dense matrix with individually added Float32, Float64,
Int64 and Boolean columns. The imputer gathers them in schema order and casts
them to the table's floating dtype before checking for missing values.
Boolean values become zero or one. Conversion can round Float64 and large
Int64 values when the table dtype cannot represent them. The caller selects
the dtype through the table and estimator types. String and categorical
storage raise a numeric-input error.

## Labeled output

Call `fit_transform_table(X)` and `transform_table(X)` for owned
`ColumnTable[dtype]` results. Both accept a matching Float32 or Float64
NDArray or a numeric table as described above. Array fits generate
`x0`, `x1`, and subsequent names. The output names follow the retained
features and then the fitted missing indicators.
Native tables use positional rows and require unique output names.

The Float64 specialization also accepts integer and Boolean NDArrays for both
labeled methods. It applies the same promotion as dense imputation, including
for strided arrays, and returns a Float64 table. An array fit generates names.
Call `fit_named` first to attach your own names for labeled replay.

These methods implement the shared `LabeledTransformer` trait. Select the
return type at the call site. Ordinary `fit_transform` and `transform`
return NDArrays. The labeled training call wraps the values produced by its
single training pass, including posterior sampling. It accepts the same
optional `metadata=` keyword as `fit_transform` when the regressor supports
fit metadata.

Build `tests/integration/labeled_output.mojo` against the impute family
manifest, then run `python tests/labeled_output_parity.py <driver-binary>`
from the algorithm directory with the locked toolchain. It checks names,
shapes, dtypes and indicators exactly against the pinned reference with
default and pandas output.
Posterior values use the same Float32 and Float64 tolerances as dense parity.
The parity cases include integer training data, strided integer replay and
replay after a named integer fit.
They also cover mixed numeric storage, insertion order, strided Int64 input,
and a change in storage dtype on replay. The Float32 comparison casts the
pandas input explicitly to match the estimator's selected dtype.

## Runtime output selection

`IterativeImputer` implements `ConfigurableTransformOutput`. Call
`set_output(transform="table")` to request an owned `ColumnTable[dtype]` or
`set_output(transform="default")` to request an owned `NDArray[dtype]`.
Omitting the argument preserves the selection. The setter returns a mutable
borrow of the estimator, and both configuration-only cloning and
`set_params` retain the selection.

Use `fit_transform_output` and `transform_output` to read the result as a
`Variant[NDArray[dtype], ColumnTable[dtype]]`. The statically typed
`fit_transform`, `transform`, and `*_table` methods retain their fixed
return types. The runtime methods accept the same floating arrays, numeric
tables, Float64 integer and Boolean overloads, and supported fit metadata as
their dense equivalents. Training and replay each run once per call,
including when sampling from the posterior.

The native `"table"` mode corresponds to scikit-learn's labeled dataframe
output and uses positional rows. Invalid mode names raise at the setter.
The labeled-output parity driver also checks both runtime modes, switching
after fit, and posterior training and replay through the runtime table mode.

A [Pipeline](../../../../../docs/pipeline/sequential.md#supervised-predictors-with-transforms)
forwards `set_output` to its IterativeImputer, including in nested pipelines
that end in a predictor. The imputer's `transform_output` exposes its selected
container. The Pipeline passes the statically typed `fit_transform` and
`transform` results between steps.

From the repository root with the locked toolchain active, compare propagated
output configuration against pinned scikit-learn:

```sh
mkdir -p builds/pr6-pipeline-output
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps families/impute/algorithms/iterative/tests/integration/pipeline_output.mojo -o builds/pr6-pipeline-output/pipeline_output
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python families/impute/algorithms/iterative/tests/pipeline_output_parity.py builds/pr6-pipeline-output/pipeline_output
```

## Iteration and regressors

Supported orders are `ascending`, `descending`, `roman`, `arabic` and
`random`. `skip_complete=True` leaves newly missing cells in previously
complete columns at their initial fill. Optional `n_nearest_features` samples
predictors without replacement, weighted by their absolute correlations on
the initially completed training matrix. `random_state` accepts a UInt32-range
integer seed or `None` for the shared default stream. To start at a specific
position in a native generator, pass `random_state_snapshot=rng.copy()` or
move the generator with `random_state_snapshot=rng^`. The imputer owns the
starting state, including its cached normal. scikit-learn advances a supplied
RandomState object directly. With an explicit copy, the Mojo caller and
imputer advance their streams independently.

Seeded and snapshot-based repeat fits continue the estimator's stream.
Configuration-only clones start from the configured seed or initial snapshot.
Update an existing snapshot with
`set_params(random_state_snapshot=Optional(rng.copy()))`.
Use `get_params()` and the record overload of `set_params()` to switch
sources, clearing the old field and setting the new one. Supplying both
sources raises a `ValueError`.

The fitted `random_state_` stores an owned snapshot of the state at the end of fit.
Call `get_random_state()` after fit for an owned snapshot of the current
generator, including any posterior replay draws. When using the shared default
stream, the snapshot also reflects draws by other users of that stream.
scikit-learn exposes the live generator as `random_state_`. Drawing from the
Mojo snapshot leaves the imputer's stream untouched. Calling the getter
before fit raises `NotFittedError`.
The dense parity runner compares starting from an advanced generator in both
floating dtypes, including repeat fits and posterior replay. Generator
positions and next MT19937 words are checked exactly.

Deterministic imputation stops once the largest absolute row sum of the change
falls strictly below `tol * max(abs(observed_training_values))`, or after
`max_iter` rounds. The row sums and scaled tolerance use the input's floating
dtype. Rounding at the stopping boundary can change the number of rounds
between Float32 and Float64. A zero iteration limit or one retained feature
uses the initial fill. Bounds apply to regression predictions. Pass scalar or
original-feature-order vector bounds using `IterativeBound(Float64(...))` or
`IterativeBound(bounds^)` for a `List[Float64]`. Omitting either argument uses
its corresponding infinity. Pass `verbose=1` to show the working shape on
fit and replay, plus the stopping diagnostics during deterministic fit.
`verbose=2` also reports completed rounds. The native console messages omit
elapsed times. Replay that returns the initial result immediately, such as
after a zero-round fit or on an entirely missing query, emits no messages.

`IterativeImputer[dtype, Regressor](estimator)` accepts a copyable native
supervised predictor whose inputs, rank-one targets and rank-one predictions
use matching NDArrays. Named regressor values can be passed with `^` or
`.copy()`. The constructor and typed parameter updates retain an unfitted
configuration clone. Each `imputation_sequence_` step owns a separate fitted
regressor and stores the retained-space target and predictor indices.
`get_params` returns a typed record, and `set_params` accepts the record or
named updates and clears learned state. Use the record to clear nullable
settings, or supply an outer `Optional` containing the new optional value.
Failed fits preserve the previous fitted estimator.

A dense k-nearest-neighbors regressor can serve as the deterministic
regressor. Choose `n_neighbors` no greater than the number of observed
training rows for any feature the imputer fits.

```mojo
from moxie.impute import IterativeImputer
from moxie.neighbors import KNeighborsRegressor

comptime Regressor = KNeighborsRegressor[DType.float64]
var imputer = IterativeImputer[DType.float64, Regressor](
    Regressor(n_neighbors=10), random_state=0, max_iter=40, tol=1e-2,
)
```

The random forest gallery regressor uses the Float64 feature specialization.
It accepts the imputer's Float64 arrays and casts the predictors to Float32
inside the forest, matching scikit-learn's tree inputs. Targets and predictions
remain Float64. Each step retains its own fitted ensemble.

```mojo
from moxie.ensemble import RandomForestRegressor
from moxie.ensemble._sampling import MaxSamples
from moxie.impute import IterativeImputer

comptime Regressor = RandomForestRegressor[DType.float64]
var imputer = IterativeImputer[DType.float64, Regressor](
    Regressor(
        n_estimators=5, max_depth=10, bootstrap=True,
        max_samples=MaxSamples(0.5), n_jobs=2, random_state=0,
    ),
    random_state=0, max_iter=40, tol=1e-1,
)
```

The polynomial Nystroem + Ridge gallery regressor uses the regular typed
pipeline. Pass its type to the imputer and move in the configured pipeline.
Both children support fitted copies, so copying the imputer also copies
each round's fitted basis and coefficients.

```mojo
from moxie.impute import IterativeImputer
from moxie.kernel_approximation import Nystroem
from moxie.linear_model import Ridge
from moxie.pipeline import make_pipeline

var regressor = make_pipeline(
    Nystroem(kernel="polynomial", degree=2.0, random_state=0),
    Ridge(alpha=1e4),
)
var imputer = IterativeImputer[DType.float64, type_of(regressor)](
    regressor^, random_state=0, max_iter=40, tol=1e-1,
)
```

Set `sample_posterior=True` to draw from the predictive Gaussian truncated to
the fitted feature bounds. Each missing row with a positive deviation and a
mean inside the bounds consumes one uniform draw. A nonpositive deviation
uses the mean, and a mean outside the bounds uses the nearest bound. Posterior
fitting runs all `max_iter` rounds when more than one feature remains.
Repeated transforms continue the stream. Copying a fitted imputer with an
explicit seed or snapshot captures an independent copy of its current stream.
With both settings omitted, fits and transforms draw from the process default
stream.

BayesianRidge supplies uncertainty by default. A custom posterior regressor
implements `IterativePosteriorRegressor` from `moxie.impute` with
`predict_std(X)` returning `Tuple[Prediction, Prediction]`
containing the mean and standard deviation. Each result must be finite and
rank one with one entry per query row. Deterministic regressors still need
only their ordinary `predict(X)` method.

Verbose diagnostics use Mojo console output. Import directly from
`moxie.impute` without an experimental opt-in.

## Regressor fit metadata

Pass a typed `metadata` dictionary to `fit`, `fit_named`, or `fit_transform`.
Its keys are strings and its values have the imputer's `FitMetadataWeight`
type. A leaf regressor supplies that type as `R.SampleWeight` when it
implements `WeightedSupervisedEstimator`. It can expose a fit request through
`FitMetadataRequestProvider` or `FitScoreMetadataRequestProvider`.
For example, with a regressor that requests `sample_weight` as
`training_weights`, call `imputer.fit_transform(X, metadata={"training_weights": weights.view()})`.
The regressor's weight type must be copyable. An empty dictionary uses the
ordinary fit path. An unrequested key raises an error before fitting.

A regressor implementing the shared `FitWeightRouter`, such as a supervised
Pipeline, can consume several keys in the same call. The imputer uses the
router's `FitMetadataWeight` type and validates keys against the combined requests
before forwarding the dictionary.

`get_fit_weight_requests()` returns owned snapshots of all configured fit
requests. `get_metadata_routing()` still returns an owned optional snapshot
for a leaf request. The current BayesianRidge has no fit request provider.

A supervised Pipeline can use an IterativeImputer with a routing-capable
regressor as its prefix. Pass the dictionary to `Pipeline.fit(X, y, metadata=...)`.
The Pipeline validates the keys for the imputer's regressor and the remaining
steps together. The imputer routes its own keys and ignores other steps'
keys. This uses the shared `FitTransformWeightRouter` contract.
A transformer-only Pipeline can also route `fit(X, metadata=...)` to an
IterativeImputer as its final step, including inside a nested Pipeline.
Through `UnsupervisedFitWeightRouter`, the imputer applies the regressor's
weights in the same training call used by its direct `fit` method.
Its weighted `fit_transform_table(X, metadata=...)` and
`fit_transform_output(X, metadata=...)` calls also pass the requested aliases
to the final imputer. The native table and runtime-selected output wrap the
training values, so a posterior fit returns its first draws and subsequent
transforms continue from the resulting random state. The parity driver compares
native table names with pandas column labels and checks the training and replay
values within `1e-12` absolute tolerance for inverse-CDF rounding.

As in the pinned reference, the full value is forwarded unchanged for every
feature and round, even when individual regressors train on fewer rows.
Regressors that require one weight per training row therefore reject a
full-length weight vector when the feature has missing cells. `transform`
replays the fitted regressors without fit metadata.

The `tests/integration/fit_metadata.mojo` driver exercises both request
providers. Run `python tests/fit_metadata_parity.py <driver-binary>` with the locked
Python environment to compare the fitted sequence and replay against the
pinned reference. The driver covers dense table training and replay, and
labeled integer training with aliased sample weights. It also checks exact
training results, replay, and weighted scaler means for a nested
`StandardScaler` and regressor with separate aliases. The terminal-imputer
cases check direct and nested transformer pipelines, extra-key rejection
before fitting, and refits that supply only the prefix weight.

## Numerical implementation and validation

The implementation reuses the live BayesianRidge SVD owner, SimpleImputer,
MissingIndicator and shared RandomState. Numax `stats.corrcoef` takes a
Numax Tensor. With NuMojo storage, an adapter would require materializing and
converting the training array for that operation. Correlation uses the approved
NuMojo rank-two product over a centered Float64 workspace, followed by
normalization in the Gram buffer. The convergence loop writes each row of
absolute differences into a reusable scratch vector while updating the
snapshot. It calls the existing `pairwise_sum_in` reduction to match NumPy's
contiguous row summation order in the input dtype. This uses one scratch
element per feature. Numax `core.rowwise.sum_axis` reassociates sums,
and Moxie's `sum_axis2d` widens Float32 sums. Both can change the stopping
decision at a rounding boundary. Integer promotion uses NuMojo
`astype` for contiguous inputs and `contiguous` followed by `astype` for
strided inputs because the cast traverses physical storage.
Posterior sampling composes Moxie's existing Cephes normal CDF and quantile
with Float64 inverse-CDF interpolation. The complementary tail avoids
cancellation near probability one. For intervals contained within
`1e-8` standard deviations of the mean, the Gaussian density varies below
Float64 precision and interpolation uses the original bounds. Numax's scalar
`erfcinv` goes through `1 - p`, which loses the small tail in this sampler.
The existing normal quantile works directly on scalar probabilities.

From the repository root, with the locked toolchain active:

```sh
python families/impute/algorithms/iterative/tests/parity.py
```

Parity compares training fills, held-out replay, initial statistics, round
counts, estimator ordering, sampled predictor indices, RNG draws and feature names
against the pinned iterative, simple and Bayesian regression sources.
The generator position and next word are compared exactly after fit and each
replay, including for posterior draws from the shared default stream.
The stopping cases compare exact round counts where dtype rounding affects
the scaled tolerance or the sum of changes within a row. The eight-feature
fixtures exercise pairwise summation in Float32 and Float64.
Replay diagnostics are compared by event and round count, including
summary-only output, early returns and a fitted sequence with zero steps.
Integer cases compare signed and unsigned input layouts, mixed integer and
Float64 fit and replay, and missing-mask equality after Float64 rounding.
Boolean cases compare contiguous and reversed layouts, default and finite
markers, missing indicators and posterior replay.
Float64 comparisons use absolute and relative tolerances of `5e-8`. Float32
uses `3e-4`. The allowances cover the reference's dtype-specific reductions
and the use of SciPy SVD versus the native BayesianRidge solver across
repeated updates. `test_iterative.mojo` covers typed configuration, feature
names, signed strides, bounds, unfitted errors, state replacement, and
independent clones and copies. The focused integration probe uses
LinearRegression as both an iterative regressor and a downstream pipeline
estimator.

The k-NN gallery configuration has a separate integration check. It compares
Float32 and Float64 training fills, held-out replay and fitted sequence
metadata with the pinned scikit-learn imputer and regressor on a small
deterministic fixture. The fixture also exercises a column that is complete at
fit and has missing cells at transform. Observed values and sequence metadata
match exactly. Fill tolerances account for reduction order in the neighbor
means and are `3e-6` for Float32 and `2e-12` for Float64. The native check
also verifies that clones start unfitted and that a fitted copy preserves its
replay after the original is refit.

```sh
mkdir -p builds/pr6-iterative-knn
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps families/impute/algorithms/iterative/tests/integration/knn_regressor.mojo -o builds/pr6-iterative-knn/knn_regressor
python families/impute/algorithms/iterative/tests/knn_regressor_parity.py builds/pr6-iterative-knn/knn_regressor
```

The Nystroem + Ridge integration checks training fills, held-out replay,
round counts, feature order, sampled basis indices, and preservation of
observed cells. It also checks that a configuration clone starts unfitted
and that a fitted copy survives mutation and refitting of the original.
It uses a full-rank Float32 fixture, a Float32 fixture with duplicate basis
rows, and a rank-deficient Float64 fixture. In the duplicate-row case, each
regression for an incomplete training feature fits 13 rows from four distinct
predictor pairs. The native check verifies that regression changes the initial
fill.
Fill tolerances are `3e-4` for Float32 and `5e-8` for Float64, accounting for
the different SVD and Ridge solvers. Severely ill-conditioned Float32 bases
can diverge in both fills and convergence rounds. Running the unscaled 17-row
Float64 fixture in Float32 exposes this limit even when the two basis Gram
matrices agree elementwise. The same clipping and transform stages are
described in the [Nystroem numerical contract](../../../../../docs/kernel_approximation/nystroem/api.md).

```sh
mkdir -p builds/pr6-nystroem
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps families/impute/algorithms/iterative/tests/integration/nystroem_ridge.mojo -o builds/pr6-nystroem/nystroem_ridge
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python families/impute/algorithms/iterative/tests/nystroem_ridge_parity.py builds/pr6-nystroem/nystroem_ridge
```

The random forest integration uses the gallery parameters and compares Float64
training fills and held-out replay, including missing cells in a feature that
was complete at fit time. It checks round counts, feature and predictor order,
member seeds and preservation of observed values. Fill comparisons allow
absolute and relative tolerances of `2e-14` for differences in summation order.
The native probe checks unfitted transforms, configuration clones and replay
from an independent fitted copy after the original has been refit.

Run the parity script with an importable scikit-learn build from the revision
recorded in the [estimator contract](../../../../../docs/interfaces.md).

```sh
mkdir -p builds/pr6-forest
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps families/impute/algorithms/iterative/tests/integration/random_forest.mojo -o builds/pr6-forest/random_forest
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python families/impute/algorithms/iterative/tests/random_forest_parity.py builds/pr6-forest/random_forest
```

The [California housing gallery comparison](../../../../../notebooks/impute/plot_iterative_imputer_variants_comparison.ipynb)
compares five held-out fold scores for each iterative regressor and the
complete-data, mean and median baselines. Each fold fits its own robust scaler,
imputer and final Bayesian ridge predictor. The native examples use a nested
two-stage pipeline and specify the public cross-validation adapter type
explicitly for Mojo 1.0.

From the repository root with the pinned scikit-learn build available:

```sh
pixi run -e notebooks notebooks notebooks/impute/plot_iterative_imputer_variants_comparison.ipynb
```
