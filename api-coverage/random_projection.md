# Random projection API coverage and tracker disposition

Reference is local scikit-learn `4358542a1bd39af2e7e1cbace8b9fed067473c5b`
(1.10.dev0), specifically `sklearn/random_projection.py` (its three `__all__`
exports), `sklearn/base.py` (inherited API),
`sklearn/tests/test_random_projection.py`, and `doc/modules/random_projection.rst`.
Initial audit used Moxie `f385f3a9`. Its family sources, tests, docs and
notebooks agree with the locally available `origin/main` at `1773cd25`.

## Public coverage

In the table, GRP is `GaussianRandomProjection` and SRP is
`SparseRandomProjection`. Both live in
[`src/moxie/random_projection.mojo`](../src/moxie/random_projection.mojo).
The native [API guide](../docs/random_projection/api.md) defines the supported
types, sample and feature axes, and error conventions.

| Public API | Disposition and contract | Source and evidence |
| --- | --- | --- |
| `johnson_lindenstrauss_min_dim(n_samples, *, eps=0.1)` | Adapted. Scalar Float64 and one-dimensional List overloads return Int/List[Int], with scalar and length-one broadcasting. Scalar counts must be at least one. List counts may be positive fractions, including entries that yield negative bounds. Arbitrary NumPy rank/dtype/broadcasting has no equivalent in the List API. Nonfinite inputs and unrepresentable signed bounds raise Mojo errors. | `johnson_lindenstrauss_min_dim` overloads; [contracts.mojo](../tests/random_projection/contracts.mojo) and [gaussian_contracts.mojo](../tests/random_projection/gaussian_contracts.mojo) (`test_dimensions_and_jl`); [check_parity.py](../tests/random_projection/check_parity.py) (`jl` and `jl-list` fixtures). |
| GRP constructor | Implemented for Float32/Float64. Defaults are `n_components="auto"`, `eps=0.1`, `compute_inverse_components=False`, `random_state=None`. Positive integer counts and `"auto"` use `ComponentCount`. | `GaussianRandomProjection.__init__`, `_dimensions`; `test_gaussian_lifecycle` and `test_invalid_parameters_and_inputs` in [gaussian_contracts.mojo](../tests/random_projection/gaussian_contracts.mojo). |
| SRP constructor | Implemented for Float32/Float64, with GRP defaults plus `density="auto"` and `dense_output=False`. `ProjectionDensity` holds a Float64 in (0, 1] or `"auto"`. | `SparseRandomProjection.__init__`, `_density`; `test_sparse_lifecycle_and_output` and `test_invalid_parameters_and_inputs` in [contracts.mojo](../tests/random_projection/contracts.mojo). |
| Both `fit(X, y=None)` | Adapted. Fit accepts matching-dtype NDArray or dense/CSR ProjectionMatrix. The ignored target has a static type. Returns a mutable borrow, and a failed fit preserves learned state. Auto dimensions must be positive and at most the input width. | Estimator `fit` overloads and `_fit_with_rng`; lifecycle, dimension and invalid-input contracts; [test_public.mojo](../tests/random_projection/test_public.mojo); pinned model fixtures. |
| Both `random_state` and native `fit(X, rng=state)` | Adapted. Optional integer seeds restart the native legacy MT19937 stream, None uses Moxie's global stream, and a native RandomState can be borrowed per fit with `random_state=None`. Python RandomState objects and their persistence depend on Python's object model. Moxie initializes and resets its own global stream. | `fit`, `_gaussian_from_rng`, `_sparse_from_rng`, [shared RNG contract](../shared/random/docs/random.md); mixed-stream fixtures in [check_parity.py](../tests/random_projection/check_parity.py) and [gaussian_parity.py](../tests/random_projection/gaussian_parity.py); native RNG contracts in [gaussian_contracts.mojo](../tests/random_projection/gaussian_contracts.mojo). |
| GRP `transform`; SRP `transform` | Implemented within supported storage. Shape is (samples, fitted components). GRP and the NDArray path always return dense output. SRP's concrete overload returns CSR only with CSR input, CSR components and `dense_output=False`. | Estimator methods and [matrix.mojo](../src/moxie/_projection/matrix.mojo) (`project`, `project_dense`, `validate_dense`); [contracts.mojo](../tests/random_projection/contracts.mojo) (`test_dense_trait_path`, `test_sparse_lifecycle_and_output`, `test_csr_validation_and_duplicates`); pinned model fixtures. |
| Both `fit_transform` | Implemented for both native input representations through fit followed by transform. | Estimator overloads; [test_public.mojo](../tests/random_projection/test_public.mojo), [test_composition.mojo](../tests/random_projection/test_composition.mojo), and [reference_properties.mojo](../tests/random_projection/reference_properties.mojo). |
| Both `inverse_transform` | Implemented within supported storage. Returns dense reconstruction of shape (samples, fitted input width). Uses the cached inverse when enabled and recomputes otherwise. Static dtype requires explicit conversion by callers who would rely on NumPy mixed-dtype promotion. | Estimator methods, [linalg.mojo](../src/moxie/_projection/linalg.mojo) (`pseudoinverse`); cache and input-validation contracts; both [family](../tests/random_projection/check_parity.py) and [Gaussian](../tests/random_projection/gaussian_parity.py) model and inverse fixtures. |
| Both `get_feature_names_out(input_features=None)` | Adapted. List[String] output with class-name prefixes, and optional input names are length-checked. Auto mode uses learned width, where the pinned mixin fails because fit stores the string constructor value as `_n_features_out`. Dataframe name matching depends on stored `feature_names_in_`. | `_feature_names` and estimator methods; [reference_properties.mojo](../tests/random_projection/reference_properties.mojo) (`test_shared_feature_metadata_traits`); lifecycle contracts and union/column name checks in [test_composition.mojo](../tests/random_projection/test_composition.mojo). |
| Both `get_params`, `set_params`, `clone` | Adapted. Typed Params and named partial updates replace dynamic dictionaries. None in named updates preserves a setting; use the full record to clear the seed. Fit and parameter setters support fluent mutable borrows. Clone copies configuration into an unfitted estimator. Native `.copy()` retains independent fitted buffers. | Params records and estimator methods; [contracts.mojo](../tests/random_projection/contracts.mojo), [gaussian_contracts.mojo](../tests/random_projection/gaussian_contracts.mojo), [test_public.mojo](../tests/random_projection/test_public.mojo) and [test_composition.mojo](../tests/random_projection/test_composition.mojo). |
| Both `n_components_`, `n_features_in_`, `components_`; SRP `density_` | Adapted. Native fields start at zero or empty, and `get_n_features_in()` raises before fit. Components use owned ProjectionMatrix, including SRP CSR in sampling order at effective density below one. SciPy may sort when casting to Float32. `density_` is the fitted effective density. | Estimator fields, `_fit_with_rng`, `get_n_features_in`; pinned model and sampling fixtures; lifecycle and feature metadata contracts. |
| Both `inverse_components_` | Adapted. Optional cache is populated on a successful cached fit and cleared on an uncached refit. The pinned source retains the previous array after an uncached refit. | Estimator fields and `_fit_with_rng`; [gaussian_contracts.mojo](../tests/random_projection/gaussian_contracts.mojo) (`test_inverse_cache_ownership`), [contracts.mojo](../tests/random_projection/contracts.mojo), and pinned model fixtures. |
| Both `DataDimensionalityWarning` | Adapted. Explicit expansion records the reference category and exact message on the fitted estimator. A later successful fit replaces the list. Warning records use the shared per-fit API in place of Python filters and emission. | `_dimension_warnings`, [warnings.mojo](../src/moxie/warnings.mojo); [test_public.mojo](../tests/random_projection/test_public.mojo), [test_composition.mojo](../tests/random_projection/test_composition.mojo) and [family parity runner](../tests/random_projection/parity_runner.mojo). |
| Both `set_output`, `get_metadata_routing`, `__sklearn_tags__`, `feature_names_in_` | Unsupported on these estimators. Output uses a fixed native type, and they implement no labeled-dataframe, metadata-routing or Python tags interfaces. The shared traits for native feature names and input width are supported. Any follow-up should start from the shared output/metadata contracts and define native semantics and composition tests. | Estimator trait declarations; [shared interfaces](../docs/interfaces.md#explicit-mojo-differences); [reference_properties.mojo](../tests/random_projection/reference_properties.mojo). |
| Native `ProjectionMatrix` | Adapted storage API. Owns dense row-major or CSR buffers, including duplicates and unsorted indices. Supports construction, validation, indexing, copy, dense/CSR conversions and a dense transpose. CSC/COO, SciPy objects, list-of-lists and implicit integer conversion have no family overload; shared sparsity work owns the deferred storage decisions. | [matrix.mojo](../src/moxie/_projection/matrix.mojo); [contracts.mojo](../tests/random_projection/contracts.mojo), [test_public.mojo](../tests/random_projection/test_public.mojo), [mixed_dtype.mojo](../tests/random_projection/compile_fail/mixed_dtype.mojo). |
| Native `RandomProjector`, `ComponentCount`, `ProjectionDensity`, and Params records | Implemented native interfaces. Generic transforms use NDArray and concrete methods also accept ProjectionMatrix. | Estimator type declarations and [public consumer](../tests/random_projection/test_public.mojo). |
| Native `GaussianRandomProjectionSchema` and `SparseRandomProjectionSchema` | Partial. Native versioned archives restore learned dense components, any cached inverse, counts, density and current configuration without refitting. Unfitted archives also work. Warning records are transient. CSR payloads are deferred by the shared wire contract; Python pickle and external RNG snapshots are outside the format. | [random_projection_serialization.mojo](../src/moxie/random_projection_serialization.mojo); [test_serialization.mojo](../tests/random_projection/test_serialization.mojo); dense round trips in [parity_runner.mojo](../tests/random_projection/parity_runner.mojo). |

## Tracker #19

| Part | Disposition for closure |
| --- | --- |
| 1. Dense composition | Delivered by `e159a2da` (merge #39). The NDArray trait path and concrete ProjectionMatrix overloads are in current source; [composition contracts](../tests/random_projection/test_composition.mojo) cover both dtypes, RidgeClassifier pipelines, FeatureUnion feature names/values, held-out rows, clones, typed nested refit and input-width metadata. The [JL notebook](../notebooks/random_projection/plot_johnson_lindenstrauss_bound.ipynb) contains the digits pipeline comparison. Family tests now cover dense ColumnTransformer positional selection, block and name ordering and held-out projection in both dtypes. A [typed CV/search contract](../tests/random_projection/test_model_selection.mojo) covers a Float64 SRP–RidgeClassifier pipeline, five-fold CV, grid refit, warning propagation and prediction equivalence with a direct refit. This is native integration evidence for that adapter and estimator pairing. Shared CSR composition remains part of the sparsity backlog. |
| 2. Persistence | Dense and unfitted scope delivered by `fad1c2a6` (merge #70). Both dtypes, post-fit parameter edits, cache preservation, independent loads, invalid version/dtype/shape and CSR rejection are covered by [test_serialization.mojo](../tests/random_projection/test_serialization.mojo). Extend schemas and add CSR pointer/index validation and round trips once the shared sparse wire contract exists. |
| 3. Dimensionality warning | Delivered by `4ba3e545` (merge #104). The shared FitWarning contract is in [interfaces.md](../docs/interfaces.md#fit-warnings). Parity compares the exact category/message, and native tests check fit/clone/copy/refit lifecycle and access through a pipeline child. |
| 4. CSC/COO/list input | Maintainer-deferred scope. Local backlog `../moxie-sparsity/sources/pr-19.md` tracks storage conversions, shared CSR composition and sparse archive work. Preserve direct ProjectionMatrix CSR methods while the shared ABI and wire representation are decided. |
| 5. Native differences | Informational. See the table and [family API guide](../docs/random_projection/api.md) for typed configuration and RNG, automatic output names, cache reset, CSR ordering, JL input domain, and unsupported Python surfaces. |

## Implementation PRs and interrupted work

The assignment lists zero open implementation PRs. Tracker #19 is administrative.
The ticket's older `polish/04-dense-inputs` change `5b37ca75` was compared with
`e159a2da` and current main. Its NDArray trait and strided projection kernel,
concrete overloads, and native Pipeline/FeatureUnion cases are integrated in
the current estimator, matrix helper, and `test_composition.mojo`; the
integration also adds pinned dense-path checks and the notebook comparison.
The closure tests retain the older branch’s changed-row-count pipeline refit
case alongside the later nested parameter update checks.

The read-only `moxie-ticket-19` worktree has no uncommitted tracked or unignored
work. Its tip `4ba3e545` is an ancestor of current HEAD. The ignored
`builds/random_projection/check_projection_search.mojo` is the historical CV
and grid search probe. Its current equivalent is [test_model_selection.mojo](../tests/random_projection/test_model_selection.mojo).

## Remaining follow-ups

- General JL array broadcasting needs an explicit NDArray input and integer
  output contract. The List API covers the supported one-dimensional shapes.
  A future NDArray overload should exercise the multidimensional case from
  pinned `sklearn/tests/test_random_projection.py::test_input_size_jl_min_dim`
  and preserve the signed range check.
- Parts 2 and 4 retain the sparse backlog for archives and additional storage
  types. Validate CSC/COO conversion, duplicate entries and CSR archive bounds
  once the shared ABI and wire representation are defined.
- Dataframe names, configurable output, Python metadata routing and tags need
  shared native contracts or bindings. Current supported naming uses generated
  projection columns and the native feature-metadata traits.

## Validation evidence

Current rerun on 2026-12-01 used the existing locked Mojo 1.0.0 /
MAX 26.5.0 environment and live assembled sources. The family-only build
compiled nine test/runner entry points and two examples. The native gate
passed 16 test-suite cases, five persistence contract groups, both dense
composition executables, the public API and isolated consumer, the examples,
the ownership check and the expected mixed-dtype compilation failure.
Pinned parity passed 382 family and 127 Gaussian fixtures. The seven added
list fixtures cover fractional counts, equal-length and length-one
broadcasting, and empty results. The support versions were scikit-learn
1.9.1, NumPy 2.5.3 and SciPy 1.18.1.

The initial map is a source audit. The 2026-10-23 report predates delivery of
parts 1–3. The 2026-11-25 delivery reports record 375 family plus 127 Gaussian
fixtures against the pinned source, 88 dense fitted archive round trips, and
32 expansion warnings among 160 fits. They also report passing native
contracts, both notebooks, and a private CV/grid search probe. The notebooks
used installed scikit-learn 1.9.1 for their comparisons. The digits pipeline
matched all 300 predictions, 98.67% training accuracy, and decision values
within 2.11e-14. Both notebook results are historical. The specified default
environment lacks the notebook runner dependencies.

Reproduce the native contracts with `tools/random_projection_checks.py test-only`
and pinned parity with `tools/random_projection_checks.py parity-only` after
assembling the current root manifest and building just the projection tests and
examples against `builds/deps`. Compile with Mojo 1.0.0 from the existing MAX
26.5.0 environment and `--fp-mode=contract=off`. The oracles load the pinned
`random_projection.py`; NumPy, SciPy and installed scikit-learn supply test
utilities. Exact comparisons cover dimensions, storage rules and warning text.
Numerical comparisons use the [documented dtype-specific tolerances](../docs/random_projection/api.md#validation-and-references).
