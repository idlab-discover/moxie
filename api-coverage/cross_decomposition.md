# Cross-decomposition API coverage

The baseline is Moxie main `19b19e5c`. Coverage includes the follow-up in
this worktree and uses the clean local scikit-learn
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` checkout. The reference exports
`PLSRegression`, `PLSCanonical`, `CCA`, and `PLSSVD` from
`sklearn/cross_decomposition/__init__.py`. Estimator behavior comes from
`sklearn/cross_decomposition/_pls.py`; inherited behavior comes from
`sklearn/base.py` and the metadata and output helpers under `sklearn/utils`.
The native scope is dense NuMojo Float32/64 and numeric `ColumnTable` inputs.
“Covered” refers to the linked cases and contracts.

## Public API

**PLS** in this table means all three of PLSRegression, PLSCanonical and CCA.
The implementation pointers are [PLS](../src/moxie/cross_decomposition/_pls.mojo)
and [PLSSVD](../src/moxie/cross_decomposition/_plssvd.mojo).
The primary numerical evidence is the pinned
[PLS/CCA oracle](../tests/cross_decomposition/pls/parity.py) and
[PLSSVD oracle](../tests/cross_decomposition/plssvd/parity.py).
The concrete test entry points are
[PLS contracts](../tests/cross_decomposition/pls/contracts.mojo),
[PLSSVD contracts](../tests/cross_decomposition/plssvd/contracts.mojo) and
[public imports](../tests/cross_decomposition/public.mojo).

| Reference API | Estimators | Native coverage and evidence |
| --- | --- | --- |
| Public classes | All four | Concrete public exports in [the package](../src/moxie/cross_decomposition/__init__.mojo). The three PLS names specialize the same implementation. PLSSVD is its own type. Both input dtypes are compile-time parameters. |
| `n_components=2` | All four | Covered. Fit checks the rank bound and positive count. Regression uses `min(n,p)`; the others use `min(n,p,q)`. Primary oracles cover bounds and edge cases. |
| `scale=True` | All four | Covered. Sample standard deviation and zero-scale handling. `False` still centers. Primary oracles cover both settings. |
| `copy=True` | All four | Adapted. Constructor and keyword setter use `copy`; the public storage field is `copy_input` because `copy()` is the fitted-copy operation. Borrowing fit preserves inputs. Explicit mutable fitting honors `copy=False` on writable Float64 blocks. Primary oracles check caller-visible values. |
| `max_iter=500`, `tol=1e-6` | PLS | Covered as NIPALS controls, including cap, tolerances and convergence records. PLSSVD exposes neither parameter. See PLS contracts and oracle. |
| `algorithm="nipals"` | PLSCanonical | Covered with `"nipals"` and `"svd"`. The PLS parameter record has an algorithm field for all three variants. Regression and CCA fix it to `"nipals"`, and reject non-NIPALS values. Reference implementation fields `mode` and `deflation_mode` are fixed internally by flavor in Mojo. |
| `fit(X, y)` | All four | Covered for dense rank-one and rank-two targets, invalid inputs, repeat fits and both dtypes. Returns a mutable borrow of the same estimator. Optional-target PLSSVD fit for Pipeline still requires a supplied target. Named inputs and copy controls are described below. |
| `fit_transform(X, y=None)` | All four | Adapted. A supplied y returns `PairedScores`; a typed `Optional(y)` or the explicit X-only methods serve native composition. Fitting requires y in both implementations. `fit_transform_inplace` projects caller-visible blocks after honoring the fit copy flag. Primary oracles and [X-only tests](../tests/cross_decomposition/x_only_inplace_parity.py) cover these paths. |
| `transform(X, y=None, copy=True)` | PLS | Adapted. X-only returns a Float64 matrix; the paired result keeps each block's row count. Explicit `copy=` overloads take mutable inputs, with `False` normalizing writable blocks. [Paired-width oracle](../tests/cross_decomposition/pls/paired_width_parity.py) covers broadcasting and width errors, including mutation before an error. |
| `transform(X, y=None)` | PLSSVD | Adapted to overloads and a paired record. Input arithmetic is Float64, caller inputs are borrowed, and singleton target columns broadcast. See the PLSSVD oracle. |
| `inverse_transform(X, y=None)` | PLS | Adapted to overloads and a paired record. Rank-two Float32/64 score blocks may have independent dtypes and row counts. Numeric score tables are accepted by position. See [inverse-block oracle](../tests/cross_decomposition/pls/inverse_blocks_parity.py). |
| `predict(X, copy=True)` | PLS | Adapted to borrowed or mutable overloads. `copy=False` centers writable X. Float64 predictions retain the rank of the fitted target. Primary oracle, [named-input oracle](../tests/cross_decomposition/named_input_parity.py) and [composition tests](../tests/cross_decomposition/composition.mojo) cover direct and composed calls. |
| `score(X, y, sample_weight=None)` | PLS | Covered for dense uniform-average R², two target ranks, independent Float32/64 target and weight dtypes, and numeric tables. Generic and routed weight traits use Float64. The single-sample result is NaN without Python's score-time warning. See [score-edge oracle](../tests/cross_decomposition/pls/score_edges_parity.py). |
| `predict`, `score`, `inverse_transform` | PLSSVD | Absent in the reference. [Compile-failure probes](../tests/cross_decomposition/negative) guard their absence in Mojo. |
| `get_feature_names_out(input_features=None)` | All four | Covered with owned `List[String]`, fitted component counts, lowercase class prefixes, and names or width validation. See composition and named-input tests. |
| `get_params(deep=True)` | All four | Adapted to `PLSParams` or `PLSSVDParams`; there are no nested estimators. Tested by family contracts. |
| `set_params(**params)` | All four | Adapted to records and typed keyword overloads returning a mutable borrow. Configuration changes preserve learned state until refit. Family, composition and [archive contracts](../tests/cross_decomposition/serialization.mojo) exercise this distinction. |
| `set_output(transform=...)` | All four | Partial. Native `"default"` and `"table"` select `transform_output` and `fit_transform_output`; static methods retain fixed return types. Paired named output labels only X and keeps dense Y. [Named-output oracle](../tests/cross_decomposition/named_output_parity.py) compares native labels and values with scikit-learn pandas output. The Python pandas/polars containers and automatic Python wrapping require shared bindings and an output-container contract. |
| `set_transform_request(copy=...)` | PLS | Adapted. Typed request snapshot via `get_transform_request()`, mutable inference overloads, and native Pipeline/ColumnTransformer routes. Tested by archive and composition contracts. |
| `set_predict_request(copy=...)` | PLS | Adapted. Typed snapshot via `get_predict_request()`, mutable predict overloads, and supervised Pipeline/Frozen routes. Tested by archive and composition contracts. |
| `set_score_request(sample_weight=...)` | PLS | Adapted. Typed Float64 score routes support unset, accept, decline and alias values. The native request is usable outside a Python global config context. See archive and composition contracts. |
| `get_metadata_routing()` | All four | Partial. PLS exposes a fit/score snapshot and separate transform/predict copy snapshots. PLSSVD accepts no routable method arguments and exposes no empty router. A single Python-style heterogeneous routing object and universal parent forwarding require a shared contract. |
| `x_weights_`, `y_weights_` | All four | Covered as Float64 `(p,k)` and `(q,k)`. The primary oracles use objective or subspace comparisons when singular vectors are underdetermined. |
| `x_loadings_`, `y_loadings_`, `x_rotations_`, `y_rotations_` | PLS | Covered as Float64 `(p,k)` and `(q,k)`. Compared by the PLS oracle. |
| `x_scores_`, `y_scores_` | PLSRegression | Covered as Float64 `(n,k)`. Mojo also exposes the training scores on PLSCanonical and CCA, where the reference keeps them private. |
| `coef_`, `intercept_` | PLS | Covered as Float64 `(q,p)` and `(q,)`. Predictions center X before the coefficient product. Compared by the PLS oracle. |
| `n_iter_` | PLS | Covered by exact iteration counts where stable. SVD has an empty list. Early-termination and nonconvergence are represented by `fit_warnings` and legacy `diagnostics_`. |
| `n_features_in_` | All four | Covered. Mojo also exposes the fitted-only `get_n_features_in()` used by typed composition. |
| `feature_names_in_` | All four | Adapted. A named fit stores `Optional[List[String]]` from X, a positional fit clears it, and clone starts with none. Named inference checks names and order. The Python warning for a name-presence mismatch is omitted. See the named-input oracle and archive contracts. |
| Clone and fitted-state hooks | All four | Covered through native `__sklearn_clone__` and `__sklearn_is_fitted__`; ordinary copies own learned buffers. Checked in family, public and archive contracts. |
| Estimator tags | All four | Unsupported as a public tag query in this baseline. The types declare individual capabilities through native traits. Add `EstimatorTagsProvider` for representable dense shape and target tags; full Python tag metadata needs shared types. |
| Python-only base behavior | All four | Python reflection, rich HTML representation, documentation-link and pickle behavior require a Python binding. The native schemas provide independent archive persistence. |

### Representation and remaining gaps

- X uses the estimator's declared dtype. Direct fit and paired projection
  accept Float32/64 y independently, with arrays or numeric tables for
  either input. X-only training with a named target and direct PLS scoring
  also accept both target dtypes. See the
  [mixed-dtype contracts](../tests/cross_decomposition/mixed_dtypes.mojo)
  and [pinned comparisons](../tests/cross_decomposition/mixed_dtypes_parity.py)
  for both dtype orders, labeled results, and caller-visible mutation.
  The optional-array X-only methods use the estimator's declared target
  dtype, which is the associated type required by the composition traits.
  For mixed-array X-only training, use `fit(X, y).transform(X)` or take the
  X member of the paired result. A future overload can take an explicitly
  typed optional target on the concrete estimator.
- `ColumnTable` supports unique string names and numeric gathering. Added
  columns use workspaces, so their storage and values are preserved on mutable
  operations. Writable matrix-backed columns can reflect mutations. Test
  coverage is in the [named-target oracle](../tests/cross_decomposition/named_target_parity.py)
  and the named-input oracle. Sparse input is outside the native dense scope
  and is also rejected by the reference estimators.
- Python array-like coercion requires bindings. Native callers convert lists
  and integer arrays to a Float32 or Float64 NuMojo array before fitting.
  Numeric native tables gather into their declared floating dtype and
  retain named columns, with rows represented by position.
- Failed native fits preserve fitted state, names, and warning records. Mutation
  of writable arrays on successful fit and on some failing projections is
  tested separately. Paired mutable inputs require nonoverlapping storage.
- Pipeline factories expose scikit-learn's step names. Named child access
  uses `pipe.named_steps().get[StepType](name)` with a concrete Mojo type
  for the borrowed result. See the [Pipeline access contract](../docs/pipeline/sequential.md).
- Numerical suites use conditioning-aware tolerances. PLS sign ties and
  perturbation-sensitive directions use per-component objectives. PLSSVD
  checks null-space completion by orthonormality. Exact signed results for
  those degenerate directions can vary with the SVD backend.
- Fit warnings are per-estimator records under the
  [shared warning contract](../docs/interfaces.md#fit-warnings).
  Process-wide warning filters and inference or scoring warnings need a
  separate shared contract. Native errors carry descriptive prefixes.
- For native output and metadata behavior, see the
  [family guide](../docs/cross_decomposition/README.md) and
  [shared interface](../docs/interfaces.md). The existing
  [shared owner requests](../COMMON-FAMILY-REQUIREMENTS.md) cover the pandas
  binding and composition forwarding. Python warning integration belongs
  with the shared warning and binding contracts.

### Native exports

| API | Coverage and evidence |
| --- | --- |
| `CrossDecompositionTransformer`, `PLSPredictor` | Typed capabilities in [the family traits](../src/moxie/cross_decomposition/_base.mojo), exercised in the public and composition contracts. |
| `TableProjection`, `PairedTableScores` | Labeled X-only adapter and paired native result record. [Named-output parity](../tests/cross_decomposition/named_output_parity.py) and the [archive contracts](../tests/cross_decomposition/serialization.mojo) cover labels, paired values and routing. |
| `PLSEngine` | Shared numerical engine in [PLS](../src/moxie/cross_decomposition/_pls.mojo), with [engine contracts](../tests/cross_decomposition/pls/engine.mojo) and both estimator oracles. |
| `PLSParams`, `PLSSVDParams`, `PLSMetadataRequest` | Typed configuration and score-only request snapshot. Parameter and request lifecycle are exercised by the family and archive contracts. |
| `PLSRegressionSchema`, `PLSCanonicalSchema`, `CCASchema`, `PLSSVDSchema` | Opt-in archives linked under tracker part 3. |

## Tracker #23 disposition

| Part | Disposition against current main |
| --- | --- |
| 1. Factory step names | Implemented. `17a9de60` uses public class names in [Pipeline](../src/moxie/_pipeline_api.mojo); `523ee54b` extends the contract to [Compose](../src/moxie/compose/_column_transformer.mojo). [Column-name regression](../tests/cross_decomposition/column_names.mojo) checks all four names and duplicate suffixes against the pinned source. The [PCR notebook](../notebooks/cross_decomposition/plot_pcr_vs_pls.ipynb) now checks the step name. |
| 2. CV and search adapters | Implemented for the requested dense PLSRegression workflow. `7912a87e` exercises [DenseSupervisedAdapter](../families/model_selection/algorithms/search/docs/search.md), default KFold/R², and an `n_components` grid for vector and matrix y. [Composition oracle](../tests/cross_decomposition/composition_parity.py) compares folds, candidates, and refit with the reference. Nonempty search still takes a typed parameter applier because Mojo has no dynamic keyword assignment. |
| 3. Persistence | Implemented in `7819a809` with four [versioned schemas](../src/moxie/cross_decomposition/_serialization.mojo). Archive contracts cover fitted/unfitted state, invalid archives, configuration separate from fitted state, learned names, output mode and requests. See [native archive usage](../docs/cross_decomposition/README.md#native-persistence). |
| 4. Multilabel gallery | Implemented by `639bce6b`. [The notebook](../notebooks/cross_decomposition/plot_multilabel.ipynb) uses native CCA/PCA and one-vs-rest linear SVC for both fixtures, comparing signed coordinates, label predictions, decisions, boundaries and the sensitivity of an intercept. See PR #140 below. |
| 5. Benchmark evidence | Historical delivery only. `a3820a52` adds [native driver](../tests/cross_decomposition/benchmark.mojo), [pyperf harness](../tools/cross_decomposition_benchmark.py), and the [reproduction guide](../docs/cross_decomposition/README.md#dense-fit-benchmark). The archived `23-005/result.json` reports a run and variability. Fresh performance evidence is outside this assignment. Use the existing harness and retain raw results if a later maintainer needs current measurements. |
| 6. Shared facilities | Partial. Typed fit warning records, native feature names and outputs, score and copy requests, parent routes, and explicit in-place operations are present. Python binding work and remaining interoperability follow-ups are described above. |

## Implementation PR reconciliation

- [#140](https://github.com/idlab-discover/moxie/pull/140), head
  `aba58c77`. Its complete diff adds the notebook and guide entry. The
  notebook's fixtures, estimator calls, assertions, tolerances, and boundary
  investigation are present in main via `639bce6b`; the notebook delta on
  main enables inline figures and refreshes execution metadata. The guide
  retains the reproduction entry. No unique code remains to integrate.
- [#175](https://github.com/idlab-discover/moxie/pull/175), head
  `3ae52235`. Its title and body describe Compose naming, while both the
  GitHub diff and local merge-base diff contain the benchmark driver, harness,
  guide/scope edits, and deletion of the older per-estimator benchmark probes.
  Main's `a3820a52` carries the same added and removed lines across all
  seven files. Driver and harness match byte for byte, the old probes are
  absent, and the guide retains the benchmark usage. The naming change
  described by the PR is independently on main as
  `523ee54b`, with the pinned column-name regression. No unique patch
  content remains. Benchmark evidence remains historical as recorded under
  tracker part 5.

The comparison uses each PR's merge base with the initial main snapshot.
During the assignment GitHub reported both PRs merged, #140 as `331dd278`
and #175 as `758bba5b`. Both reconciliation merges have empty first-parent
diffs. The newer main introduced no family source or test differences against
the initial snapshot. The finalization worktree made no remote changes.

The interrupted worktree was clean at `5af90a67`. Main already contains its
Float32 direct-score weights change via `0f885180`, with byte-identical
family code, documentation and tests. The generic Float64 weight contract
remains deliberate.

## Validation record

The original verification map and ticket delivery reports are historical.
Their original 124/93 parity counts and the PCR naming gap describe the
older baseline. Fresh checks use the locked Mojo environment, live
`DEPENDENCIES.json` assembly, one BLAS/OpenMP thread, and the pinned
`_pls.py` oracle loaded by the parity scripts. These scripts load the checked
out source over the locked environment's compiled sklearn support.

The initial audit rebuilt and ran `tests/cross_decomposition/column_names.mojo`
with `mojo build -O3 --fp-mode=contract=off -I builds/deps`. All five factory
names matched a separate `make_column_transformer` call with the pinned
estimator classes.

The follow-up compiled the public entry points and focused tests with Mojo
1.0.0, `-O1 --fp-mode=contract=off`, and a private assembly of the current
working sources. The assembly reused the existing environment's locked
Snappy asset. Fresh results:

- The [mixed-dtype oracle](../tests/cross_decomposition/mixed_dtypes_parity.py)
  matched 88 cases, including 24 cases for mixed-dtype named fit and projection.
  It checks rank, dtype, values, names and the writable input state. Float64
  comparisons use `1e-10`; Float32 normalization allows `2e-7` for the
  affected block and its projection or prediction.
- The PLS and PLSSVD estimator contracts passed 15/15 and 5/5, respectively.
  The shared engine passed 6/6. Public estimator imports, fluent trait
  dispatch, Frozen composition, assembly ownership and all four
  compile-failure probes passed.
- The pinned PLS/CCA and PLSSVD oracles passed 133/133 and 101/101. They
  checked 13 rounding-sensitive PLS cases by component objectives and five
  PLSSVD cases by score spectra.
- The weighted R² oracle matched 165 cases, including `5af90a67`'s 42
  Float32 weight cases. The paired-width oracle matched 24 transform
  failures and caller-visible input states. Mixed-dtype inverse score
  blocks passed for all three PLS estimators.
- The [named-output oracle](../tests/cross_decomposition/named_output_parity.py)
  passed all ten checks, including routed ColumnTransformer projections and
  direct PLSSVD Pipeline use. The [X-only oracle](../tests/cross_decomposition/x_only_inplace_parity.py)
  passed 24 cases.
- A focused runner reused `aliased_pipeline_names` and
  `cross_validation_and_search` from `tests/cross_decomposition/composition.mojo`.
  The search section of its pinned oracle matched two fixtures, 30 fold
  scores, winner selection and refit predictions.
- A focused archive runner reused `pls_round_trip`, `plssvd_round_trip` and
  `invalid_state` from `tests/cross_decomposition/serialization.mojo`. It
  passed fitted and unfitted round trips and malformed-state rejection.
- The comparison, multilabel, and PCR notebooks reran from scratch and
  passed 60/60, 67/67, and 13/13, respectively. Their notebook Python kernel
  used the existing notebooks environment and native cells used the locked
  Mojo toolchain. Executed copies were saved under private builds.

The full `named_target.mojo` driver exceeded the compiler watchdog and the
retry exhausted compiler address space. The full `serialization.mojo` and
`composition.mojo` drivers also exhausted compiler address space. As a result,
`named_input_parity.py` and the full `composition_parity.py` output and routing
sections retain historical evidence. The focused archive, search, named-output,
X-only and mixed-dtype runs above provide fresh evidence for their stated cases.
Split the larger drivers into independent entry points to rerun the remaining
combinations under the repository's compiler limits.
