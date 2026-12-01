# Decomposition API coverage

Reference is local scikit-learn `4358542a1bd39af2e7e1cbace8b9fed067473c5b`
(1.10.dev0), starting Moxie main `19b19e5c`. This accounts for all 20 names
in `sklearn/decomposition/__init__.py::__all__`. The current package uses
the root [dependency manifest](../DEPENDENCIES.json) and live family and engine
sources. The October tracker described 14 dense APIs and six raising stubs.
All 20 now have dense implementations. Supported modes have native code and
tracked evidence. The test scripts cover bounded fixtures and tolerances.

## Public APIs

Paths in this table are relative to [families/decomposition](../families/decomposition).
In the evidence column, each named directory under `tests/` includes
`contracts.mojo` and `parity.py` unless paths are listed individually.
Persistence for all 14 estimators uses their corresponding
`<Estimator>Schema` in
[src/moxie/decomposition_serialization.mojo](../families/decomposition/src/moxie/decomposition_serialization.mojo).
The shared limitations below apply to each applicable row.

| Public name | Mojo source and evidence | Dense coverage, differences and follow-up |
| --- | --- | --- |
| `PCA` | `src/moxie/decomposition/_pca.mojo`, `tests/pca/` (`evaluate.mojo`), `tests/test_serialization.mojo` | Five solver names, integer/fraction/MLE/automatic rank, whitening, fit, both projections, covariance, precision and probabilistic scores. Numeric named inputs supported for fit, forward projection and scores. Exact dense ARPACK, explicit mutable `copy=False`, singular precision raises, near-one rank rounding and infinite-tolerance validation differ. See [PCA guide](../families/decomposition/docs/pca.md). Retain edge fixtures when changing rank/precision rules. Static backend validation is historical (part 10). |
| `IncrementalPCA` | `src/moxie/decomposition/_incremental_pca.mojo`, `tests/incremental_pca/`, `tests/test_serialization.mojo` | Fit, partial fit, whitened/inverse projection, covariance/precision, running moments and restored training. Numeric named training, partial updates and transform. Float32 projections retain dtype despite sklearn promotion across batches, and undersized first fit raises to avoid inconsistent component state. Explicit mutable methods and residual validation under `check_input=False`. See [IncrementalPCA guide](../families/decomposition/docs/incremental_pca.md). |
| `TruncatedSVD` | `src/moxie/decomposition/_truncated_svd.mojo`, `tests/truncated_svd/`, `tests/test_serialization.mojo` | Randomized and exact dense ARPACK with fit, transform, inverse and variance statistics. Numeric named fit and projection. Sparse LSA is deferred (part 3). Keep repeated-spectrum checks subspace-based. See [TruncatedSVD guide](../families/decomposition/docs/truncated_svd.md). |
| `FactorAnalysis` | `src/moxie/decomposition/_factor_analysis.mojo`, `tests/factor_analysis/`, `tests/test_serialization.mojo` | EM with native exact/randomized SVD, varimax/quartimax, transform, covariance/precision, sample/mean scores and convergence record. Numeric named training, projection and scoring. `lapack` selects native factorization, learned numerical arrays use Float64, and `copy=False` uses explicit mutable entry points. See [FactorAnalysis guide](../families/decomposition/docs/factor_analysis.md). |
| `FastICA` | `src/moxie/decomposition/_fastica.mojo`, `tests/fastica/`, `tests/test_serialization.mojo` | Both algorithms, three whitening configurations, SVD/eigh, built-in nonlinearities, both projections and fit warnings. Numeric named training and forward projection. Arbitrary callable nonlinearities need a typed native callable contract; explicit `w_init` retains Float32 output, and input mutation uses `transform_inplace`. See [FastICA guide](../families/decomposition/docs/fastica.md). |
| `fastica` | `src/moxie/decomposition/_fastica.mojo::fastica`, `tests/fastica/{driver.mojo,parity.py}` | Same dense ICA modes, optional sources and iterations, typed `FastICAResult` with diagnostics. Built-in nonlinearities only for the same callable limitation. |
| `KernelPCA` | `src/moxie/decomposition/_kernel_pca.mojo`, `tests/kernel_pca/`, `tests/test_serialization.mojo` | Five named kernels and precomputed, dense/exact-ARPACK/randomized solvers, zero-rank projection and optional learned inverse. Numeric named fit/projection, including precomputed column order. Auto uses the exact dense solver; callable kernels need a typed estimator API. `copy_X=False` raises because the fitted model owns its training snapshot. See [KernelPCA guide](../families/decomposition/docs/kernel_pca.md). |
| `NMF` | `src/moxie/decomposition/_nmf.mojo::NMF`, `tests/nmf/`, `tests/test_serialization.mojo::test_nmf` | CD for Frobenius, MU across beta losses, custom initial factors, transform, inverse including zero rows, and fit warnings. `fit(X, W=..., H=...)` accepts typed input factors. At automatic rank, mismatched factors raise during validation to keep invalid shapes out of native kernels. The named setter omits `verbose`, which is available in Params. No named tables yet. See [NMF guide](../families/decomposition/docs/nmf.md). |
| `MiniBatchNMF` | `src/moxie/decomposition/_nmf.mojo::MiniBatchNMF`, `tests/nmf/`, `tests/test_serialization.mojo::test_minibatch_nmf` | Online MU, stopping/restarts, custom factors through fit, fit_transform or the first partial_fit, forward/inverse projection, warning records and restored training. A failed ordinary refit preserves the learned snapshot, including the settings used for later inference and updates. Some configuration keywords require typed Params. No named tables yet. |
| `non_negative_factorization` | `src/moxie/decomposition/_nmf.mojo::non_negative_factorization`, `tests/nmf/{driver.mojo,parity.py}` | CD/MU, initial factors, fixed H and typed `NMFResult` with warnings. `verbose` is configuration only across the NMF group; no Python progress output is wired. |
| `LatentDirichletAllocation` | `src/moxie/decomposition/_lda.mojo`, `tests/lda/`, `tests/test_serialization.mojo`, `tests/unsupervised_cv/parity.py` | Batch/online fit, partial fit, normalized/raw projection, score, perplexity and resumed RNG. Numeric named training, projection and scoring. Perplexity preserves fitted metadata where sklearn resets it. Only `n_jobs=None/1` supported because parallel partitioning changes RNG consumption. `verbose` is silent. See [LDA guide](../families/decomposition/docs/lda.md). |
| `SparseCoder` | `shared/sparse_coding/src/moxie/decomposition/_sparse_coding.mojo::SparseCoder`, `tests/sparse_coding/`, `tests/test_serialization.mojo::test_sparse_coder` | Default OMP and four other algorithms, stateless transform/inverse, fit records dimensions, split signs in both dtypes. Float32 split stays Float32; split feature names follow sklearn's one-name-per-atom rule even though output width doubles. No named tables yet. See [coding guide](../families/decomposition/docs/sparse_coding.md). |
| `sparse_encode` | `shared/sparse_coding/src/moxie/decomposition/_sparse_coding.mojo::sparse_encode`, `tests/sparse_coding/{driver.mojo,parity.py}` | Threshold, CD, OMP, LARS, default Lasso LARS, positive codes where supported, borrowed Gram/covariance and CD warm starts. Serial `n_jobs`; `copy_cov=False` still borrows read-only, `check_input=False` retains safety validation, and singleton codes stay rank two. Solver exit diagnostics (CD convergence, OMP dependence, LARS pivots) are unavailable because the coding API currently returns arrays only. |
| `DictionaryLearning` | `src/moxie/decomposition/_dictionary.mojo::DictionaryLearning`, `tests/dictionary/` plus `estimator.mojo`, `serialization.mojo` | Batch fit with LARS/CD, positive constraints, warm initialization, transform through five solvers, inverse and fit state. Native callbacks and owned initialization; clear callbacks before save. No named tables yet. See [dictionary guide](../families/decomposition/docs/dictionary.md). |
| `dict_learning` | `src/moxie/decomposition/_dictionary.mojo::dict_learning`, `tests/dictionary/{driver.mojo,parity.py}` | LARS/CD, seeded atom replacement, initial factors, positive constraints and typed callback/result. Callback receives a fixed native signature in place of sklearn's locals dictionary. |
| `MiniBatchDictionaryLearning` | `src/moxie/decomposition/_online_dictionary.mojo::MiniBatchDictionaryLearning`, `tests/online_dictionary/` plus `serialization.mojo` | LARS/CD, fit and partial fit, early stopping, transform/inverse, resumable sufficient statistics/RNG. Typed callbacks must be cleared before save. No named tables yet. See [online dictionary guide](../families/decomposition/docs/online_dictionary.md). |
| `dict_learning_online` | `src/moxie/decomposition/_online_dictionary.mojo::dict_learning_online`, `tests/online_dictionary/{driver.mojo,parity.py}` | Dense LARS/CD, fitted dictionary and optional codes through a typed result; callbacks use fixed native arguments. |
| `SparsePCA` | `src/moxie/decomposition/_sparse_pca.mojo::SparsePCA`, `tests/sparse_pca/` plus `serialization.mojo` | LARS/CD loadings, initial factors, ridge transform and inverse. One-row codes stay rank two; zero-ridge minimum-norm cutoff can differ from sklearn on nearly rank-deficient designs. No named tables yet. See [SparsePCA guide](../families/decomposition/docs/sparse_pca.md). |
| `MiniBatchSparsePCA` | `src/moxie/decomposition/_sparse_pca.mojo::MiniBatchSparsePCA`, `tests/sparse_pca/` plus `serialization.mojo` | Online LARS/CD loadings, one-row and zero-ridge behavior as for SparsePCA, optional typed callback and model files. No reference `partial_fit`. Clear callback before save. No named tables yet. |
| `randomized_svd` | `shared/svd_engine/src/moxie/decomposition/_svd_engine.mojo::randomized_svd`, `shared/svd_engine/tests/{test_engine.mojo,test_contracts.mojo,evaluate.mojo,parity.py}` | Native `gesdd` and `gesvd` equivalents, sign flips, normalization, oversampling and transpose selection. Omitted or explicit `None` advances the native process stream, an integer starts a fresh stream, and a mutable native RNG advances by borrow. The native stream is separate from NumPy and concurrent leases raise. Uses typed auto sentinels and `SVDResult`. Compare degenerate spectra by subspace. See [engine API](../families/decomposition/shared/svd_engine/docs/api.md). |

## Shared ergonomics and remaining gaps

- Float32/Float64 are static NuMojo dtypes, with Float64 the estimator
  default. Fits own learned state, `fit`, `partial_fit` and `set_params` return
  a mutable borrow where they implement the shared traits, and clone starts
  unfitted. Parameter records preserve settings through fits and saves.
  Alternatives such as PCA rank, NMF loss and FastICA whitening use typed
  variants. Clear optional settings through nested Optional values where
  required. Learned arrays are Optional values on many estimators. Mojo
  errors use named prefixes. See the [interface contract](../docs/interfaces.md).
- PCA, IncrementalPCA and FactorAnalysis use `copy_input` for direct field
  access and in Params so that `copy()` can return an owned model copy.
  Their constructors and named setters accept `copy=`.
- Numeric named inputs exist on the seven estimators identified above.
  The other seven lack `ColumnTable` entry points and fitted schema fields.
  Extend them with the shared feature metadata validator, document which
  signatures accept tables, and add named fit, mismatch and persistence
  contracts in both dtypes. Supported mixed table/array calls match by
  position without sklearn warnings. `set_output` accepts native/default
  output. pandas/polars output, dynamic parameter dictionaries, Python RNG
  objects, and Python metadata routing require binding/container contracts.
- Named setters can have fewer parameters than the typed record. Add missing
  keywords where direct calls are common while keeping the record overload.
  Estimators accept integer seeds or None with native entropy, while
  `randomized_svd` separately accepts a mutable native RNG. Parallel
  `n_jobs` in the dictionary/coding group is accepted for API compatibility;
  the available coding path is serial.
- Fit warnings are per-estimator/result records, conforming to
  [the shared warning contract](../docs/interfaces.md#fit-warnings).
  Read-only transforms cannot update those records. Callback persistence is
  intentionally data-only, so callback-bearing models must be saved with the
  function cleared. Model schemas are experimental; static PCA/IPCA backends
  have no model-file schema because the current adapters require the runtime
  backend. See [persistence](../families/decomposition/docs/serialization.md).

## Tracker #20 disposition

| Part | Disposition and current evidence |
| --- | --- |
| 1. Build | The locked Mojo 1.0/MAX 26.5 Snappy package is declared in root `DEPENDENCIES.json` as a compiled asset. The shared repair (`662c1dfe`) and split compose acceptance (`56c5880d`) are historical. The last tracker reported an interrupted post-repair root build. Full root acceptance still requires the shared owner to run `pixi run build` and `pixi run --skip-deps test`. This audit used private family builds. |
| 2a. Reusable coding solvers | Implemented. Coding dispatch imports the current linear-model Gram CD, OMP and least-angle kernels. Public LARS/Gram path landed through `3fdb2bf6` and `e3391c82`. See `src/moxie/linear_model/_cd_fast.mojo`, `_omp.mojo`, `_least_angle.mojo` and the imports in the family coding module. Remaining solver warning work is described above. |
| 2b. Default coding | Implemented for dense storage in all five modes, with rank/strided singleton contracts, zero-sweep CD and Float32 split signs. Evidence is `tests/sparse_coding/`; compare solver diagnostics before any warning-channel extension. |
| 2c. Dictionary and sparse loadings | Implemented for dense storage in all six previously stubbed names, including online updates and ridge projection. Tests and residual limitations are in the public table. |
| 3. Sparse storage | Maintainer deferred. Dense sparse codes/loadings are implemented. CSR training/projection is a separate backlog requiring a supported storage/solver contract and type, shape and parity tests. See `tests/compile_fail/unsupported_sparse.mojo` and the historical sparsity tracker. |
| 4. Composition | Transformer-only and three-step PCR pipelines, unions, typed flat step/slice access and nested configuration landed. `families/decomposition/tests/test_composition.mojo`, `families/decomposition/tests/unsupervised_cv/`, and `tests/pipeline/three_step_parity.py` are companion evidence; see [pipeline factories](../docs/pipeline/sequential.md#factories). |
| 5. Targetless CV/search | Shared `cross_val_score`, `cross_validate` and `DenseUnsupervisedSearchAdapter` support default scores, typed callable scorers, grouped/shuffled/stratified splitters, and PCA grid search using typed parameter mapping. `families/decomposition/tests/unsupervised_cv/{driver.mojo,parity.py}` covers standalone and composed use. No Python scorer dispatch or arbitrary string parameter routing exists in this typed model. |
| 6. Persistence | All dense runtime estimators implement schemas. Both dtypes, unfitted/fitted state, invalid model state and applicable incremental continuations have tracked contracts. Static backends and callable configuration remain subject to the restrictions above. PR #161 audit below. |
| 7. KernelPCA eigensolver | Main routes dense KernelPCA to `shared/linalg/src/moxie/_symmetric_eigh.mojo` following `d430d8a6`. KernelPCA correctness evidence includes the gallery case in `tests/kernel_pca/parity.py`. No fresh performance validation was in scope. |
| 8. Warnings | FactorAnalysis, FastICA, NMF and MiniBatchNMF adopted the fit warning channel (`58a6a3d`, `fa3a2bf`, `e071dc8a`). Estimator contracts, parity drivers, and schema migration tests check lifecycle and records. Coding warning and read-only transform limitations remain above. |
| 9. Test quality | Current FA score assertions, IPCA covariance/precision/inverse, PCA rank and public entry-point checks, FastICA inverse/held-out/wide fixtures, KernelPCA named kernels and randomized inverse, and TruncatedSVD reference comparisons replace the October gaps. Guard messages were strengthened for FA/NMF/LDA/coding. Keep any generic negative assertions in older suites as candidates for message-specific tests. The six old stubs were removed and now have positive parity suites. |
| 10. Static Numax PCA | `13db3dfa` restored assembly imports and parity. Historical delivery ran `tools/check_numax_pca.py test` and 368 pinned parity cases with Mojo 1.1/MAX 26.6. This audit uses the requested locked Mojo 1.0 installation. Revalidate under the existing optional lock after changes to NuMojo, feature metadata or the static backend. |
| 11. Typed API differences | Current differences and targeted follow-ups are listed above and in the linked guides. Named input and fit warnings landed after the original tracker. |

## Open implementation PR #161

[PR #161](https://github.com/idlab-discover/moxie/pull/161) was read with
`gh pr view` and `gh pr diff`. Git compared `origin/main...d9392dfee`
and the family trees at `d9392dfee` and `c5fa6504`. The latter comparison is
empty, and `c5fa6504` is an ancestor of current main through the NMF warning
delivery merged in #226. The GitHub patch and that commit both have stable
patch ID `1106ab0047339df7f57e263184cbce5517584774`. Its six paths account
for the entire live diff.

- `decomposition_serialization.mojo` keeps `NMFSchema` and
  `MiniBatchNMFSchema`, including nonnegative array validation and learned
  state separate from later parameter changes. Main adds schema v2 warnings
  and reads v1 archives.
- `tests/test_serialization.mojo::test_nmf` and `::test_minibatch_nmf` cover
  both dtypes, fitted/unfitted files, unsupported versions, malformed arrays,
  learned-state ownership, mutable settings and resumed mini-batch training.
  `tests/nmf/driver.mojo::evaluate` round-trips fitted estimators before
  inference and the online estimator between updates.
- `tools/family.py::serialization_check` includes the NMF driver and oracle;
  `docs/scope.md` and `docs/serialization.md` retain the capabilities.
  There is no unique unmerged PR content to salvage. Administrative closure
  can cite `c5fa6504` and the current tests.

The PR description also refers to `fbad1de6` for LDA and SparseCoder.
Main carries the same patch as `bbb312df` (stable patch ID
`23b2b7b94d12399e6766fbbff93b1c6a1597fd09`), including the shared RNG
snapshot contract. Current `LatentDirichletAllocationSchema`,
`SparseCoderSchema`, and `test_lda` and `test_sparse_coder` in
`tests/test_serialization.mojo` cover resumed RNG and independent fitted
dimensions. Their parity drivers also round-trip the estimators. The PR body's
old ten-estimator count predates four later dictionary and SparsePCA schemas.

The interrupted checkout `../moxie-ticket-20` had a clean tracked/untracked
status and no commits absent from main. Its latest named-LDA change
`27e175f3` is already on main through #1359. Ignored build/log files are
historical evidence.

## Validation provenance

- Current checkout, pinned clean scikit-learn algorithm files, locked
  Mojo 1.0.0/MAX 26.5.0. Family assembly checked current source bytes and
  license ownership. Validation uses the existing locked environment and a
  local copy of its declared Snappy asset for assembly.
- On the starting checkout, `MOXIE_ESTIMATORS=nmf python
  families/decomposition/tools/family.py serialization-check` passed the
  ten schemas exercised by `tests/test_serialization.mojo` in both dtypes
  and 168 pinned NMF cases.
- After the NMF changes, freshly built `tests/nmf/contracts.mojo`,
  `tests/nmf/driver.mojo` and `tests/test_serialization.mojo` passed.
  `tests/nmf/parity.py` passed 176 cases, including eight through the new
  fit overload. The selected NMF and LDA serialization contracts passed
  in both dtypes. Before the fix, the rejected-refit regression caused
  the old model's next transform to fail on incompatible matrix shapes.
- Fresh LDA and sparse-coding contracts passed in both dtypes. With the
  newly compiled drivers, `tests/lda/parity.py --named` passed 68 pinned
  cases and `tests/sparse_coding/parity.py` passed 844, including restored
  models and Float32 split signs.
- Fresh SVD engine `test_contracts.mojo` passed in both dtypes and
  `shared/svd_engine/tests/parity.py` passed 921 pinned cases after rebuilding
  its `evaluate.mojo` driver. The new cases compare public omitted-seed factors
  and subsequent draws for both native factorization drivers. Native contracts
  also check explicit `None` and lease release on a rejected call.
- Fresh `tests/test_composition.mojo` passed. The rebuilt
  `tests/unsupervised_cv/driver.mojo` passed 26 targetless score cases,
  four detailed validations, and four grid searches in
  `tests/unsupervised_cv/parity.py`.
- October family verification (1,806 estimator cases and 917 SVD-engine cases,
  plus four notebooks) predates the new dictionary, warnings, persistence and
  named-input work. November delivery reports and committed test paths
  identify later evidence. Other estimator suites and notebooks remained
  outside the scoped rerun. Their rows cite tracked contracts and historical
  results.
