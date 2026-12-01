# Kernel approximation API coverage

Tracking PR [#18](https://github.com/idlab-discover/moxie/pull/18). The reference
is local scikit-learn `4358542a1bd39af2e7e1cbace8b9fed067473c5b`,
`sklearn/kernel_approximation.py`, with inherited methods in `sklearn/base.py`
and `sklearn/utils/_set_output.py`. The current
[public module](../src/moxie/kernel_approximation.mojo) exports all five reference
estimators. The supported numerical surface uses Float32/Float64 NuMojo arrays,
including valid strided input views. Outputs and fitted snapshots own their storage. The dtype is a compile-time choice.
The reference also coerces array-likes and selects its floating dtype at runtime.
Pass an explicitly converted dense matrix in Mojo.

## Public API

For every estimator, samples are rows, `p` is the input feature count, `m` is
`n_components`, and `k = min(m, n_samples)` for Nystroem. Each source link in
the table applies to its estimator's subsequent rows.

| API | Status and current behavior | Source and test |
| --- | --- | --- |
| `PolynomialCountSketch(gamma=1.0, degree=2, coef0=0, n_components=100, random_state=None)` | Implemented for dense Float32/Float64. Gamma, degree, width and seed are validated at fit. | [Source](../src/moxie/_kernel_polynomial.mojo), [contracts](../tests/kernel_approximation/polynomial/contracts.mojo) |
| Polynomial `fit`, `indexHash_`, `bitHash_` | Implemented. Int64 tables of shape `(degree, p + (coef0 != 0))`, with reference draw order. | [Parity](../tests/kernel_approximation/polynomial/parity.py) |
| Polynomial `transform`, `fit_transform` | Partial. Dense Float64 `(n, m)` by default, with opt-in Float32 rounding at output. Negative `coef0` raises at transform where sklearn returns NaNs. A post-fit degree update is silently ignored because transform reads the hash-table height. The reference uses the current degree. | [Parity](../tests/kernel_approximation/polynomial/parity.py), [composition](../tests/kernel_approximation/test_composition.mojo) |
| Polynomial `get_feature_names_out` | Adapted. Native `List[String]`, `polynomialcountsketch0…` using the fitted width. | [Contracts](../tests/kernel_approximation/polynomial/contracts.mojo) |
| `RBFSampler(gamma=1.0, n_components=100, random_state=None)` | Implemented for dense Float32/Float64. Numeric gamma and the string `"scale"` are distinct typed overloads. Constant data under `"scale"` gives effective gamma 1. | [Source](../src/moxie/_kernel_fourier.mojo), [contracts](../tests/kernel_approximation/fourier/contracts.mojo), [edges](../tests/kernel_approximation/test_edges.mojo) |
| RBF `fit`, `random_weights_`, `random_offset_` | Implemented. Fitted input dtype, shapes `(p, m)` and `(m,)`. RBF stores private effective `_gamma`. | [Parity](../tests/kernel_approximation/fourier/parity.py) |
| RBF `transform`, `fit_transform` | Implemented for dense input. Output `(n, m)` keeps the dtype. After a width update, transform uses the fitted basis and the current positive width for normalization. | [Contracts](../tests/kernel_approximation/fourier/contracts.mojo), [parity](../tests/kernel_approximation/fourier/parity.py) |
| RBF `get_feature_names_out` | Adapted. Native `List[String]`, `rbfsampler0…` using the fitted width. | [Contracts](../tests/kernel_approximation/fourier/contracts.mojo), [composition](../tests/kernel_approximation/test_composition.mojo) |
| `SkewedChi2Sampler(skewedness=1.0, n_components=100, random_state=None)` | Implemented for dense Float32/Float64. Fit accepts finite real skewedness. | [Source](../src/moxie/_kernel_fourier.mojo), [contracts](../tests/kernel_approximation/fourier/contracts.mojo) |
| Skewed `fit`, `random_weights_`, `random_offset_` | Implemented. Fitted input dtype, shapes `(p, m)` and `(m,)`. | [Parity](../tests/kernel_approximation/fourier/parity.py) |
| Skewed `transform`, `fit_transform` | Implemented for dense input. Output `(n, m)` keeps the dtype. Transform requires `X > -skewedness` and uses the live skewedness. Nonpositive post-fit widths raise before arithmetic. | [Contracts](../tests/kernel_approximation/fourier/contracts.mojo), [parity](../tests/kernel_approximation/fourier/parity.py) |
| Skewed `get_feature_names_out` | Adapted. Native `List[String]`, `skewedchi2sampler0…` using the fitted width. | [Contracts](../tests/kernel_approximation/fourier/contracts.mojo) |
| `AdditiveChi2Sampler(sample_steps=2, sample_interval=None)` | Implemented for dense Float32/Float64. Implicit intervals for steps 1/2/3 are 0.8/0.5/0.4. Other step counts need an explicit interval. | [Source](../src/moxie/_kernel_additive.mojo), [contracts](../tests/kernel_approximation/additive_chi2/contracts.mojo) |
| Additive `fit`, `transform`, `fit_transform` | Adapted. Transform accepts nonnegative input before fit and validates fitted width afterward. It revalidates current parameters even without fit so invalid intervals or step counts fail explicitly. Output `(n, p * (2 * sample_steps - 1))` keeps the dtype. | [Contracts](../tests/kernel_approximation/additive_chi2/contracts.mojo), [parity](../tests/kernel_approximation/additive_chi2/parity.py) |
| Additive `get_feature_names_out` | Adapted. Requires fit for input width. Returns `List[String]` with the reference sqrt, then cos/sin blocks in column order. | [Contracts](../tests/kernel_approximation/additive_chi2/contracts.mojo), [composition](../tests/kernel_approximation/test_composition.mojo) |
| `Nystroem(kernel="rbf", gamma=None, coef0=None, degree=None, kernel_params=None, n_components=100, random_state=None, n_jobs=None)` | Adapted. Nine named strings including the `poly`/`polynomial` aliases, plus precomputed and native `RowKernel` callables. `NystroemKernelParams` holds optional gamma/coef0/degree. Explicit named arguments take precedence. Callable settings live on the typed kernel. MAX workers follow the native `n_jobs` contract rather than joblib contexts. | [Source](../src/moxie/_kernel_nystroem.mojo), [contracts](../tests/kernel_approximation/nystroem/contracts.mojo), [API](../docs/kernel_approximation/nystroem/api.md) |
| Nystroem `fit`, `components_`, `component_indices_`, `normalization_` | Partial. Stores an owned `(k, p)` basis and Int64 `(k,)` indices in permutation order plus the `(k, k)` normalization. Basis clipping warnings are stored in `fit_warnings` and replaced on a successful refit. Ill-conditioned float32 normalization has conditioning limits. Precomputed input follows the reference full-basis shape restriction, but currently rejects `n_jobs=0` even though the pinned precomputed branch bypasses joblib. | [Parity](../tests/kernel_approximation/nystroem/parity.py), [edges](../tests/kernel_approximation/test_edges.mojo) |
| Nystroem `transform`, `fit_transform` | Adapted. Returns `(n, k)`. Sequential Float32 Laplacian needs `output_dtype=DType.float64`; all other kernels and the parallel Laplacian path use matching input/output dtype. A typed callback that produces nonfinite results raises through the kernel engine. | [Contracts](../tests/kernel_approximation/nystroem/contracts.mojo), [parity](../tests/kernel_approximation/nystroem/parity.py), [kernel engine](../src/moxie/_kernel_ridge/_kernels.mojo) |
| Nystroem `get_feature_names_out` | Adapted. Native `List[String]`, `nystroem0…` using the fitted and possibly clipped basis width. | [Contracts](../tests/kernel_approximation/nystroem/contracts.mojo), [edges](../tests/kernel_approximation/test_edges.mojo) |
| All `fit(X, y=None)` and `n_features_in_` | Adapted. Fit fluently borrows the mutated estimator and ignores the typed optional target. The field is initialized to zero. `get_n_features_in()` is the guarded accessor and raises before fit. | [Family contract](../src/moxie/_kernel_approximation_contracts.mojo), [composition](../tests/kernel_approximation/test_composition.mojo) |
| All `get_params`, `set_params`, clone and fitted-state protocol | Adapted. Owned typed `Estimator.Params` records and fluent full or named updates. Use the record to reset an optional field to None, since named None means omission. Clone copies configuration into an unfitted estimator. Native `copy()` retains fitted state with independent arrays. Mojo errors carry textual prefixes. | [Interface contract](../docs/interfaces.md), [family tests](../tests/kernel_approximation/test_family.mojo), [composition](../tests/kernel_approximation/test_composition.mojo), [mixed ColumnTransformer contract](../tests/compose/columns/mixed_kernel_maps.mojo) |
| Randomized maps' `random_state`, `fit_with_rng`, `fit_transform_with_rng` | Adapted. Integer seeds restart per fit. None advances the shared process stream through regular fit and fit-transform, including composition. The native stream lease rejects overlapping acquisition. Caller-owned mutable streams use the explicit RNG methods because the configuration record owns values. | [RNG contract](../shared/random/docs/random.md), [composition](../tests/kernel_approximation/test_composition.mojo) |
| All `feature_names_in_` and labeled validation | Unsupported. The estimators fit positional numeric matrices and keep no input name identity. Explicit names to `get_feature_names_out` check length and supply Additive's name stems. A native named-input extension would need to retain and validate names in fit and replay. | [Family API](../docs/kernel_approximation/README.md), [composition](../tests/kernel_approximation/test_composition.mojo) |
| All `set_output`, `get_metadata_routing`, `__sklearn_tags__` | Unsupported. The family has a static array result, no configurable-output conformance or metadata request methods. Python container wrapping, routing and dynamic tags need binding/framework support. Native output selection and a labeled kernel-map contract would be separate additions. | [Shared interfaces](../docs/interfaces.md), [family contract](../src/moxie/_kernel_approximation_contracts.mojo) |
| Sparse input/output and Array API | Unsupported. The family accepts dense NuMojo storage. Skewed is also dense-only in the reference. Reference Polynomial accepts CSC, the others accept CSR, and Additive preserves sparse output. Nystroem's reference Array API dispatch has no native device/namespace equivalent. | [Sparse probe](../tests/kernel_approximation/negative/sparse.mojo), [Nystroem scope](../docs/kernel_approximation/nystroem/scope.md) |

The family adds the `KernelFeatureMap` trait and the Nystroem support types
`NoCallableKernel` and `NystroemKernelParams`. Prediction, scoring, inverse
transform and partial fit are outside the five reference APIs. The native
[capability test](../tests/kernel_approximation/test_capabilities.mojo) and
[negative probes](../tests/kernel_approximation/negative/) guard the typed surface.

## Tracker disposition

| Part | Disposition | Closure evidence or follow-up |
| --- | --- | --- |
| 1. CSR/CSC | Maintainer-deferred. | Keep under the separate sparsity backlog (`../moxie-sparsity/sources/pr-18.md`). Add typed CSR/CSC paths and parity for implicit zeros and sparse Additive output when the owner contract is selected. |
| 2. Search/CV | Implemented for typed dense search. | `585d32c` provides `DenseSupervisedAdapter`, and `4f74692` adds [kernel composition coverage](../tests/kernel_approximation/test_composition.mojo). The integer callback writes `params.transformer.n_components`. Twenty stratified fold scores and the winning refit are checked against manual fits, with expected scores and predictions from the pinned search fixture. General Python nested dictionaries remain outside this typed contract. |
| 3. Default RNG in pipelines | Implemented in `c6ae1f3a`. | [Composition tests](../tests/kernel_approximation/test_composition.mojo) compare ordinary fits with an explicitly owned stream and cover default-lease behavior. The failed default pipeline fit in the original tracker describes earlier source. |
| 4. Float32 PolynomialCountSketch composition | Implemented in `e1fdf7b0`. | [Composition tests](../tests/kernel_approximation/test_composition.mojo) exercise Float32 pipeline and union, and [parity](../tests/kernel_approximation/polynomial/parity.py) confirms exact equivalence to a cast of the validated Float64 path. |
| 5. Nystroem normalization backend | Integrated in `60860cf1` on current main. | [Normalization source](../src/moxie/_kernel_nystroem.mojo) uses the eigensolver for eligible exactly symmetric RBF bases and retains SVD and the `1e-12` floor for other bases. [Parity](../tests/kernel_approximation/nystroem/parity.py) covers representative 270-component cases and 36 clipping spectra. Historical delivery describes this as branch-only. This pass audits implementation and correctness only. |
| 6. Documented adaptations | Accounted for above. | The [family API pages](../docs/kernel_approximation/README.md) give the native usage. Keep the two focused post-fit/precomputed discrepancies and the conditioning follow-up visible until verified. |

### Implementation PRs and interrupted checkout

The supplied open implementation PR list was empty. The interrupted checkout
was inspected read-only. Its clean detached HEAD `1c8d9a46` and the four family
ticket commits above are ancestors of local `origin/main`; there is no unique
tracked diff from that tip to salvage. Current main also includes `1eebd062`
(Nystroem fitted copyability for composition). The ignored search fixture from
the interrupted checkout was copied into the private build area and rerun here.

## Known issues and verification limits

- Polynomial currently ignores post-fit degree changes. Use the current positive
  degree with the available hash rows and explicitly reject an increase beyond
  the fitted hash capacity. Compare reduced-degree output and the failure case
  with the pinned transform, then verify refitting at the new degree. The pinned
  transform used fewer hash rows after decreasing degree and raised IndexError
  after an increase beyond the fitted degree.
- Nystroem precomputed Gram input does not run kernel workers. Skip job-count
  validation on that route to match the pinned pairwise dispatch. Keep zero
  invalid for kernels that invoke job scheduling. The pinned precomputed fit
  and transform accepted zero on a two-row identity Gram.
- Severe Float32 Nystroem conditioning can amplify differences between native
  Jacobi and LAPACK even when the Gram entries agree. The unscaled 17-row
  polynomial Nystroem + Ridge fixture changes both fill values and stopping
  rounds. Compare clipped SVD factors and subsequent Ridge solutions before
  widening that integration contract. See the [impute coverage](impute.md) and
  [Nystroem numerical contract](../docs/kernel_approximation/nystroem/api.md).
- Fourier comparisons bound fitted-value rounding and phase error. Exact RNG
  continuation is tested, but bitwise agreement of the transformed normal or
  sech draw is wider than that evidence. The [Fourier API](../docs/kernel_approximation/fourier/api.md)
  records the dtype-specific bounds and large-phase stress case.
- Python estimator checks, full gallery replay, and broader cross-family
  composition are unverified in this pass. The family oracles execute selected
  pinned bodies with NumPy/SciPy and support-wheel infrastructure. Expand
  tracked fixtures per composition as needed. The polynomial gallery notebook
  uses synthetic data in place of Covtype.

## Evidence

- Rerun on this checkout: the pinned search fixture reproduced all 20 expected
  fold scores, selected 15 components, and reproduced the winning predictions.
  It loads search, splitter, pipeline and sampler from the pin, with
  `RidgeClassifier` from the locked support wheel. The independently compiled
  native composition test and the four differential suites are the family gates.
- Historical evidence: the October verification reports both gallery notebooks
  passing their asserted checks with typed adaptations and one plotting skip.
  The delivery reports cover the ticket-by-ticket tests and the pinned search
  fixture. Prior notebook results and delivery claims are separate from this
  checkout's scoped validation.
