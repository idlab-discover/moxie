# Manifold API coverage and tracker #27

Audited from Moxie `aa0d05a3` against the clean local scikit-learn checkout at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`. All ten names in the pinned
`sklearn/manifold/__init__.py` have pure-Mojo implementations. Dense support
varies by metric, solver, and composition capability. The original tracker and
the October audit describe an earlier two-implementation snapshot.

## Public API

Paths in the table are relative to [families/manifold](../families/manifold).
The pinned source modules are under `../scikit-learn/sklearn/manifold`, with
Python tests under its `tests/` directory. The pinned names use the Python
module with the same basename as the Mojo module below, except `smacof`,
which sklearn defines in `_mds.py`. The table lists test sources. See the
validation section for run status.

| Pinned public API | Dense support and learned state | Limits and follow-up | Native source, contract, and oracle |
| --- | --- | --- | --- |
| `ClassicalMDS` | `fit`, `fit_transform`, clone and typed params. Learns `embedding_`, `eigenvalues_`, `dissimilarity_matrix_`, `n_features_in_`. Leading spectrum and coordinates are Float64, including for Float32 inputs. Default two components with Euclidean distance. | The distance code supports Euclidean, squared Euclidean, Manhattan, Chebyshev, cosine, Minkowski and dense precomputed, including documented aliases. Metric options are a scalar dictionary limited to Minkowski `p`. Add further metrics through the typed distance engine and test callback, option and output-dtype behavior. Precomputed configuration lacks the shared pairwise capability. | `src/moxie/manifold/_classical_mds.mojo`, `tests/test_classical_mds.mojo`, `tests/classical_mds_driver.mojo`, `tools/parity.py` |
| `MDS` | Metric and non-metric SMACOF, explicit/random/classical initialization, restart selection, normalized stress and legacy option warnings. Learns `embedding_`, `dissimilarity_matrix_`, `stress_`, `n_iter_`, `n_features_in_`. `fit` and `fit_transform` accept typed explicit initialization. | Typed neighbor metrics and parameters cover a subset of SciPy. Generic Python callables and mutable Python RNG objects require a binding. Native Float64 optimization and stored input-dtype distances differ from some reference Float32 paths. Non-metric normalization with no usable observed constraints raises. Pairwise capability is absent, including for legacy `dissimilarity="precomputed"`. | `src/moxie/manifold/_mds.mojo`, `src/moxie/manifold/_smacof.mojo`, `tests/test_mds.mojo`, `tests/mds_driver.mojo`, `tools/mds_parity.py` |
| `smacof` | Dense metric and non-metric fits, explicit initialization, normalized stress, seeded serial and parallel restarts. `SMACOFResult` contains coordinates, stress, optional iteration count and warning records. | Same normalization and RNG constraints as MDS. Worker counts are resolved natively, independently of joblib backend context. | `src/moxie/manifold/_smacof.mojo`, `tests/test_mds.mojo`, `tests/mds_driver.mojo`, `tools/mds_parity.py` |
| `TSNE` | Exact and default Barnes–Hut (1–3 dimensions). Dense precomputed dissimilarities, PCA/random/array initialization, native callbacks and workers, perplexity search, early exaggeration, progress/gradient stopping. Learns `embedding_`, `kl_divergence_`, `n_iter_`, `learning_rate_` and `n_features_in_`; provides feature names and default output. | The [metric guide](../families/manifold/docs/tsne.md) specifies supported names and method-specific options. Native tree/neighbor arithmetic, stable cutoff ties, and backend-independent dispatch can differ from sklearn. Some optimized neighbor settings require explicit variances/covariances. Zero-variance PCA initialization raises. Add parity cases before extending those paths. Precomputed configuration lacks the shared pairwise capability. | `src/moxie/manifold/_t_sne.mojo`, `src/moxie/manifold/_barnes_hut_tsne.mojo`, `tests/test_tsne.mojo`, `tests/tsne_driver.mojo`, `tools/tsne_parity.py` |
| `Isomap` | Fixed-k or radius neighborhoods, Floyd–Warshall/Dijkstra/auto, disconnected dense graph repair, dense precomputed training and query distances, held-out `transform`, `reconstruction_error`, feature names and default output. Learns `embedding_`, `dist_matrix_`, `nbrs_`, `kernel_pca_`, `n_features_in_`. | Distance parameters and algorithm selection follow native NearestNeighbors; Python callables require a binding. KernelPCA supplies a dense exact solve for the supported solver options, so iterative convergence controls lack ARPACK semantics. Ties are deterministic; Float32 reconstruction residual can differ because it avoids subtracting near-equal norms. A sparse neighbor graph needs CSR support. | `src/moxie/manifold/_isomap.mojo`, `tests/test_isomap.mojo`, `tests/isomap_driver.mojo`, `tools/isomap_parity.py` |
| `LocallyLinearEmbedding` | Standard, modified, Hessian and LTSA. `fit`, `fit_transform`, held-out `transform`, feature names and default output. Learns `embedding_`, `reconstruction_error_`, `nbrs_`, `n_features_in_`. | `auto` always uses a full dense solve; explicit `arpack` raises. The dense solve has a fixed convergence policy, independent of ARPACK controls. Neighbor queries run serially in the dense owner path despite accepting `n_jobs`. Float64 computation and eigenspace basis choices can differ from the reference. | `src/moxie/manifold/_locally_linear.mojo`, `src/moxie/manifold/_lle_reconstruction.mojo`, `tests/test_lle.mojo`, `tests/lle_driver.mojo`, `tools/lle_parity.py` |
| `locally_linear_embedding` | All four dense methods with an array or fitted `NearestNeighbors`. Returns a named embedding/error record. Reuses fitted tree metrics; the brute-force overload follows the reference Euclidean query behavior. | Same solver and worker limits as the estimator. Functional standard LLE computes Float64 even when the pinned function retains Float32. Test eigenpair residuals or subspaces where individual eigenvectors are non-unique. | `src/moxie/manifold/_locally_linear.mojo`, `src/moxie/manifold/_lle_reconstruction.mojo`, `tests/test_lle.mojo`, `tests/lle_driver.mojo`, `tools/lle_parity.py` |
| `SpectralEmbedding` | RBF, dense precomputed and native callable affinity. `fit`, `fit_transform`, pairwise capability, `embedding_`, `affinity_matrix_`, `n_features_in_`, and RBF `gamma_`. | Default `nearest_neighbors` and `precomputed_nearest_neighbors` raise because their affinity graphs require deferred sparse integration. The associated `n_neighbors_` is absent. `n_jobs` and `n_neighbors` are retained configuration for dense modes. Default/ARPACK selects modes by reference shift using full dense factorization. Iterative `eigen_tol`, LOBPCG and AMG need separate solver support. | `src/moxie/manifold/_spectral_embedding.mojo`, `tests/test_spectral.mojo`, `tests/spectral_driver.mojo`, `tools/spectral_parity.py` |
| `spectral_embedding` | Dense normalized or unnormalized Laplacian, optional first-mode drop, signed affinity subject to normalized degree constraints, input-dtype coordinates. | Same solver limitations as estimator. Standalone return carries coordinates only, so it has no warning record for disconnected or asymmetric inputs. A warning-bearing result would need an API that preserves the existing coordinates return. Negative normalized degrees raise because their square roots are undefined. | `src/moxie/manifold/_spectral_embedding.mojo`, `tests/test_spectral.mojo`, `tests/spectral_driver.mojo`, `tools/spectral_parity.py` |
| `trustworthiness` | Float64 score from possibly mixed Float32/Float64 arrays. Supports Euclidean, squared Euclidean, Manhattan, cosine and dense precomputed plus aliases. Enforces `0 < n_neighbors < n_samples / 2`. | Other metrics and callables lack a rank-query adapter. Sample-index tie breaking and widened distance arithmetic can differ from sklearn's unstable ordering/Float32 rounding. Keep untied reference comparisons and verify tied cases with a stable rank oracle. | `src/moxie/manifold/_t_sne.mojo`, `tests/test_trustworthiness.mojo`, `tests/trustworthiness_driver.mojo`, `tools/parity.py` |

### Native API conventions

- All six estimators expose typed get/set parameters and an unfitted clone.
  `fit` and `set_params` return mutable borrows. Learned arrays are optional
  before fit and successful ordinary fits replace state. Only Isomap and LLE
  expose held-out `transform`. No estimator here has a sklearn scoring method.
- Most estimators support named partial parameter updates; full parameter
  records can reset optional fields. ClassicalMDS exposes its parameter
  record via `get_params`, with named updates for `n_components` and
  `metric` at the audit baseline.
- Isomap, LLE and TSNE expose `get_feature_names_out` and array-only
  `set_output`. NDArray inputs do not carry column labels, so the family
  has no `feature_names_in_`. Pandas/Polars output, dynamic parameter
  routing, `get_metadata_routing` and `MDS.set_fit_request` need binding
  support. Native warning records are available on MDS, TSNE, Isomap,
  SpectralEmbedding and SMACOF results. Errors use Mojo `Error`.
- Sparse inputs, graph-returning APIs and sparse solvers remain deferred
  at the maintainer's request. The dense implementations learn and predict
  in Mojo. Python, NumPy, SciPy and sklearn supply the oracle only.

## Original tracker disposition

| Part | Disposition and remaining work |
| --- | --- |
| 1. TSNE | Dense exact `da4baa7d` and Barnes–Hut `11888674` implemented. Current source includes native metric callbacks, method-specific weights, serial and parallel query options, precomputed self-selection, distance-rounding cases and covariance validation through `53a1493a`. Run the listed contract and pinned parity harness for new metrics. Retain the sparse deferral and the documented precision and tie differences. |
| 2. Isomap | Dense fit, graph repair, all supported paths and transform implemented in `0a5dc569`. Sparse precomputed transformer pipelines require the separate neighbors graph work. |
| 3. MDS and SMACOF | Dense metric/non-metric and typed result implemented in `c07c23cc`. Keep native warning and normalization checks. The remaining distance or binding gaps are in the API table. |
| 4. LLE | Four methods implemented in `11967707`; fitted-neighbor function path added in `77adfe1d`. ARPACK remains explicit unsupported pending an iterative solver. |
| 5. SpectralEmbedding and spectral_embedding | Dense RBF/precomputed implemented in `9881572c`, callable affinity in `484312a`. Cluster uses the manifold coordinate and solver helpers from [its spectral implementation](../families/cluster/algorithms/spectral/src/moxie/cluster/_spectral.mojo). Sparse defaults and missing solver backends remain open as above. |
| 6. Pipeline final embedding | The shared pipeline accepts terminal `FitTransformer`; [embedding contract](../tests/pipeline/test_pipeline_embedding.mojo) and [digits notebook](../notebooks/manifold/plot_lle_digits.ipynb) exercise ClassicalMDS. The notebook final-step parity delivery is `adae6ebb`. ClassicalMDS has no held-out transform, matching sklearn. |
| 7. Build blocker | The shared Snappy fix is present. The live manifest consumes the locked Mojo 1.0 compiled codec. The old source-compiler failure is historical; post-repair whole-root acceptance belongs to #20 part 1. |
| 8. ClassicalMDS eigensolver | `cb2753b9` adopts the shared tridiagonal solver. The current call is `leading_symmetric_eigenpairs` in `_classical_mds.mojo`. See `tools/parity.py` for coordinate and spectrum checks. |
| 9. Smaller adaptations | Shared `pow_float64` removed the old standard-library power discrepancy in `7482441a`. Metric subsets and retained Float32 dissimilarities remain. If extending metrics, check SciPy promotion and compare both the matrix and fitted coordinates. Persistence is opt-in and ClassicalMDS has no schema. Add a versioned family schema, shape/dtype validation and fitted/unfitted round trips before exposing persistence. |
| 10. Native ergonomics | Typed config, optional learned buffers, fit borrows, stable ties and binding exclusions are listed above. The previous digits tie comparison is historical. |

## Implementation PRs and interrupted work

The supplied open implementation PR list was empty. There were no diffs to
salvage and no implementation PRs to close. The interrupted
`../moxie-ticket-27` worktree had a clean status and no commits ahead of
`origin/main`. Its tip `53a1493a` is an ancestor of the audited checkout.
There was no tracked manifold diff between that tip, current main and the
audit baseline. Ignored binaries and logs in that worktree are historical.

## Validation provenance

- Historical sources include the October family audit, the per-delivery
  `27-*/result.json` reports, [family validation record](../families/manifold/VALIDATION.json)
  and the notebook. Historical counts and scaffold descriptions apply to
  their respective revisions.
- Current scoped validation uses the existing locked Mojo 1.0 environment,
  a local copy of its declared Snappy asset, current source assembly, and
  private build outputs. The oracle scripts verify the loaded sklearn
  source against the pinned checkout and use installed compiled support
  or compile pinned extensions where the harness requires it.
- At the coverage baseline, the family checker has been started. Results
  will be recorded after the scoped reruns. Notebook and whole-root
  acceptance remain outside this run.
