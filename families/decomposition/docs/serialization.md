# Dense decomposition model files

Use the experimental [Moxie model format](../../../docs/serialization.md) to
save configuration and learned state. Import the schema from
`moxie.decomposition_serialization` and select the model's input dtype at
compile time. The schema dtype defaults to Float64.

| Estimator | Schema |
| --- | --- |
| PCA with `RuntimePCABackend` | `PCASchema` |
| IncrementalPCA with `RuntimePCABackend` | `IncrementalPCASchema` |
| TruncatedSVD | `TruncatedSVDSchema` |
| FactorAnalysis | `FactorAnalysisSchema` |
| FastICA | `FastICASchema` |
| KernelPCA | `KernelPCASchema` |
| NMF | `NMFSchema` |
| MiniBatchNMF | `MiniBatchNMFSchema` |
| LatentDirichletAllocation | `LatentDirichletAllocationSchema` |
| SparseCoder | `SparseCoderSchema` |
| DictionaryLearning | `DictionaryLearningSchema` |
| MiniBatchDictionaryLearning | `MiniBatchDictionaryLearningSchema` |
| SparsePCA | `SparsePCASchema` |
| MiniBatchSparsePCA | `MiniBatchSparsePCASchema` |

```mojo
from moxie.decomposition import IncrementalPCA
from moxie.decomposition_serialization import IncrementalPCASchema
from moxie.serialization import save_model, load_model

var model = IncrementalPCA[DType.float32](2)
_ = model.partial_fit(first_batch)
save_model[IncrementalPCASchema[DType.float32]](model, "projection.moxie")
var restored = load_model[IncrementalPCASchema[DType.float32]]("projection.moxie")
_ = restored.partial_fit(next_batch)
```

All schemas restore independent learned arrays in logical row order and accept
unfitted instances. Current settings and learned state are stored separately
so parameter changes made after fitting survive a round trip.
IncrementalPCA stores its running mean and variance in Float64 for both model
dtypes and restores the sample count needed for the next update. A model fitted
with `partial_fit` can have `batch_size_ == 0`.
FactorAnalysis stores its learned arrays and likelihood history in Float64,
including for Float32 inputs. Schema version 2 preserves its fit warning, and
version 3 also preserves learned column names. Version 1 files load with an
empty `fit_warnings` list. Versions 1 and 2 load with absent names.
FastICA restores its unmixing matrix and any fitted whitening and centering
state. It preserves the optional Float64 `w_init` configuration in logical
row order.
KernelPCA restores the fitted training data, eigenspace and kernel centering
statistics, including for precomputed kernels and zero-component fits. It
stores any learned inverse map independently of the current
`fit_inverse_transform` setting. Version 2 also preserves learned input
column names. Version 1 files load with absent names.
NMF and MiniBatchNMF preserve the learned rank, reconstruction error, and
iteration count. MiniBatchNMF also restores the numerator and denominator
accumulators, step count, and fit-time settings needed to continue
`partial_fit`. A MiniBatchNMF model trained only by `partial_fit` can have
`n_steps_ > 0` and `n_iter_ == 0`. Both schemas preserve `fit_warnings` in
version 2. Version 1 files load with empty warning lists.
LatentDirichletAllocation restores both topic matrices, the fitted priors,
iteration counters, bound and its owned MT19937 stream, including any cached
normal. This preserves the next `partial_fit` update even after a change to
the configured seed.
SparseCoder stores its finite, nonempty dictionary even before fitting because
it can transform without fitting. The fitted feature and component counts are
stored independently of the current dictionary. Coding algorithm support and
the Float64 requirement for `split_sign` follow the estimator contract.
DictionaryLearning stores the fitted dictionary, Float64 objective history,
iteration count and input width, including overcomplete dictionaries and
zero-iteration fits. Optional `code_init` and `dict_init` arrays must be finite,
nonempty matrices and are stored in logical row order as configuration. Clear
`callback` before saving and assign a Mojo function to the restored model to use
it on a future fit.
MiniBatchDictionaryLearning stores the atoms, step and epoch counts, fitted
solver, sufficient statistics, and owned MT19937 stream, including any cached
normal. The restored model can continue `partial_fit` after ordinary fit,
zero-iteration fit, or earlier partial fits. The current seed and fit solver
remain configuration for the next ordinary fit. The optional `dict_init`
is stored in logical row order and can have zero rows. Clear `callback` before
saving and reattach the Mojo function after loading if a future fit needs it.
SparsePCA and MiniBatchSparsePCA preserve the fitted mean, loadings,
component count, feature count and iteration count, including fits with zero
iterations. SparsePCA also stores its Float64 objective history and optional
finite, nonempty rank-2 `U_init` and `V_init` arrays. MiniBatchSparsePCA
requires `callback = None` when saving. To resume using a callback for a
future fit, assign the function to the restored model in Mojo.

The schemas support Float32 and Float64 inputs. Loading checks
the estimator identity, schema version, dtype, array shapes and fitted metadata.
Undefined variance ratios on constant data and undefined explained variance
after a single sample retain their NaNs. TruncatedSVD preserves positive
infinity in variance ratios from division by zero. TruncatedSVD saves positional
models in state version 1 and models with learned column names in version 2.
The loader accepts both versions. FastICA saves learned column names and fit
warnings in version 3 and reads versions 1 and 2 for earlier positional models.
FactorAnalysis preserves positive infinity in likelihood history when a
singular value is zero. LatentDirichletAllocation writes named models in
version 2 and positional models in version 1. Both versions preserve the RNG
and batch state for continuing `partial_fit`.

From the Moxie root, run the focused check:

```sh
pixi run python families/decomposition/tools/family.py serialization-check
```

It checks raw file round trips, resumption, strided learned arrays and invalid
state. The differential drivers pass restored models through the pinned
scikit-learn comparisons. The IncrementalPCA, MiniBatchNMF,
LatentDirichletAllocation and MiniBatchDictionaryLearning drivers also
restore state between partial-fit batches.
Use `MOXIE_ESTIMATORS=sparse_pca` for the two SparsePCA schemas'
file contracts and pinned differential checks of restored models.
Use `MOXIE_ESTIMATORS=dictionary` for the DictionaryLearning file contracts and
the pinned comparison of restored estimators.
Use `MOXIE_ESTIMATORS=online_dictionary` for MiniBatchDictionaryLearning file
and continuation contracts and the pinned comparison, including atom resampling.
Set `MOXIE_ESTIMATORS` to a
comma-separated list of supported estimator names to select the differential
runs.
