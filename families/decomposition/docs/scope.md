# Current dense scope

Implemented for Float32/Float64 runtime matrices, each with build/test/parity:
PCA (full, covariance_eigh, dense-exact arpack, randomized, auto), IncrementalPCA,
TruncatedSVD (randomized, dense-exact arpack), FactorAnalysis (lapack and
randomized SVD, varimax/quartimax), FastICA/fastica, NMF/MiniBatchNMF/
non_negative_factorization (cd and mu, all beta losses), LatentDirichletAllocation
(batch/online, sequential E-step; see [lda.md](lda.md)), KernelPCA
(named/precomputed kernels, dense/dense-exact arpack/randomized eigenspaces,
learned inverse maps; see [kernel_pca.md](kernel_pca.md)), SparseCoder/sparse_encode
(all five dense coding modes; see [sparse_coding.md](sparse_coding.md)), and randomized_svd (both
drivers) from `shared/svd_engine`. Batch [DictionaryLearning and dict_learning](dictionary.md)
and [MiniBatchDictionaryLearning and dict_learning_online](online_dictionary.md)
support LARS and coordinate descent, as do [SparsePCA and MiniBatchSparsePCA](sparse_pca.md).
The guides document adaptations and tolerances.

"arpack" is served by an exact truncated factorization: on dense input the
leading singular triplets are what ARPACK converges to, so every `tol` is
satisfied; no Lanczos iteration is performed.

`SparseCoder` defaults to OMP and `sparse_encode` defaults to Lasso LARS.

Historical performance measurements for PCA/SVD/FA/ICA/NMF: the native kernels are scalar and certify every
factorization; on 200x10 to 1000x20 inputs fits are 20-100x slower than
sklearn with LAPACK (`benchmarks/family.json`, single thread). No speed claim
is made; optimization is separate work.

Sparse inputs and Python-only facilities (callable `fun`, process-wide warning
filters, metadata routing, pandas output) remain deferred.

Sparse inputs and outputs are unsupported; there is no implicit densification.
The original scaffold documentation is available in the standalone Git history.

## Validation

See the [coverage map](../../../api-coverage/decomposition.md) for the current
export inventory, scoped reruns and remaining parity work.

The October family verification baseline passed `pixi run test`: package precompilation,
all nine algorithm-group contract programs and examples, and two isolated
consumers exercising the implemented APIs. Differential checks were then run
without rebuilding those binaries using:

```sh
pixi run python -c 'import sys; sys.path.insert(0,"tools"); import family; family.parity()'
```

All 1,806 cases passed: PCA 349, IncrementalPCA 318, TruncatedSVD 358,
FactorAnalysis 186, FastICA 180, NMF/MiniBatchNMF 156, LDA 60, KernelPCA 55,
and threshold sparse coding 144. `pixi run parity` runs the current checks after
building. See the individual guides for added cases, tolerances and coverage
limits.

Runtime PCA, IncrementalPCA, TruncatedSVD, FactorAnalysis, FastICA, KernelPCA,
NMF, MiniBatchNMF, LatentDirichletAllocation, SparseCoder, DictionaryLearning,
MiniBatchDictionaryLearning, SparsePCA and MiniBatchSparsePCA support fitted and
unfitted native model files.
See [persistence](serialization.md) for the supported dtypes, schema selection,
and resuming IncrementalPCA, MiniBatchNMF, LatentDirichletAllocation and
MiniBatchDictionaryLearning.
