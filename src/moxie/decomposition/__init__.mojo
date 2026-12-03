"""Matrix decomposition, owned by Moxie."""

from moxie.decomposition._base import (
    DecompositionTransformer,
    IncrementalDecomposition,
    InvertibleDecomposition,
)
from moxie.decomposition._dictionary import (
    dict_learning,
    DictionaryLearning,
    DictionaryLearningParams,
    DictionaryLearningResult,
)
from moxie.decomposition._factor_analysis import (
    FactorAnalysis,
    FactorAnalysisParams,
)
from moxie.decomposition._fastica import (
    FastICA,
    fastica,
    FastICAParams,
    FastICAResult,
)
from moxie.decomposition._incremental_pca import (
    IncrementalPCA,
    IncrementalPCAParams,
)
from moxie.decomposition._kernel_pca import (
    KernelPCA,
    KernelPCAParams,
)
from moxie.decomposition._lda import (
    LatentDirichletAllocation,
    LatentDirichletAllocationParams,
)
from moxie.decomposition._nmf import (
    MiniBatchNMF,
    MiniBatchNMFParams,
    NMF,
    NMFParams,
    NMFResult,
    non_negative_factorization,
)
from moxie.decomposition._online_dictionary import (
    dict_learning_online,
    MiniBatchDictionaryLearning,
    MiniBatchDictionaryLearningParams,
    OnlineDictionaryLearningResult,
)
from moxie.decomposition._pca import (
    PCA,
    PCAParams,
)
from moxie.decomposition._sparse_coding import (
    sparse_encode,
    SparseCoder,
    SparseCoderParams,
)
from moxie.decomposition._sparse_pca import (
    MiniBatchSparsePCA,
    MiniBatchSparsePCAParams,
    SparsePCA,
    SparsePCAParams,
)
from moxie.decomposition._svd_engine import (
    randomized_svd,
)
from moxie.decomposition._truncated_svd import (
    TruncatedSVD,
    TruncatedSVDParams,
)
