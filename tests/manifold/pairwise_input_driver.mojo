from moxie.multiclass._contracts import pairwise_input
from moxie.base import clone
from moxie.manifold import ClassicalMDS, MDS, TSNE


def report[dtype: DType]() raises:
    var classical = ClassicalMDS[dtype]()
    print(Int(pairwise_input(classical)))
    _ = classical.set_params(metric="precomputed")
    print(Int(pairwise_input(clone(classical))))
    _ = classical.set_params(metric="euclidean")
    print(Int(pairwise_input(classical)))

    var mds = MDS[dtype](metric=False)
    print(Int(pairwise_input(mds)))
    _ = mds.set_params(dissimilarity="precomputed")
    print(Int(pairwise_input(clone(mds))))
    _ = mds.set_params(dissimilarity="deprecated", metric="precomputed")
    print(Int(pairwise_input(mds)))
    _ = mds.set_params(metric="euclidean")
    print(Int(pairwise_input(mds)))

    var tsne = TSNE[dtype](init="random")
    print(Int(pairwise_input(tsne)))
    _ = tsne.set_params(metric="precomputed")
    print(Int(pairwise_input(clone(tsne))))
    _ = tsne.set_params(metric="euclidean")
    print(Int(pairwise_input(tsne)))


def main() raises:
    report[DType.float32]()
    report[DType.float64]()
