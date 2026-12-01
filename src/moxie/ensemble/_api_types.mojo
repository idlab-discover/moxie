"""Typed configuration for random tree embeddings."""

from moxie.tree._classes import SampleCount


@fieldwise_init
struct RandomTreesEmbeddingParams(Copyable, Movable):
    var n_estimators: Int
    var max_depth: Optional[Int]
    var min_samples_split: SampleCount
    var min_samples_leaf: SampleCount
    var min_weight_fraction_leaf: Float64
    var max_leaf_nodes: Optional[Int]
    var min_impurity_decrease: Float64
    var sparse_output: Bool
    var n_jobs: Optional[Int]
    var random_state: Optional[Int]
    var verbose: Int
    var warm_start: Bool
