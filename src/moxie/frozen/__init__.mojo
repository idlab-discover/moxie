"""Frozen fitted estimators with conditional inference capabilities."""
from moxie.base import is_clusterer
from ._base import FrozenEstimatorAPI
from ._frozen import FrozenEstimator, FrozenParams, FrozenPipelineSlice
