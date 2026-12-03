"""Gaussian and sparse random projections (sklearn.random_projection).

See docs/random_projection.md for the native storage contract and
LICENSES/random_projection-THIRD_PARTY_NOTICES for source attributions.
"""

from moxie.random_projection._matrix import ProjectionMatrix
from moxie.random_projection._random_projection import (
    ComponentCount,
    GaussianRandomProjection,
    GaussianRandomProjectionParams,
    ProjectionDensity,
    RandomProjector,
    SparseRandomProjection,
    SparseRandomProjectionParams,
    johnson_lindenstrauss_min_dim,
)
