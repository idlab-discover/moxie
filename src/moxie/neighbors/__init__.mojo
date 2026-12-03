"""Dense nearest-neighbor estimators, spatial trees and their contracts."""

from moxie.neighbors._ball_tree import (
    BallTree,
)
from moxie.neighbors._base import (
    KNeighborsClassifierAPI,
    KNeighborsQuery,
    KNeighborsRegressorAPI,
    NeighborDensity,
    NoveltyDetector,
    RadiusNeighborsClassifierAPI,
    RadiusNeighborsQuery,
    RadiusNeighborsRegressorAPI,
)
from moxie.neighbors._classification import (
    KNeighborsClassifier,
)
from moxie.neighbors._contracts import (
    DenseMetric,
    DenseQueryBackend,
    fit_snapshot,
    RadiusResult,
    TopKResult,
    validate_k,
    validate_matrix,
    validate_radius_options,
)
from moxie.neighbors._kd_tree import (
    KDTree,
)
from moxie.neighbors._kde import (
    KernelDensity,
)
from moxie.neighbors._lof import (
    LocalOutlierFactor,
)
from moxie.neighbors._metrics import (
    VALID_METRICS,
)
from moxie.neighbors._nca import (
    NCACallback,
    NCAParams,
    NeighborhoodComponentsAnalysis,
    NoNCACallback,
)
from moxie.neighbors._nearest_centroid import (
    NearestCentroid,
)
from moxie.neighbors._query_engine import (
    BuiltinWeights,
    NeighborWeights,
)
from moxie.neighbors._radius_classification import (
    RadiusNeighborsClassifier,
)
from moxie.neighbors._radius_regression import (
    RadiusNeighborsRegressor,
)
from moxie.neighbors._regression import (
    KNeighborsRegressor,
)
from moxie.neighbors._unsupervised import (
    NearestNeighbors,
    NeighborParams,
)
