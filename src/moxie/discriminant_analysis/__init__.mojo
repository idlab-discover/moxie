# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Linear and quadratic discriminant analysis (sklearn.discriminant_analysis).

Dense Float32/Float64 NuMojo input. See docs/discriminant_analysis.md for Mojo adaptations.
"""

from moxie.discriminant_analysis._contracts import (
    DiscriminantClassifier,
    LinearDiscriminantTransformer,
)
from moxie.discriminant_analysis._covariance import (
    CovarianceEstimator,
    CovarianceEstimatorAdapter,
    NoCovarianceEstimator,
    Shrinkage,
)
from moxie.discriminant_analysis._labels import ClassLabel
from moxie.discriminant_analysis._lda import (
    LinearDiscriminantAnalysis,
    LinearDiscriminantAnalysisParams,
)
from moxie.discriminant_analysis._qda import (
    QuadraticDiscriminantAnalysis,
    QuadraticDiscriminantAnalysisParams,
)
