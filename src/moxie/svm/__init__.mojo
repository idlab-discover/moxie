"""Dense support vector machines, owned by Moxie."""

from moxie.svm._base import (
    OneClassSupportVector,
    ProbabilisticSVC,
    SupportVectorClassifier,
    SupportVectorRegressor,
)
from moxie.svm._bounds import (
    l1_min_c,
)
from moxie.svm._c_svm import (
    SVC,
    SVCParams,
    SVR,
    SVRParams,
)
from moxie.svm._classification import (
    Gamma,
    Probability,
)
from moxie.svm._linear import (
    ClassWeight,
    Dual,
    LinearSVC,
    LinearSVR,
)
from moxie.svm._nu_svm import (
    NuSVC,
    NuSVCParams,
    NuSVR,
    NuSVRParams,
)
from moxie.svm._one_class import (
    OneClassSVM,
    OneClassSVMParams,
)
