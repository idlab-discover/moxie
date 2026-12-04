"""Dense kernel feature maps (sklearn.kernel_approximation). See docs/kernel_approximation.md."""

from moxie.kernel_approximation._additive import AdditiveChi2Sampler
from moxie.kernel_approximation._contracts import KernelFeatureMap
from moxie.kernel_approximation._fourier import RBFSampler, SkewedChi2Sampler
from moxie.kernel_approximation._nystroem import (
    NoCallableKernel,
    Nystroem,
    NystroemKernelParams,
)
from moxie.kernel_approximation._polynomial import PolynomialCountSketch
