"""The scikit-learn wheel's RBFSampler and SkewedChi2Sampler are the oracle."""
from pathlib import Path
from sklearn.kernel_approximation import RBFSampler, SkewedChi2Sampler
ROOT=Path(__file__).resolve().parents[3]
def load():
    return {'RBFSampler':RBFSampler,'SkewedChi2Sampler':SkewedChi2Sampler}
