"""The scikit-learn wheel's AdditiveChi2Sampler is the oracle."""
from pathlib import Path
from sklearn.kernel_approximation import AdditiveChi2Sampler
ROOT = Path(__file__).resolve().parents[3]


def load():
    return AdditiveChi2Sampler
