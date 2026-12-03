"""The scikit-learn wheel's Nystroem and pairwise kernels are the oracle."""
from pathlib import Path
import sklearn.metrics.pairwise as pairwise
from sklearn.kernel_approximation import Nystroem
ROOT = Path(__file__).resolve().parents[3]


def load():
    return Nystroem, vars(pairwise)
