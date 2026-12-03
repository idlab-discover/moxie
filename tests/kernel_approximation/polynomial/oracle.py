"""The scikit-learn wheel's PolynomialCountSketch is the oracle (FFT via scipy.fft)."""
from pathlib import Path
from sklearn.kernel_approximation import PolynomialCountSketch
ROOT = Path(__file__).resolve().parents[3]


def load():
    return PolynomialCountSketch
