"""The scikit-learn wheel's dummy estimators are the oracle."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import sklearn.dummy

ROOT = Path(__file__).resolve().parents[2]

def load():
    return sklearn.dummy
