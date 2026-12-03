"""KernelRidge oracle from the scikit-learn wheel, plus the shared fixture namespace."""
from pathlib import Path
import json, subprocess, sys, warnings
import numpy as np
import scipy, scipy.linalg
import sklearn
import sklearn.metrics.pairwise as support
from sklearn.kernel_ridge import KernelRidge as KR
from sklearn.linear_model._ridge import _solve_cholesky_kernel as solve
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from check import run, compile, environment

# Wheel pairwise namespace, with the kernel table in the fixture order the runners expect.
ns=dict(vars(support))
ns['PAIRWISE_KERNEL_FUNCTIONS']={name:ns[fn] for name,fn in dict(linear='linear_kernel',poly='polynomial_kernel',polynomial='polynomial_kernel',rbf='rbf_kernel',laplacian='laplacian_kernel',sigmoid='sigmoid_kernel',cosine='cosine_similarity',chi2='chi2_kernel',additive_chi2='additive_chi2_kernel').items()}
