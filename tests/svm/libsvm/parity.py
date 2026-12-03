"""Kernel arithmetic and solver acceptance against LIBSVM from the scikit-learn 1.9.1 wheel."""
from kernel_parity import run as kernels
from solver_parity import run as solvers

kernels()
solvers()
