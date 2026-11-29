# Adapted from sklearn/linear_model/_omp.py, scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense Gram orthogonal matching pursuit."""
from std.math import abs, isfinite, sqrt

from mojo_linalg import triangular_solve
from numojo import NDArray, NDArrayStrides, Shape, zeros
from ._linear_base import _entry, _vector_entry, check_finite


@fieldwise_init
struct OMPGramResult[dtype: DType](Movable):
    """Owned coefficients and per-target pursuit diagnostics."""

    var coef: NDArray[Self.dtype]
    var paths: List[NDArray[Self.dtype]]
    var n_iters: List[Int]
    var premature: List[Bool]


def _check_gram[dtype: DType](gram: NDArray[dtype]) raises:
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.shape[0] == 0:
        raise Error("ValueError: OMP gram must have shape (features, features)")
    check_finite(gram, "gram", "OMP")


def _check_count(count: Int, atoms: Int) raises:
    if count < 1 or count > atoms:
        raise Error(
            "ValueError: OMP n_nonzero_coefs must be between 1 and the number of features"
        )


def orthogonal_mp_gram[dtype: DType](
    Gram: NDArray[dtype],
    Xy: NDArray[dtype],
    *,
    n_nonzero_coefs: Optional[Int] = None,
    tol: Optional[Float64] = None,
    norms_squared: Optional[NDArray[dtype]] = None,
    return_path: Bool = False,
) raises -> OMPGramResult[dtype]:
    """Fit count- or residual-constrained OMP from a Gram matrix and X.T @ y."""
    _check_gram(Gram)
    var atoms = Gram.shape[0]
    if (Xy.ndim != 1 and Xy.ndim != 2) or Xy.shape[0] != atoms:
        raise Error(
            "ValueError: OMP Xy must have shape (features,) or (features, targets)"
        )
    var targets = Xy.shape[1] if Xy.ndim == 2 else 1
    if targets == 0:
        raise Error("ValueError: OMP Xy must have at least one target")
    check_finite(Xy, "Xy", "OMP")

    if n_nonzero_coefs and n_nonzero_coefs.value() < 1:
        raise Error("ValueError: OMP n_nonzero_coefs must be positive")
    var count = n_nonzero_coefs.or_else(atoms // 10)
    if tol:
        var threshold = tol.value()
        if not isfinite(threshold) or threshold < 0:
            raise Error("ValueError: OMP tol must be finite and nonnegative")
        if not norms_squared:
            raise Error("ValueError: Gram OMP needs norms_squared when tol is set")
        ref norms = norms_squared.value()
        if norms.ndim != 1 or norms.shape[0] != targets:
            raise Error("ValueError: OMP norms_squared must have shape (targets,)")
        check_finite(norms, "norms_squared", "OMP")
        for target in range(targets):
            if _vector_entry(norms, target) < 0:
                raise Error("ValueError: OMP norms_squared must be nonnegative")
        count = atoms
    else:
        _check_count(count, atoms)

    return _solve_gram(Gram, Xy, targets, count, tol, norms_squared, return_path)


def omp_gram_codes[dtype: DType](
    gram: NDArray[dtype], covariance: NDArray[dtype], n_nonzero_coefs: Int
) raises -> NDArray[dtype]:
    """Solve fixed-count OMP for covariance columns, returning one row per target."""
    _check_gram(gram)
    var atoms = gram.shape[0]
    if covariance.ndim != 2 or covariance.shape[0] != atoms or covariance.shape[1] == 0:
        raise Error("ValueError: OMP cov must have shape (atoms, samples)")
    _check_count(n_nonzero_coefs, atoms)
    check_finite(covariance, "cov", "OMP")
    var result = _solve_gram[code_layout=True](
        gram, covariance, covariance.shape[1], n_nonzero_coefs, None, None, False
    )
    var coefficients = zeros[dtype](Shape(0))
    swap(coefficients, result.coef)
    return coefficients^


def _solve_gram[dtype: DType, //, code_layout: Bool = False](
    gram: NDArray[dtype],
    covariance: NDArray[dtype],
    targets: Int,
    n_nonzero_coefs: Int,
    tol: Optional[Float64],
    norms_squared: Optional[NDArray[dtype]],
    return_path: Bool,
) raises -> OMPGramResult[dtype]:
    var atoms = gram.shape[0]
    var shape: Shape
    comptime if code_layout:
        shape = Shape(targets, atoms)
    else:
        shape = Shape(atoms) if targets == 1 else Shape(atoms, targets)
    var code = zeros[dtype](shape)
    var paths = List[NDArray[dtype]]()
    var n_iters = List[Int]()
    var premature = List[Bool]()
    var initial = zeros[dtype](Shape(atoms))
    var factor = zeros[dtype](Shape(n_nonzero_coefs, n_nonzero_coefs))
    var residual = zeros[dtype](Shape(atoms))
    var order = List[Int](capacity=atoms)
    for atom in range(atoms):
        order.append(atom)
    comptime eps = Scalar[dtype](
        1.1920928955078125e-7 if dtype == DType.float32 else 2.220446049250313e-16
    )

    for target in range(targets):
        for atom in range(atoms):
            order[atom] = atom
            var correlation = (
                _vector_entry(covariance, atom) if covariance.ndim == 1
                else _entry(covariance, atom, target)
            )
            initial.unsafe_set(atom, correlation)
            residual.unsafe_set(atom, correlation)

        var coefficients = zeros[dtype](Shape(0))
        var path_values = List[Scalar[dtype]]()
        var stopped = False
        var norm = (
            _vector_entry(norms_squared.value(), target) if tol else Scalar[dtype](0)
        )
        var previous_explained = Scalar[dtype](0)
        for active in range(n_nonzero_coefs):
            # Preserve the reference's swap order when correlations tie.
            var selected = 0
            var largest = abs(residual.unsafe_get(order[0]))
            for position in range(1, atoms):
                var magnitude = abs(residual.unsafe_get(order[position]))
                if magnitude > largest:
                    largest = magnitude
                    selected = position
            if selected < active or largest * largest < eps:
                stopped = True
                break

            var atom = order[selected]
            var pivot = _entry(gram, atom, atom)
            if active > 0:
                var previous = factor.view_with_layout(
                    Shape(active, active), NDArrayStrides(n_nonzero_coefs, 1), 0
                )
                var cross = zeros[dtype](Shape(active))
                for col in range(active):
                    cross.unsafe_set(col, _entry(gram, atom, order[col]))
                var row = triangular_solve(previous, cross)
                var row_norm = Scalar[dtype](0)
                for col in range(active):
                    var value = row.unsafe_get(col)
                    row_norm += value * value
                    factor.unsafe_set(active * n_nonzero_coefs + col, value)
                pivot -= row_norm
            if pivot <= (eps if active > 0 else Scalar[dtype](0)):
                stopped = True
                break

            factor.unsafe_set(active * n_nonzero_coefs + active, sqrt(pivot))
            order[selected] = order[active]
            order[active] = atom

            var size = active + 1
            var lower = factor.view_with_layout(
                Shape(size, size), NDArrayStrides(n_nonzero_coefs, 1), 0
            )
            var rhs = zeros[dtype](Shape(size))
            for col in range(size):
                rhs.unsafe_set(col, initial.unsafe_get(order[col]))
            var forward = triangular_solve(lower, rhs)
            coefficients = triangular_solve(lower, forward, transpose=True)
            if return_path:
                for col in range(size):
                    path_values.append(coefficients.unsafe_get(col))
            if not tol and size == n_nonzero_coefs:
                break

            var explained = Scalar[dtype](0)
            for position in range(atoms):
                var candidate = order[position]
                var projection = Scalar[dtype](0)
                for col in range(size):
                    projection += _entry(
                        gram, candidate, order[col]
                    ) * coefficients.unsafe_get(col)
                var correlation = initial.unsafe_get(candidate) - projection
                if not isfinite(correlation):
                    raise Error(
                        "ValueError: OMP residual correlations must remain finite"
                    )
                residual.unsafe_set(candidate, correlation)
                if tol and position < size:
                    explained += coefficients.unsafe_get(position) * projection
            if tol:
                norm += previous_explained
                norm -= explained
                previous_explained = explained
                if not isfinite(norm):
                    raise Error(
                        "ValueError: OMP residual squared norm must remain finite"
                    )
                if abs(Float64(norm)) <= tol.value():
                    break
                # There is no unused atom on the next iteration.
                if size == atoms:
                    stopped = True

        var steps = coefficients.shape[0]
        for col in range(steps):
            var feature = order[col]
            var index = (
                target * atoms + feature if code_layout else feature * targets + target
            )
            code.unsafe_set(index, coefficients.unsafe_get(col))
        if return_path:
            var path = zeros[dtype](Shape(atoms, steps))
            var index = 0
            for step in range(steps):
                for col in range(step + 1):
                    path.unsafe_set(order[col] * steps + step, path_values[index])
                    index += 1
            paths.append(path^)
        comptime if not code_layout:
            n_iters.append(steps)
            premature.append(stopped)

    return OMPGramResult(code^, paths^, n_iters^, premature^)
