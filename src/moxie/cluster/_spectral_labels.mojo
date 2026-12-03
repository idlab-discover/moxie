# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Label assignment on the dense Float64 clustering embedding."""

from std.math import abs, sqrt

from moxie._linalg import SVDFactor, qr, svd
from numojo import NDArray, Shape, empty, zeros
from moxie.utils._random import RandomState

comptime _Matrix = NDArray[DType.float64]
comptime _Labels = NDArray[DType.int64]


def _row_maxima[absolute: Bool](scores: _Matrix) raises -> _Labels:
    var rows = scores.shape[0]
    var columns = scores.shape[1]
    var labels = empty[DType.int64](Shape(rows))
    for row in range(rows):
        var offset = row * columns
        var best = 0
        var largest = scores.unsafe_get(offset)
        comptime if absolute:
            largest = abs(largest)
        for column in range(1, columns):
            var value = scores.unsafe_get(offset + column)
            comptime if absolute:
                value = abs(value)
            if value > largest:
                best = column
                largest = value
        labels.unsafe_set(row, Int64(best))
    return labels^


def cluster_qr(vectors: _Matrix) raises -> _Labels:
    var dimensions = vectors.shape[1]
    var pivots = qr(vectors.T()).permutation()
    var anchors = empty[DType.float64](Shape(dimensions, dimensions))
    for column in range(dimensions):
        var sample = pivots[column]
        for row in range(dimensions):
            anchors.unsafe_set(
                row * dimensions + column,
                vectors.unsafe_get(sample * dimensions + row),
            )
    var factors = svd(anchors)
    var rotation = factors.u() @ factors.vt()
    return _row_maxima[True](vectors @ rotation)


def _normalize_for_discretization(mut vectors: _Matrix) raises:
    var samples = vectors.shape[0]
    var dimensions = vectors.shape[1]
    for column in range(dimensions):
        var squared_norm: Float64 = 0
        for row in range(samples):
            var value = vectors.unsafe_get(row * dimensions + column)
            squared_norm += value * value
        var scale = sqrt(Float64(samples) / squared_norm)
        if vectors.unsafe_get(column) > 0:
            scale = -scale
        for row in range(samples):
            var index = row * dimensions + column
            vectors.unsafe_set(index, vectors.unsafe_get(index) * scale)
    for row in range(samples):
        var squared_norm: Float64 = 0
        for column in range(dimensions):
            var value = vectors.unsafe_get(row * dimensions + column)
            squared_norm += value * value
        if squared_norm == 0:
            raise Error("LinAlgError: cannot discretize an all-zero embedding row")
        var norm = sqrt(squared_norm)
        for column in range(dimensions):
            var index = row * dimensions + column
            vectors.unsafe_set(index, vectors.unsafe_get(index) / norm)


def _initial_rotation(vectors: _Matrix, first_sample: Int) raises -> _Matrix:
    var samples = vectors.shape[0]
    var dimensions = vectors.shape[1]
    var rotation = empty[DType.float64](Shape(dimensions, dimensions))
    var correlations = zeros[DType.float64](Shape(samples))
    var selected = first_sample
    for column in range(dimensions):
        for row in range(dimensions):
            rotation.unsafe_set(
                row * dimensions + column,
                vectors.unsafe_get(selected * dimensions + row),
            )
        if column + 1 == dimensions:
            break
        var best = 0
        for sample in range(samples):
            var dot: Float64 = 0
            for feature in range(dimensions):
                dot += vectors.unsafe_get(sample * dimensions + feature) * rotation.unsafe_get(
                    feature * dimensions + column
                )
            var correlation = correlations.unsafe_get(sample) + abs(dot)
            correlations.unsafe_set(sample, correlation)
            if correlation < correlations.unsafe_get(best):
                best = sample
        selected = best
    return rotation^


def discretize(var vectors: _Matrix, mut rng: RandomState) raises -> _Labels:
    _normalize_for_discretization(vectors)
    var samples = vectors.shape[0]
    var dimensions = vectors.shape[1]
    for _ in range(30):
        var rotation = _initial_rotation(vectors, rng.randint(samples))
        var previous_objective: Float64 = 0
        for iteration in range(21):
            var labels = _row_maxima[False](vectors @ rotation)

            # A row of the partition matrix has a single one at its label.
            var cross_product = zeros[DType.float64](Shape(dimensions, dimensions))
            for sample in range(samples):
                var cluster_offset = Int(labels.unsafe_get(sample)) * dimensions
                var sample_offset = sample * dimensions
                for column in range(dimensions):
                    var index = cluster_offset + column
                    cross_product.unsafe_set(
                        index,
                        cross_product.unsafe_get(index) + vectors.unsafe_get(sample_offset + column),
                    )

            var factors: SVDFactor[DType.float64]
            try:
                factors = svd(cross_product)
            except:
                break
            var singular_values = factors.singular_values()
            var trace: Float64 = 0
            for index in range(dimensions):
                trace += singular_values.unsafe_get(index)
            var objective = 2 * (Float64(samples) - trace)
            if abs(objective - previous_objective) < 2.220446049250313e-16 or iteration == 20:
                return labels^
            previous_objective = objective
            rotation = factors.vt().T() @ factors.u().T()
    raise Error("LinAlgError: spectral discretization SVD did not converge")
