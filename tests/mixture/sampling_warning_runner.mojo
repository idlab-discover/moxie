"""Exercise sampling with a fitted covariance on either side of singularity."""
from std.sys import argv
from numojo import NDArray, Shape, zeros
from moxie.mixture import BayesianGaussianMixture, GaussianMixture


def emit(points: NDArray[DType.float64], labels: NDArray[DType.int64]) raises:
    print(points.ndim, points.shape[0], points.shape[1], labels.ndim, labels.size)
    for row in range(points.shape[0]):
        print(points.unsafe_get(2 * row), points.unsafe_get(2 * row + 1), labels.unsafe_get(row))


def main() raises:
    var args = argv()
    var covariance_type = String(args[2])
    var X = zeros[DType.float64](Shape(4, 2))
    X.unsafe_set(0, 1.0)
    X.unsafe_set(2, -1.0)
    X.unsafe_set(5, 2.0)
    X.unsafe_set(7, -2.0)
    var variance = Float64(-5e-8) if args[3] == "indefinite" else Float64(0)

    # Inject the same covariance after a valid fit to isolate the sampler
    # from backend-dependent rounding in the fit.
    if args[1] == "gaussian":
        var model = GaussianMixture(covariance_type=covariance_type, random_state=0)
        _ = model.fit(X)
        model.covariances_.unsafe_set(0, 1.0)
        model.covariances_.unsafe_set(3, variance)
        var draws = model.sample(6)
        emit(draws[0], draws[1])
    else:
        var model = BayesianGaussianMixture(covariance_type=covariance_type, random_state=0)
        _ = model.fit(X)
        model.covariances_.unsafe_set(0, 1.0)
        model.covariances_.unsafe_set(3, variance)
        var draws = model.sample(6)
        emit(draws[0], draws[1])
