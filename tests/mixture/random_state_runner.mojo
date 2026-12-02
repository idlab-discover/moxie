"""Exercise the process-default stream through both public mixture classes."""
from numojo import NDArray, Shape, arange
from std.testing import assert_raises
from moxie.utils._random import check_random_state, seed_global_random_state
from moxie.mixture import BayesianGaussianMixture, GaussianMixture


def emit_draws(
    points: NDArray[DType.float64], labels: NDArray[DType.int64],
) raises:
    for row in range(labels.size):
        print(points.item(row, 0), points.item(row, 1), labels.item(row))


def main() raises:
    var X = arange[DType.float64](12).reshape(Shape(6, 2))
    var gaussian = GaussianMixture(
        2, covariance_type="diag", init_params="random_from_data", max_iter=0,
    )
    var bayesian = BayesianGaussianMixture(
        n_components=2, covariance_type="diag", init_params="random_from_data",
        max_iter=0,
    )
    seed_global_random_state(31)
    _ = gaussian.fit(X)
    var first = gaussian.sample(3)
    emit_draws(first[0], first[1])

    with assert_raises(contains="Invalid value for 'n_samples'"):
        _ = gaussian.sample(0)
    _ = bayesian.fit_predict(X)
    var second = bayesian.sample(5)
    emit_draws(second[0], second[1])

    _ = gaussian.set_params(random_state=7).fit(X)
    var seeded = gaussian.sample(4)
    emit_draws(seeded[0], seeded[1])
    with check_random_state() as rng:
        print(rng[].next_uint32())
