"""Compare the default MT19937 stream across public mixture calls."""
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from compose_parity_io import load_pinned, pinned_code, verify_reference


def main():
    base = 'sklearn/mixture/_base.py'
    gaussian_path = 'sklearn/mixture/_gaussian_mixture.py'
    bayesian_path = 'sklearn/mixture/_bayesian_mixture.py'
    verify_reference([base, gaussian_path, bayesian_path])
    load_pinned(base, register=True)
    gaussian = load_pinned(gaussian_path, register=True).GaussianMixture
    bayesian = load_pinned(bayesian_path, register=True).BayesianGaussianMixture
    for estimator in (gaussian, bayesian):
        pinned_code(estimator.fit_predict, base)
        pinned_code(estimator.sample, base)

    X = np.arange(12.0).reshape(6, 2)
    params = dict(n_components=2, covariance_type='diag',
                  init_params='random_from_data', max_iter=0)
    np.random.seed(31)
    first = gaussian(**params).fit(X)
    expected_first = first.sample(3)
    try:
        first.sample(0)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected sampling zero rows to fail')
    second = bayesian(**params)
    second.fit_predict(X)
    expected_second = second.sample(5)
    expected_seeded = gaussian(**params, random_state=7).fit(X).sample(4)
    expected_tail = np.random.randint(0, 2**32, dtype=np.uint32)

    runner = ROOT / 'builds/tests/mixture/random_state_runner'
    *draws, tail = subprocess.check_output([runner], text=True).splitlines()
    actual = np.loadtxt(draws)
    expected = (expected_first, expected_second, expected_seeded)
    expected_points = np.concatenate([points for points, _ in expected])
    expected_labels = np.concatenate([labels for _, labels in expected])
    np.testing.assert_allclose(actual[:, :2], expected_points, rtol=1e-9, atol=1e-11)
    np.testing.assert_array_equal(actual[:, 2], expected_labels)
    assert int(tail) == expected_tail, (tail, expected_tail)
    print('PASS: shared default stream and seeded isolation against pinned scikit-learn')


if __name__ == '__main__':
    main()
