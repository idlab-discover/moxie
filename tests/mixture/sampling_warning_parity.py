"""Compare full and tied mixture sampling at a nearly singular covariance."""
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from compose_parity_io import load_pinned, verify_reference

MESSAGE = 'covariance is not symmetric positive-semidefinite.'


def main(runner):
    base = 'sklearn/mixture/_base.py'
    gaussian = 'sklearn/mixture/_gaussian_mixture.py'
    bayesian = 'sklearn/mixture/_bayesian_mixture.py'
    verify_reference([base, gaussian, bayesian])
    load_pinned(base, register=True)
    models = {
        'gaussian': load_pinned(gaussian, register=True).GaussianMixture,
        'bayesian': load_pinned(bayesian, register=True).BayesianGaussianMixture,
    }
    X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    checks = 0
    for name, estimator in models.items():
        for kind in ('full', 'tied'):
            model = estimator(covariance_type=kind, random_state=0).fit(X)
            for case, variance in (('singular', 0.0), ('indefinite', -5e-8)):
                model.covariances_.reshape(2, 2)[:] = np.diag([1.0, variance])
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter('always')
                    points, labels = model.sample(6)
                expected = [] if case == 'singular' else [(RuntimeWarning, MESSAGE)]
                assert [(w.category, str(w.message)) for w in recorded] == expected

                native = subprocess.run(
                    [runner, name, kind, case], check=False, capture_output=True, text=True,
                )
                assert native.returncode == 0, (name, kind, case, native.stderr)
                assert native.stderr == ''.join(f'{c.__name__}: {m}\n' for c, m in expected)
                header, *rows = native.stdout.splitlines()
                assert header.split() == ['2', '6', '2', '1', '6']
                draws = np.loadtxt(rows)
                np.testing.assert_array_equal(draws[:, 2], labels)
                # For this diagonal covariance the SVD factors can differ only
                # by column signs. Compare magnitudes at Float64 roundoff.
                np.testing.assert_allclose(abs(draws[:, :2]), abs(points), rtol=1e-14, atol=1e-16)
                checks += 1
    print(f'PASS: {checks} mixture covariance warning and draw comparisons against pinned scikit-learn')


if __name__ == '__main__':
    default = ROOT / 'builds/tests/mixture/sampling_warning_runner'
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
