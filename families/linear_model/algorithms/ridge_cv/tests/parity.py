"""Compare the dense leave-one-out branch with pinned RidgeCV and explicit refits."""
from pathlib import Path
import subprocess
import sys

import numpy as np

CHILD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHILD.parents[1] / 'tools'))
import parity_io as io

SOURCES = ['sklearn/linear_model/_base.py', 'sklearn/linear_model/_ridge.py']
RNG = np.random.default_rng(8149)


def compare(driver):
    print('Pinned sources', io.verify_reference(SOURCES))
    io.load_pinned(SOURCES[0], register=True)
    ridge = io.load_pinned(SOURCES[1], register=True)
    for function in (ridge.RidgeCV.fit, ridge._BaseRidgeCV.fit, ridge._RidgeGCV.fit, ridge.Ridge.fit):
        io.pinned_code(function, SOURCES[1])
    fixture = driver.parent / 'loo.fixtures'
    cases = []

    def add(name, X, y, *, mode=None, alphas=(0.01, 0.1, 1.0, 10.0, 100.0), intercept=True,
            per_target=False, weights=None, store=True, reject=False, brute=False):
        for bits, dtype in ((32, np.float32), (64, np.float64)):
            params = dict(mode=mode, alphas=list(alphas) if np.ndim(alphas) else alphas,
                          fit_intercept=intercept,
                          alpha_per_target=per_target, store_cv_results=store)
            sw = np.asarray(weights, dtype=dtype) if weights is not None and np.ndim(weights) else weights
            cases.append((f'{name}-{bits}', bits, X.astype(dtype), y.astype(dtype), sw, params, reject, brute))

    for samples, features in [(27, 5), (9, 9), (8, 15)]:
        X = RNG.normal(size=(samples, features)) + 0.5
        y = X[:, 0] * 1.5 - X[:, 1] + RNG.normal(size=samples) * 0.3
        Y = np.column_stack([y, RNG.normal(size=samples), np.zeros(samples)])
        weights = RNG.uniform(0.1, 2, samples)
        weights[1] = 0
        for mode in (None, 'auto', 'eigen', 'svd'):
            key = f'{samples}-{features}-{mode}'
            add(f'{key}-vector', X, y, mode=mode, brute=True)
            add(f'{key}-column', X, y[:, None], mode=mode, per_target=True, weights=0.7)
            add(f'{key}-per-target', X, Y, mode=mode, per_target=True, weights=weights, brute=True)
            add(f'{key}-joint', X, Y, mode=mode, weights=weights, intercept=False)
            add(f'{key}-no-results', X, y, mode=mode, store=False, weights=3.0, alphas=0.33)
            deficient = X.copy()
            deficient[:, 0] = deficient[:, 1]
            deficient[:, 2] = 0.0
            add(f'{key}-rank-deficient', deficient, y, mode=mode, weights=weights)
    add('per-target-distinct', X, Y[:, :2], per_target=True, alphas=(0.001, 1.0, 1e4), brute=True)
    add('first-tied-candidate', X, np.zeros(X.shape[0]), alphas=(7.0, 0.2, 2.0))
    add('weighted-constant-target', X, np.full(X.shape[0], 1.5), alphas=(0.5,), weights=weights, brute=True)
    add('zero-alpha', X, y, alphas=(0.0, 1.0), reject=True)
    add('negative-alpha', X, y, alphas=(-0.1,), reject=True)
    add('invalid-mode', X, y, mode='cholesky', reject=True)
    add('invalid-samples', X, y[:-1], reject=True)
    add('nonfinite-target', X, np.full_like(y, np.inf), reject=True)

    lines = []
    for name, bits, X, y, weights, params, *_ in cases:
        options = dict(mode=params['mode'] or 'none', intercept=int(params['fit_intercept']),
                       store=int(params['store_cv_results']), per_target=int(params['alpha_per_target']),
                       scalar=int(np.ndim(params['alphas']) == 0))
        arrays = dict(x=X, y=y, alphas=params['alphas'])
        if isinstance(weights, np.ndarray):
            arrays['weights'] = weights
        elif weights is not None:
            options['scalar_weight'] = weights
        lines.append(io.case_line(name, bits, options, arrays))
    fixture.write_text('\n'.join(lines) + '\n')
    results = io.parse_results(subprocess.check_output([driver, fixture], text=True))
    assert len(results) == len(cases)
    maximum = {}
    refits = 0
    distinct = 0
    for name, bits, X, y, weights, params, reject, brute in cases:
        actual = results[name]
        expected = ridge.RidgeCV(**{k: v for k, v in params.items() if k != 'mode'}, gcv_mode=params['mode'])
        if reject:
            try:
                expected.fit(X, y, sample_weight=weights)
            except ValueError:
                assert 'ValueError' in actual.get('error', ''), (name, actual)
            else:
                raise AssertionError(f'{name} accepted by the reference')
            continue
        expected.fit(X, y, sample_weight=weights)
        assert 'error' not in actual, (name, actual)
        assert actual['features'] == expected.n_features_in_
        assert actual['scalar_alpha'] == (np.ndim(expected.alpha_) == 0)
        np.testing.assert_array_equal(actual['alpha'], np.atleast_1d(expected.alpha_), err_msg=name)
        distinct += int(np.unique(expected.alpha_).size > 1)
        expected_values = dict(coef=expected.coef_, intercept=np.broadcast_to(expected.intercept_, actual['intercept'].shape),
                               best_score=np.atleast_1d(expected.best_score_), predictions=expected.predict(X),
                               score=expected.score(X, y))
        assert 'cv_results' in actual if params['store_cv_results'] else 'cv_results' not in actual
        if params['store_cv_results']:
            assert actual['cv_ndim'] == expected.cv_results_.ndim
            assert tuple(actual[f'cv_dim{i}'] for i in range(expected.cv_results_.ndim)) == expected.cv_results_.shape
            expected_values['cv_results'] = expected.cv_results_.ravel()
        tol = 2e-10 if bits == 64 else 4e-6
        for key, values in expected_values.items():
            error = io.close(actual[key], values, tol, tol, f'{name}.{key}')
            maximum[key] = max(maximum.get(key, 0), error)
        if brute:
            X, y = X.astype(np.float64), y.astype(np.float64)
            w = np.ones(len(y)) if weights is None else np.broadcast_to(weights, len(y))
            for column, alpha in enumerate(params['alphas']):
                loo = []
                for i in range(len(y)):
                    train = np.arange(len(y)) != i
                    model = ridge.Ridge(alpha=alpha, fit_intercept=params['fit_intercept'], solver='svd')
                    delta = model.fit(X[train], y[train], sample_weight=w[train]).predict(X[i:i+1])[0] - y[i]
                    loo.append(w[i] * delta**2)
                    refits += 1
                np.testing.assert_allclose(expected.cv_results_[..., column], loo, rtol=tol, atol=tol, err_msg=name)
    assert distinct > 0, 'cases must exercise distinct per-target winners'
    rejected = sum(case[-2] for case in cases)
    print(f'PASS: {len(cases)-rejected} dense RidgeCV fits, {rejected} rejections, {refits} explicit LOO refits')
    print('Maximum absolute errors', maximum)


if __name__ == '__main__':
    compare(Path(sys.argv[1]).resolve())
