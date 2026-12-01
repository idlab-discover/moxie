"""Compare dense leave-one-out and explicit fold selection with pinned RidgeCV."""
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import warnings

import numpy as np
import sklearn.metrics as metrics
import sklearn.metrics.cluster as cluster_metrics
from sklearn.utils import _encode

CHILD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHILD.parents[1] / 'tools'))
import parity_io as io

BASE = 'sklearn/linear_model/_base.py'
RIDGE = 'sklearn/linear_model/_ridge.py'
SPLIT = 'sklearn/model_selection/_split.py'
VALIDATION = 'sklearn/model_selection/_validation.py'
SEARCH = 'sklearn/model_selection/_search.py'
REGRESSION = 'sklearn/metrics/_regression.py'
CLASSIFICATION = 'sklearn/metrics/_classification.py'
RANKING = 'sklearn/metrics/_ranking.py'
CLUSTER = 'sklearn/metrics/cluster/_supervised.py'
METRICS_BASE = 'sklearn/metrics/_base.py'
ENCODE = 'sklearn/utils/_encode.py'
SCORER = 'sklearn/metrics/_scorer.py'
RESPONSE = 'sklearn/utils/_response.py'
REGRESSION_SCORERS = {
    'd2_absolute_error_score': 'd2_absolute_error_score',
    'explained_variance': 'explained_variance_score',
    'neg_max_error': 'max_error',
    'neg_mean_absolute_error': 'mean_absolute_error',
    'neg_mean_absolute_percentage_error': 'mean_absolute_percentage_error',
    'neg_mean_gamma_deviance': 'mean_gamma_deviance',
    'neg_mean_poisson_deviance': 'mean_poisson_deviance',
    'neg_mean_squared_error': 'mean_squared_error',
    'neg_mean_squared_log_error': 'mean_squared_log_error',
    'neg_median_absolute_error': 'median_absolute_error',
    'neg_root_mean_squared_error': 'root_mean_squared_error',
    'neg_root_mean_squared_log_error': 'root_mean_squared_log_error',
    'r2': 'r2_score',
}
RNG = np.random.default_rng(8149)


def compare(driver):
    print('Pinned sources', io.verify_reference([
        BASE, RIDGE, SPLIT, VALIDATION, SEARCH, REGRESSION, CLASSIFICATION, RANKING, CLUSTER,
        METRICS_BASE, ENCODE, SCORER, RESPONSE,
    ]))
    regression = io.load_pinned(REGRESSION, register=True)
    for name in REGRESSION_SCORERS.values():
        function = getattr(regression, name)
        io.pinned_code(function, REGRESSION)
        setattr(metrics, name, function)
    encode = io.load_pinned(ENCODE)
    io.load_pinned(METRICS_BASE, register=True)
    with patch.multiple(_encode, _encode_labels=encode._encode_labels, _unique=encode._unique, create=True):
        ranking = io.load_pinned(RANKING)
    for path, source, public, names in (
        (CLASSIFICATION, io.load_pinned(CLASSIFICATION, register=True), metrics, (
            'accuracy_score', 'balanced_accuracy_score', 'f1_score', 'jaccard_score',
            'matthews_corrcoef', 'precision_score', 'recall_score', 'class_likelihood_ratios',
        )),
        (RANKING, ranking, metrics, ('roc_auc_score', 'average_precision_score', 'top_k_accuracy_score')),
        (CLUSTER, io.load_pinned(CLUSTER), cluster_metrics, ('adjusted_rand_score',)),
    ):
        for name in names:
            function = getattr(source, name)
            io.pinned_code(function, path)
            setattr(public, name, function)
    scorer = io.load_pinned(SCORER, register=True)
    scorer._get_response_values = io.load_pinned(RESPONSE)._get_response_values
    split = io.load_pinned(SPLIT, register=True)
    io.load_pinned(VALIDATION, register=True)
    search = io.load_pinned(SEARCH, register=True)
    io.load_pinned(BASE, register=True)
    ridge = io.load_pinned(RIDGE, register=True)
    # The support package's public re-export was bound before loading the pinned module.
    ridge.GridSearchCV = search.GridSearchCV
    ridge.check_scoring = scorer.check_scoring
    io.pinned_code(search.GridSearchCV.fit, SEARCH)
    for function in (ridge.RidgeCV.fit, ridge._BaseRidgeCV.fit, ridge._RidgeGCV.fit, ridge.Ridge.fit):
        io.pinned_code(function, RIDGE)
    fixture = driver.parent / 'loo.fixtures'
    cases = []

    def add(name, X, y, *, mode=None, alphas=(0.01, 0.1, 1.0, 10.0, 100.0), intercept=True,
            per_target=False, weights=None, store=True, reject=False, brute=False,
            folds=None, scoring=None):
        for bits, dtype in ((32, np.float32), (64, np.float64)):
            params = dict(mode=mode, alphas=list(alphas) if np.ndim(alphas) else alphas,
                          fit_intercept=intercept,
                          alpha_per_target=per_target, store_cv_results=store,
                          folds=folds, scoring=scoring)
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

    X = RNG.normal(size=(23, 5))
    y = X[:, 0] - X[:, 1] + RNG.normal(size=len(X))
    Y = np.column_stack([y, RNG.normal(size=len(X))])
    weights = RNG.uniform(0.1, 3, len(X))
    for folds in (4, 'shuffled', 'time_series'):
        add(f'fold-{folds}-vector', X, y, folds=folds, store=False)
        add(f'fold-{folds}-weighted-column', X, y[:, None], folds=folds, store=False,
            scoring='r2', weights=weights)
        add(f'fold-{folds}-weighted-multioutput', X, Y, folds=folds, store=False,
            scoring='neg_mean_squared_error', weights=weights, intercept=False)
        add(f'fold-{folds}-weighted-default', X, y, folds=folds, store=False, weights=weights)
        add(f'fold-{folds}-zero-alpha', X[:, :2], y, folds=folds, store=False, alphas=(0.0,))
    add('fold-zero-alpha-sensitive', X, y, folds='time_series', store=False, alphas=(0.0,))
    add('fold-max-error', X, y, folds=4, store=False, scoring='neg_max_error', weights=weights)
    add('fold-scalar-weight', X, Y, folds=4, store=False, scoring='neg_mean_absolute_error', weights=2.0)
    for scoring in ('d2_absolute_error_score', 'explained_variance', 'neg_mean_absolute_percentage_error',
                    'neg_mean_gamma_deviance', 'neg_mean_poisson_deviance', 'neg_mean_squared_log_error',
                    'neg_median_absolute_error', 'neg_root_mean_squared_error', 'neg_root_mean_squared_log_error'):
        add(f'fold-{scoring}', X, y + 12, folds=4, store=False, scoring=scoring, weights=weights)
    add('fold-tie', X, np.zeros(len(y)), folds=4, store=False, alphas=(7.0, 0.2, 2.0))
    add('fold-singleton-r2', X[:6], y[:6], folds=6, store=False, alphas=(1.0, 0.01))
    add('fold-store-incompatible', X, y, folds=4, reject=True)
    add('fold-per-target-incompatible', X, Y, folds=4, store=False, per_target=True, reject=True)
    add('fold-invalid-count', X, y, folds=1, store=False, reject=True)
    add('fold-negative-alpha', X, y, folds=4, store=False, alphas=(-1.0,), reject=True)
    add('fold-invalid-scorer', X, y, folds=4, store=False, scoring='invalid', reject=True)

    scoring_rng = np.random.default_rng(3643)
    for samples, features in ((21, 5), (8, 12)):
        X = scoring_rng.normal(size=(samples, features))
        signal = X[:, 0] - 0.5 * X[:, 1] + scoring_rng.normal(scale=0.3, size=samples)
        y = 10 + signal
        Y = np.column_stack([y, 15 + scoring_rng.normal(size=samples)])
        weights = scoring_rng.uniform(0.2, 3, samples)
        for scoring in REGRESSION_SCORERS:
            add(f'loo-{samples}-{scoring}', X, y, scoring=scoring, mode='eigen',
                weights=None if scoring == 'neg_max_error' else weights, brute=True)
        add(f'loo-{samples}-joint', X, Y, scoring='neg_root_mean_squared_error',
            mode='svd', weights=weights, brute=True)
        add(f'loo-{samples}-per-target', X, Y, scoring='r2', mode='svd',
            weights=weights, per_target=True, brute=True)
        add(f'loo-{samples}-per-target-max', X, Y, scoring='neg_max_error',
            per_target=True, brute=True)
        add(f'loo-{samples}-scalar-weight', X, y[:, None], scoring='neg_mean_absolute_error',
            weights=2.0, per_target=True, brute=True)
        add(f'loo-{samples}-no-intercept', X, signal, scoring='r2',
            intercept=False, weights=weights, brute=True)
        add(f'loo-{samples}-no-results', X, y, scoring='neg_mean_absolute_error', store=False)
    add('loo-invalid-scorer', X, y, scoring='invalid', reject=True)
    add('loo-weighted-max', X, y, scoring='neg_max_error', weights=weights, reject=True)
    add('loo-joint-max', X, Y, scoring='neg_max_error', reject=True)
    add('loo-gamma-domain', X, signal - 10, scoring='neg_mean_gamma_deviance', reject=True)
    zero_weight = weights.copy()
    zero_weight[0] = 0
    add('loo-zero-weight-r2', X, y, scoring='r2', weights=zero_weight, reject=True)

    def custom_score(estimator, X, y, sample_weight=None):
        predictions = estimator.predict(X)
        return 0.25 + 0.01 * float(X.flat[0]) + 0.05 * y.ndim - regression.mean_absolute_error(
            y, predictions, sample_weight=sample_weight,
        )

    add('callable-loo-vector', X, y, scoring=custom_score, brute=True)
    add('callable-loo-weighted-column', X, y[:, None], scoring=custom_score,
        weights=2.0, brute=True)
    add('callable-loo-per-target-column', X, y[:, None], scoring=custom_score,
        weights=weights, per_target=True, brute=True)
    add('callable-loo-per-target', X, Y, scoring=custom_score, mode='svd',
        weights=weights, per_target=True, brute=True)
    add('callable-loo-joint', X, Y, scoring=custom_score, mode='eigen',
        weights=weights, brute=True)
    add('callable-loo-zero-weight', X, y, scoring=custom_score,
        weights=zero_weight, reject=True)
    add('callable-folds-unweighted', X, y, scoring=custom_score, folds=4, store=False)
    add('callable-folds-weighted', X, Y, scoring=custom_score, folds='shuffled',
        weights=weights, store=False)
    add('callable-folds-scalar-weight', X, Y, scoring=custom_score, folds='time_series',
        weights=2.0, store=False)

    lines = []
    for name, bits, X, y, weights, params, *_ in cases:
        options = dict(mode=params['mode'] or 'none', intercept=int(params['fit_intercept']),
                       store=int(params['store_cv_results']), per_target=int(params['alpha_per_target']),
                       scalar=int(np.ndim(params['alphas']) == 0))
        arrays = dict(x=X, y=y, alphas=params['alphas'])
        if params['folds'] is not None:
            options['folds'] = params['folds']
        if callable(params['scoring']):
            options['callable'] = 1
        elif params['scoring'] is not None:
            options['scoring'] = params['scoring']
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
        folds = params['folds']
        cv = (split.KFold(4, shuffle=True, random_state=41) if folds == 'shuffled' else
              list(split.TimeSeriesSplit(n_splits=3).split(X)) if folds == 'time_series' else folds)
        expected = ridge.RidgeCV(**{k: v for k, v in params.items() if k not in ('mode', 'folds')},
                                 gcv_mode=params['mode'], cv=cv)
        if reject:
            with np.errstate(invalid='ignore'):
                try:
                    expected.fit(X, y, sample_weight=weights)
                except (ValueError, TypeError) as error:
                    category = 'ValueError' if isinstance(error, ValueError) else 'TypeError'
                    assert category in actual.get('error', ''), (name, actual)
                else:
                    raise AssertionError(f'{name} accepted by the reference')
            continue
        # Native scalar fit weights are expanded once so scorers get a vector.
        oracle_weights = np.full(len(y), weights, dtype=X.dtype) if (
            (folds is not None or params['scoring'] is not None)
            and weights is not None and np.ndim(weights) == 0
        ) else weights
        with warnings.catch_warnings():
            if folds == len(y):
                warnings.filterwarnings('ignore', message=r'R\^2 score is not well-defined.*')
                warnings.filterwarnings('ignore', message='One or more of the test scores are non-finite.*')
            if params['scoring'] == 'neg_max_error':
                warnings.filterwarnings('ignore', message='The scoring .* does not support sample_weight.*')
            expected.fit(X, y, sample_weight=oracle_weights)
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
            if key == 'best_score' and np.isnan(values).all():
                assert np.isnan(actual[key]).all(), (name, actual[key])
                continue
            # The first unregularized TimeSeriesSplit fold amplifies Float32 solver rounding.
            value_tol = 2e-5 if name == 'fold-zero-alpha-sensitive-32' and key == 'best_score' else tol
            error = io.close(actual[key], values, value_tol, value_tol, f'{name}.{key}')
            maximum[key] = max(maximum.get(key, 0), error)
        if brute:
            X, y = X.astype(np.float64), y.astype(np.float64)
            w = np.ones(len(y)) if weights is None else np.broadcast_to(weights, len(y))
            for column, alpha in enumerate(params['alphas']):
                loo = []
                for i in range(len(y)):
                    train = np.arange(len(y)) != i
                    model = ridge.Ridge(alpha=alpha, fit_intercept=params['fit_intercept'], solver='svd')
                    prediction = model.fit(X[train], y[train], sample_weight=w[train]).predict(X[i:i+1])[0]
                    prediction = np.asarray(prediction).reshape(np.shape(y[i]))
                    loo.append(prediction if params['scoring'] else w[i] * (prediction - y[i])**2)
                    refits += 1
                np.testing.assert_allclose(expected.cv_results_[..., column], loo, rtol=tol, atol=tol, err_msg=name)
    assert distinct > 0, 'cases must exercise distinct per-target winners'
    rejected = sum(case[-2] for case in cases)
    print(f'PASS: {len(cases)-rejected} dense RidgeCV fits, {rejected} rejections, {refits} explicit LOO refits')
    print('Maximum absolute errors', maximum)
    compare_classifier(driver, ridge, split)


def classifier_callable(estimator, X, y, sample_weight=None):
    decision = estimator.decision_function(X)
    return (0.5 + 0.25 * float(decision.flat[0]) + 0.125 * len(estimator.classes_)
            + estimator.score(X, y, sample_weight=sample_weight))


def compare_classifier(driver, ridge, split):
    io.pinned_code(ridge.RidgeClassifierCV.fit, RIDGE)
    io.pinned_code(ridge._RidgeClassifierMixin._prepare_data, RIDGE)
    io.pinned_code(ridge._RidgeGCV._score, RIDGE)
    io.pinned_code(ridge._IdentityClassifier.predict, BASE)
    rng = np.random.default_rng(52501)
    cases = []
    grid = (0.01, 0.1, 1.0, 10.0, 100.0)

    def add(name, X, y, *, alphas=grid, intercept=True, weights=None,
            class_weight=None, store=True, folds=None, scoring=None, reject=False):
        for bits, dtype in ((32, np.float32), (64, np.float64)):
            cases.append((f'{name}-{bits}', bits, X.astype(dtype), y,
                          np.asarray(weights, dtype=dtype) if np.ndim(weights) else weights,
                          dict(alphas=alphas, fit_intercept=intercept, class_weight=class_weight,
                               store_cv_results=store, cv=folds, scoring=scoring), reject))

    for n, p in ((26, 5), (9, 9), (9, 13)):
        X = rng.normal(size=(n, p))
        X[:, -1] = X[:, 0]
        binary = np.where(X[:, 1] + 0.2 * X[:, 2] > 0, -7, 3)
        multiclass = np.array([-7, 3, 42])[np.arange(n) % 3]
        multilabel = np.column_stack([X[:, 0] > 0, X[:, 1] < 0, X[:, 2] > 0]).astype(int)
        weights = rng.uniform(0.1, 2, n)
        weights[2] = 0
        add(f'{n}x{p}-binary', X, binary)
        add(f'{n}x{p}-column', X, binary[:, None], weights=0.75, class_weight='balanced')
        add(f'{n}x{p}-multiclass', X, multiclass, weights=weights, class_weight={-7: 0.5, 3: 1.7})
        add(f'{n}x{p}-multiclass-unweighted', X, multiclass, store=False, intercept=False)
        add(f'{n}x{p}-multilabel', X, multilabel, weights=weights, class_weight='balanced')
        add(f'{n}x{p}-multilabel-unweighted', X, multilabel, intercept=False)
    add('first-tie', np.zeros_like(X), multiclass, alphas=(2.0, 0.1, 0.1))
    add('positive-alpha-required', X, binary, alphas=(0.1, 0.0), reject=True)
    add('negative-alpha', X, binary, alphas=(-0.1, 1.0), reject=True)
    add('nonfinite-features', np.full_like(X, np.inf), binary, reject=True)
    add('weights-shape', X, binary, weights=np.ones((len(binary), 1)), reject=True)
    add('invalid-target-matrix', X, np.column_stack([binary, multiclass]), reject=True)

    named_rng = np.random.default_rng(1381)
    for n, p in ((32, 4), (16, 23)):
        features = named_rng.normal(size=(n, p))
        binary_target = np.where(features[:, 0] > 0, -7, 3)
        multiclass_target = np.array([42, -7, 3])[np.arange(n) % 3]
        multilabel_target = (features[:, :3] > 0).astype(int)
        positive_weights = named_rng.uniform(0.5, 2, n)
        add(f'loo-{n}-binary-accuracy', features, binary_target, scoring='accuracy')
        add(f'loo-{n}-binary-auc', features, binary_target[:, None], scoring='roc_auc')
        add(f'loo-{n}-multiclass-f1', features, multiclass_target, scoring='f1_macro',
            weights=positive_weights, class_weight={-7: 0.5, 3: 1.7})
        add(f'loo-{n}-multiclass-top-k', features, multiclass_target, scoring='top_k_accuracy',
            weights=positive_weights, intercept=False, store=False)
        add(f'loo-{n}-multiclass-average-precision', features, multiclass_target,
            scoring='average_precision')
        add(f'loo-{n}-multilabel-accuracy', features, multilabel_target, scoring='accuracy',
            weights=positive_weights, class_weight='balanced')
        zero_weight = positive_weights.copy()
        zero_weight[0] = 0
        add(f'loo-{n}-binary-zero-weight', features, binary_target, scoring='accuracy',
            weights=zero_weight)
    add('loo-callable-binary', X, binary[:, None], scoring=classifier_callable, weights=0.75)
    add('loo-callable-multiclass', X, multiclass, scoring=classifier_callable,
        weights=np.linspace(0.5, 2, len(X)), class_weight={-7: 0.5, 3: 1.7})
    add('loo-callable-multilabel', X, multilabel, scoring=classifier_callable,
        class_weight='balanced')
    add('loo-invalid-scorer', X, binary, scoring='invalid', reject=True)
    add('loo-binary-average-precision', X, binary, scoring='average_precision', reject=True)
    add('loo-unweighted-metric', X, multiclass, scoring='adjusted_rand_score', reject=True)

    X = rng.normal(size=(30, 5))
    binary = np.where(X[:, 0] + X[:, 1] > 0, -7, 3)
    multiclass = np.repeat([42, -7, 3], [9, 12, 9])
    multilabel = np.column_stack([X[:, 0] > 0, X[:, 1] < 0, X[:, 2] > 0]).astype(int)
    weights = rng.uniform(0.1, 2, len(X))
    weights[7] = 0
    add('stratified-binary', X, binary, folds=4, store=False)
    add('stratified-column-accuracy', X, binary[:, None], folds=4, store=False,
        scoring='accuracy', weights=weights, class_weight='balanced')
    add('stratified-multiclass', X, multiclass, folds=3, weights=weights, store=False,
        class_weight={-7: 0.5, 3: 1.7})
    add('shuffled-multiclass', X, multiclass, folds='shuffled', weights=0.75, store=False,
        intercept=False, class_weight='balanced')
    add('materialized-binary', X, binary, folds='time_series', weights=weights, store=False)
    add('kfold-multilabel', X, multilabel, folds=4, weights=weights, store=False,
        class_weight='balanced', scoring='accuracy')
    add('balanced-accuracy', X, binary, folds=3, weights=weights, store=False,
        scoring='balanced_accuracy')
    add('binary-f1', X, (binary == 3).astype(int), folds=3, store=False, scoring='f1')
    add('multiclass-f1', X, multiclass, folds=3, weights=weights, store=False,
        class_weight={-7: 0.5, 3: 1.7}, scoring='f1_macro')
    add('multiclass-recall', X, multiclass, folds='shuffled', store=False, scoring='recall_weighted')
    add('multilabel-jaccard', X, multilabel, folds=3, weights=weights, store=False, scoring='jaccard_samples')
    add('multiclass-matthews', X, multiclass, folds=3, store=False, scoring='matthews_corrcoef')
    add('binary-roc-auc', X, binary, folds=3, weights=weights, store=False, scoring='roc_auc')
    add('binary-average-precision', X, (binary == 3).astype(int), folds='time_series',
        weights=weights, store=False, scoring='average_precision')
    single_class_fold = np.tile([0, 1], len(X) // 2)
    single_class_fold[-7:] = 1
    add('average-precision-single-class-validation', X, single_class_fold, folds='time_series',
        store=False, scoring='average_precision')
    add('multiclass-top-two', X, multiclass, folds=3, weights=weights, store=False, scoring='top_k_accuracy')
    add('weighted-fit-unweighted-rand', X, multiclass, folds=3, weights=weights, store=False,
        scoring='adjusted_rand_score')
    add('fold-callable-binary', X, binary, folds=3, store=False, scoring=classifier_callable,
        weights=weights, class_weight='balanced')
    add('fold-callable-multiclass', X, multiclass, folds='shuffled', store=False,
        scoring=classifier_callable, weights=0.75, class_weight={-7: 0.5, 3: 1.7})
    add('fold-callable-multilabel', X, multilabel, folds=3, store=False, scoring=classifier_callable)
    add('fold-invalid-scorer', X, binary, folds=3, store=False, scoring='invalid', reject=True)
    # The pinned oracle writes back the validated singleton alpha.
    add('fold-zero-alpha', X, binary, alphas=[0.0], folds=3, store=False)
    add('fold-first-tied-alpha', np.zeros_like(X), binary, alphas=(8.0, 0.1, 2.0),
        folds=3, store=False, intercept=False)
    add('fold-stored-results-incompatible', X, binary, folds=3, reject=True)
    add('fold-negative-alpha', X, binary, alphas=(0.1, -1.0), folds=3, store=False, reject=True)
    add('fold-invalid-count', X, binary, folds=1, store=False, reject=True)
    bool_target = X[:, 0] > np.median(X[:, 0])
    bool_weights = np.linspace(0.5, 1.5, len(X))
    add('boolean-loo', X, bool_target, weights=bool_weights, class_weight='balanced')
    add('boolean-folds', X, bool_target[:, None], folds=3, store=False, weights=bool_weights)

    fixture = driver.parent / 'classifier_cv.fixtures'
    lines = []
    for name, bits, X, y, weights, params, _ in cases:
        options = dict(classifier=1, intercept=int(params['fit_intercept']), store=int(params['store_cv_results']))
        if y.dtype == np.bool_:
            options['boolean'] = 1
        arrays = dict(x=X, y=y, alphas=params['alphas'])
        if params['cv'] is not None:
            options['folds'] = params['cv']
        if callable(params['scoring']):
            options['callable'] = 1
        elif params['scoring'] is not None:
            options['scoring'] = params['scoring']
        if params['class_weight'] is not None:
            options['class_weight'] = 'balanced' if params['class_weight'] == 'balanced' else 'explicit'
        if np.ndim(weights):
            arrays['weights'] = weights
        elif weights is not None:
            options['scalar_weight'] = weights
        lines.append(io.case_line(name, bits, options, arrays))
    fixture.write_text('\n'.join(lines) + '\n')
    results = io.parse_results(subprocess.check_output([driver, fixture], text=True))
    assert len(results) == len(cases)
    maximum = {}
    for name, bits, X, y, weights, params, reject in cases:
        actual = results[name]
        oracle_params = params.copy()
        if params['cv'] == 'shuffled':
            oracle_params['cv'] = split.KFold(4, shuffle=True, random_state=41)
        elif params['cv'] == 'time_series':
            oracle_params['cv'] = list(split.TimeSeriesSplit(n_splits=3).split(X))
        model = ridge.RidgeClassifierCV(**oracle_params)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='A column-vector y was passed.*')
            warnings.filterwarnings('ignore', message='The scoring .* does not support sample_weight.*')
            try:
                model.fit(X, y, sample_weight=weights)
            except (ValueError, TypeError) as error:
                prefix = 'ValueError' if isinstance(error, ValueError) else 'TypeError'
                assert reject and actual.get('error', '').startswith(prefix), (name, actual)
                continue
        assert not reject and 'error' not in actual, (name, actual)
        assert actual['features'] == model.n_features_in_
        assert actual['alpha'] == model.alpha_, (name, actual['alpha'], model.alpha_)
        for key, value in (('classes', model.classes_), ('predictions', model.predict(X)),
                           ('score', model.score(X, y))):
            np.testing.assert_array_equal(actual[key], value, err_msg=name)
        assert model.coef_.dtype == X.dtype
        if params['fit_intercept']:
            assert model.intercept_.dtype == X.dtype
        expected = dict(coef=model.coef_, intercept=np.atleast_1d(model.intercept_),
                        decision=model.decision_function(X), best_score=model.best_score_)
        # The native intercept is a length-n_targets array even without an intercept fit.
        expected['intercept'] = np.broadcast_to(expected['intercept'], actual['intercept'].shape)
        if params['store_cv_results']:
            assert actual['cv_ndim'] == model.cv_results_.ndim
            assert tuple(actual[f'cv_dim{i}'] for i in range(model.cv_results_.ndim)) == model.cv_results_.shape
            assert model.cv_results_.dtype == X.dtype
            expected['cv_results'] = model.cv_results_.ravel()
        else:
            assert 'cv_results' not in actual
        tol = 2e-10 if bits == 64 else 4e-6
        for key, value in expected.items():
            error = io.close(actual[key], value, tol, tol, f'{name}.{key}')
            maximum[key] = max(maximum.get(key, 0), error)
    rejected = sum(case[-1] for case in cases)
    print(f'PASS: {len(cases)-rejected} dense RidgeClassifierCV fits, {rejected} rejections')
    print('Classifier maximum absolute errors', maximum)


if __name__ == '__main__':
    compare(Path(sys.argv[1]).resolve())
