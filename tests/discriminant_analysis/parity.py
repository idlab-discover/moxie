"""Differential parity against the pinned scikit-learn source.

Python only generates fixtures from the pinned oracle (tests/oracle.py); the
compiled native runner (tests/parity_runner.mojo, built from the verified
assembly) fits every case in Mojo and compares. Environment:
MOXIE_PARITY_SEEDS (default "0,1,2") selects the random dataset seeds.
"""
from collections import defaultdict
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn import config_context
from sklearn.base import BaseEstimator
from sklearn.datasets import make_blobs
from sklearn.exceptions import UnsetMetadataPassedError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import load, load_target_encoder, ROOT, REVISION, _module
from named_input_parity import check_numeric_array_targets, check_named_input

ORACLE = load()
DA = ORACLE['da']
SEEDS = [int(s) for s in os.environ.get('MOXIE_PARITY_SEEDS', '0,1,2').split(',')]
# Norm-wise tolerances relative to each compared array's largest magnitude.
# Float64: both sides compute in double precision with backward-stable
# factorizations (Jacobi vs LAPACK); 1e-10 covers the conditioning of these
# datasets. Float32: sklearn computes several paths in single precision while
# the native port accumulates in Float64 and rounds at the end, so the
# difference is dominated by sklearn's float32 rounding (~1e-6 relative),
# amplified by conditioning; 5e-4 is used.
TOLERANCE = {np.float64: 1e-10, np.float32: 5e-4}


def enc(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        return f'{a.shape[0]}:-1:' + ','.join(repr(float(x)) for x in a)
    return f'{a.shape[0]}:{a.shape[1]}:' + ','.join(repr(float(x)) for x in a.ravel())


def enc_labels(labels):
    return ','.join(str(x) for x in labels)


class StandardizedLedoitWolf:
    """sklearn test helper (test_lda_ledoitwolf): Ledoit-Wolf on standardized data."""

    def fit(self, X):
        sc = ORACLE['data'].StandardScaler()
        X_sc = sc.fit_transform(X)
        s = ORACLE['shrunk'].ledoit_wolf(X_sc)[0]
        self.covariance_ = sc.scale_[:, np.newaxis] * s * sc.scale_[np.newaxis, :]
        return self


class DiagonalCovariance:
    """User-defined estimator: diagonal of the biased variance."""

    def fit(self, X):
        self.covariance_ = np.diag(np.var(X, axis=0))
        return self


def covariance_estimator(kind):
    if kind == 'none':
        return None
    if kind.startswith('shrunk:'):
        return ORACLE['shrunk'].ShrunkCovariance(shrinkage=float(kind.split(':')[1]), store_precision=False)
    if kind == 'lw':
        return ORACLE['shrunk'].LedoitWolf(store_precision=False)
    if kind == 'oas':
        return ORACLE['shrunk'].OAS(store_precision=False)
    if kind == 'stdlw':
        return StandardizedLedoitWolf()
    if kind == 'diag':
        return DiagonalCovariance()
    if kind == 'empirical':
        return ORACLE['empirical'].EmpiricalCovariance(store_precision=False)
    raise ValueError(kind)


def sign_aligned_columns(values):
    """Number of leading columns whose values are well separated (bases comparable)."""
    values = np.asarray(values, dtype=np.float64)
    scale = max(np.max(np.abs(values)) if values.size else 0.0, 1e-300)
    count = 0
    for i, v in enumerate(values):
        gaps = [abs(v - w) for j, w in enumerate(values) if j != i]
        if abs(v) <= 1e-9 * scale or (gaps and min(gaps) <= 1e-6 * scale):
            break
        count += 1
    return count


CASES = []


def add_case(estimator, name, X, y, T, dtype, labels='int', expect_extra='', **params):
    X = np.asarray(X, dtype=dtype)
    T = np.asarray(T, dtype=dtype)
    y = np.asarray(y)
    if labels == 'str':
        y = np.array([f'c{v}' for v in y])
    cov_kind = params.pop('covariance_estimator', 'none')
    kwargs = dict(params)
    if cov_kind != 'none':
        kwargs['covariance_estimator'] = covariance_estimator(cov_kind)
    cls = DA.LinearDiscriminantAnalysis if estimator == 'lda' else DA.QuadraticDiscriminantAnalysis
    lines = [f'case {len(CASES)}:{name}', f'est {estimator}', f'dtype {np.dtype(dtype).itemsize * 8}',
             f'labels {labels}', f'tol_check {TOLERANCE[dtype]!r}', f'cov {cov_kind}']
    for key in ['solver', 'shrinkage', 'priors', 'n_components', 'store_covariance', 'tol', 'reg_param']:
        if key in params:
            value = params[key]
            if value is None:
                text = 'none'
            elif isinstance(value, (list, tuple, np.ndarray)):
                text = ','.join(repr(float(v)) for v in value)
            elif isinstance(value, bool):
                text = str(int(value))
            else:
                text = str(value)
            lines.append(f'param {key} {text}')
    lines += [f'X {enc(X)}', f'y {enc_labels(y)}', f'T {enc(T)}']
    model = cls(**kwargs)
    try:
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter('always')
            model.fit(X, y)
    except Exception as exc:  # the reference rejected this configuration
        kind = type(exc).__name__
        kind = {'InvalidParameterError': 'ValueError'}.get(kind, kind)
        lines.append(f'error {kind}{expect_extra}')
        CASES.append('\n'.join(lines) + '\nend')
        return
    if estimator == 'lda':
        lines.append(f'fit_warning_count {len(fit_warnings)}')
        for i, warning in enumerate(fit_warnings):
            lines.append(f'fit_warning_{i} {warning.category.__name__}: {warning.message}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lines.append(f'classes {enc_labels(model.classes_)}')
        lines.append(f'means_ {enc(model.means_)}')
        lines.append(f'priors_ {enc(model.priors_)}')
        lines.append(f'decision {enc(model.decision_function(T))}')
        lines.append(f'proba {enc(model.predict_proba(T))}')
        lines.append(f'log_proba {enc(model.predict_log_proba(T))}')
        lines.append(f'predict {enc_labels(model.predict(T))}')
        lines.append(f'score {model.score(X, y)!r}')
        if estimator == 'lda':
            lines.append(f'coef_ {enc(model.coef_)}')
            lines.append(f'intercept_ {enc(model.intercept_)}')
            for attr in ['covariance_', 'explained_variance_ratio_', 'xbar_']:
                lines.append(f'{attr} {enc(getattr(model, attr)) if hasattr(model, attr) else "absent"}')
            lines.append(f'feature_names {len(model.get_feature_names_out())}')
            if hasattr(model, 'scalings_'):
                if params.get('solver', 'svd') == 'eigen':
                    evals = np.linalg.eigvals(np.linalg.solve(model.covariance_, _between(model, X, y, kwargs))).real
                    comparable = sign_aligned_columns(np.sort(evals)[::-1])
                else:
                    comparable = model.scalings_.shape[1]
                lines.append(f'scalings_ {enc(model.scalings_)}')
                lines.append(f'comparable {comparable}')
                lines.append(f'transform {enc(model.transform(T))}')
            else:
                lines += ['scalings_ absent', 'transform absent']
        else:
            lines.append(f'n_scalings {len(model.scalings_)}')
            for k, (s, r) in enumerate(zip(model.scalings_, model.rotations_)):
                lines.append(f'q_scaling_{k} {enc(s)}')
                lines.append(f'q_rotation_{k} {enc(r)}')
                lines.append(f'q_comparable_{k} {sign_aligned_columns(s)}')
            if hasattr(model, 'covariance_'):
                for k, c in enumerate(model.covariance_):
                    lines.append(f'q_covariance_{k} {enc(c)}')
            else:
                lines.append('q_covariance absent')
    CASES.append('\n'.join(lines) + '\nend')


def _between(model, X, y, kwargs):
    """Between-class scatter St - Sw as used by the eigen solver (for eigenvalue gaps)."""
    St = DA._cov(np.asarray(X, dtype=np.float64), kwargs.get('shrinkage'), kwargs.get('covariance_estimator'))
    return St - model.covariance_


def toy():
    X = np.array([[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1]])
    y = np.array([1, 1, 1, 2, 2, 2])
    y3 = np.array([1, 1, 2, 2, 3, 3])
    X1 = np.array([[-2], [-1], [-1], [1], [1], [2]])
    X6 = np.array([[0, 0], [-2, -2], [-2, -1], [-1, -1], [-1, -2], [1, 3], [1, 2], [2, 1], [2, 2]])
    y6 = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2])
    y7 = np.array([1, 2, 3, 2, 3, 1, 2, 3, 1])
    X7 = np.array([[-3], [-2], [-1], [-1], [0], [1], [1], [2], [3]])
    X2 = np.array([[-3, 0], [-2, 0], [-1, 0], [-1, 0], [0, 0], [1, 0], [1, 0], [2, 0], [3, 0]])
    y4 = np.array([1, 1, 1, 1, 1, 1, 1, 1, 2])
    return X, y, y3, X1, X6, y6, y7, X7, X2, y4


def composition_features(n):
    """Mirror the deterministic feature generator in composition.mojo."""
    i, j = np.ogrid[:n, :4]
    return ((i % 3) * (j % 2 + 1) * 1.5 + j * 10.0
            + (np.sin((i * 31 + j * 17) * 12.9898) + 0.5 * np.cos((i * 7 + j) * 3.1)) * (j + 1))


def check_pipeline_projection(output, *, routed=False, nested=False, runtime_output=False):
    """Compare projection values and component names with pinned pandas output."""
    columns = {}
    projections = {}
    prefix = 'routed_projection' if routed else 'projection'
    if nested:
        prefix = 'nested_copy_projection'
    if runtime_output:
        prefix = 'nested_runtime_projection' if nested else 'runtime_projection'
    if routed and nested:
        prefix = 'nested_weighted_output_projection'
    for line in output.splitlines():
        if line.startswith(f'{prefix}_column '):
            _, dtype, split, name = line.split()
            columns.setdefault((dtype, split), []).append(name)
        elif line.startswith(f'{prefix} '):
            _, dtype, split, *values = line.split()
            projections.setdefault((dtype, split), []).append([float(v) for v in values])
    assert set(projections) == {(dtype, split) for dtype in ('float32', 'float64')
                               for split in ('train', 'query')}
    assert set(columns) == set(projections)

    X = composition_features(52)
    y = np.arange(45) % 3
    errors = {}
    # sklearn's Float32 scaler and SVD round earlier than the native solver.
    for dtype, tolerance in [(np.float64, 1e-10), (np.float32, 2e-5)]:
        features = X.astype(dtype)
        scaler = ORACLE['data'].StandardScaler()
        make_pipeline = ORACLE['pipeline'].make_pipeline
        lda = DA.LinearDiscriminantAnalysis(n_components=2)
        if nested:
            inner = ORACLE['data'].StandardScaler()
            pipe = make_pipeline(scaler, make_pipeline(inner, lda))
        else:
            pipe = make_pipeline(scaler, lda)
        pipe.set_output(transform='pandas')
        if routed:
            weights = (1 + np.arange(45) % 7).astype(dtype)
            with config_context(enable_metadata_routing=True):
                if nested:
                    scaler.set_fit_request(sample_weight='outer_weight')
                    inner.set_fit_request(sample_weight='inner_weight')
                    inner_weights = (1 + (np.arange(45) + 3) % 7).astype(dtype)
                    train = pipe.fit_transform(
                        features[:45], y, outer_weight=weights, inner_weight=inner_weights)
                else:
                    scaler.set_fit_request(sample_weight='training_weight')
                    train = pipe.fit_transform(features[:45], y, training_weight=weights)
        elif nested and not runtime_output:
            pipe.fit(features[:45], y)
            train = pipe.transform(features[:45])
        else:
            train = pipe.fit_transform(features[:45], y)
        if routed or runtime_output:
            query = pipe.transform(features[45:])
        elif nested:
            with config_context(enable_metadata_routing=True):
                scaler.set_transform_request(copy='outer_copy')
                inner.set_transform_request(copy='inner_copy')
                query = pipe.transform(features[45:], outer_copy=True, inner_copy=False)
        else:
            with config_context(enable_metadata_routing=True):
                scaler.set_transform_request(copy='scaler_copy')
                # sklearn permits in-place scaling. Preserve the original query for this check.
                query = pipe.transform(features[45:].copy(), scaler_copy=False)
        actual_train = np.asarray(projections[dtype.__name__, 'train'])
        signs = np.where(np.sum(actual_train * train.to_numpy(), axis=0) < 0, -1, 1)
        for split, frame in [('train', train), ('query', query)]:
            assert columns[dtype.__name__, split] == frame.columns.tolist()
            expected = frame.to_numpy()
            assert expected.dtype == dtype
            actual = np.asarray(projections[dtype.__name__, split]) * signs
            np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance,
                                       err_msg=f'{dtype.__name__} {split} projection')
            errors[f'{dtype.__name__}/{split}'] = float(np.max(np.abs(actual - expected)))
    mode = ('runtime output selection' if runtime_output else
            'routed fit weights' if routed else 'routed query copy')
    steps = 'scaler → scaler → LDA' if nested else 'scaler → LDA'
    print(f'PASS: pinned sklearn {steps} projection ({mode}), four comparisons (max errors {errors})')


def check_pipeline_routed_fit(output):
    probabilities = defaultdict(list)
    means = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('routed_fit '):
            _, dtype, kind, *values = line.split()
            probabilities[dtype, kind].append([float(value) for value in values])
        elif line.startswith('routed_fit_mean '):
            _, dtype, kind, mean = line.split()
            means[dtype, kind].append(float(mean))
    models = {'lda': DA.LinearDiscriminantAnalysis, 'qda': DA.QuadraticDiscriminantAnalysis}
    dtypes = (np.float32, np.float64)
    assert set(probabilities) == {(dtype.__name__, kind) for dtype in dtypes for kind in models}
    assert set(means) == set(probabilities)

    for dtype in dtypes:
        X = composition_features(52).astype(dtype)
        y = np.arange(45) % 3
        weights = (1 + np.arange(45) % 7).astype(dtype)
        for kind, model in models.items():
            scaler = ORACLE['data'].StandardScaler()
            pipe = ORACLE['pipeline'].make_pipeline(scaler, model())
            with config_context(enable_metadata_routing=True):
                with np.testing.assert_raises(UnsetMetadataPassedError):
                    pipe.fit(X[:45], y, sample_weight=weights)
                scaler.set_fit_request(sample_weight=False)
                with np.testing.assert_raises_regex(TypeError, 'unexpected argument'):
                    pipe.fit(X[:45], y, sample_weight=weights)
                scaler.set_fit_request(sample_weight=True)
                pipe.fit(X[:45], y, sample_weight=weights)
                standard = pipe.predict_proba(X[45:])
                scaler.set_fit_request(sample_weight='training_weight')
                pipe.fit(X[:45], y, training_weight=weights)
                expected = pipe.predict_proba(X[45:])
            np.testing.assert_array_equal(expected, standard)
            # Float32 scaling and solver rounding can shift held-out probabilities.
            tolerance = 2e-5 if dtype == np.float32 else 1e-10
            np.testing.assert_allclose(means[dtype.__name__, kind], scaler.mean_,
                                       atol=1e-12, rtol=1e-12,
                                       err_msg=f'{dtype.__name__} {kind} weighted means')
            np.testing.assert_allclose(probabilities[dtype.__name__, kind], expected,
                                       atol=tolerance, rtol=tolerance,
                                       err_msg=f'{dtype.__name__} {kind} routed fit')
    print('PASS: pinned sklearn scaler → LDA/QDA fit weight routing, four comparisons')


def check_mutable_prefix_output(output):
    """Compare routed projections through a fitted FrozenEstimator prefix."""
    paths = ('sklearn/cross_decomposition/_pls.py', 'sklearn/frozen/_frozen.py')
    assert not subprocess.check_output(
        ['git', '-C', str(ROOT / '../scikit-learn'), 'status', '--porcelain', '--', *paths],
        text=True,
    )
    pls = _module('sklearn.cross_decomposition._da_pinned_pls', paths[0]).PLSRegression
    frozen = _module('sklearn.frozen._da_pinned_frozen', paths[1]).FrozenEstimator
    projections = defaultdict(list)
    projection_methods = (
        'mutable_prefix_output', 'mutable_prefix_table',
        'first_mutable_prefix_output', 'first_mutable_prefix_table',
        'first_inplace_output', 'first_inplace_table',
    )
    for line in output.splitlines():
        method, _, record = line.partition(' ')
        if method in (*projection_methods, 'first_inplace_query'):
            dtype, copy, value = record.split()
            projections[method, dtype, int(copy)].append(float(value))
    assert set(projections) == {
        (method, dtype, copy)
        for method in (*projection_methods, 'first_inplace_query')
        for dtype in ('float32', 'float64')
        for copy in (0, 1)
    }
    with config_context(enable_metadata_routing=True):
        # Float32 scaling rounds before the Float64 PLS and LDA projections.
        for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-10)):
            X = composition_features(52).astype(dtype)
            train, query = X[:45], X[45:].copy()
            middle = pls(1, scale=False).fit(train, train[:, 0]).set_transform_request(copy='pls_copy')
            outer = ORACLE['data'].StandardScaler().set_transform_request(copy='scale_copy')
            lda = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
            tail = ORACLE['pipeline'].make_pipeline(frozen(middle), lda)
            pipe = ORACLE['pipeline'].make_pipeline(outer, tail).fit(train, np.arange(45) % 3)
            for copy in (False, True):
                table = pipe.transform(query, scale_copy=True, pls_copy=copy)
                assert table.columns.tolist() == ['lineardiscriminantanalysis0']
                expected = table.to_numpy().ravel()
                first_query = query.copy()
                first_table = tail.transform(first_query, pls_copy=copy)
                assert first_table.columns.tolist() == table.columns.tolist()
                expected_first = first_table.to_numpy().ravel()
                for method in projection_methods:
                    actual = np.asarray(projections[method, dtype.__name__, int(copy)])
                    reference = expected_first if method.startswith('first_') else expected
                    # The sign of the single LDA singular vector can differ across solvers.
                    if np.dot(actual, reference) < 0:
                        actual = -actual
                    np.testing.assert_allclose(actual, reference, rtol=tolerance, atol=tolerance,
                                               err_msg=f'{method} {dtype.__name__} copy={copy}')
                actual_query = np.asarray(projections['first_inplace_query', dtype.__name__, int(copy)])
                np.testing.assert_allclose(actual_query.reshape(query.shape), first_query,
                                           rtol=tolerance, atol=tolerance)
                assert np.array_equal(first_query, query) == copy
                np.testing.assert_array_equal(query, X[45:])
    print('PASS: pinned sklearn frozen PLS → LDA copy routing, 24 projection and 4 query comparisons')
    check_union_lda_projection(output, pls, frozen)
    check_union_lda_training(output, pls, frozen)
    check_training_copy_output(output, frozen)
    check_frozen_pls_training(output, pls, frozen)


def check_frozen_pls_training(output, pls, frozen):
    """Compare training with the frozen prefix's numeric target supplied only at prefit."""
    projections = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('frozen_pls_training '):
            _, dtype, flag, *values = line.split()
            projections[dtype, int(flag)].append([float(value) for value in values])
    assert set(projections) == {
        (dtype, flag) for dtype in ('float32', 'float64') for flag in (-1, 0, 1)
    }
    with config_context(enable_metadata_routing=True):
        # The Float32 fixture rounds before PLS promotes its projection to Float64.
        for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-10)):
            train = composition_features(45).astype(dtype)
            y = np.arange(len(train)) % 3
            prefix = pls(1, scale=False).fit(train, train[:, 0])
            prefix.set_transform_request(copy='pls_copy')
            lda = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
            pipe = ORACLE['pipeline'].make_pipeline(frozen(prefix), lda)
            for flag in (-1, 0, 1):
                metadata = {} if flag < 0 else {'pls_copy': bool(flag)}
                fitted = pipe.fit(train.copy(), y, **metadata)
                separate = fitted.transform(train.copy()).to_numpy().ravel()
                table = pipe.fit_transform(train.copy(), y, **metadata)
                assert table.columns.tolist() == ['lineardiscriminantanalysis0']
                reference = table.to_numpy().ravel()
                actual = np.asarray(projections[dtype.__name__, flag])
                assert actual.shape == (len(train), 5)
                for method, values, expected in zip(
                    ('fit then transform', 'fit_transform', 'table', 'dense output', 'table output'),
                    actual.T, (separate, reference, reference, reference, reference),
                ):
                    # A different SVD implementation may choose the opposite component sign.
                    if np.dot(values, expected) < 0:
                        values = -values
                    np.testing.assert_allclose(
                        values, expected, rtol=tolerance, atol=tolerance,
                        err_msg=f'{method}, {dtype.__name__}, copy flag={flag}',
                    )
    print('PASS: pinned sklearn frozen PLS → LDA, 30 training comparisons')


def check_training_copy_output(output, frozen):
    """Compare nested copy routing in native training projections against sklearn."""
    projections = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('training_copy_output '):
            _, dtype, copy, *values = line.split()
            projections[dtype, int(copy)].append([float(value) for value in values])
    assert set(projections) == {
        (dtype, copy) for dtype in ('float32', 'float64') for copy in (0, 1)
    }
    with config_context(enable_metadata_routing=True):
        # Scale the tolerance by the projection norm so near-zero scores
        # allow Float32 rounding from scaling and factorization.
        for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-10)):
            train = composition_features(45).astype(dtype)
            scaler = ORACLE['data'].StandardScaler
            first = scaler(with_std=False).fit(train).set_transform_request(copy='center_copy')
            second = scaler(with_mean=False).fit(first.transform(train)).set_transform_request(copy='scale_copy')
            lda = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
            tail = ORACLE['pipeline'].make_pipeline(frozen(second), lda)
            pipe = ORACLE['pipeline'].make_pipeline(frozen(first), tail)
            for copy in (False, True):
                # sklearn may mutate the supplied input. Native training borrows it.
                expected = pipe.fit_transform(
                    train.copy(), np.arange(45) % 3, center_copy=not copy, scale_copy=copy,
                )
                assert expected.columns.tolist() == ['lineardiscriminantanalysis0']
                reference = expected.to_numpy().ravel()
                actual = np.asarray(projections[dtype.__name__, int(copy)])
                assert actual.shape == (len(train), 3)
                for method, values in zip(('table', 'dense output', 'table output'), actual.T):
                    if np.dot(values, reference) < 0:
                        values = -values
                    np.testing.assert_allclose(
                        values, reference, rtol=0, atol=tolerance * np.max(np.abs(reference)),
                        err_msg=f'{method}, {dtype.__name__}, scale_copy={copy}',
                    )
    print('PASS: pinned sklearn nested frozen prefixes → LDA, 12 training output comparisons')


def check_grouped_training(output):
    """Compare grouped TargetEncoder–LDA training and inference projections."""
    encoder = load_target_encoder()
    X = np.tile(['a', 'b', 'c'], 6).reshape(-1, 1)
    y = np.array([
        'no', 'yes', 'no', 'no', 'yes', 'yes', 'no', 'yes', 'yes',
        'yes', 'yes', 'no', 'no', 'no', 'yes', 'no', 'yes', 'no',
    ])
    groups = np.repeat(np.arange(6).astype(str), 3)
    results = defaultdict(list)
    for line in output.splitlines():
        kind, _, record = line.partition(' ')
        if kind == 'grouped_training':
            method, value = record.split()
            results[method].append(float(value))
    assert set(results) == {
        'training', 'inference', 'nested_training', 'nested_inference',
        'terminal_training', 'terminal_inference', 'terminal_fit_inference',
        'terminal_table', 'terminal_selected_dense', 'terminal_selected_table',
    }
    with config_context(enable_metadata_routing=True):
        cv = ORACLE['split'].GroupKFold(3).set_split_request(groups=True)
        pipeline = ORACLE['pipeline'].make_pipeline
        direct = pipeline(encoder(cv=cv, smooth=1.0), DA.LinearDiscriminantAnalysis(n_components=1))
        nested = pipeline(direct, DA.LinearDiscriminantAnalysis(n_components=1))
        terminal = pipeline('passthrough', direct)
        for prefix, pipe in (('', direct), ('nested_', nested), ('terminal_', terminal)):
            training = pipe.fit_transform(X, y, groups=groups).ravel()
            inference = pipe.transform(X).ravel()
            assert not np.allclose(training, inference)
            # Use one SVD sign for both projections from the same training fit.
            sign = -1 if np.dot(results[prefix + 'training'], training) < 0 else 1
            for method, expected in (('training', training), ('inference', inference)):
                np.testing.assert_allclose(
                    sign * np.asarray(results[prefix + method]), expected, rtol=0, atol=1e-10,
                    err_msg=prefix + method,
                )
        training_table = terminal.set_output(transform='pandas').fit_transform(X, y, groups=groups)
        assert training_table.columns.tolist() == ['lineardiscriminantanalysis0']
        expected = training_table.to_numpy().ravel()
        sign = -1 if np.dot(results['terminal_training'], expected) < 0 else 1
        for method in ('terminal_table', 'terminal_selected_dense', 'terminal_selected_table'):
            np.testing.assert_allclose(
                sign * np.asarray(results[method]), expected, rtol=0, atol=1e-10,
                err_msg=method,
            )
        terminal.set_output(transform='default')
        terminal.fit(X, y, groups=groups)
        fit_inference = terminal.transform(X).ravel()
        sign = -1 if np.dot(results['terminal_fit_inference'], fit_inference) < 0 else 1
        np.testing.assert_allclose(
            sign * np.asarray(results['terminal_fit_inference']), fit_inference, rtol=0, atol=1e-10,
            err_msg='terminal_fit_inference',
        )
    print('PASS: pinned sklearn grouped LDA projections, including nested-final output modes')


class _TrainingCopyProbe(BaseEstimator):
    """Mirror the native copy probe with an observable value for each flag."""

    def fit(self, X, y=None):
        return self

    def transform(self, X, copy=None):
        output = np.array(X, copy=True)
        if copy is not None:
            output.flat[1] = 10.0 if copy else -10.0
        return output

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

    def set_output(self, *, transform=None):
        return self


def check_grouped_column_training(output):
    """Compare native grouped mixed-table training to a pinned sklearn pipeline."""
    import pandas as pd

    columns_type = _module(
        'sklearn.compose._da_pinned_columns', 'sklearn/compose/_column_transformer.py',
    ).ColumnTransformer
    encoder = load_target_encoder()
    train = pd.DataFrame({
        'signal': [1., 4., 2., 3., 9., 4., 2., 5., 3., 7., 4., 2., 6., 3., 9., 2., 4., 3.],
        'category': np.tile(['a', 'b', 'c'], 6),
    })
    query = pd.DataFrame({'signal': [3., 7., 2.], 'category': ['new', 'b', 'a']})
    y = np.array([
        'no', 'yes', 'no', 'no', 'yes', 'yes', 'no', 'yes', 'yes',
        'yes', 'yes', 'no', 'no', 'no', 'yes', 'no', 'yes', 'no',
    ])
    groups = np.repeat(np.arange(6).astype(str), 3)
    results = defaultdict(list)
    for line in output.splitlines():
        if not line.startswith('PASS:'):
            method, value = line.split()
            results[method].append(float(value))
    with config_context(enable_metadata_routing=True):
        cv = ORACLE['split'].GroupKFold(3).set_split_request(groups=True)
        columns = columns_type([
            ('scaled', ORACLE['data'].StandardScaler().set_fit_request(sample_weight='signal_weight'), ['signal']),
            ('encoded', encoder(cv=cv, smooth=1.0), ['category']),
        ])
        lda = DA.LinearDiscriminantAnalysis(n_components=1)
        pipe = ORACLE['pipeline'].make_pipeline(columns, lda)
        pipe.fit(train, y, groups=groups)
        fit_query = pipe.transform(query).ravel()
        training = pipe.fit_transform(train, y, groups=groups).ravel()
        train_inference = pipe.transform(train).ravel()
        assert not np.allclose(training, train_inference)
        assert lda.classes_.tolist() == ['no', 'yes']
        assert columns.get_feature_names_out().tolist() == ['scaled__signal', 'encoded__category']
        query_projection = pipe.transform(query).ravel()
        labeled = pipe.set_output(transform='pandas').fit_transform(train, y, groups=groups)
        assert labeled.columns.tolist() == ['lineardiscriminantanalysis0']
        labeled_values = labeled.to_numpy().ravel()
        pipe.set_output(transform='default')
        weights = 1. + np.arange(len(y)) % 7
        signal_weights = 1. + np.arange(len(y)) % 5
        scaler = ORACLE['data'].StandardScaler().set_fit_request(sample_weight='training_weight')
        weighted = ORACLE['pipeline'].make_pipeline(
            columns, ORACLE['pipeline'].make_pipeline(scaler, DA.LinearDiscriminantAnalysis(n_components=1)),
        )
        weighted.fit(train, y, groups=groups, training_weight=weights, signal_weight=signal_weights)
        weighted_fit_query = weighted.transform(query).ravel()
        weighted_training = weighted.fit_transform(
            train, y, groups=groups, training_weight=weights, signal_weight=signal_weights,
        ).ravel()
        weighted_mean = scaler.mean_
        weighted_labeled = weighted.set_output(transform='pandas').fit_transform(
            train, y, groups=groups, training_weight=weights, signal_weight=signal_weights,
        )
        assert weighted_labeled.columns.tolist() == labeled.columns.tolist()
        frozen = _module('sklearn.frozen._da_pinned_frozen', 'sklearn/frozen/_frozen.py').FrozenEstimator
        scaler_type = ORACLE['data'].StandardScaler
        pipeline = ORACLE['pipeline'].make_pipeline
        prefit = np.array([[2.], [8.], [5.]])
        center = scaler_type(with_std=False).fit(
            pd.DataFrame(prefit, columns=['signal']),
        ).set_transform_request(copy='column_copy')
        scale = scaler_type(with_mean=False).fit(
            np.column_stack((prefit, np.arange(len(prefit)))),
        ).set_transform_request(copy='prefix_copy')
        copy_columns = columns_type([
            ('scaled', pipeline(
                frozen(center), scaler_type(with_mean=False).set_fit_request(sample_weight='signal_weight'),
            ), ['signal']),
            ('encoded', encoder(cv=cv, smooth=1.0), ['category']),
        ])
        with_copy = pipeline(
            copy_columns,
            pipeline(
                scaler_type().set_fit_request(sample_weight='training_weight'),
                pipeline(frozen(scale), DA.LinearDiscriminantAnalysis(n_components=1)),
            ),
        )
        metadata = dict(groups=groups, signal_weight=signal_weights, training_weight=weights)
        with_copy.fit(train.copy(), y, **metadata, column_copy=False, prefix_copy=True)
        copy_fit_query = with_copy.transform(query).ravel()
        copy_training = with_copy.fit_transform(
            train.copy(), y, **metadata, column_copy=True, prefix_copy=False,
        ).ravel()

        observed_columns = columns_type([
            ('scaled', pipeline(
                scaler_type(with_mean=False).set_fit_request(sample_weight='signal_weight'),
                _TrainingCopyProbe().set_transform_request(copy='column_copy'),
                # Route the probe through sklearn's intermediate fit/transform path.
                'passthrough',
            ), ['signal']),
            ('encoded', encoder(cv=cv, smooth=1.0), ['category']),
        ])
        observed = pipeline(
            'passthrough',
            pipeline(observed_columns, pipeline(
                scaler_type().set_fit_request(sample_weight='training_weight'),
                pipeline(_TrainingCopyProbe().set_transform_request(copy='prefix_copy'),
                         DA.LinearDiscriminantAnalysis(n_components=1)),
            )),
        )
        projected = {}
        for flag in (False, True):
            params = dict(metadata, column_copy=flag, prefix_copy=not flag)
            key = int(flag)
            dense = observed.set_output(transform='default').fit_transform(train, y, **params)
            labeled_copy = observed.set_output(transform='pandas').fit_transform(train, y, **params)
            assert labeled_copy.columns.tolist() == ['lineardiscriminantanalysis0']
            assert labeled_copy.dtypes.tolist() == [np.dtype('float64')]
            projected[f'copy_labeled_{key}'] = labeled_copy.to_numpy().ravel()
            projected[f'copy_selected_dense_{key}'] = dense.ravel()
            projected[f'copy_selected_table_{key}'] = labeled_copy.to_numpy().ravel()

    expected = {
        **projected,
        'training': training, 'train_inference': train_inference,
        'query': query_projection, 'fit_query': fit_query,
        'labeled': labeled_values, 'selected_dense': training, 'selected_table': labeled_values,
        'weighted_fit_query': weighted_fit_query, 'weighted_training': weighted_training,
        'weighted_mean': weighted_mean,
        'weighted_labeled': weighted_labeled.to_numpy().ravel(),
        'weighted_selected_dense': weighted_training,
        'weighted_selected_table': weighted_labeled.to_numpy().ravel(),
        'copy_fit_query': copy_fit_query, 'copy_training': copy_training,
    }
    assert results.keys() == expected.keys()
    sign = -1 if np.dot(results['training'], training) < 0 else 1
    weighted_sign = -1 if np.dot(results['weighted_training'], weighted_training) < 0 else 1
    copy_sign = -1 if np.dot(results['copy_training'], copy_training) < 0 else 1
    for method, values in expected.items():
        if method in projected:
            # The flag changes the training data, so each fit has its own SVD sign.
            key = method.rsplit('_', 1)[1]
            dense_key = f'copy_selected_dense_{key}'
            factor = -1 if np.dot(results[dense_key], projected[dense_key]) < 0 else 1
        elif method.startswith('copy_'):
            factor = copy_sign
        elif method.startswith('weighted_') and method != 'weighted_mean':
            factor = weighted_sign
        else:
            factor = 1 if method == 'weighted_mean' else sign
        # Allow different double-precision reduction/factorization roundoff.
        np.testing.assert_allclose(
            factor * np.asarray(results[method]), values, rtol=0, atol=1e-10, err_msg=method,
        )
    print(f'PASS: pinned sklearn mixed-column LDA projections ({sum(map(len, expected.values()))} values)')


def check_training_metadata(output):
    """Compare LDA training output with weights and copy flags in one call."""
    path = 'sklearn/frozen/_frozen.py'
    assert not subprocess.check_output(
        ['git', '-C', str(ROOT / '../scikit-learn'), 'status', '--porcelain', '--', path],
        text=True,
    )
    frozen = _module('sklearn.frozen._da_pinned_frozen', path).FrozenEstimator
    results = defaultdict(list)
    for line in output.splitlines():
        kind, _, record = line.partition(' ')
        if kind in ('mean', 'projection'):
            dtype, copy, *values = record.split()
            results[kind, dtype, int(copy)].append([float(value) for value in values])
    assert set(results) == {
        (kind, dtype, copy) for kind in ('mean', 'projection')
        for dtype in ('float32', 'float64') for copy in (0, 1)
    }
    with config_context(enable_metadata_routing=True):
        for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-10)):
            train, prefit = np.split(composition_features(90).astype(dtype), 2)
            y = np.arange(len(train)) % 3
            weights = (1 + np.arange(len(train)) % 7).astype(dtype)
            scaler = ORACLE['data'].StandardScaler
            center = scaler(with_std=False).fit(prefit).set_transform_request(copy='center_copy')
            scale = scaler(with_mean=False).fit(prefit).set_transform_request(copy='scale_copy')
            weighted = scaler().set_fit_request(sample_weight='training_weight')
            lda = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
            pipeline = ORACLE['pipeline'].make_pipeline
            pipe = pipeline(frozen(center), pipeline(weighted, pipeline(frozen(scale), lda)))
            for copy in (False, True):
                expected = pipe.fit_transform(
                    train.copy(), y, center_copy=copy, scale_copy=not copy, training_weight=weights,
                )
                assert expected.columns.tolist() == ['lineardiscriminantanalysis0']
                reference = expected.to_numpy().ravel()
                actual = np.asarray(results['projection', dtype.__name__, int(copy)])
                assert actual.shape == (len(train), 3)
                # The SVD projection may flip sign. Scaling rounds in Float32.
                for values in actual.T:
                    if np.dot(values, reference) < 0:
                        values = -values
                    np.testing.assert_allclose(
                        values, reference, rtol=0, atol=tolerance * np.max(np.abs(reference)),
                    )
                mean = np.asarray(results['mean', dtype.__name__, int(copy)]).ravel()
                np.testing.assert_allclose(mean, weighted.mean_, atol=1e-12, rtol=1e-12)
    print('PASS: pinned sklearn joint fit weights and copy flags, 12 projections and 4 scaler means')
    check_pipeline_prefix_training_metadata(output, frozen)


def check_pipeline_prefix_training_metadata(output, frozen):
    """Check a routed supervised pipeline used as the first transformation."""
    results = defaultdict(list)
    for line in output.splitlines():
        kind, _, record = line.partition(' ')
        if kind in ('prefix_mean', 'prefix_projection'):
            dtype, *values = record.split()
            results[kind, dtype].append([float(value) for value in values])
    assert set(results) == {
        (kind, dtype) for kind in ('prefix_mean', 'prefix_projection')
        for dtype in ('float32', 'float64')
    }
    scaler = ORACLE['data'].StandardScaler
    pipeline = ORACLE['pipeline'].make_pipeline
    with config_context(enable_metadata_routing=True):
        for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-10)):
            train, prefit = np.split(composition_features(90).astype(dtype), 2)
            y = np.arange(len(train)) % 3
            weights = (1 + np.arange(len(train)) % 7).astype(dtype)
            center = scaler(with_std=False).fit(prefit).set_transform_request(copy='prefix_copy')
            weighted = scaler().set_fit_request(sample_weight='prefix_weight')
            prefix = pipeline(frozen(center), pipeline(weighted, DA.LinearDiscriminantAnalysis(n_components=2)))
            last = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
            pipe = pipeline(prefix, last)
            expected = pipe.fit_transform(train.copy(), y, prefix_weight=weights, prefix_copy=False)
            assert expected.columns.tolist() == ['lineardiscriminantanalysis0']
            reference = expected.to_numpy().ravel()
            actual = np.asarray(results['prefix_projection', dtype.__name__])
            assert actual.shape == (len(train), 5)
            # Independent SVD implementations may choose opposite component signs.
            for values in actual.T:
                if np.dot(values, reference) < 0:
                    values = -values
                np.testing.assert_allclose(
                    values, reference, rtol=0, atol=tolerance * np.max(np.abs(reference)),
                )
            mean = np.asarray(results['prefix_mean', dtype.__name__]).ravel()
            np.testing.assert_allclose(mean, weighted.mean_, atol=1e-12, rtol=1e-12)
    print('PASS: pinned sklearn weighted LDA pipeline prefix, 10 projections and 2 scaler means')


def check_union_training_weights(output):
    """Compare FeatureUnion branch statistics and LDA training scores."""
    projections = defaultdict(list)
    means = defaultdict(list)
    for line in output.splitlines():
        if line.startswith("union_weighted_projection "):
            _, dtype, copy, value = line.split()
            projections[dtype, int(copy)].append(float(value))
        elif line.startswith("union_weighted_means "):
            _, dtype, left, right = line.split()
            means[dtype].append([float(left), float(right)])

    path = 'sklearn/frozen/_frozen.py'
    assert not subprocess.check_output(
        ['git', '-C', str(ROOT / '../scikit-learn'), 'status', '--porcelain', '--', path],
        text=True,
    )
    frozen_estimator = _module('sklearn.frozen._da_pinned_frozen', path).FrozenEstimator
    pipeline = ORACLE['pipeline']
    scaler = ORACLE['data'].StandardScaler
    X = composition_features(90)
    y = np.arange(45) % 3
    assert set(projections) == {(dtype.__name__, copy) for dtype in (np.float32, np.float64) for copy in (0, 1)}
    assert set(means) == {'float32', 'float64'}
    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            train, prefit = X.astype(dtype).reshape((2, 45, 4))
            for copy in (False, True):
                left = scaler().set_fit_request(sample_weight='left_weight')
                right = scaler(with_std=False).set_fit_request(sample_weight='right_weight')
                frozen = frozen_estimator(scaler(with_mean=False).fit(prefit))
                frozen.set_transform_request(copy='branch_copy')
                inner = pipeline.FeatureUnion([('right', right), ('frozen', frozen)])
                union = pipeline.FeatureUnion([('left', left), ('inner', inner)])
                lda = DA.LinearDiscriminantAnalysis(n_components=1)
                pipe = pipeline.make_pipeline(union, lda)
                expected = pipe.fit_transform(
                    train.copy(), y, left_weight=(1 + np.arange(45) % 7).astype(dtype),
                    right_weight=(1 + (np.arange(45) + 3) % 7).astype(dtype),
                    branch_copy=copy,
                ).ravel()
                actual = np.asarray(projections[dtype.__name__, int(copy)])
                if np.dot(actual, expected) < 0:
                    actual = -actual
                np.testing.assert_allclose(actual, expected, rtol=0,
                                           atol=TOLERANCE[dtype] * max(1, np.max(np.abs(expected))))
                np.testing.assert_allclose(
                    means[dtype.__name__], np.column_stack((left.mean_, right.mean_)),
                    atol=1e-12, rtol=1e-12,
                )
    print('PASS: pinned sklearn weighted FeatureUnion → LDA, four projections and four branch means')


def check_union_lda_training(output, pls, frozen):
    """Compare training after a frozen union branch with a different target type."""
    projections = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('union_lda_training '):
            _, flag, *values = line.split()
            projections[int(flag)].append([float(value) for value in values])
    assert set(projections) == {-1, 0, 1}

    train = composition_features(45)
    y = np.arange(len(train)) % 3
    with config_context(enable_metadata_routing=True):
        prefix = pls(1, scale=False).fit(train, train[:, 0])
        prefix.set_transform_request(copy='pls_copy')
        union = ORACLE['pipeline'].FeatureUnion([
            ('projection', frozen(prefix)), ('raw', 'passthrough'),
        ])
        lda = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
        pipe = ORACLE['pipeline'].make_pipeline(union, lda)
        for flag in (-1, 0, 1):
            if flag == 0:
                # Give the PLS branch a workspace, matching native FeatureUnion isolation.
                workspace = train.copy()
                scores = prefix.transform(workspace, copy=False)
                assert not np.array_equal(workspace, train)
                expected = lda.fit_transform(np.column_stack((scores, train)), y)
            else:
                metadata = {} if flag < 0 else {'pls_copy': True}
                expected = pipe.fit_transform(train.copy(), y, **metadata)
            assert expected.columns.tolist() == ['lineardiscriminantanalysis0']
            reference = expected.to_numpy().ravel()
            actual = np.asarray(projections[flag])
            assert actual.shape == (len(train), 5)
            for method, values in zip(
                ('fit then transform', 'fit_transform', 'table', 'dense output', 'table output'),
                actual.T,
            ):
                if np.dot(values, reference) < 0:
                    values = -values
                np.testing.assert_allclose(
                    values, reference, rtol=TOLERANCE[np.float64], atol=TOLERANCE[np.float64],
                    err_msg=f'{method}, FeatureUnion copy flag={flag}',
                )
    print('PASS: pinned sklearn frozen PLS in FeatureUnion → LDA, 15 training comparisons')


def check_union_lda_projection(output, pls, frozen):
    """Compare LDA after union branches that each see the original query."""
    projections = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('union_lda_projection '):
            _, copy, value = line.split()
            projections[int(copy)].append(float(value))
    assert set(projections) == {0, 1}

    X = composition_features(52)
    train, query = X[:45], X[45:].copy()
    with config_context(enable_metadata_routing=True):
        projection = pls(1, scale=False).fit(train, train[:, 0])
        projection.set_transform_request(copy='pls_copy')
        union = ORACLE['pipeline'].FeatureUnion([
            ('projection', frozen(projection)), ('raw', 'passthrough'),
        ])
        lda = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
        pipe = ORACLE['pipeline'].make_pipeline(union, lda).fit(train, np.arange(45) % 3)
        routed = pipe.transform(query, pls_copy=True)
        assert routed.columns.tolist() == ['lineardiscriminantanalysis0']
        shared = query.copy()
        shared_projection = pipe.transform(shared, pls_copy=False).to_numpy().ravel()
        # sklearn's sequential passthrough sees the input after PLS has centered it.
        assert not np.array_equal(shared, query)
        assert not np.allclose(shared_projection, routed.to_numpy().ravel())
        for copy in (False, True):
            # Give PLS its own workspace to match Mojo's independent union branches.
            workspace = query.copy()
            scores = projection.transform(workspace, copy=copy)
            assert np.array_equal(workspace, query) == copy
            expected = lda.transform(np.column_stack((scores, query))).to_numpy().ravel()
            np.testing.assert_array_equal(expected, routed.to_numpy().ravel())
            actual = np.asarray(projections[int(copy)])
            if np.dot(actual, expected) < 0:
                actual = -actual
            # Float64 factorization differences and SVD signs follow the existing LDA parity rules.
            np.testing.assert_allclose(actual, expected, rtol=TOLERANCE[np.float64],
                                       atol=TOLERANCE[np.float64], err_msg=f'FeatureUnion copy={copy}')
    print('PASS: pinned sklearn FeatureUnion → LDA, two copy-routing projection comparisons')


def check_column_lda_projection(output):
    """Compare routed projections with overlapping numeric column selections."""
    path = 'sklearn/compose/_column_transformer.py'
    assert not subprocess.check_output(
        ['git', '-C', str(ROOT / '../scikit-learn'), 'status', '--porcelain', '--', path],
        text=True,
    )
    compose = _module('sklearn.compose._da_pinned_columns', path)
    projections = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('column_lda_projection '):
            _, kind, copy, value = line.split()
            projections[kind, int(copy)].append(float(value))
    assert set(projections) == {(kind, copy) for kind in ('array', 'table') for copy in (0, 1)}

    X = composition_features(52)
    train, query = X[:45], X[45:].copy()
    with config_context(enable_metadata_routing=True):
        scaler = ORACLE['data'].StandardScaler().set_transform_request(copy='scale_copy')
        columns = compose.ColumnTransformer([
            ('scaled', scaler, [0, 1]),
            ('raw', 'passthrough', [1, 2, 3]),
        ])
        lda = DA.LinearDiscriminantAnalysis(n_components=1).set_output(transform='pandas')
        pipe = ORACLE['pipeline'].make_pipeline(columns, lda).fit(train, np.arange(45) % 3)
        for copy in (False, True):
            routed = pipe.transform(query, scale_copy=copy)
            assert routed.columns.tolist() == ['lineardiscriminantanalysis0']
            np.testing.assert_array_equal(query, X[45:])
            expected = routed.to_numpy().ravel()
            for kind in ('array', 'table'):
                actual = np.asarray(projections[kind, int(copy)])
                if np.dot(actual, expected) < 0:
                    actual = -actual
                np.testing.assert_allclose(actual, expected, rtol=TOLERANCE[np.float64],
                                           atol=TOLERANCE[np.float64], err_msg=f'{kind} copy={copy}')
    print('PASS: pinned sklearn ColumnTransformer → LDA, four copy-routing projection comparisons')

    weighted = defaultdict(list)
    prefix = defaultdict(list)
    means = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('column_lda_weighted '):
            _, kind, split, value = line.split()
            weighted[kind, split].append(float(value))
        elif line.startswith('column_lda_weighted_prefix '):
            _, kind, *values = line.split()
            prefix[kind].append([float(value) for value in values])
        elif line.startswith('column_lda_weighted_mean '):
            _, kind, value = line.split()
            means[kind].append(float(value))
    assert set(weighted) == {(kind, split) for kind in ('array', 'table') for split in ('train', 'query')}
    rows = np.arange(len(train))
    with config_context(enable_metadata_routing=True):
        scaler = ORACLE['data'].StandardScaler().set_fit_request(sample_weight='column_weight')
        next_scaler = ORACLE['data'].StandardScaler().set_fit_request(sample_weight='next_weight')
        columns = compose.ColumnTransformer([
            ('scaled', scaler, [0, 1]),
            ('raw', 'passthrough', [1, 2, 3]),
        ])
        lda = DA.LinearDiscriminantAnalysis(n_components=1)
        pipe = ORACLE['pipeline'].make_pipeline(
            columns, ORACLE['pipeline'].make_pipeline(next_scaler, lda),
        )
        pipe.fit(train, rows % 3, column_weight=1 + rows % 7, next_weight=1 + (rows + 3) % 7)
        expected_train = pipe.transform(train).ravel()
        expected_query = pipe.transform(query).ravel()
        expected_prefix = pipe.steps[0][1].transform(train)[:, :2]
        expected_mean = pipe.steps[1][1].steps[0][1].mean_
        for kind in ('array', 'table'):
            np.testing.assert_allclose(prefix[kind], expected_prefix, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(means[kind], expected_mean, rtol=1e-10, atol=1e-10)
            sign = -1 if np.dot(weighted[kind, 'train'], expected_train) < 0 else 1
            for split, expected in (('train', expected_train), ('query', expected_query)):
                np.testing.assert_allclose(sign * np.asarray(weighted[kind, split]), expected,
                                           rtol=TOLERANCE[np.float64], atol=TOLERANCE[np.float64],
                                           err_msg=f'{kind} weighted {split}')
    print('PASS: pinned sklearn weighted ColumnTransformer → nested LDA, four projection comparisons')


def check_pipeline_routed_inference(output, *, nested=False):
    prefix = 'nested_routed_inference' if nested else 'routed_inference'
    records = defaultdict(list)
    for line in output.splitlines():
        if line.startswith(prefix + ' '):
            _, dtype, kind, *values = line.split()
            records[dtype, kind].append([float(value) for value in values])

    models = {'lda': DA.LinearDiscriminantAnalysis, 'qda': DA.QuadraticDiscriminantAnalysis}
    dtypes = (np.float32, np.float64)
    assert set(records) == {(dtype.__name__, kind) for dtype in dtypes for kind in models}
    X = composition_features(52)
    y = np.arange(45) % 3
    for dtype in dtypes:
        features = X.astype(dtype)
        for kind, model in models.items():
            scaler = ORACLE['data'].StandardScaler()
            inner = ORACLE['data'].StandardScaler() if nested else None
            make_pipeline = ORACLE['pipeline'].make_pipeline
            final = model() if inner is None else make_pipeline(inner, model())
            pipe = make_pipeline(scaler, final)
            pipe.fit(features[:45], y)
            actual = np.asarray(records[dtype.__name__, kind])
            assert actual.shape == (7, 10)
            with config_context(enable_metadata_routing=True):
                if inner is None:
                    scaler.set_transform_request(copy='query_copy')
                    metadata = {'query_copy': False}
                else:
                    scaler.set_transform_request(copy='outer_copy')
                    inner.set_transform_request(copy='inner_copy')
                    metadata = {'outer_copy': True, 'inner_copy': False}
                # sklearn may transform in place when copy=False.
                expected = pipe.predict(features[45:].copy(), **metadata)
                np.testing.assert_array_equal(actual[:, 0], expected)
                for offset, method in enumerate(('predict_proba', 'predict_log_proba', 'decision_function')):
                    expected = getattr(pipe, method)(features[45:].copy(), **metadata)
                    np.testing.assert_allclose(actual[:, 1 + 3 * offset:4 + 3 * offset],
                                               expected, rtol=TOLERANCE[dtype], atol=TOLERANCE[dtype],
                                               err_msg=f'{dtype.__name__} {kind} {method}')
    chain = 'nested scalers' if nested else 'scaler'
    print(f'PASS: pinned sklearn {chain} → LDA/QDA inference copy routing, 16 comparisons')


def check_pipeline_routed_scores(output):
    records = {}
    copy_records = {}
    for line in output.splitlines():
        if line.startswith('routed_score '):
            _, dtype, kind, score = line.split()
            assert (dtype, kind) not in records
            records[dtype, kind] = float(score)
        elif line.startswith('routed_score_copy '):
            _, dtype, kind, unweighted, weighted = line.split()
            assert (dtype, kind) not in copy_records
            copy_records[dtype, kind] = (float(unweighted), float(weighted))
    models = {'lda': DA.LinearDiscriminantAnalysis, 'qda': DA.QuadraticDiscriminantAnalysis}
    dtypes = (np.float32, np.float64)
    assert set(records) == {
        (dtype.__name__, prefix + kind)
        for dtype in dtypes for kind in models for prefix in ('', 'nested_')
    }
    assert set(copy_records) == set(records)

    routing = _module('sklearn.utils._da_pipeline_routing', 'sklearn/utils/_metadata_requests.py')
    training_y = np.arange(45) % 3
    score_y = training_y.copy()
    score_y[0] = 1
    make_pipeline = ORACLE['pipeline'].make_pipeline
    scaler = ORACLE['data'].StandardScaler
    for dtype in dtypes:
        X = composition_features(45).astype(dtype)
        weights = (1 + np.arange(45) % 7).astype(dtype)
        for kind, model in models.items():
            pipe = make_pipeline(scaler(), model())
            pipe.fit(X, training_y)
            final_name, final = pipe.steps[-1]
            with config_context(enable_metadata_routing=True):
                with np.testing.assert_raises(UnsetMetadataPassedError):
                    pipe.score(X, score_y, sample_weight=weights)
                final.set_score_request(sample_weight=False)
                with np.testing.assert_raises_regex(TypeError, 'unexpected argument'):
                    pipe.score(X, score_y, sample_weight=weights)
                final.set_score_request(sample_weight=True)
                expected = pipe.score(X, score_y, sample_weight=weights)
                scaler_name, prefix = pipe.steps[0]
                prefix.set_transform_request(copy='query_copy')
                unweighted_copy = pipe.score(X.copy(), score_y, query_copy=False)
                weighted_copy = pipe.score(X.copy(), score_y, sample_weight=weights, query_copy=False)
                final.set_score_request(sample_weight='validation_weight')
                # The pinned Pipeline.score inserts sample_weight=None alongside
                # the alias. Exercise the pinned router with the supplied key only.
                routed = routing.process_routing(pipe, 'score', validation_weight=weights)
                alias_score = final.score(pipe.steps[0][1].transform(X), score_y,
                                          **routed[final_name].score)
                assert alias_score == expected
                routed = routing.process_routing(
                    pipe, 'score', query_copy=False, validation_weight=weights
                )
                assert routed[scaler_name].transform == {'copy': False}
                alias_copy = final.score(prefix.transform(X.copy(), **routed[scaler_name].transform),
                                         score_y, **routed[final_name].score)
                assert alias_copy == weighted_copy
            # The sklearn metric may round its weighted result in Float32.
            atol = 1e-7 if dtype == np.float32 else 1e-15
            np.testing.assert_allclose(records[dtype.__name__, kind], expected, rtol=0, atol=atol)
            np.testing.assert_allclose(copy_records[dtype.__name__, kind], (unweighted_copy, alias_copy),
                                       rtol=0, atol=atol)

            final = model()
            inner = make_pipeline(scaler(), final)
            outer = make_pipeline(scaler(), inner)
            outer.fit(X, training_y)
            outer_name = outer.steps[-1][0]
            inner_name = inner.steps[-1][0]
            outer_scaler_name, outer_scaler = outer.steps[0]
            inner_scaler_name, inner_scaler = inner.steps[0]
            with config_context(enable_metadata_routing=True):
                final.set_score_request(sample_weight=True)
                expected = outer.score(X, score_y, sample_weight=weights)
                outer_scaler.set_transform_request(copy='outer_copy')
                inner_scaler.set_transform_request(copy='inner_copy')
                inner_only = outer.score(X.copy(), score_y, inner_copy=False)

                final.set_score_request(sample_weight='validation_weight')
                outer_params = routing.process_routing(outer, 'score', validation_weight=weights)
                inner_params = routing.process_routing(inner, 'score', **outer_params[outer_name].score)
                Xt = inner_scaler.transform(outer_scaler.transform(X))
                assert final.score(Xt, score_y, **inner_params[inner_name].score) == expected

                outer_params = routing.process_routing(
                    outer, 'score', outer_copy=True, inner_copy=False, validation_weight=weights,
                )
                inner_params = routing.process_routing(inner, 'score', **outer_params[outer_name].score)
                assert outer_params[outer_scaler_name].transform == {'copy': True}
                assert inner_params[inner_scaler_name].transform == {'copy': False}
                Xt = outer_scaler.transform(X.copy(), **outer_params[outer_scaler_name].transform)
                Xt = inner_scaler.transform(Xt, **inner_params[inner_scaler_name].transform)
                both = final.score(Xt, score_y, **inner_params[inner_name].score)
            nested_key = (dtype.__name__, 'nested_' + kind)
            np.testing.assert_allclose(records[nested_key], expected, rtol=0, atol=atol)
            np.testing.assert_allclose(copy_records[nested_key], (inner_only, both), rtol=0, atol=atol)
    print('PASS: pinned sklearn LDA/QDA Pipeline score routing, 8 weight and 16 copy comparisons')


def check_lda_search(output):
    records = defaultdict(list)
    for line in output.splitlines():
        if line.startswith('lda_'):
            field, dtype, *values = line.split()
            records[dtype, field].append([float(value) for value in values])

    labels = np.arange(61) % 3
    order = np.argsort(labels, kind='stable')
    y = labels[order]
    for dtype in (np.float32, np.float64):
        X = composition_features(61)[order].astype(dtype)
        model = DA.LinearDiscriminantAnalysis(solver='lsqr', shrinkage=0.25)
        search = ORACLE['search'].GridSearchCV(
            model, {'shrinkage': [1.0, 0.25, 0.0, 0.7]}, error_score='raise',
        ).fit(X, y)
        folds = ORACLE['split'].StratifiedKFold().split(X, y)
        results = search.cv_results_
        dtype_name = dtype.__name__
        np.testing.assert_array_equal(
            records[dtype_name, 'lda_index'],
            [(fold, row) for fold, (_, test) in enumerate(folds) for row in test],
        )
        np.testing.assert_array_equal(
            records[dtype_name, 'lda_cv'],
            [(fold, results[f'split{fold}_test_score'][1]) for fold in range(search.n_splits_)],
        )
        np.testing.assert_array_equal(
            records[dtype_name, 'lda_fold'],
            [(candidate, fold, results[f'split{fold}_test_score'][candidate])
             for candidate in range(len(results['params'])) for fold in range(search.n_splits_)],
        )
        np.testing.assert_allclose(
            records[dtype_name, 'lda_mean'], list(enumerate(results['mean_test_score'])),
            atol=1e-15, rtol=0,  # Only the mean reduction order can affect the result.
        )
        np.testing.assert_array_equal(
            records[dtype_name, 'lda_rank'], list(enumerate(results['rank_test_score'])),
        )
        np.testing.assert_array_equal(records[dtype_name, 'lda_best'], [[search.best_index_]])
        np.testing.assert_array_equal(records[dtype_name, 'lda_predict'], search.predict(X)[:, None])
    print('PASS: pinned sklearn LDA stratified CV and shrinkage grid search (Float32/Float64)')


def main():
    X, y, y3, X1, X6, y6, y7, X7, X2, y4 = toy()
    grid = [('svd', None), ('lsqr', None), ('eigen', None), ('lsqr', 'auto'), ('lsqr', 0),
            ('lsqr', 0.43), ('eigen', 'auto'), ('eigen', 0), ('eigen', 0.43)]
    # Classes have different horizontal variances and a shared vertical variance.
    # Far along the vertical axis, every unshifted score can exponentiate to zero
    # while the normalized class probabilities still have several nonzero entries.
    offsets = np.array([[-1, -2], [-1, 2], [1, -2], [1, 2]])
    qda_train = np.vstack([offsets * [width, 1] + [center, 0]
                           for center, width in [(-3, 1), (0, 1.5), (3, 2.5)]])
    qda_labels = np.repeat([1, 2, 3], len(offsets))
    axis = [-128, -32, -8, -4, -2, -1, 0, 1, 2, 4, 8, 32, 128]
    qda_queries = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    for dtype in [np.float64, np.float32]:
        for solver in ['svd', 'eigen']:
            add_case('qda', f'posterior-grid-{solver}', qda_train, qda_labels, qda_queries, dtype, solver=solver)
        # The plot_lda gallery example has one informative feature plus noise.
        # With 20 training rows and two classes, the covariance rank is at most 18.
        rng = np.random.RandomState(0)
        for width in [33, 49, 73]:
            X_train, y_train = make_blobs(20, centers=[[-2], [2]], random_state=rng)
            X_train = np.column_stack((X_train, rng.normal(size=(20, width - 1))))
            X_test, _ = make_blobs(200, centers=[[-2], [2]], random_state=rng)
            X_test = np.column_stack((X_test, rng.normal(size=(200, width - 1))))
            for shrinkage in [None, 0]:
                add_case('lda', f'rank-deficient-{width}-lsqr-{shrinkage}',
                         X_train, y_train, X_test, dtype, solver='lsqr', shrinkage=shrinkage)
        for labels in ['int', 'str']:
            for solver, shrinkage in grid:
                for name, Xa, ya in [('toy', X, y), ('toy1d', X1, y), ('toy3', X, y3), ('toy6', X6, y6), ('toy7', X6, y7)]:
                    add_case('lda', f'{name}-{solver}-{shrinkage}', Xa, ya, Xa, dtype, labels,
                             solver=solver, shrinkage=shrinkage, store_covariance=True)
            for solver in ['svd', 'eigen']:
                for name, Xa, ya in [('toy6', X6, y6), ('toy7', X7, y6), ('toy6y7', X6, y7), ('toy', X, y)]:
                    add_case('qda', f'{name}-{solver}', Xa, ya, Xa, dtype, labels, solver=solver, store_covariance=True)
        # Priors, n_components, tol, store_covariance defaults and error branches.
        for solver in ['svd', 'lsqr', 'eigen']:
            add_case('lda', 'priors', X6, y6, X6, dtype, solver=solver, priors=[0.2, 0.8])
            add_case('lda', 'priors-renorm', X6, y6, X6, dtype, solver=solver, priors=[0.5, 0.6])
            add_case('lda', 'priors-within-tolerance', X6, y6, X6, dtype, solver=solver, priors=[0.5, 0.500008])
            add_case('lda', 'priors-negative', X6, y6, X6, dtype, solver=solver, priors=[0.5, -0.5])
            add_case('lda', 'default-cov', X6, y6, X6, dtype, solver=solver)
            add_case('lda', 'n-samples-eq-classes', [[0.5, 0.6], [0.6, 0.5]], [0, 1], [[0.5, 0.6]], dtype, solver=solver)
            add_case('lda', 'n-components-too-large', X6, y7, X6, dtype, solver=solver, n_components=3)
            add_case('lda', 'n-components-1', X6, y7, X6, dtype, solver=solver, n_components=1)
            add_case('lda', 'bad-solver', X6, y7, X6, dtype, solver='foo')
            add_case('lda', 'bad-shrinkage', X6, y7, X6, dtype, solver='lsqr', shrinkage=1.5)
        add_case('lda', 'svd-shrinkage', X, y, X, dtype, solver='svd', shrinkage='auto')
        add_case('lda', 'svd-estimator', X, y, X, dtype, solver='svd', covariance_estimator='lw')
        add_case('lda', 'estimator-and-shrinkage', X, y, X, dtype, solver='lsqr', shrinkage=0.1, covariance_estimator='shrunk:0.5')
        add_case('lda', 'estimator-and-zero-shrinkage', X, y, X, dtype, solver='lsqr', shrinkage=0, covariance_estimator='shrunk:0.5')
        add_case('lda', 'svd-tol-large', X6, y7, X6, dtype, solver='svd', tol=0.5)
        add_case('lda', 'eigen-singular', X2, y6, X2, dtype, solver='eigen')
        add_case('lda', 'svd-constant-feature', X2, y6, X2, dtype, solver='svd')
        add_case('qda', 'priors-tiny', X, y, X, dtype, priors=[1e-30, 1 - 1e-30])
        add_case('qda', 'eigen-priors', X6, y6, X6, dtype, solver='eigen', priors=[0.5, 0.5])
        add_case('qda', 'one-sample-class', X6, y4, X6, dtype)
        add_case('qda', 'single-class', X6, np.ones(9, int), X6, dtype)
        add_case('qda', 'svd-not-full-rank', X2, y6, X2, dtype, solver='svd')
        add_case('qda', 'eigen-not-full-rank', X2, y6, X2, dtype, solver='eigen')
        add_case('qda', 'svd-reg', X2, y6, X2, dtype, solver='svd', reg_param=0.01, store_covariance=True)
        add_case('qda', 'eigen-shrinkage', X2, y6, X2, dtype, solver='eigen', shrinkage=0.01, store_covariance=True)
        add_case('qda', 'svd-shrinkage', X, y, X, dtype, solver='svd', shrinkage='auto')
        add_case('qda', 'svd-estimator', X, y, X, dtype, solver='svd', covariance_estimator='lw')
        add_case('qda', 'estimator-and-shrinkage', X, y, X, dtype, solver='eigen', shrinkage=0.1, covariance_estimator='shrunk:0.5')
        add_case('qda', 'bad-reg', X6, y6, X6, dtype, reg_param=2.0)
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            # Tall multiclass Gaussian blobs.
            means = rng.normal(scale=3, size=(3, 4))
            Xg = np.vstack([rng.normal(size=(20, 4)) @ rng.normal(size=(4, 4)) * 0.5 + m for m in means])
            yg = np.repeat([0, 1, 2], 20)
            Tg = rng.normal(scale=3, size=(12, 4))
            for solver, shrinkage in grid:
                add_case('lda', f'blobs-{seed}-{solver}-{shrinkage}', Xg, yg, Tg, dtype, solver=solver,
                         shrinkage=shrinkage, store_covariance=True)
            for solver in ['svd', 'eigen']:
                add_case('qda', f'blobs-{seed}-{solver}', Xg, yg, Tg, dtype, solver=solver, store_covariance=True)
            add_case('qda', f'blobs-{seed}-svd-reg', Xg, yg, Tg, dtype, solver='svd', reg_param=0.3)
            for shrinkage in ['auto', 0.2]:
                add_case('qda', f'blobs-{seed}-eigen-{shrinkage}', Xg, yg, Tg, dtype, solver='eigen', shrinkage=shrinkage)
            for kind in ['shrunk:0.3', 'stdlw', 'lw', 'diag', 'empirical', 'oas']:
                for solver in ['lsqr', 'eigen']:
                    add_case('lda', f'blobs-{seed}-{solver}-{kind}', Xg, yg, Tg, dtype, solver=solver,
                             covariance_estimator=kind)
                add_case('qda', f'blobs-{seed}-eigen-{kind}', Xg, yg, Tg, dtype,
                         solver='eigen', covariance_estimator=kind, store_covariance=True)
            # Four classes, strongly different feature scales (test_lda_scaling-like).
            Xs = np.vstack([rng.uniform(-1, 1, (15, 3)) + [c * 5, 0, 0] for c in range(4)]) * [1, 100, 10000]
            ys = np.repeat([3, 5, 7, 9], 15)
            Ts = rng.uniform(-1, 16, (10, 3)) * [1, 100, 10000]
            for solver in ['svd', 'lsqr', 'eigen']:
                add_case('lda', f'scaled-{seed}-{solver}', Xs, ys, Ts, dtype, solver=solver, store_covariance=True)
                add_case('lda', f'scaled-{seed}-{solver}-k2', Xs, ys, Ts, dtype, solver=solver, n_components=2)
            for solver in ['svd', 'eigen']:
                add_case('qda', f'scaled-{seed}-{solver}', Xs, ys, Ts, dtype, solver=solver)
            # Wide data (more features than samples): svd rank handling, shrinkage solvers.
            Xw = rng.normal(size=(12, 20))
            yw = np.tile([0, 1, 2], 4)
            Tw = rng.normal(size=(5, 20))
            add_case('lda', f'wide-{seed}-svd', Xw, yw, Tw, dtype, solver='svd')
            for solver in ['lsqr', 'eigen']:
                for shrinkage in ['auto', 0.3]:
                    add_case('lda', f'wide-{seed}-{solver}-{shrinkage}', Xw, yw, Tw, dtype, solver=solver, shrinkage=shrinkage)
            add_case('qda', f'wide-{seed}-eigen-auto', Xw, yw, Tw, dtype, solver='eigen', shrinkage='auto')
            add_case('qda', f'wide-{seed}-svd', Xw, yw, Tw, dtype, solver='svd')
            # Collinear duplicated feature: rank-deficient within-class data for svd.
            Xc = rng.normal(size=(30, 3))
            Xc = np.hstack([Xc, Xc[:, :1] * 2.0])
            yc = rng.randint(0, 2, size=30)
            yc[:2] = [0, 1]
            add_case('lda', f'collinear-{seed}-svd', Xc, yc, rng.normal(size=(6, 4)), dtype, solver='svd')
            add_case('lda', f'collinear-{seed}-lsqr-auto', Xc, yc, rng.normal(size=(6, 4)), dtype, solver='lsqr', shrinkage='auto')
            # Binary with extreme separation (probabilities saturate to 0/1).
            Xb = np.vstack([rng.normal(size=(10, 2)) - 30, rng.normal(size=(10, 2)) + 30])
            yb = np.repeat([0, 1], 10)
            for solver in ['svd', 'lsqr', 'eigen']:
                add_case('lda', f'saturated-{seed}-{solver}', Xb, yb, Xb, dtype, solver=solver)
            add_case('qda', f'saturated-{seed}', Xb, yb, Xb, dtype)
    out = ROOT / 'builds/discriminant_analysis/parity'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'fixtures.txt').write_text('\n'.join(CASES) + '\n')
    (out / 'metadata.json').write_text(json.dumps({
        'revision': REVISION, 'seeds': SEEDS, 'cases': len(CASES), 'numpy': np.__version__,
        'support_sklearn': __import__('sklearn').__version__, 'source_hashes': ORACLE['hashes'],
        'tolerances': {'float64': TOLERANCE[np.float64], 'float32': TOLERANCE[np.float32]}}, indent=2))
    runner = ROOT / 'builds/tests/discriminant_analysis/parity_runner'
    result = subprocess.run([str(runner), str(out / 'fixtures.txt')], capture_output=True, text=True)
    (out / 'result.txt').write_text(result.stdout + result.stderr)
    print(result.stdout[-4000:], end='')
    if result.returncode != 0:
        print(result.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f'parity failed ({out / "result.txt"})')
    composition = ROOT / 'builds/tests/discriminant_analysis/composition'
    output = ''.join(
        subprocess.check_output([str(driver), '--composition-parity'], text=True)
        for driver in (composition, composition.with_name('composition_float32'))
    )
    check_pipeline_projection(output)
    check_pipeline_projection(output, routed=True)
    check_pipeline_projection(output, routed=True, nested=True)
    check_pipeline_projection(output, nested=True)
    check_pipeline_projection(output, runtime_output=True)
    check_pipeline_projection(output, nested=True, runtime_output=True)
    check_pipeline_routed_fit(output)
    mutable_output = ROOT / 'builds/tests/discriminant_analysis/mutable_output'
    check_mutable_prefix_output(subprocess.check_output([str(mutable_output)], text=True))
    grouped_training = ROOT / 'builds/tests/discriminant_analysis/grouped_training'
    check_grouped_training(subprocess.check_output([str(grouped_training)], text=True))
    grouped_columns = ROOT / 'builds/tests/discriminant_analysis/grouped_column_training'
    grouped_column_copy = grouped_columns.with_name('grouped_column_copy_training')
    grouped_copy_output = grouped_columns.with_name('grouped_column_copy_output')
    check_grouped_column_training(
        subprocess.check_output([str(grouped_columns)], text=True)
        + subprocess.check_output([str(grouped_column_copy)], text=True)
        + subprocess.check_output([str(grouped_copy_output)], text=True),
    )
    training_metadata = ROOT / 'builds/tests/discriminant_analysis/training_metadata'
    check_training_metadata(subprocess.check_output([str(training_metadata)], text=True))
    column_output = ROOT / 'builds/tests/discriminant_analysis/column_output'
    check_column_lda_projection(subprocess.check_output([str(column_output)], text=True))
    union_training = ROOT / 'builds/tests/discriminant_analysis/union_training_weights'
    check_union_training_weights(subprocess.check_output([str(union_training)], text=True))
    check_pipeline_routed_inference(output)
    check_pipeline_routed_inference(output, nested=True)
    check_pipeline_routed_scores(output)
    check_lda_search(output)
    check_named_input(DA, ROOT / 'builds/tests/discriminant_analysis/serialization')
    check_numeric_array_targets(DA, ROOT / 'builds/tests/discriminant_analysis/array_targets')


if __name__ == '__main__':
    main()
