"""Differential checks for native named tables and the sklearn DataFrame path."""

import ast
import subprocess
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import sklearn.base
import sklearn.metrics
from sklearn.metrics import _classification
from sklearn.exceptions import DataConversionWarning
from sklearn.utils import validation

from oracle import SOURCE, _function, _module


def check_named_input(da, runner):
    path = 'sklearn/utils/validation.py'
    routing_path = 'sklearn/utils/_metadata_requests.py'
    output_path = 'sklearn/utils/_set_output.py'
    assert not subprocess.check_output(
        ['git', '-C', str(SOURCE), 'status', '--porcelain', '--', path, routing_path, output_path],
        text=True,
    )
    namespace = vars(validation).copy()
    _, check_names_out, check_names = _function(
        path, ['_get_feature_names', '_check_feature_names_in', '_check_feature_names'], namespace
    )
    routing = _module('sklearn.utils._da_pinned_routing', routing_path)
    (set_output,) = _function(output_path, ['set_output'], {}, cls='_SetOutputMixin')
    output = subprocess.check_output([str(runner), '--named-parity'], text=True)
    seen = set()
    with (
        patch.object(validation, '_check_feature_names', check_names),
        patch.object(sklearn.base, '_check_feature_names_in', check_names_out),
    ):
        for line in output.splitlines():
            if '|' not in line:
                continue
            kind, dtype, names, *values = line.split('|')
            assert (kind, dtype) not in seen, (kind, dtype)
            seen.add((kind, dtype))
            assert names.startswith('[') and names.endswith(']'), names
            _compare(da, routing, set_output, kind, dtype, names[1:-1].split(', '), values)
    assert seen == {
        (kind, dtype)
        for kind in ['lda', 'qda', 'projection', 'rank_reduced_projection',
                     'runtime_train', 'runtime_query']
        for dtype in ['float32', 'float64']
    }, seen
    print('Named-table, labeled projection and routed score parity PASS in Float32 and Float64')


def check_numeric_array_targets(da, runner):
    """Compare numeric target fits, weighted scores, and LDA projections."""
    seen = set()
    output = subprocess.check_output([str(runner)], text=True)
    for line in output.splitlines():
        if '|' not in line:
            continue
        kind, dtype, *values = line.split('|')
        assert (kind, dtype) not in seen, (kind, dtype)
        seen.add((kind, dtype))
        X = pd.DataFrame({'length': np.array([2, 3, 5, -5, -3, -2], dtype=dtype)})
        if kind.endswith('-bool'):
            low = False
            target = np.empty(12, dtype=np.bool_)[::-2]
            target[:] = [True] * 3 + [False] * 3
        elif kind.endswith('-float'):
            target_dtype = np.float64 if dtype == 'float32' else np.float32
            low = -500
            target = np.empty(12, dtype=target_dtype)[::-2]
            target[:] = [500] * 3 + [low] * 3
        elif kind == 'projection-int32':
            target = np.array([500] * 3 + [-500] * 3, dtype=np.int32)
        else:
            target_dtype, low = (np.uint64, 2**63) if kind == 'qda-uint64' else (np.int64, 2**53)
            target = np.empty(12, dtype=target_dtype)[::-2]
            target[:] = [low + 1] * 3 + [low] * 3
        # sklearn rounds some Float32 intermediates that Moxie evaluates in Float64.
        tol = 5e-4 if dtype == 'float32' else 1e-10
        if kind in ('projection', 'projection-int32', 'projection-float', 'projection-bool'):
            expected = da.LinearDiscriminantAnalysis().fit_transform(X.to_numpy(), target)
            actual = np.array(ast.literal_eval(values[0])).reshape(expected.shape)
            actual *= np.sign(np.vdot(actual, expected))
            np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
            continue

        cls = {
            'lda': da.LinearDiscriminantAnalysis,
            'lda-float': da.LinearDiscriminantAnalysis,
            'lda-bool': da.LinearDiscriminantAnalysis,
            'qda-float': da.QuadraticDiscriminantAnalysis,
            'qda-bool': da.QuadraticDiscriminantAnalysis,
            'qda': da.QuadraticDiscriminantAnalysis,
            'qda-uint64': da.QuadraticDiscriminantAnalysis,
        }[kind]
        if kind in ('qda', 'qda-uint64', 'qda-float', 'qda-bool', 'lda-bool'):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', DataConversionWarning)
                model = cls().fit(X, target[:, None])
            assert any(item.category is DataConversionWarning for item in caught)
        else:
            model = cls().fit(X, target)
        labels = ast.literal_eval(values[0])
        assert labels == model.predict(X).tolist()
        if kind.endswith('-bool'):
            assert all(type(value) is bool for value in labels)
            assert model.classes_.dtype == np.bool_
            assert model.classes_.tolist() == [False, True]
        expected = model.predict_proba(X)
        actual = np.array(ast.literal_eval(values[1])).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
        score_labels = target.copy()
        score_labels[0] = low
        weights = np.array([4, 1, 1, 1, 1, 1], dtype=dtype)
        np.testing.assert_allclose(
            float(values[2]), model.score(X, score_labels, sample_weight=weights),
            atol=1e-7 if dtype == 'float32' else 1e-15, rtol=0,
        )
    assert seen == {
        (kind, dtype)
        for kind in ('lda', 'qda', 'projection', 'qda-uint64', 'projection-int32',
                     'lda-float', 'qda-float', 'projection-float',
                     'lda-bool', 'qda-bool', 'projection-bool')
        for dtype in ('float32', 'float64')
    }, seen
    _check_float_target_validation(da)
    print(f'Numeric target parity PASS for LDA, QDA, and LDA projection ({len(seen)} cases)')


def _check_float_target_validation(da):
    multiclass_path = 'sklearn/utils/multiclass.py'
    metrics_path = 'sklearn/metrics/_classification.py'
    subprocess.run(
        ['git', '-C', str(SOURCE), 'diff', '--quiet', 'HEAD', '--', multiclass_path, metrics_path],
        check=True,
    )
    multiclass = _module('sklearn.utils._da_pinned_multiclass', multiclass_path)
    metrics = dict(vars(_classification), type_of_target=multiclass.type_of_target)
    _, accuracy_score = _function(metrics_path, ['_check_targets', 'accuracy_score'], metrics)
    X = np.array([2, 3, 5, -5, -3, -2], dtype=np.float64)[:, None]
    with (
        patch.multiple(
            da, unique_labels=multiclass.unique_labels,
            check_classification_targets=multiclass.check_classification_targets,
        ),
        patch.object(sklearn.metrics, 'accuracy_score', accuracy_score),
    ):
        for cls in (da.LinearDiscriminantAnalysis, da.QuadraticDiscriminantAnalysis):
            for container in (np.asarray, list):
                y = [500.] * 3 + [-500.] * 3
                model = cls().fit(X, container(y))
                assert model.predict(X).tolist() == y
                assert model.score(X, container(y)) == 1
                for value, fit_message, score_message in [
                    (0.5, 'Unknown label type', 'continuous'),
                    (np.nan, 'NaN', 'NaN'),
                    (np.inf, 'infinity', 'infinity'),
                    (2.**63, 'Unknown label type', 'continuous'),
                ]:
                    bad = container([value, *y[1:]])
                    with np.errstate(invalid='ignore'):
                        with np.testing.assert_raises_regex(ValueError, fit_message):
                            cls().fit(X, bad)
                        with np.testing.assert_raises_regex(ValueError, score_message):
                            model.score(X, bad)
                y[:3] = [-(2.**63)] * 3
                assert cls().fit(X, container(y)).classes_[0] == -(2.**63)
    print('Pinned float Lists and arrays PASS for fit/score and invalid target bounds')


def _compare(da, routing, set_output, kind, dtype, names, values):
    columns = ['mass', 'âge']
    X = pd.DataFrame(
        [[0, 0], [-2, -2], [-2, -1], [-1, -1], [-1, -2], [1, 3], [1, 2], [2, 1], [2, 2]],
        columns=columns, dtype=dtype,
    )
    y = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2])
    if kind == 'rank_reduced_projection':
        X = np.array(
            [[-4, 0], [-2, 0], [-3, -1], [-3, 1],
             [-1, 0], [1, 0], [0, -1], [0, 1],
             [2, 0], [4, 0], [3, -1], [3, 1]], dtype=dtype,
        )
        y = np.repeat([0, 1, 2], 4)
    cls = da.QuadraticDiscriminantAnalysis if kind == 'qda' else da.LinearDiscriminantAnalysis
    model = cls().fit(X, y)
    # Float32 sklearn rounds intermediate values that Moxie computes in Float64.
    tol = 5e-4 if dtype == 'float32' else 1e-10
    if kind in ('runtime_train', 'runtime_query'):
        set_output(model, transform='pandas')
        set_output(model)
        frame = model.fit_transform(X, y) if kind == 'runtime_train' else model.transform(X)
        assert frame.columns.tolist() == names
        assert frame.shape == (len(X), 1)
        assert frame.dtypes.iloc[0] == np.dtype(dtype)
        expected = frame.to_numpy()[:, 0]
        actual = np.array(ast.literal_eval(values[0]))
        actual *= np.sign(np.dot(actual, expected))
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
    elif kind in ('projection', 'rank_reduced_projection'):
        expected = model.transform(X)
        feature_names = model.get_feature_names_out().tolist()
        assert names == feature_names[:expected.shape[1]]
        if kind == 'rank_reduced_projection':
            assert len(feature_names) == 2 and expected.shape == (12, 1)
        else:
            assert feature_names == model.get_feature_names_out(columns).tolist()
            with np.testing.assert_raises_regex(ValueError, 'input_features is not equal'):
                model.get_feature_names_out(columns[::-1])
        expected = expected[:, 0]
        actual = np.array(ast.literal_eval(values[0]))
        # A discriminant direction is identifiable up to sign.
        actual *= np.sign(np.dot(actual, expected))
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
    else:
        assert names == model.feature_names_in_.tolist()
        assert ast.literal_eval(values[0]) == model.predict(X).tolist()
        expected = model.predict_proba(X)
        actual = np.array(ast.literal_eval(values[1])).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
        with np.testing.assert_raises_regex(ValueError, 'feature names should match'):
            model.predict(X[columns[::-1]])
        request = routing.MethodMetadataRequest(owner=type(model).__name__, method='score')
        request.add_request(param='sample_weight', alias='validation_weight')
        score_labels = y.copy()
        score_labels[0] = 2
        weights = np.array([4, 1, 1, 1, 1, 1, 1, 1, 1], dtype=dtype)
        routed = request._route_params(
            {'validation_weight': weights}, parent='TestParent', caller='score'
        )
        # The weighting sum is 12. A Float32 accuracy implementation may
        # round a fractional score in single precision.
        np.testing.assert_allclose(
            float(values[2]), model.score(X, score_labels, **routed),
            atol=1e-7 if dtype == 'float32' else 1e-15, rtol=0,
        )
        model.fit(X.to_numpy(), y)
        assert not hasattr(model, 'feature_names_in_')
