"""Compare dense native LinearSVC selectors with the pinned sklearn sources."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT.parent / 'scikit-learn'
REVISION = '4358542a1bd39af2e7e1cbace8b9fed067473c5b'
OUTPUT = ROOT / 'builds/linear-svc-selection-parity'
sys.path.insert(0, str(ROOT / 'tools'))
from compiler_limits import compiler_command


def reference_module(package, module):
    source = REFERENCE / 'sklearn' / package / f'{module}.py'
    assert not subprocess.check_output(['git', '-C', REFERENCE, 'diff', 'HEAD', '--', source], text=True)
    spec = importlib.util.spec_from_file_location(f'sklearn.{package}._moxie_reference{module}', source)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


HEADER = """\
import numojo as nm
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.feature_selection import DenseSupervisedCV, FeatureCount, LinearSVCImportance, RFE, RFECV, SelectFromModel, SequentialCV
from moxie.pipeline import Passthrough, Pipeline, TransformerPipeline
from moxie.svm import LinearSVC
from std.testing import assert_equal, assert_false, assert_raises

def dump[dtype: DType](values: nm.NDArray[dtype]) raises:
    print(values.ndim)
    for axis in range(values.ndim):
        print(values.shape[axis])
    for i in range(values.size):
        print(values.unsafe_get(i))
"""


def fixture(selector_name, dtype, label, penalty, SVC, SelectFromModel, rfe, *, near_tie=False):
    multiclass = label == 'String'
    labels = ['é', 'alpha', 'z'] if multiclass else [2**53 + 1, 2**53]
    if near_tie:
        # One Float32 input ULP separates the positive samples' two features.
        # LIBLINEAR's Float64 coefficients differ but round to the same Float32.
        edge = np.nextafter(np.float32(0.25), np.float32(1))
        groups = np.tile(np.arange(2), 9)
        X = np.array([[-0.25, -0.25], [edge, 0.25]])[groups]
    else:
        rng = np.random.RandomState(124)
        groups = rng.permutation(np.tile(np.arange(len(labels)), 6 if multiclass else 9))
        X = rng.normal(scale=.4, size=(len(groups), 4))
        X[:, 2] += 2 * groups
        X[:, 0] += 1.4 * (groups == 1)
    X = X.astype(dtype)
    y = np.array(labels)[groups]
    weights = np.linspace(.75, 1.75, len(y)).astype(dtype)
    # Keep both the unweighted full fit and the smaller RFECV folds at a
    # Float32 rounding boundary. The weighted fixtures use C=0.7.
    inverse_strength = 0.09 if near_tie and selector_name == 'RFECV' else 0.7
    model = SVC(C=inverse_strength, penalty=penalty, dual=False, random_state=11, tol=1e-9, max_iter=5000)
    getter = 'coef_' if multiclass else 'auto'
    feature_count = 1 if near_tie else 2
    if selector_name == 'SelectFromModel':
        selector = SelectFromModel(model, importance_getter=getter)
    elif selector_name == 'RFE':
        selector = rfe.RFE(model, n_features_to_select=feature_count, importance_getter=getter)
    else:
        selector = rfe.RFECV(model, cv=3, importance_getter=getter)
    weighted = selector_name != 'RFECV'
    selector.fit(X, y, **({'sample_weight': weights} if weighted else {}))
    if near_tie:
        np.testing.assert_array_equal(selector.get_support(), [True, False])
        if selector_name == 'SelectFromModel':
            first, second = np.abs(selector.estimator_.coef_[0])
            assert first > second and np.float32(first) == np.float32(second)
        elif selector_name == 'RFECV':
            training_rows = [np.arange(len(y))]
            training_rows.extend(train for train, _ in StratifiedKFold(3).split(X, y))
            for train in training_rows:
                first, second = np.abs(model.fit(X[train], y[train]).coef_[0])
                assert first > second and np.float32(first) == np.float32(second)

    lines = [HEADER, f'comptime E = LinearSVCImportance[{label}, DType.{dtype}]']
    adapter = 'DenseSupervisedCV[E, E.dtype]' if selector_name == 'RFECV' else 'E'
    lines += [f'comptime S = {selector_name}[{adapter}]']
    lines += ['def main() raises:',
              f'    var model = LinearSVC[{label}](C={inverse_strength}, penalty="{penalty}", dual=False, random_state=11, tol=1e-9, max_iter=5000)']
    numbers = []
    comparisons = 0

    def add(line):
        lines.append('    ' + line)

    def literal(value):
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, (bool, np.bool_)):
            return 'True' if value else 'False'
        return str(value)

    def exact(expression, expected):
        nonlocal comparisons
        add(f'assert_equal({expression}, {literal(expected)})')
        comparisons += 1

    def exact_list(name, expected, *, shaped=False):
        exact(f'len({name})' if not shaped else f'{name}.size', len(expected))
        for i, value in enumerate(expected):
            index = f'nm.Item({i})' if shaped else str(i)
            exact(f'{name}[{index}]', value)

    def dump(expression, expected, *, dtype=None):
        values = np.asarray(expected, dtype=dtype)
        add(f'dump({expression})')
        numbers.extend([values.ndim, *values.shape, *values.flat])

    def input_array(name, values):
        # Exercise logical row/column order with negative strides and a nonzero offset.
        shape = ', '.join(map(str, values.shape))
        strides = f'-{values.shape[1]}, -1' if values.ndim == 2 else '-1'
        add(f'var {name}_backing = nm.zeros[DType.{dtype}](nm.Shape({values.size + 1}))')
        add(f'var {name} = {name}_backing.view_with_layout(nm.Shape({shape}), nm.NDArrayStrides({strides}), {values.size})')
        for index in np.ndindex(values.shape):
            item = ', '.join(map(str, index))
            add(f'{name}[nm.Item({item})] = {float(values[index])!r}')

    input_array('X', X)
    add(f'var y: List[{label}] = [{", ".join(map(literal, y.tolist()))}]')
    if weighted:
        input_array('weights', weights)
    if selector_name == 'RFECV':
        add('var adapter = DenseSupervisedCV[E, E.dtype]()')
        add(f'var splits = SequentialCV(3).splits({len(y)}, adapter.cv_labels(y), adapter.is_classifier())')
        for fold, (train, test) in enumerate(StratifiedKFold(3).split(X, y)):
            exact_list(f'splits[{fold}].train', train, shaped=True)
            exact_list(f'splits[{fold}].test', test, shaped=True)
    options = {'SelectFromModel': '', 'RFE': f', n_features_to_select=FeatureCount({feature_count})',
               'RFECV': ', cv=SequentialCV(3)'}
    add(f'var selector = S(E(model^), importance_getter="{getter}"{options[selector_name]})')
    add('with assert_raises(contains="NotFittedError"):')
    add('    _ = selector.transform(X)')
    target = 'y.copy()' if selector_name == 'SelectFromModel' else 'y'
    add(f'_ = selector.fit(X, {target}{", sample_weight=weights" if weighted else ""})')
    add('assert_false(selector.estimator.__sklearn_is_fitted__())')
    add('assert_false(clone(selector).__sklearn_is_fitted__())')
    add('var mask = selector.get_support()[List[Bool]].copy()')
    exact_list('mask', selector.get_support())
    dump('selector.transform(X)', selector.transform(X))
    add('var fitted = selector.estimator_()')
    add('var classes = fitted.classes_()')
    exact_list('classes', selector.estimator_.classes_.tolist())
    dump('fitted.importances("coef_")', selector.estimator_.coef_, dtype=dtype)
    dump('fitted.selection_importances("coef_")', selector.estimator_.coef_)
    if near_tie:
        add('comptime assert type_of(selector.transform(X)) == nm.NDArray[DType.float32]')
        add('comptime assert type_of(fitted.importances("coef_")) == nm.NDArray[DType.float32]')
    if selector_name == 'SelectFromModel':
        dump('fitted.decision_function(X)', selector.estimator_.decision_function(X))
        add('print(selector.threshold_())')
        numbers.append(selector.threshold_)
        if near_tie:
            return '\n'.join(lines) + '\n', numbers, comparisons
        with config_context(enable_metadata_routing=True):
            model.set_fit_request(sample_weight='selector_weights')
            routed = SelectFromModel(model, importance_getter=getter)
            transformed = routed.fit_transform(X, y, selector_weights=weights)
            if dtype == 'float64':
                projection = make_pipeline('passthrough', SelectFromModel(model, importance_getter=getter))
                projected = projection.fit_transform(X, y, selector_weights=weights)
                projected_names = projection.get_feature_names_out()
                projected_coef = projection[-1].estimator_.coef_
                final_weights = weights[::-1].copy()
                terminal = SVC(dual=False, tol=1e-9, max_iter=5000)
                terminal.set_fit_request(sample_weight='classifier_weights')
                pipeline = make_pipeline(SelectFromModel(model), terminal)
                pipeline.fit(X, y, selector_weights=weights, classifier_weights=final_weights)

        add(f'var metadata = Dict[String, nm.NDArray[DType.{dtype}]]()')
        add('metadata["sample_weight"] = weights.copy()')
        add('with assert_raises(contains="UnsetMetadataPassedError"):')
        add('    _ = selector.fit(X, y.copy(), metadata=metadata)')
        add('assert_equal(selector.get_support()[List[Bool]], mask)')
        add('_ = selector.estimator.model.set_fit_request(sample_weight=False)')
        add('with assert_raises(contains="unexpected metadata"):')
        add('    _ = selector.fit(X, y.copy(), metadata=metadata)')
        add('_ = selector.estimator.model.set_fit_request(sample_weight=True)')
        add('_ = selector.fit(X, y.copy(), metadata=metadata)')
        dump('selector.estimator_().importances("coef_")', selector.estimator_.coef_, dtype=dtype)
        add('_ = selector.estimator.model.set_fit_request(sample_weight="selector_weights")')
        add('var routed = clone(selector)')
        add('assert_false(routed.__sklearn_is_fitted__())')
        add('assert_equal(routed.get_fit_weight_requests()[0].requested_name().value(), "selector_weights")')
        add(f'metadata = Dict[String, nm.NDArray[DType.{dtype}]]()')
        add('metadata["selector_weights"] = weights.copy()')
        dump('routed.fit_transform(X, y.copy(), metadata=metadata)', transformed)
        dump('routed.estimator_().importances("coef_")', routed.estimator_.coef_, dtype=dtype)
        add(f'var table = ColumnTable[DType.{dtype}](X, ["a", "b", "c", "d"])')
        add('_ = routed.fit(table, y.copy(), metadata=metadata)')
        add('assert_equal(routed.feature_names_in_(), ["a", "b", "c", "d"])')
        dump('routed.estimator_().importances("coef_")', routed.estimator_.coef_, dtype=dtype)
        add('var prefit = S(routed.estimator_(), prefit=True)')
        add('assert_equal(prefit.get_fit_weight_requests()[0].requested_name().value(), "selector_weights")')
        dump('prefit.fit_transform(X, y.copy(), metadata=metadata)', transformed)
        if dtype == 'float64':
            add(f'var projection = TransformerPipeline(Passthrough[nm.NDArray[DType.float64], List[{label}]](), clone(routed))')
            add('with assert_raises(contains="unexpected metadata keys"):')
            add('    _ = projection.fit_transform_table(X, y.copy(), metadata={"unknown": weights.copy()})')
            add('assert_false(projection.estimator.__sklearn_is_fitted__())')
            add('_ = projection.fit(X, y.copy(), metadata=metadata)')
            dump('projection.transform(X)', projected)
            dump('projection.estimator.estimator_().selection_importances("coef_")', projected_coef)
            dump('projection.fit_transform_output(X, y.copy(), metadata=metadata)[nm.NDArray[DType.float64]]', projected)
            add('var projection_table = projection.fit_transform_table(X, y.copy(), metadata=metadata)')
            dump('projection_table.values()', projected)
            add('var names = projection_table.schema().names.copy()')
            exact_list('names', projected_names.tolist())
            add('_ = projection.set_output(transform="table")')
            add('var configured = projection.fit_transform_output(X, y.copy(), metadata=metadata)')
            dump('configured[ColumnTable[DType.float64]].values()', projected)
            add('var configured_names = configured[ColumnTable[DType.float64]].schema().names.copy()')
            exact_list('configured_names', projected_names.tolist())
            dump('projection.estimator.estimator_().selection_importances("coef_")', projected_coef)
            add(f'var terminal = LinearSVC[{label}](dual=False, tol=1e-9, max_iter=5000)')
            add('_ = terminal.set_fit_request(sample_weight="classifier_weights")')
            add('var pipe = Pipeline(clone(routed), terminal^)')
            add(f'metadata["classifier_weights"] = nm.array[DType.float64]({final_weights.tolist()}, [{len(final_weights)}])')
            add('_ = pipe.fit(X, y, metadata=metadata)')
            add('var pipe_mask = pipe.transformer.get_support()[List[Bool]].copy()')
            exact_list('pipe_mask', pipeline.steps[0][1].get_support())
            dump('pipe.estimator.coef_', pipeline.steps[1][1].coef_)
            add('var prediction = pipe.predict(X)')
            exact_list('prediction', pipeline.predict(X).tolist())
    else:
        add('var ranking = selector.ranking_()')
        exact_list('ranking', selector.ranking_)
        add('var prediction = selector.predict(X)')
        exact_list('prediction', selector.predict(X).tolist())
        dump('selector.decision_function(X)', selector.decision_function(X))
        weight_arg = ', weights.copy()' if weighted else ''
        add(f'print(selector.score(X, y{weight_arg}))')
        numbers.append(selector.score(X, y, **({'sample_weight': weights} if weighted else {})))
    if selector_name == 'RFE' and not near_tie:
        fit_alias = 'selector_weights'
        score_alias = 'evaluation_weights'
        y_score = y.copy()
        wrong_rows = [0, 3]
        y_score[wrong_rows] = np.asarray(labels)[(groups[wrong_rows] + 1) % len(labels)]
        score_weights = weights[::-1].copy()
        with config_context(enable_metadata_routing=True):
            with np.testing.assert_raises(UnsetMetadataPassedError):
                selector.fit(X, y, sample_weight=weights)
            with np.testing.assert_raises(UnsetMetadataPassedError):
                selector.score(X, y, sample_weight=score_weights)
            model.set_fit_request(sample_weight=False)
            with np.testing.assert_raises(TypeError):
                selector.fit(X, y, sample_weight=weights)
            model.set_fit_request(sample_weight=True)
            direct = rfe.RFE(model, n_features_to_select=2, importance_getter=getter).fit(
                X, y, sample_weight=weights,
            )
            model.set_fit_request(sample_weight=fit_alias)
            model.set_score_request(sample_weight=score_alias)
            routed = rfe.RFE(model, n_features_to_select=2, importance_getter=getter)
            transformed = routed.fit_transform(X, y, **{fit_alias: weights})
            score = routed.score(X, y_score, **{score_alias: score_weights})
            assert score != routed.score(X, y_score)
            terminal = SVC(dual=False, tol=1e-9, max_iter=5000)
            terminal.set_fit_request(sample_weight='classifier_weights')
            terminal.set_score_request(sample_weight=True)
            nested = make_pipeline(
                rfe.RFE(model, n_features_to_select=2),
                rfe.RFE(terminal, n_features_to_select=1),
            )
            nested.fit(X, y, **{fit_alias: weights, 'classifier_weights': score_weights})
            nested_score = nested.score(X, y_score, sample_weight=score_weights)

        add(f'var y_score: List[{label}] = [{", ".join(map(literal, y_score.tolist()))}]')
        input_array('score_weights', score_weights)
        add(f'var metadata = Dict[String, nm.NDArray[DType.{dtype}]]()')
        add('metadata["sample_weight"] = weights.copy()')
        add('with assert_raises(contains="UnsetMetadataPassedError"):')
        add('    _ = selector.fit(X, y, metadata=metadata)')
        add('with assert_raises(contains="UnsetMetadataPassedError"):')
        add('    _ = selector.score(X, y, metadata=metadata)')
        add('assert_equal(selector.get_support()[List[Bool]], mask)')
        add('_ = selector.estimator.model.set_fit_request(sample_weight=False)')
        add('with assert_raises(contains="unexpected metadata"):')
        add('    _ = selector.fit(X, y, metadata=metadata)')
        add('_ = selector.estimator.model.set_fit_request(sample_weight=True)')
        add('_ = selector.fit(X, y, metadata=metadata)')
        dump('selector.estimator_().selection_importances("coef_")', direct.estimator_.coef_)
        add(f'_ = selector.estimator.model.set_fit_request(sample_weight="{fit_alias}")')
        add(f'_ = selector.estimator.model.set_score_request(sample_weight="{score_alias}")')
        add('var routed = clone(selector)')
        add('with assert_raises(contains="NotFittedError"):')
        add('    _ = routed.score(X, y, metadata=metadata)')
        add('with assert_raises(contains="unexpected metadata"):')
        add('    _ = routed.fit(X, y, metadata=metadata)')
        add(f'metadata = Dict[String, nm.NDArray[DType.{dtype}]]()')
        add(f'metadata["{fit_alias}"] = weights.copy()')
        dump('routed.fit_transform(X, y.copy(), metadata=metadata)', transformed)
        dump('routed.estimator_().selection_importances("coef_")', routed.estimator_.coef_)
        add('var route_ranking = routed.ranking_()')
        exact_list('route_ranking', routed.ranking_)
        add(f'var scoring = Dict[String, nm.NDArray[DType.{dtype}]]()')
        add(f'scoring["{score_alias}"] = score_weights.copy()')
        add('print(routed.score(X, y_score, metadata=scoring))')
        numbers.append(score)
        add(f'var terminal = LinearSVC[{label}](dual=False, tol=1e-9, max_iter=5000)')
        add('_ = terminal.set_fit_request(sample_weight="classifier_weights")')
        add('_ = terminal.set_score_request(sample_weight=True)')
        add('metadata["classifier_weights"] = score_weights.copy()')
        add('var nested = Pipeline(clone(routed), S(E(terminal^), n_features_to_select=FeatureCount(1)))')
        add('_ = nested.fit(X, y, metadata=metadata)')
        add('var prefix_ranking = nested.transformer.ranking_()')
        exact_list('prefix_ranking', nested.steps[0][1].ranking_)
        dump('nested.estimator.estimator_().selection_importances("coef_")', nested.steps[1][1].estimator_.coef_)
        add(f'scoring = Dict[String, nm.NDArray[DType.{dtype}]]()')
        add('scoring["sample_weight"] = score_weights.copy()')
        add('print(nested.score(X, y_score, metadata=scoring))')
        numbers.append(nested_score)
    if selector_name == 'RFECV':
        add('var results = selector.cv_results_()')
        for key, column in selector.cv_results_.items():
            name = f'result_{key}'
            if key == 'n_features':
                add(f'var {name} = results["{key}"][List[Int]].copy()')
                exact_list(name, column)
            elif key.endswith(('_support', '_ranking')):
                typ = 'Bool' if key.endswith('_support') else 'Int'
                add(f'var {name} = results["{key}"][List[List[{typ}]]].copy()')
                exact(f'len({name})', len(column))
                for row, values in enumerate(column):
                    exact_list(f'{name}[{row}]', values)
            else:
                dump(f'results["{key}"][nm.NDArray[DType.float64]]', column)
    return '\n'.join(lines) + '\n', numbers, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--select-from-model-only', action='store_true')
    target.add_argument('--rfe-only', action='store_true')
    parser.add_argument('--near-tie-only', action='store_true', help='Run the Float32 precision regressions only')
    args = parser.parse_args()
    assert subprocess.check_output(['git', '-C', REFERENCE, 'rev-parse', 'HEAD'], text=True).strip() == REVISION
    svc = reference_module('svm', '_classes').LinearSVC
    model = reference_module('feature_selection', '_from_model').SelectFromModel
    rfe = reference_module('feature_selection', '_rfe')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assembly = ROOT / 'builds/deps'
    count = 0
    if args.select_from_model_only:
        selectors = ('SelectFromModel',)
    elif args.rfe_only:
        selectors = ('RFE',)
    else:
        selectors = ('RFECV', 'RFE', 'SelectFromModel')
    for selector in selectors:
        cases = [('float32', 'Int64', True)]
        if not args.near_tie_only:
            cases = [('float32', 'String', False), ('float64', 'Int64', False), *cases]
        for dtype, label, near_tie in cases:
            penalty = 'l1' if selector == 'SelectFromModel' and dtype == 'float64' else 'l2'
            code, expected, comparisons = fixture(selector, dtype, label, penalty, svc, model, rfe, near_tie=near_tie)
            suffix = '-near-tie' if near_tie else ''
            source = OUTPUT / f'{selector}-{dtype}{suffix}.mojo'
            source.write_text(code)
            binary = source.with_suffix('')
            # The nested RFE Pipeline instantiates two routed selectors.
            flags = ['-O1', '--fp-mode=contract=off'] if selector == 'RFE' else ['-O3']
            with source.with_suffix('.log').open('w') as log:
                try:
                    subprocess.run(compiler_command(['mojo', 'build', *flags, '-I', assembly, source, '-o', binary]),
                                   check=True, stdout=log, stderr=log)
                except subprocess.CalledProcessError:
                    print(f'Compiler log: {log.name}', file=sys.stderr)
                    raise
            actual = np.array(subprocess.check_output([binary], text=True).split(), dtype=float)
            # LIBLINEAR termination and Float32 importance storage can round
            # coefficients and scores. Masks, class labels and folds are exact.
            tolerance = 3e-6 if dtype == 'float32' else 2e-7
            np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
            count += comparisons + len(expected)
            print(f'PASS {selector}/{dtype}{suffix}/{label}/{penalty} ({comparisons + len(expected)} comparisons)', flush=True)
    print(f'PASS LinearSVC selector parity ({count} comparisons)')


if __name__ == '__main__':
    main()
