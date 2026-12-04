"""Parity: TargetEncoder and its KFold / StratifiedKFold fold stand-in.

Native features are Moxie CategoricalColumns (string None / float NaN =
missing); sklearn receives the equivalent object/float/int arrays. Targets are
NumericLabels (Float64, Float32, Int64, including a one-column matrix) or
StringLabels. Cross-fitted fit_transform outputs, transform outputs,
encodings_, target_mean_, categories_, classes_, target_type_ and feature names
are compared exactly (rtol=0): the native code reproduces sklearn's fold
indices, NumPy's pairwise mean/variance and the pyx accumulation order.
Fold vectors from the native splitter stand-ins are compared directly with
sklearn's KFold / StratifiedKFold test indices, including random_state=None
with both global streams seeded alike. Error cases check that both sides raise.
"""
import math
import warnings

import numpy as np
import pandas as pd

from harness import Driver, oracle

oracle()
from sklearn import config_context
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, LeaveOneGroupOut, LeaveOneOut, LeavePGroupsOut,
    LeavePOut, PredefinedSplit, RepeatedKFold, RepeatedStratifiedKFold, ShuffleSplit,
    StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit, TimeSeriesSplit,
)
from sklearn.preprocessing import TargetEncoder

warnings.simplefilter('ignore')
MISSING = '<missing>'
d = Driver('target_encoder')
checks = []  # (case, name, expected, kind)


def expect(case, name, value, kind='array'):
    checks.append((case, name, value, kind))


d.prelude('''
from moxie.utils._categorical import categorical_column, CategoricalColumn, StringCategories, NumericCategories
from moxie.compose._table import ColumnTable
from moxie.metadata_routing import FitTransformGroupsRequestProvider
from moxie.utils._random import seed_global_random_state, RandomState
from moxie.model_selection import GroupKFold, IndexSplit, KFold, LeaveOneGroupOut, LeaveOneOut, PredefinedSplit, SplitLabels, StratifiedGroupKFold, StratifiedKFold
from moxie.model_selection import LeavePGroupsOut, LeavePOut, RepeatedKFold, RepeatedStratifiedKFold
from moxie.model_selection import GroupShuffleSplit, ShuffleSplit, SplitSize, StratifiedShuffleSplit, TimeSeriesSplit
from moxie.preprocessing._vocabulary import CategoryKind, StringKind, StringNaNKind, NumericKind
from moxie.preprocessing._label import LabelKind, StringLabels, NumericLabels
from moxie.preprocessing._target_encoder import kfold_test_folds, stratified_kfold_test_folds

comptime MISSING = "<missing>"

def fit_with_group_metadata[E: FitTransformGroupsRequestProvider](
    mut model: E, X: E.Input, y: E.Target, groups: E.FitTransformGroups,
) raises -> E.Transformed where conforms_to(E.Target, Copyable & Deinitable):
    var metadata = Dict[String, E.FitTransformGroups]()
    metadata["groups"] = groups.copy()
    var routed_groups = model.get_fit_transform_groups_request().route(metadata)
    if routed_groups:
        return model.fit_transform(X, Optional(y.copy()), groups=routed_groups.value())
    raise Error("Expected a groups request for the configured splitter")

def emit_list(name: String, values: List[Int]) raises:
    var array = nm.zeros[DType.int64](Shape(len(values)))
    for i in range(len(values)):
        array[Item(i)] = Int64(values[i])
    emit(name, array)

def text_categories[K: CategoryKind](name: String, categories: List[List[Optional[K.Domain.Value]]]) raises:
    for j in range(len(categories)):
        var texts = List[String]()
        for value in categories[j]:
            texts.append(K.text(value.value()) if value else String(MISSING))
        emit_names(name + "_" + String(j), texts)

def text_labels[Y: LabelKind](name: String, classes: Y.Labels) raises:
    var texts = List[String]()
    for i in range(Y.rows(classes)):
        texts.append(Y.python_str(Y.get(classes, i)))
    emit_names(name, texts)
''')


# ---- fold stand-ins ------------------------------------------------------------
def sk_folds(splitter, n, y=None):
    folds = np.full(n, -1, dtype=np.int64)
    for f, (train, test) in enumerate(splitter.split(np.zeros((n, 1)), y)):
        assert np.all(folds[test] == -1)
        folds[test] = f
        # train is the ascending complement of test, so a fold vector is exact.
        assert np.array_equal(train, np.setdiff1d(np.arange(n), test)) and np.all(np.diff(test) > 0)
    return folds


fold_cases = 0
for n, k in [(10, 3), (17, 5), (5, 5), (101, 7), (2, 2)]:
    for shuffle, seed in [(False, None), (True, 0), (True, 42), (True, 4294967295)]:
        fold_cases += 1
        tag = f'kfold_{fold_cases}'
        d.case(tag, f'emit_list("f", kfold_test_folds({n}, {k}, {shuffle}, {"None" if seed is None else seed}))')
        expect(tag, 'f', sk_folds(KFold(k, shuffle=shuffle, random_state=seed), n))
rng = np.random.RandomState(7)
label_sets = {
    'balanced': np.repeat([3, 1, 2], 10),
    'imbalanced': rng.choice([5, -1, 9, 0], 53, p=[0.5, 0.3, 0.15, 0.05]),
    'binary': rng.choice([1, 0], 31),
    'interleaved': np.tile([2, 0, 1, 1], 9),
    'singleton': np.array([0, 0, 0, 0, 1, 1, 1, 2]),
}
for name, labels in label_sets.items():
    for k in (2, 3, 5):
        for shuffle, seed in [(False, None), (True, 0), (True, 123)]:
            if np.all(k > np.bincount(np.unique(labels, return_inverse=True)[1])):
                continue
            tag = f'strat_{name}_{k}_{int(shuffle)}_{seed}'
            vec = '[' + ', '.join(str(int(v)) for v in labels) + ']'
            d.case(tag, f'var labels: List[Int] = {vec}\nemit_list("f", stratified_kfold_test_folds(labels, {k}, {shuffle}, {"None" if seed is None else seed}))')
            expect(tag, 'f', sk_folds(StratifiedKFold(k, shuffle=shuffle, random_state=seed), len(labels), labels))
# random_state=None draws from the process stream: seed both globals alike.
np.random.seed(11)
expected_none_k = sk_folds(KFold(4, shuffle=True), 23)
expected_none_s = sk_folds(StratifiedKFold(3, shuffle=True), 30, label_sets['balanced'])
d.case('kfold_global', 'seed_global_random_state(11)\nemit_list("k", kfold_test_folds(23, 4, True, None))\n'
       'var labels: List[Int] = [' + ', '.join(str(int(v)) for v in label_sets['balanced']) + ']\n'
       'emit_list("s", stratified_kfold_test_folds(labels, 3, True, None))')
expect('kfold_global', 'k', expected_none_k)
expect('kfold_global', 's', expected_none_s)
for tag, code, needle in [
    ('fold_err_samples', 'emit_list("f", kfold_test_folds(4, 5, False, None))', 'n_splits=5 greater'),
    ('fold_err_seed', 'emit_list("f", kfold_test_folds(9, 3, False, 0))', 'no effect since shuffle is False'),
    ('fold_err_members', 'var labels: List[Int] = [0, 0, 1, 1, 2]\nemit_list("f", stratified_kfold_test_folds(labels, 3, False, None))', 'number of members in each class'),
]:
    d.case(tag, code)
    expect(tag, 'error', needle, 'error')


# ---- datasets -------------------------------------------------------------------
n = 60
S = np.empty((n, 3), dtype=object)
S[:, 0] = rng.choice(['red', 'green', 'blue', 'amber', 'cyan'], n, p=[0.4, 0.25, 0.2, 0.1, 0.05])
S[:, 1] = rng.choice(['x', 'y'], n)
S[:, 2] = rng.choice(['a', 'b', 'c', None], n, p=[0.5, 0.2, 0.2, 0.1])
S_test = np.array([['red', 'x', 'a'], ['violet', 'y', None], ['cyan', 'z', 'b'], ['blue', 'x', 'q']], dtype=object)
F = np.round(rng.randn(n, 2), 0) * 1.5 + 0.0  # no negative zeros (category sign is not compared)
F[rng.rand(n, 2) < 0.1] = np.nan
F_test = np.array([[1.5, np.nan], [np.nan, 0.0], [99.0, -1.5]])
I = rng.randint(-2, 3, size=(n, 2)).astype(np.int64)
I_test = np.array([[0, 7], [2, -2]], dtype=np.int64)

y_cont = rng.randn(n) * 10 + 3
y_f32 = (rng.randn(n) * 7 + 1).astype(np.float32)
y_int = rng.randint(0, 100, n).astype(np.int64)
y_bin = rng.randint(0, 2, n).astype(np.int64)
y_bin_s = np.where(rng.rand(n) < 0.3, 'yes', 'no')
y_multi = rng.choice([4, 0, 2, 9], n).astype(np.int64)
y_multi_f = rng.choice([1.0, 2.0, 4.0], n)
y_multi_s = rng.choice(['cat', 'dog', 'eel'], n, p=[0.5, 0.3, 0.2])
y_one = np.full(n, 3, dtype=np.int64)

KIND = {'s': 'StringKind', 'n': 'StringNaNKind', 'f': 'NumericKind[DType.float64]', 'i': 'NumericKind[DType.int64]'}
DOMAIN_T = {'s': 'String', 'n': 'String', 'f': 'Float64', 'i': 'Int64'}


def nan_strings(X):
    Y = X.copy()
    Y[np.equal(Y, None)] = np.nan
    return Y


DATA = {'s': (S, S_test), 'n': (nan_strings(S), nan_strings(S_test)), 'f': (F, F_test), 'i': (I, I_test)}


def columns(kind, X):
    if kind in 'sn':
        Xs = np.where(np.equal(X, X) & np.not_equal(X, None), X, None) if kind == 'n' else X
        return '[' + ', '.join(f'categorical_column({d.optional_strings(Xs[:, j].tolist())})' for j in range(X.shape[1])) + ']'
    return '[' + ', '.join(f'categorical_column({d.input(np.ascontiguousarray(X[:, j]))})' for j in range(X.shape[1])) + ']'


def mojo_value(kind, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return 'None'
    if kind in 'sn':
        return f'Optional[String]("{v}")'
    if kind == 'f':
        return f'Optional[Float64]({float(v)!r})'
    return f'Optional[Int64]({int(v)})'


def target(y):
    if y.dtype.kind == 'U':
        return 'StringLabels', d.strings(y.tolist())
    dtype = {np.dtype(np.float64): 'DType.float64', np.dtype(np.float32): 'DType.float32', np.dtype(np.int64): 'DType.int64'}[y.dtype]
    return f'NumericLabels[{dtype}]', d.input(y)


def native_args(kind, kw):
    parts = []
    for k, v in kw.items():
        if k == 'categories':
            rows = ', '.join('[' + ', '.join(mojo_value(kind, x) for x in cats) + ']' for cats in v)
            parts.append(f'categories=Optional[List[List[Optional[{DOMAIN_T[kind]}]]]]([{rows}])')
        elif k == 'cv' and isinstance(v, (KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold)):
            shuffle = 'True' if v.shuffle else 'False'
            parts.append(f'cv={type(v).__name__}({v.n_splits}, shuffle={shuffle}, random_state={v.random_state})')
        elif k == 'cv' and isinstance(v, (LeaveOneOut, LeaveOneGroupOut)):
            parts.append(f'cv={type(v).__name__}()')
        elif k == 'cv' and isinstance(v, LeavePOut):
            parts.append(f'cv=LeavePOut({v.p})')
        elif k == 'cv' and isinstance(v, LeavePGroupsOut):
            parts.append(f'cv=LeavePGroupsOut({v.n_groups})')
        elif k == 'cv' and isinstance(v, PredefinedSplit):
            parts.append(f'cv=PredefinedSplit({d.input(v.test_fold)})')
        elif k == 'cv' and isinstance(v, (RepeatedKFold, RepeatedStratifiedKFold)):
            parts.append(f'cv={type(v).__name__}(n_splits={v.cvargs["n_splits"]}, '
                         f'n_repeats={v.n_repeats}, random_state={v.random_state})')
        elif k == 'cv' and isinstance(v, (ShuffleSplit, GroupShuffleSplit, StratifiedShuffleSplit)):
            train_size = 'None' if v.train_size is None else f'SplitSize({v.train_size})'
            test_size = 'None' if v.test_size is None else f'SplitSize({v.test_size})'
            parts.append(f'cv={type(v).__name__}({v.n_splits}, train_size={train_size}, '
                         f'test_size={test_size}, random_state={v.random_state})')
        elif k == 'cv' and isinstance(v, TimeSeriesSplit):
            parts.append(f'cv=TimeSeriesSplit({v.n_splits}, test_size={v.test_size}, gap={v.gap})')
        elif k == 'cv' and isinstance(v, list):
            indices = ', '.join(f'IndexSplit({d.input(train)}, {d.input(test)})' for train, test in v)
            parts.append(f'cv=TargetEncoderSplits([{indices}])')
        elif k == 'smooth':
            parts.append(f'smooth=Optional[Float64]({float(v)!r})')
        elif isinstance(v, str):
            parts.append(f'{k}="{v}"')
        else:
            parts.append(f'{k}={v}')
    return ', '.join(parts)


def sklearn_kw(kind, kw):
    gap = None if kind == 's' else np.nan
    out = dict(kw)
    if 'categories' in out:
        out['categories'] = [[gap if v is None else v for v in cats] for cats in out['categories']]
    return out


def text(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return MISSING
    return str(v)


def grouped_fit_transform(encoder, X, y, groups):
    with config_context(enable_metadata_routing=True):
        encoder.cv.set_split_request(groups=True)
        return encoder.fit_transform(X, y, groups=groups)


def run_case(tag, kind, y, kw, *, column_y=False, global_seed=None, test=True, groups=None):
    Xtr, Xte = DATA[kind]
    Xtr = Xtr[:len(y)]
    label_kind, y_expr = target(y.reshape(-1, 1) if column_y else y)
    native = f'TargetEncoder[{KIND[kind]}, {label_kind}]'
    C = f'List[CategoricalColumn[{KIND[kind]}.Domain]]'
    body = [f'var Xtr: {C} = {columns(kind, Xtr)}', f'var Xte: {C} = {columns(kind, Xte)}',
            f'var y = {y_expr}', f'var enc = {native}({native_args(kind, kw)})']
    if global_seed is not None:
        body.append(f'seed_global_random_state({global_seed})')
        np.random.seed(global_seed)
    ref = TargetEncoder(**sklearn_kw(kind, kw))
    y_ref = y.reshape(-1, 1) if column_y else y
    if groups is None:
        expected = ref.fit_transform(Xtr, y_ref)
        fit = 'enc.fit_transform(Xtr, y)'
    else:
        group_expr = d.strings(groups.tolist()) if groups.dtype.kind == 'U' else d.input(groups)
        fit = f'fit_with_group_metadata(enc, Xtr, y, SplitLabels({group_expr}))'
        expected = grouped_fit_transform(ref, Xtr, y_ref, groups)
    body += [f'emit("fit", {fit})',
             'for k in range(len(enc.encodings_)):\n    emit("enc_" + String(k), enc.encodings_[k])',
             'emit("mean", enc.target_mean_)',
             'var fitted_mean = enc.get_target_mean()',
             'if fitted_mean.isa[Float64]():\n    emit_scalar("fitted_mean", fitted_mean[Float64])\n'
             'else:\n    emit("fitted_mean", fitted_mean[NDArray[DType.float64]])',
             'emit_names("type", [enc.target_type_])',
             f'text_categories[{KIND[kind]}]("cat", enc.categories_)',
             'emit_names("names", enc.get_feature_names_out())',
             'emit("again", enc.transform(Xtr))']
    expect(tag, 'fit', expected)
    for k, e in enumerate(ref.encodings_):
        expect(tag, f'enc_{k}', np.asarray(e, dtype=np.float64))
    expect(tag, 'mean', np.atleast_1d(np.asarray(ref.target_mean_, dtype=np.float64)))
    expect(tag, 'fitted_mean', np.asarray(ref.target_mean_, dtype=np.float64))
    expect(tag, 'type', [ref.target_type_], 'names')
    for j, cats in enumerate(ref.categories_):
        expect(tag, f'cat_{j}', [text(v) for v in cats.tolist()], 'names')
    expect(tag, 'names', [str(v) for v in ref.get_feature_names_out()], 'names')
    expect(tag, 'again', ref.transform(Xtr))
    if ref.classes_ is None:
        body.append('emit_int("no_classes", 0 if enc.classes_ else 1)')
        expect(tag, 'no_classes', 1, 'int')
    else:
        body.append(f'text_labels[{label_kind}]("classes", enc.classes_.value())')
        expect(tag, 'classes', [str(v) for v in ref.classes_.tolist()], 'names')
    if test:
        body.append('emit("test", enc.transform(Xte))')
        expect(tag, 'test', ref.transform(Xte))
    body.append('var custom: List[String] = [' + ', '.join(f'"f{j}"' for j in range(Xtr.shape[1])) + ']')
    body.append('emit_names("custom", enc.get_feature_names_out(custom^))')
    expect(tag, 'custom', [str(v) for v in ref.get_feature_names_out([f'f{j}' for j in range(Xtr.shape[1])])], 'names')
    # Plain fit learns the same state as fit_transform.
    body.append('var plain = ' + f'{native}({native_args(kind, kw)})' + '\nplain.fit(Xtr, y)\nemit("plain", plain.transform(Xtr))')
    expect(tag, 'plain', TargetEncoder(**sklearn_kw(kind, kw)).fit(Xtr, y.reshape(-1, 1) if column_y else y).transform(Xtr))
    d.case(tag, '\n'.join(body))


def labeled_case(tag, y, *, named, groups=None, selected=False, raw_first=False):
    Xtr, Xte = DATA['s']
    Xtr = Xtr[:len(y)]
    names = ['color', 'size', 'pattern']
    y_kind, y_expr = target(y)
    native = f'TargetEncoder[StringKind, {y_kind}]'
    cv = 'GroupKFold(3)' if groups is not None else 'KFold(3)'
    body = [
        f'var Xtr: List[CategoricalColumn[StringCategories]] = {columns("s", Xtr)}',
        f'var Xte: List[CategoricalColumn[StringCategories]] = {columns("s", Xte)}',
        f'var y = {y_expr}',
        f'var enc = {native}(cv={cv})',
    ]
    train_input, test_input = 'Xtr', 'Xte'
    if named:
        for source, array in [('Xtr', Xtr), ('Xte', Xte)]:
            body.append(f'var {source}_table = ColumnTable(nm.zeros[DType.float32](Shape({len(array)}, 0)), [])')
            for j, name in enumerate(names):
                if raw_first and j == 0:
                    body.append(f'{source}_table.add_strings("{name}", {d.strings(array[:, j])})')
                else:
                    body.append(f'{source}_table.add_categorical("{name}", {source}[{j}])')
        train_input, test_input = 'Xtr_table', 'Xte_table'
        Xtr = pd.DataFrame(Xtr, columns=names, dtype=object)
        Xte = pd.DataFrame(Xte, columns=names, dtype=object)
    ref = TargetEncoder(cv=GroupKFold(3) if groups is not None else KFold(3))
    ref.set_output(transform='pandas')
    group_arg = '' if groups is None else f', groups=SplitLabels({d.input(groups)})'
    training = (
        ref.fit_transform(Xtr, y)
        if groups is None else grouped_fit_transform(ref, Xtr, y, groups)
    )
    if selected:
        body.extend([
            '_ = enc.set_output(transform="table")',
            f'var fit_result = enc.fit_transform_output({train_input}, y{group_arg})',
            f'var transform_result = enc.transform_output({test_input})',
            'ref training = fit_result[ColumnTable[DType.float64]]',
            'ref inference = transform_result[ColumnTable[DType.float64]]',
        ])
    else:
        body.extend([
            f'var training = enc.fit_transform_table({train_input}, y{group_arg})',
            f'var inference = enc.transform_table({test_input})',
        ])
    inference = ref.transform(Xte)
    for label, frame in [('training', training), ('inference', inference)]:
        body.extend([
            f'emit("{label}", {label}.values())',
            f'emit_names("{label}_names", {label}.schema().names)',
            f'emit_names("{label}_dtypes", {label}.schema().dtypes)',
        ])
        expect(tag, label, frame.to_numpy())
        expect(tag, f'{label}_names', frame.columns.tolist(), 'names')
        expect(tag, f'{label}_dtypes', frame.dtypes.astype(str).tolist(), 'names')
    if named:
        body.extend([
            '_ = enc.set_output(transform="table")',
            f'emit("dense_training", enc.fit_transform({train_input}, y{group_arg}))',
            f'emit("dense_inference", enc.transform({test_input}))',
            'emit_names("dense_input_names", enc.feature_names_in_.value())',
        ])
        expect(tag, 'dense_training', training.to_numpy())
        expect(tag, 'dense_inference', inference.to_numpy())
        expect(tag, 'dense_input_names', ref.feature_names_in_.tolist(), 'names')
    d.case(tag, '\n'.join(body))


labeled_case('labeled_continuous', y_cont, named=True)
labeled_case('labeled_binary', y_bin, named=False)
labeled_case('labeled_multiclass', y_multi_s, named=True)
groups_for_labels = np.arange(n, dtype=np.int64) % 6
labeled_case('labeled_grouped', y_cont, named=True, groups=groups_for_labels)
labeled_case('labeled_grouped_positional', y_cont, named=False, groups=groups_for_labels)
labeled_case('selected_multiclass', y_multi_s, named=True, selected=True)
labeled_case('selected_grouped', y_cont, named=True, groups=groups_for_labels, selected=True)
labeled_case('selected_grouped_raw', y_cont, named=True, groups=groups_for_labels, selected=True, raw_first=True)
labeled_case('selected_grouped_positional', y_cont, named=False, groups=groups_for_labels, selected=True)


seeded = dict(random_state=0)
for kind in 'snfi':
    run_case(f'cont_{kind}', kind, y_cont, seeded)
    run_case(f'bin_{kind}', kind, y_bin, dict(random_state=3))
    run_case(f'multi_{kind}', kind, y_multi, dict(random_state=5, cv=3))
for smooth in (0.0, 5.0, 1e6):
    run_case(f'smooth_{smooth}_cont', 's', y_cont, dict(random_state=1, smooth=smooth))
    run_case(f'smooth_{smooth}_multi', 'f', y_multi_s, dict(random_state=1, smooth=smooth))
run_case('f32', 's', y_f32, dict(random_state=2))
run_case('f32_smooth', 'f', y_f32, dict(random_state=2, smooth=2.5))
run_case('int_cont', 's', y_int, dict(random_state=4, target_type='continuous'))
run_case('int_auto_multi', 'i', y_int, dict(random_state=4, cv=2))
run_case('bin_strings', 's', y_bin_s, dict(random_state=9))
run_case('multi_strings', 'n', y_multi_s, dict(random_state=9, cv=4))
run_case('multi_floats', 's', y_multi_f, dict(random_state=8))
run_case('noshuffle_cont', 's', y_cont, dict(shuffle=False, cv=4))
run_case('noshuffle_bin', 'f', y_bin, dict(shuffle=False, cv=2))
run_case('noshuffle_multi', 'i', y_multi, dict(shuffle=False))
run_case('shuffle_true', 's', y_bin, dict(shuffle=True, random_state=77, cv=2))
run_case('column_y', 's', y_cont, dict(random_state=6), column_y=True)
run_case('forced_binary', 's', y_multi, dict(random_state=6, target_type='binary'))
run_case('forced_binary_cont', 'f', y_cont, dict(random_state=6, target_type='binary', smooth=1.0))
run_case('forced_cont', 's', y_bin, dict(random_state=6, target_type='continuous'))
run_case('forced_multi', 's', y_multi_f, dict(random_state=6, target_type='multiclass'))
run_case('one_class', 'i', y_one, dict(random_state=6, target_type='multiclass'))
run_case('global_default', 's', y_cont, {}, global_seed=1234)
run_case('global_multi', 'n', y_multi, dict(cv=3), global_seed=99)
run_case('none_cv_cont', 's', y_cont, dict(cv=None, random_state=42))
run_case('none_cv_binary', 's', y_bin, dict(cv=None, shuffle=False))
run_case('none_cv_multiclass', 'n', y_multi_s, dict(cv=None), global_seed=42)
run_case('explicit_kfold', 's', y_cont, dict(cv=KFold(4, shuffle=True, random_state=42)))
run_case('explicit_kfold_binary', 's', y_bin, dict(cv=KFold(4), shuffle=True, random_state=42))
run_case('explicit_stratified', 's', y_multi_s, dict(cv=StratifiedKFold(4, shuffle=True, random_state=42)))
run_case('explicit_stratified_global', 's', y_bin, dict(cv=StratifiedKFold(4, shuffle=True)), global_seed=42)
group_ids = np.arange(n, dtype=np.int64) % 9
group_names = np.asarray([f'team-{i}' for i in group_ids])
run_case('group_kfold_int', 's', y_cont, dict(cv=GroupKFold(4)), groups=group_ids)
run_case('group_kfold_shuffled', 's', y_cont,
         dict(cv=GroupKFold(4, shuffle=True, random_state=42)), groups=group_names)
run_case('group_kfold_global', 's', y_cont, dict(cv=GroupKFold(4, shuffle=True)),
         global_seed=42, groups=group_names)
run_case('stratified_group_kfold', 's', y_multi_s, dict(cv=StratifiedGroupKFold(4)),
         groups=group_ids)
run_case('stratified_group_kfold_shuffled', 's', y_bin, dict(cv=StratifiedGroupKFold(4, shuffle=True, random_state=42)),
         groups=group_names)
run_case('leave_one_out', 's', y_cont, dict(cv=LeaveOneOut()))
run_case('leave_one_group_out', 's', y_multi_s,
         dict(cv=LeaveOneGroupOut(), categories=[['red'], ['x'], ['a']]), groups=group_names[::-1])
run_case('leave_p_out', 's', y_cont, dict(cv=LeavePOut(1)))
run_case('leave_p_groups_out', 's', y_multi_s,
         dict(cv=LeavePGroupsOut(1), categories=[['red'], ['x'], ['a']]), groups=group_names[::-1])
predefined = np.resize(np.array([8, -2, 4, 8], dtype=np.int64), n)
run_case('predefined_continuous', 's', y_cont, dict(cv=PredefinedSplit(predefined)))
run_case('predefined_multiclass', 's', y_multi_s,
         dict(cv=PredefinedSplit(predefined), categories=[['red'], ['x'], ['a']]))
run_case('predefined_one_fold', 's', y_cont, dict(cv=PredefinedSplit(np.zeros_like(predefined))))
run_case('repeated_kfold', 's', y_cont, dict(cv=RepeatedKFold(n_splits=4, n_repeats=1, random_state=0)))
run_case('repeated_stratified', 's', y_multi_s,
         dict(cv=RepeatedStratifiedKFold(n_splits=4, n_repeats=1, random_state=42)))
run_case('repeated_kfold_global', 's', y_cont,
         dict(cv=RepeatedKFold(n_splits=4, n_repeats=1)), global_seed=42)
run_case('repeated_stratified_global', 's', y_bin,
         dict(cv=RepeatedStratifiedKFold(n_splits=4, n_repeats=1)), global_seed=42)
run_case('shuffle_partition', 's', y_cont[:8],
         dict(cv=ShuffleSplit(2, test_size=0.5, random_state=131)))
run_case('stratified_shuffle_partition', 's', np.resize([2.25, 10.25], 8),
         dict(cv=StratifiedShuffleSplit(2, test_size=0.5, random_state=3)), column_y=True)
run_case('stratified_shuffle_string_labels', 's', np.resize(['a', 'z'], 8),
         dict(cv=StratifiedShuffleSplit(2, test_size=0.5, random_state=3)))
two_group_names = np.where(group_ids % 2 == 0, 'team-a', 'team-b')
run_case('group_shuffle_partition', 's', y_multi_s,
         dict(cv=GroupShuffleSplit(2, test_size=1, random_state=0)), groups=two_group_names)
run_case('group_shuffle_global', 's', y_cont,
         dict(cv=GroupShuffleSplit(2, test_size=1)), global_seed=0, groups=two_group_names)
test_parts = [np.arange(start, n, 3, dtype=np.int64)[::-1] for start in range(3)]
custom_cv = [
    (np.resize(test_parts[(i + 1) % 3][::2], 13), test)
    for i, test in enumerate(test_parts)
]
run_case('explicit_pairs_cont', 's', y_cont, dict(cv=custom_cv, smooth=0.0))
run_case('explicit_pairs_multi', 's', y_multi_s, dict(cv=custom_cv))
run_case('explicit_pairs_unknown', 's', y_cont,
         dict(cv=custom_cv, categories=[['red'], ['x'], ['a']]))
run_case('explicit_pairs_single', 's', y_cont,
         dict(cv=[(np.arange(0, n, 2, dtype=np.int64), np.arange(n, dtype=np.int64))]))
# A caller-owned RandomState (sklearn: a RandomState instance) advances across calls.
for tag, kind, y in [('rng_cont', 's', y_cont), ('rng_multi', 'f', y_multi_s)]:
    Xtr, _ = DATA[kind]
    label_kind, y_expr = target(y)
    ref = TargetEncoder(random_state=np.random.RandomState(5), cv=3)
    first, second = ref.fit_transform(Xtr, y), ref.fit_transform(Xtr, y)
    d.case(tag, f'var Xtr: List[CategoricalColumn[{KIND[kind]}.Domain]] = {columns(kind, Xtr)}\nvar y = {y_expr}\n'
           f'var enc = TargetEncoder[{KIND[kind]}, {label_kind}](cv=3)\nvar rng = RandomState(5)\n'
           'emit("first", enc.fit_transform(Xtr, y, rng))\nemit("second", enc.fit_transform(Xtr, y, rng))')
    expect(tag, 'first', first)
    expect(tag, 'second', second)
rs = np.random.RandomState(21)
expected_rng = [sk_folds(KFold(3, shuffle=True, random_state=rs), 14) for _ in range(2)]
d.case('kfold_rng', 'var rng = RandomState(21)\nemit_list("a", kfold_test_folds(14, 3, True, rng))\nemit_list("b", kfold_test_folds(14, 3, True, rng))')
expect('kfold_rng', 'a', expected_rng[0])
expect('kfold_rng', 'b', expected_rng[1])
rs = np.random.RandomState(22)
labels = label_sets['imbalanced']
expected_rng = [sk_folds(StratifiedKFold(3, shuffle=True, random_state=rs), len(labels), labels) for _ in range(2)]
d.case('strat_rng', 'var rng = RandomState(22)\nvar labels: List[Int] = [' + ', '.join(str(int(v)) for v in labels) + ']\n'
       'emit_list("a", stratified_kfold_test_folds(labels, 3, True, rng))\nemit_list("b", stratified_kfold_test_folds(labels, 3, True, rng))')
expect('strat_rng', 'a', expected_rng[0])
expect('strat_rng', 'b', expected_rng[1])
# Explicit categories: an unseen training value is unknown (-1) and every
# unknown row ends with the last fold's training mean.
run_case('explicit_s', 's', y_cont, dict(random_state=0, categories=[['red', 'green', 'blue', 'amber', 'violet'], ['y', 'x'], ['c', 'b', 'a', None]]))
run_case('explicit_multi', 's', y_multi, dict(random_state=0, smooth=3.0, categories=[['red', 'green', 'blue'], ['x', 'y', 'z'], ['a', 'b', 'c', None]]))
run_case('explicit_f', 'f', y_bin, dict(random_state=0, categories=[[-1.5, 0.0, 1.5, None], [-3.0, 0.0, 3.0]]))

# Feature names recorded by fit_named.
Xtr, _ = DATA['s']
d.case('named', f'var Xtr: List[CategoricalColumn[StringCategories]] = {columns("s", Xtr)}\nvar y = {target(y_multi)[1]}\n'
       'var enc = TargetEncoder[StringKind, NumericLabels[DType.int64]](random_state=0)\n'
       'var names: List[String] = ["colour", "axis", "letter"]\nenc.fit_named(Xtr, names, y)\nemit_names("names", enc.get_feature_names_out())')
named = TargetEncoder(random_state=0).fit(Xtr, y_multi)
named.feature_names_in_ = np.array(['colour', 'axis', 'letter'], dtype=object)  # as a DataFrame fit records
expect('named', 'names', [str(v) for v in named.get_feature_names_out()], 'names')


# ---- errors ---------------------------------------------------------------------
def sk_raises(fn):
    try:
        fn()
    except (ValueError, TypeError, IndexError):
        return
    raise SystemExit(f'reference did not raise: {fn}')


S_small, y_small = S[:6], y_cont[:6]
errors = {
    'target_type': ('TargetEncoder[StringKind](target_type="foo")', 'fit(Xs, yc)',
                    lambda: TargetEncoder(target_type='foo').fit(S_small, y_small), "'target_type' parameter"),
    'smooth': ('TargetEncoder[StringKind](smooth=Optional[Float64](-1.0))', 'fit(Xs, yc)',
               lambda: TargetEncoder(smooth=-1.0).fit(S_small, y_small), "'smooth' parameter"),
    'cv': ('TargetEncoder[StringKind](cv=1)', 'fit(Xs, yc)', lambda: TargetEncoder(cv=1).fit(S_small, y_small), "'cv' parameter"),
    'random_state': ('TargetEncoder[StringKind](random_state=-1)', 'fit(Xs, yc)',
                     lambda: TargetEncoder(random_state=-1).fit(S_small, y_small), "'random_state' parameter"),
    'length': ('TargetEncoder[StringKind]()', 'fit(Xs, y5)', lambda: TargetEncoder().fit(S_small, y_small[:5]), 'inconsistent numbers of samples: [6, 5]'),
    'multioutput': ('TargetEncoder[StringKind]()', 'fit(Xs, y2)', lambda: TargetEncoder().fit(S_small, np.c_[y_small, y_small]), "inferred to be 'continuous-multioutput'"),
    'nan_y': ('TargetEncoder[StringKind]()', 'fit(Xs, ynan)', lambda: TargetEncoder().fit(S_small, np.r_[y_small[:5], np.nan]), 'contains NaN'),
    'nan_y_cont': ('TargetEncoder[StringKind](target_type="continuous")', 'fit(Xs, ynan)',
                   lambda: TargetEncoder(target_type='continuous').fit(S_small, np.r_[y_small[:5], np.nan]), 'contains NaN'),
    'nan_y_binary_cv': ('TargetEncoder[StringKind](target_type="binary", random_state=0, cv=2)', 'fit_transform(Xs, ynan)',
                        lambda: TargetEncoder(target_type='binary', random_state=0, cv=2).fit_transform(S_small, np.r_[y_small[:5], np.nan]), 'contains NaN'),
    'noshuffle_seed': ('TargetEncoder[StringKind](shuffle=False, random_state=0)', 'fit_transform(Xs, yc)',
                       lambda: TargetEncoder(shuffle=False, random_state=0).fit_transform(S_small, y_small), 'no effect since shuffle is False'),
    'cv_samples': ('TargetEncoder[StringKind](cv=7, random_state=0)', 'fit_transform(Xs, yc)',
                   lambda: TargetEncoder(cv=7, random_state=0).fit_transform(S_small, y_small), 'n_splits=7 greater'),
    'cv_members': ('TargetEncoder[StringKind](cv=4, random_state=0)', 'fit_transform(Xs, yb)',
                   lambda: TargetEncoder(cv=4, random_state=0).fit_transform(S_small, np.array([0, 0, 0, 1, 1, 1])), 'number of members in each class'),
    'multi_two': ('TargetEncoder[StringKind](target_type="multiclass")', 'fit(Xs, yb)',
                  lambda: TargetEncoder(target_type='multiclass').fit(S_small, np.array([0, 0, 0, 1, 1, 1])), 'exactly 2 classes'),
    'multi_continuous': ('TargetEncoder[StringKind](target_type="multiclass")', 'fit(Xs, yc)',
                         lambda: TargetEncoder(target_type='multiclass').fit(S_small, y_small), 'Unknown label type'),
    'unfitted': ('TargetEncoder[StringKind]()', 'transform(Xs)', None, 'NotFittedError'),
    'features': ('TargetEncoder[StringKind]()', 'fit(Xs, yc)\nvar narrow: List[CategoricalColumn[StringCategories]] = [Xs[0].copy()]\n_ = enc.transform(narrow)',
                 lambda: TargetEncoder().fit(S_small, y_small).transform(S_small[:, :1]), 'is expecting 3 features'),
    'string_cont': ('TargetEncoder[StringKind, StringLabels](target_type="continuous")', 'fit(Xs, ys)',
                    lambda: TargetEncoder(target_type='continuous').fit(S_small, np.array(list('abcabc'))), 'TypeError'),
}
for name, (ctor, call, reference, needle) in errors.items():
    if reference is not None:
        sk_raises(reference)
    yb = d.input(np.array([0, 0, 0, 1, 1, 1], dtype=np.int64))
    body = (f'var Xs: List[CategoricalColumn[StringCategories]] = {columns("s", S_small)}\n'
            f'var yc = {d.input(y_small)}\nvar y5 = {d.input(y_small[:5])}\nvar y2 = {d.input(np.c_[y_small, y_small])}\n'
            f'var ynan = {d.input(np.r_[y_small[:5], np.nan])}\nvar yb = {yb}\nvar ys = {d.strings(list("abcabc"))}\n')
    if 'yb' in call or name == 'multi_two':
        ctor = ctor.replace('TargetEncoder[StringKind]', 'TargetEncoder[StringKind, NumericLabels[DType.int64]]')
    first, _, rest = call.partition('\n')
    body += f'var enc = {ctor}\n_ = enc.{first}' if first.startswith(('transform', 'fit_transform')) else f'var enc = {ctor}\nenc.{first}'
    if rest:
        body += '\n' + rest
    d.case(f'err_{name}', body)
    expect(f'err_{name}', 'error', needle, 'error')

for tag, splits in [
    ('overlap', [custom_cv[0], *custom_cv]),
    ('missing', custom_cv[:-1]),
]:
    sk_raises(lambda: TargetEncoder(cv=splits).fit_transform(S, y_cont))
    d.case(f'err_{tag}',
           f'var X: List[CategoricalColumn[StringCategories]] = {columns("s", S)}\n'
           f'var enc = TargetEncoder({native_args("s", dict(cv=splits))})\n'
           f'_ = enc.fit_transform(X, {d.input(y_cont)})')
    expect(f'err_{tag}', 'error', 'must cover each sample index exactly once', 'error')

for tag, test_fold, needle in [
    ('predefined_short', predefined[:-1], 'one test_fold entry per input row'),
    ('predefined_long', np.append(predefined, 8), 'one test_fold entry per input row'),
    ('predefined_training_only', np.where(predefined == -2, -1, predefined), 'must cover each sample index exactly once'),
]:
    splitter = PredefinedSplit(test_fold)
    sk_raises(lambda: TargetEncoder(cv=splitter).fit_transform(S, y_cont))
    d.case(f'err_{tag}',
           f'var X: List[CategoricalColumn[StringCategories]] = {columns("s", S)}\n'
           f'var enc = TargetEncoder({native_args("s", dict(cv=splitter))})\n'
           f'_ = enc.fit_transform(X, {d.input(y_cont)})')
    expect(f'err_{tag}', 'error', needle, 'error')

for tag, splitter, groups, needle in [
    ('group_shuffle_missing', GroupShuffleSplit(2, random_state=0), None, 'groups are required'),
    ('group_shuffle_overlap', GroupShuffleSplit(2, test_size=1, random_state=1), group_ids % 2,
     'must cover each sample index exactly once'),
    ('group_missing', GroupKFold(4), None, 'groups are required'),
    ('group_length', GroupKFold(4), group_ids[:-1], 'matching length'),
    ('group_count', GroupKFold(4), group_ids % 2, 'exceeds group count'),
    ('group_target', StratifiedGroupKFold(4), group_ids, 'Supported target types'),
    ('leave_group_missing', LeaveOneGroupOut(), None, 'groups are required'),
    ('leave_group_length', LeaveOneGroupOut(), group_ids[:-1], 'matching length'),
    ('leave_group_single', LeaveOneGroupOut(), np.zeros_like(group_ids), 'leave-out count'),
    ('leave_p_groups_overlap', LeavePGroupsOut(2), group_ids, 'must cover each sample index exactly once'),
    ('leave_p_groups_too_many', LeavePGroupsOut(2), group_ids % 2, 'leave-out count'),
]:
    sk_raises(lambda: grouped_fit_transform(TargetEncoder(cv=splitter), S, y_cont, groups))
    native_groups = '' if groups is None else f', groups=SplitLabels({d.input(groups)})'
    d.case(f'err_{tag}',
           f'var X: List[CategoricalColumn[StringCategories]] = {columns("s", S)}\n'
           f'var enc = TargetEncoder({native_args("s", dict(cv=splitter))})\n'
           f'_ = enc.fit_transform(X, {d.input(y_cont)}{native_groups})')
    expect(f'err_{tag}', 'error', needle, 'error')

for tag, splitter, y, needle in [
    ('shuffle_incomplete', ShuffleSplit(1, random_state=0), y_cont,
     'must cover each sample index exactly once'),
    ('stratified_shuffle_overlaps', StratifiedShuffleSplit(3, test_size=0.5, random_state=0), y_bin,
     'must cover each sample index exactly once'),
    ('shuffle_size_invalid', ShuffleSplit(2, test_size=n, random_state=0), y_cont,
     'size count must be positive and smaller than population'),
    ('time_series_incomplete', TimeSeriesSplit(3, gap=1), y_cont,
     'must cover each sample index exactly once'),
    ('time_series_size_invalid', TimeSeriesSplit(3, test_size=n), y_cont,
     'insufficient samples'),
    ('leave_p_overlap', LeavePOut(2), y_cont, 'must cover each sample index exactly once'),
    ('leave_p_too_many', LeavePOut(n), y_cont, 'leave-out count'),
    ('repeat_kfold_overlap', RepeatedKFold(n_splits=3, n_repeats=2, random_state=0), y_cont,
     'must cover each sample index exactly once'),
    ('repeat_stratified_overlap', RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=0), y_bin,
     'must cover each sample index exactly once'),
    ('repeat_too_many_folds', RepeatedKFold(n_splits=n + 1, n_repeats=1, random_state=0), y_cont,
     'exceeds sample count'),
    ('repeat_stratified_continuous', RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=0), y_cont,
     'Supported target types'),
]:
    sk_raises(lambda: TargetEncoder(cv=splitter).fit_transform(S, y))
    label_kind, y_expr = target(y)
    d.case(f'err_{tag}',
           f'var X: List[CategoricalColumn[StringCategories]] = {columns("s", S)}\n'
           f'var enc = TargetEncoder[StringKind, {label_kind}]({native_args("s", dict(cv=splitter))})\n'
           f'_ = enc.fit_transform(X, {y_expr})')
    expect(f'err_{tag}', 'error', needle, 'error')

# Mojo uses None for sklearn's "deprecated" sentinel.
for tag, kwargs, native_kwargs, caller_rng in [
    ('defaults', {}, 'random_state=None', False),
    ('shuffle_false', {'shuffle': False}, 'shuffle=False', False),
    ('seed_zero', {'random_state': 0}, 'random_state=0', False),
    ('both', {'shuffle': True, 'random_state': 0}, 'shuffle=True, random_state=0', False),
    ('splitter', {'cv': KFold(5), 'shuffle': False}, 'cv=KFold(5), shuffle=False', False),
    ('caller_rng', {'random_state': np.random.RandomState(0)}, '', True),
    ('small_integer_cv', {'cv': 5, 'shuffle': False}, 'cv=5, shuffle=False', False),
    ('small_none_cv', {'cv': None}, 'cv=None', False),
    ('small_caller_rng', {'random_state': np.random.RandomState(0)}, '', True),
    ('small_stratified', {'cv': StratifiedKFold(5)}, 'cv=StratifiedKFold(5)', False),
    ('small_repeated', {'cv': RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0)},
     'cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0)', False),
    ('small_repeated_global', {'cv': RepeatedStratifiedKFold(n_splits=5, n_repeats=1)},
     'cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=1)', False),
    ('small_grouped', {'cv': StratifiedGroupKFold(5)}, 'cv=StratifiedGroupKFold(5)', False),
    ('small_non_stratified', {'cv': KFold(5)}, 'cv=KFold(5)', False),
]:
    case = f'warning_{tag}'
    y_warning = (np.arange(n) < 2).astype(np.float64) if tag.startswith('small_') else y_cont
    grouped = tag == 'small_grouped'
    fit_metadata = {'groups': group_names} if grouped else {}
    enc = TargetEncoder(**kwargs)
    np.random.seed(42)
    with config_context(enable_metadata_routing=grouped), warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        expected_encoding = enc.fit_transform(S, y_warning, **fit_metadata)
        enc.transform(S)
    expect(case, 'encoding', expected_encoding)
    expect(case, 'cross_fit_warnings',
           [f'{w.category.__name__}: {w.message}' for w in recorded], 'names')
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        enc.fit(S, y_warning)
    expect(case, 'fit_warnings',
           [f'{w.category.__name__}: {w.message}' for w in recorded], 'names')
    rng_decl = 'var rng = RandomState(0)\n' if caller_rng else ''
    fit_arg = ', rng' if caller_rng else ''
    if grouped:
        groups_expr = ', '.join(f'"{group}"' for group in group_names)
        fit_arg = f', groups=SplitLabels(List[String]([{groups_expr}]))'
    d.case(case, f'''
var X: List[CategoricalColumn[StringCategories]] = {columns("s", S)}
var y = {d.input(y_warning)}
var enc = TargetEncoder({native_kwargs})
seed_global_random_state(42)
{rng_decl}emit("encoding", enc.fit_transform(X, y{fit_arg}))
_ = enc.transform(X)
var messages: List[String] = []
for warning in enc.fit_warnings:
    messages.append(warning.category + ": " + warning.message)
emit_names("cross_fit_warnings", messages)
_ = enc.fit(X, y)
messages.clear()
for warning in enc.fit_warnings:
    messages.append(warning.category + ": " + warning.message)
emit_names("fit_warnings", messages)
''')

out = d.run(imports='from moxie.preprocessing import TargetEncoder, TargetEncoderSplits')

for case, name, value, kind in checks:
    got = out.get(case, {})
    label = f'{case}.{name}'
    if kind == 'error':
        d.raises(label, got.get('error'), value)
    elif name not in got and 'error' in got:
        d.close(label, got['error'], 0)
    elif kind == 'array':
        d.close(label, got.get(name, 'missing'), value, rtol=0, atol=0)
    else:
        d.equal(label, got.get(name), value)
d.finish()
