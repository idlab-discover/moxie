"""Differential dense KNNImputer checks against the pinned sklearn source body."""
from pathlib import Path
import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import warnings
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT.parents[2]/'scikit-learn'
REVISION = '4358542a1bd39af2e7e1cbace8b9fed067473c5b'
assert subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip() == REVISION
output_source = 'sklearn/utils/_set_output.py'
files = ['sklearn/impute/_knn.py', 'sklearn/impute/_base.py', 'sklearn/impute/tests/test_knn.py',
         output_source]
assert not subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain','--',*files],text=True)
sys.path.insert(0, str(ROOT/'algorithms/simple/tests'))
from oracle import load
base = load()
output_spec = importlib.util.spec_from_file_location('sklearn.utils._set_output_pinned',
                                                    SOURCE/output_source)
output = importlib.util.module_from_spec(output_spec)
output_spec.loader.exec_module(output)
import sklearn.impute._base
previous = sys.modules['sklearn.impute._base']
sys.modules['sklearn.impute._base'] = base
try:
    path = SOURCE/'sklearn/impute/_knn.py'
    spec = importlib.util.spec_from_file_location('sklearn.impute._knn_pinned', path)
    oracle = importlib.util.module_from_spec(spec)
    with patch('sklearn.utils._set_output._wrap_method_output', output._wrap_method_output):
        spec.loader.exec_module(oracle)
finally:
    sys.modules['sklearn.impute._base'] = previous
assert inspect.unwrap(oracle.KNNImputer.transform).__code__.co_filename == str(path)
assert oracle.KNNImputer.__mro__[1] is base._BaseImputer
sys.path.insert(0, str(ROOT/'tools'))
from check import compile_source, run

lines = ['''import numojo as nm
from moxie.compose import ColumnTable
from moxie.impute import KNNImputer
from moxie.impute._plumbing import MissingValue
from moxie.neighbors._contracts import DenseMetric
from moxie.neighbors._distance import Metric
from moxie.neighbors._query_engine import NeighborWeights
from std.math import isnan, abs

@no_inline
def emit[dtype: DType](name: String, X: nm.NDArray[dtype], names: List[String]) raises:
    print("R", name, X.shape[0], X.shape[1], len(names))
    for row in range(X.shape[0]):
        for col in range(X.shape[1]):
            print(Float64(X.unsafe_get(row * Int(X.strides[0]) + col * Int(X.strides[1]))))
    for feature in names: print(feature)

@no_inline
def exercise[dtype: DType](name: String, X: nm.NDArray[dtype], T: nm.NDArray[dtype], k: Int, weights: String, keep: Bool, indicator: Bool, marker: SIMD[dtype, 1]) raises:
    var model = KNNImputer[dtype](missing_values=MissingValue[dtype](marker), n_neighbors=k, weights=weights, keep_empty_features=keep, add_indicator=indicator)
    model.fit(X)
    emit(name, model.transform(T), model.get_feature_names_out())

def exercise_labeled[dtype: DType](
    name: String, X: nm.NDArray[dtype], T: nm.NDArray[dtype], keep: Bool,
) raises:
    var names: List[String] = ["age", "empty", "count"]
    var model = KNNImputer[dtype](n_neighbors=2, add_indicator=True, keep_empty_features=keep)
    var fitted = model.fit_transform_table(ColumnTable(X, names))
    emit(name + "_fit", fitted.values(), fitted.schema().names)
    var transformed = model.transform_table(ColumnTable(T, names))
    emit(name + "_transform", transformed.values(), transformed.schema().names)
    _ = model.set_output(transform="table")
    var selected_fit = model.fit_transform_output(ColumnTable(X, names))
    var selected_replay = model.transform_output(ColumnTable(T, names))
    emit(name + "_fit_selected", selected_fit[ColumnTable[dtype]].values(),
         selected_fit[ColumnTable[dtype]].schema().names)
    emit(name + "_transform_selected", selected_replay[ColumnTable[dtype]].values(),
         selected_replay[ColumnTable[dtype]].schema().names)

def exercise_boolean_output(
    name: String, X: nm.NDArray[DType.bool], T: nm.NDArray[DType.bool],
    mut model: KNNImputer[DType.float64],
) raises:
    comptime Table = ColumnTable[DType.float64]
    var dense_fit: nm.NDArray[DType.float64] = model.fit_transform(X)
    emit(name + "_fit_dense", dense_fit, model.get_feature_names_out())
    var fitted: Table = model.fit_transform_table(X)
    emit(name + "_fit_table", fitted.values(), fitted.schema().names)
    var replay: Table = model.transform_table(T)
    emit(name + "_replay_table", replay.values(), replay.schema().names)
    _ = model.set_output(transform="table")
    var selected_fit = model.fit_transform_output(X)
    emit(name + "_fit_selected", selected_fit[Table].values(), selected_fit[Table].schema().names)
    var selected_replay = model.transform_output(T)
    emit(name + "_replay_selected", selected_replay[Table].values(), selected_replay[Table].schema().names)

def numeric_table[dtype: DType, ratio_dtype: DType](
    X: nm.NDArray[dtype], ratio: nm.NDArray[ratio_dtype],
    count: nm.NDArray[DType.int64], active: nm.NDArray[DType.bool],
) raises -> ColumnTable[dtype]:
    var table = ColumnTable(X, [String("height")])
    table.add_numeric("count", count, position=0)
    table.add_numeric("ratio", ratio)
    table.add_numeric("active", active, position=1)
    return table^

def exercise_numeric_table[dtype: DType](
    name: String, X: ColumnTable[dtype], T: ColumnTable[dtype],
) raises:
    var model = KNNImputer[dtype](n_neighbors=2, add_indicator=True)
    var fit = model.fit_transform(X)
    emit(name + "_fit_array", fit, model.get_feature_names_out())
    var labeled = model.fit_transform_table(X)
    emit(name + "_fit_table", labeled.values(), labeled.schema().names)
    _ = model.fit(X)
    emit(name + "_transform_array", model.transform(T), model.get_feature_names_out())
    var replay = model.transform_table(T)
    emit(name + "_transform_table", replay.values(), replay.schema().names)
    _ = model.set_output(transform="table").set_output(transform="default")
    var selected_fit = model.fit_transform_output(X)
    var selected_replay = model.transform_output(T)
    emit(name + "_fit_selected", selected_fit[nm.NDArray[dtype]], model.get_feature_names_out())
    emit(name + "_transform_selected", selected_replay[nm.NDArray[dtype]], model.get_feature_names_out())

struct Ones(NeighborWeights):
    def __init__(out self):
        pass
    def apply(self, distances: nm.NDArray[DType.float64], offsets: List[Int]) raises -> nm.NDArray[DType.float64]:
        return nm.ones[DType.float64](nm.Shape(distances.size))

struct Zeros(NeighborWeights):
    def __init__(out self):
        pass
    def apply(self, distances: nm.NDArray[DType.float64], offsets: List[Int]) raises -> nm.NDArray[DType.float64]:
        return nm.zeros[DType.float64](nm.Shape(distances.size))

struct WideWeights(NeighborWeights):
    def __init__(out self):
        pass
    def apply(self, distances: nm.NDArray[DType.float64], offsets: List[Int]) raises -> nm.NDArray[DType.float64]:
        return nm.full[DType.float64](nm.Shape(distances.size), 1e50)

struct SignedWeights(NeighborWeights):
    def __init__(out self):
        pass
    def apply(self, distances: nm.NDArray[DType.float64], offsets: List[Int]) raises -> nm.NDArray[DType.float64]:
        var result = nm.zeros[DType.float64](nm.Shape(distances.size))
        for i in range(distances.size): result.unsafe_set(i, Float64(1) if distances.unsafe_get(i) == 0 else Float64(-1))
        return result^

struct L1(DenseMetric):
    comptime dtype = DType.float64
    def __init__(out self):
        pass
    def validate_features(self, n_features: Int) raises:
        pass
    def distance(self, x: nm.NDArray[DType.float64], i: Int, y: nm.NDArray[DType.float64], j: Int) raises -> Float64:
        var total = Float64(0)
        for col in range(x.shape[1]):
            var a = x.unsafe_get(i * Int(x.strides[0]) + col * Int(x.strides[1]))
            var b = y.unsafe_get(j * Int(y.strides[0]) + col * Int(y.strides[1]))
            if not isnan(a) and not isnan(b): total += abs(a-b)
        return total
''']
expected = {}
promoted = {}
cases = 0

def scalar(value):
    return 'Float64("nan")' if np.isnan(value) else f'Float64({float(value)!r})'

def array(name, values, dtype):
    lines.append(f'    var {name} = nm.zeros[DType.{dtype}](nm.Shape({values.shape[0]}, {values.shape[1]}))')
    for i, value in enumerate(values.flat):
        lines.append(f'    {name}.unsafe_set({i}, {scalar(value)}.cast[DType.{dtype}]())')

def add(X, T, dtype, *, k=5, weights='uniform', keep=False, indicator=False, marker=np.nan):
    global cases
    X, T = np.array(X, dtype=dtype), np.array(T, dtype=dtype)
    model = oracle.KNNImputer(n_neighbors=k, weights=weights, missing_values=marker,
                              keep_empty_features=keep, add_indicator=indicator).fit(X)
    name = f'c{cases}'
    expected[name] = (model.transform(T), list(model.get_feature_names_out()), dtype)
    if dtype == 'float32':
        promoted[name] = oracle.KNNImputer(n_neighbors=k, weights=weights, missing_values=marker,
            keep_empty_features=keep, add_indicator=indicator).fit(X.astype('float64')).transform(T.astype('float64'))
    lines.extend(['@no_inline', f'def case{cases}() raises:'])
    array('X', X, dtype); array('T', T, dtype)
    lines.append(f'    exercise("{name}", X, T, {k}, "{weights}", {keep}, {indicator}, {scalar(marker)}.cast[DType.{dtype}]())')
    cases += 1

def add_labeled(dtype, keep):
    global cases
    names = ["age", "empty", "count"]
    X = np.array([[1, np.nan, np.nan], [3, np.nan, 4], [5, np.nan, 6]], dtype=dtype)
    T = np.array([[np.nan, 9, 2], [7, np.nan, np.nan]], dtype=dtype)
    frames = [pd.DataFrame(values, columns=names) for values in (X, T)]
    model = oracle.KNNImputer(n_neighbors=2, add_indicator=True, keep_empty_features=keep)
    name = f'c{cases}'
    if keep:
        # pandas output cannot assign the shorter names returned by the pinned model.
        with np.testing.assert_raises_regex(ValueError, "Length mismatch"):
            model.set_output(transform="pandas").fit_transform(frames[0])
        model.set_output(transform="default")
        labeled_names = names + ["missingindicator_empty", "missingindicator_count"]
        fit = model.fit_transform(frames[0])
        replay = model.transform(frames[1])
    else:
        model.set_output(transform="pandas")
        fit = model.fit_transform(frames[0])
        replay = model.transform(frames[1])
        labeled_names = fit.columns.tolist()
        assert replay.columns.tolist() == labeled_names
    for stage, output in (("fit", fit), ("transform", replay)):
        values = np.asarray(output)
        assert values.dtype == np.dtype(dtype)
        expected[f"{name}_{stage}"] = (values, labeled_names, dtype)
        expected[f"{name}_{stage}_selected"] = (values, labeled_names, dtype)
    lines.extend(['@no_inline', f'def case{cases}() raises:'])
    array('X', X, dtype)
    array('T', T, dtype)
    lines.append(f'    exercise_labeled("{name}", X, T, {keep})')
    cases += 1

def add_numeric_table(dtype):
    global cases
    names = ["count", "active", "height", "ratio"]
    train = [[2, True, 10, 0.25], [4, False, np.nan, 0.5],
             [9, True, 18, 1.25], [23, False, 30, np.nan]]
    query = [[3, False, np.nan, 0.5], [20, True, 28, np.nan]]
    ratio_dtype = "float64" if dtype == "float32" else "float32"
    storage = {"count": "int64", "active": "bool", "height": dtype, "ratio": ratio_dtype}
    frames = [pd.DataFrame(values, columns=names).astype(storage) for values in (train, query)]
    # Select the native estimator's explicit output dtype before reference validation.
    if dtype == "float32":
        frames = [frame.astype(dtype) for frame in frames]
    model = oracle.KNNImputer(n_neighbors=2, add_indicator=True).set_output(transform="pandas")
    name = f"c{cases}"
    fit = model.fit_transform(frames[0])
    replay = model.transform(frames[1])
    model.set_output(transform="default")
    default_fit = model.fit_transform(frames[0])
    default_replay = model.transform(frames[1])
    assert default_fit.dtype == default_replay.dtype == np.dtype(dtype)
    expected[f"{name}_fit_selected"] = (default_fit, fit.columns.tolist(), dtype)
    expected[f"{name}_transform_selected"] = (default_replay, replay.columns.tolist(), dtype)
    for stage, result in (("fit", fit), ("transform", replay)):
        assert result.to_numpy().dtype == np.dtype(dtype)
        for container in ("array", "table"):
            expected[f"{name}_{stage}_{container}"] = (result.to_numpy(), result.columns.tolist(), dtype)
    lines.extend(["@no_inline", f"def case{cases}() raises:"])
    for label, values in (("X", train), ("T", query)):
        array(label, np.array([[row[2]] for row in values]), dtype)
        ratio = ", ".join(f"{scalar(row[3])}.cast[DType.{ratio_dtype}]()" for row in values)
        count = ", ".join(str(row[0]) for row in values)
        active = ", ".join(str(row[1]) for row in values)
        lines.append(f"    var {label}_table = numeric_table({label}, "
                     f"nm.array[DType.{ratio_dtype}]([{ratio}], [{len(values)}]), "
                     f"nm.array[DType.int64]([{count}], [{len(values)}]), "
                     f"nm.array[DType.bool]([{active}], [{len(values)}]))")
    lines.append(f'    exercise_numeric_table("{name}", X_table, T_table)')
    cases += 1

rng = np.random.default_rng(417)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for dtype in ('float32', 'float64'):
        for keep in (False, True):
            add_labeled(dtype, keep)
        add_numeric_table(dtype)
        for weights in ('uniform', 'distance'):
            for k in (1, 2, 5, 20):
                for marker in (np.nan, -1.0):
                    for keep in (False, True):
                        X = rng.normal(size=(9, 5)).astype(dtype)
                        T = rng.normal(size=(4, 5)).astype(dtype)
                        X[rng.random(X.shape)<.25] = marker
                        T[rng.random(T.shape)<.5] = marker
                        X[:, 3] = marker
                        T[0, :] = marker
                        add(X, T, dtype, k=k, weights=weights, keep=keep, indicator=True, marker=marker)
            # No overlap, fewer defined distances than k, zero-distance donors,
            # fit-empty columns including observed transform values, no indicators.
            fixtures = [
                ([[1,np.nan],[np.nan,4]], [[np.nan,np.nan],[np.nan,3]]),
                ([[2,0],[4,0],[8,np.nan]], [[np.nan,0]]),
                ([[1,2,np.nan],[3,4,np.nan]], [[np.nan,2,99],[5,6,9]]),
                ([[np.nan,np.nan],[np.nan,np.nan]], [[1,2],[np.nan,np.nan]]),
                ([[1,2,3]], [[np.nan,2,np.nan]]),
                ([[np.nan,0],[100,.125],[10,10],[20,20]], [[np.nan,0]]),
            ]
            for X, T in fixtures:
                for keep in (False, True):
                    add(X,T,dtype,weights=weights,keep=keep,k=3)
    # Reciprocal overflow is intentional dtype-specific behavior: compare to
    # the original Float32 oracle, rather than removing overflow by promotion.
    overflow_case=f'c{cases}'
    add([[2,1e-40],[6,2e-40]],[[np.nan,0]],'float32',k=2,weights='distance')
    del promoted[overflow_case]
    for callback, native in [(lambda d: np.ones_like(d), 'Ones'), (lambda d: np.zeros_like(d), 'Zeros')]:
        X = np.array([[2.,0.],[4.,0.],[8.,np.nan]])
        T = np.array([[np.nan,0.],[np.nan,np.nan]])
        model = oracle.KNNImputer(weights=callback, n_neighbors=3).fit(X)
        name=f'c{cases}';expected[name]=(model.transform(T),list(model.get_feature_names_out()),'float64')
        lines.extend(['@no_inline',f'def case{cases}() raises:']);array('X',X,'float64');array('T',T,'float64')
        lines.append(f'    var model = KNNImputer[DType.float64, Metric[DType.float64], {native}](n_neighbors=3, weights="callable", weights_callback={native}())')
        lines.extend(['    model.fit(X)',f'    emit("{name}", model.transform(T), model.get_feature_names_out())']);cases+=1
    X=np.array([[2.,0.],[4.,1.]], dtype='float32')
    T=np.array([[np.nan,0.]], dtype='float32')
    model=oracle.KNNImputer(weights=lambda d: np.full(d.shape,1e50,dtype='float64'),n_neighbors=2).fit(X)
    name=f'c{cases}';expected[name]=(model.transform(T),list(model.get_feature_names_out()),'float32')
    lines.extend(['@no_inline',f'def case{cases}() raises:']);array('X',X,'float32');array('T',T,'float32')
    lines.append('    var model = KNNImputer[DType.float32, Metric[DType.float32], WideWeights](n_neighbors=2, weights="callable", weights_callback=WideWeights())')
    lines.extend(['    model.fit(X)',f'    emit("{name}", model.transform(T), model.get_feature_names_out())']);cases+=1
    X=np.array([[1.,0.],[2.,1.]])
    T=np.array([[np.nan,0.]])
    model=oracle.KNNImputer(weights=lambda d: np.where(d == 0, 1., -1.),n_neighbors=2).fit(X)
    name=f'c{cases}';expected[name]=(model.transform(T),list(model.get_feature_names_out()),'float64')
    lines.extend(['@no_inline',f'def case{cases}() raises:']);array('X',X,'float64');array('T',T,'float64')
    lines.append('    var model = KNNImputer[DType.float64, Metric[DType.float64], SignedWeights](n_neighbors=2, weights="callable", weights_callback=SignedWeights())')
    lines.extend(['    model.fit(X)',f'    emit("{name}", model.transform(T), model.get_feature_names_out())']);cases+=1
    def metric(x,y,*,missing_values=np.nan):
        return np.nansum(np.abs(x-y))
    X=np.array([[4,3,3,np.nan],[6,9,6,9],[4,8,6,9],[np.nan,9,11,10.]])
    model=oracle.KNNImputer(metric=metric,n_neighbors=2).fit(X)
    name=f'c{cases}';expected[name]=(model.transform(X),list(model.get_feature_names_out()),'float64')
    lines.extend(['@no_inline',f'def case{cases}() raises:']);array('X',X,'float64')
    lines.append('    var model = KNNImputer[DType.float64, L1](n_neighbors=2, metric="callable", metric_callback=L1())')
    lines.extend(['    model.fit(X)',f'    emit("{name}", model.transform(X), model.get_feature_names_out())']);cases+=1
    # sklearn validates integer and Boolean input with FLOAT_DTYPES before masking.
    for dtype, mojo_type, layout, indicator, marker in (
        ('int64', 'Int64', 'contiguous', False, -1),
        ('int32', 'Int32', 'offset', True, -1),
        ('int64', 'Int64', 'strided', True, -1),
        ('uint16', 'UInt16', 'reversed', True, 99),
        ('bool', 'Bool', 'contiguous', False, np.nan),
        ('bool', 'Bool', 'strided', True, 0),
        ('bool', 'Bool', 'reversed', True, 1),
    ):
        if dtype == 'bool':
            X = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1], [0, 0, 1]], dtype=dtype)
            T = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 1]], dtype=dtype)
        else:
            X = np.array([[1, 2, marker], [3, 4, 3], [marker, 6, 5],
                          [8, 8, 7], [2, marker, 4]], dtype=dtype)
            T = np.array([[marker, 2, 3], [4, marker, marker]], dtype=dtype)
        name = f'c{cases}'
        lines.extend(['@no_inline', f'def case{cases}() raises:'])
        oracle_inputs = []
        for label, values in (('X',X),('T',T)):
            rows, cols = values.shape
            if layout == 'contiguous':
                backing = values
                view = backing
            elif layout == 'offset':
                backing = np.vstack([np.zeros((1, cols), dtype=dtype), values])
                view = backing[1:, :]
            elif layout == 'strided':
                backing = np.zeros((rows, 2 * cols), dtype=dtype)
                backing[:, 1::2] = values
                view = backing[:, 1::2]
            else:
                backing = values
                view = backing[::-1, ::-1]
            oracle_inputs.append(view)
            shape = ', '.join(map(str, backing.shape))
            lines.append(f'    var {label}_owner = nm.zeros[DType.{dtype}](nm.Shape({shape}))')
            for i, value in enumerate(backing.flat):
                literal = str(bool(value)) if dtype == 'bool' else f'{mojo_type}({int(value)})'
                lines.append(f'    {label}_owner.unsafe_set({i}, {literal})')
            strides = ', '.join(str(stride // view.itemsize) for stride in view.strides)
            offset = (view.ctypes.data - backing.ctypes.data) // view.itemsize
            lines.append(f'    var {label} = {label}_owner.view_with_layout(nm.Shape({rows}, {cols}), nm.NDArrayStrides({strides}), {offset})')
        fitted = oracle.KNNImputer(missing_values=marker, n_neighbors=2, add_indicator=indicator).fit(oracle_inputs[0])
        out = fitted.transform(oracle_inputs[1])
        assert out.dtype == np.float64
        expected[name] = (out, list(fitted.get_feature_names_out()), 'float64')
        lines.append(f'    var model = KNNImputer(missing_values=MissingValue[DType.float64]({scalar(marker)}), n_neighbors=2, add_indicator={indicator})')
        lines.extend(['    _ = model.fit(X)', f'    emit("{name}", model.transform(T), model.get_feature_names_out())'])
        names = ["left", "middle", "right"]
        fitted.set_output(transform="pandas")
        fitted.fit(pd.DataFrame(oracle_inputs[0], columns=names))
        named = fitted.transform(pd.DataFrame(oracle_inputs[1], columns=names))
        assert named.values.dtype == np.float64
        expected[f"{name}_named"] = (named.values, named.columns.tolist(), 'float64')
        lines.extend([
            '    model.fit_named(X, ["left", "middle", "right"])',
            '    var named = model.transform_table(T)',
            f'    emit("{name}_named", named.values(), named.schema().names)',
        ])
        if dtype == 'bool':
            training = fitted.fit_transform(oracle_inputs[0])
            replay = fitted.transform(oracle_inputs[1])
            for suffix, frame in (
                ("fit_dense", training), ("fit_table", training), ("fit_selected", training),
                ("replay_table", replay), ("replay_selected", replay),
            ):
                assert frame.values.dtype == np.float64
                expected[f"{name}_{suffix}"] = (frame.values, frame.columns.tolist(), 'float64')
            lines.append(f'    exercise_boolean_output("{name}", X, T, model)')
        cases += 1
for dtype in ('float32', 'float64'):
    for marker, weights in ((np.nan, 'uniform'), (-1., 'distance')):
        X = np.array([[1, marker, 0, marker], [9, 20, 1, marker],
                      [1, 30, 2, marker]], dtype=dtype)
        T = np.array([[marker, marker, marker, marker], [marker, marker, 0, 17],
                      [8, 7, 6, 18]], dtype=dtype)
        backing = np.full((3, 8), 99, dtype=dtype)
        view = backing[::-1, 1::2]
        view[...] = T
        model = oracle.KNNImputer(n_neighbors=1, weights=weights, missing_values=marker,
                                  copy=False, keep_empty_features=True).fit(X.copy())
        name = f'c{cases}'
        result = model.transform(view)
        assert np.shares_memory(result, backing)
        np.testing.assert_array_equal(result, view)
        np.testing.assert_array_equal(backing[:, ::2], 99)
        expected[name] = (view.copy(), list(model.get_feature_names_out()), dtype)
        lines.extend(['@no_inline', f'def case{cases}() raises:'])
        array('X', X, dtype)
        input_backing = np.full_like(backing, 99)
        input_backing[::-1, 1::2] = T
        array('backing', input_backing, dtype)
        lines.extend([
            '    var T = backing.view_with_layout(nm.Shape(3, 4), nm.Strides(-8, 2), 17)',
            '    T.flags.WRITEABLE = True',
            f'    var model = KNNImputer[DType.{dtype}](n_neighbors=1, weights="{weights}", '
            f'missing_values=MissingValue[DType.{dtype}]({scalar(marker)}.cast[DType.{dtype}]()), '
            'copy=False, keep_empty_features=True)',
            '    _ = model.fit(X)',
            '    model.transform_inplace(T)',
            f'    emit("{name}", T, model.get_feature_names_out())',
        ])
        cases += 1
lines.append('def main() raises:')
lines.extend(f'    case{i}()' for i in range(cases))
source=ROOT/'builds/knn/parity.mojo';source.parent.mkdir(exist_ok=True)
source.write_text('\n'.join(lines)+'\n')
compile_source(source,source.with_suffix(''))
result=run(source.with_suffix(''),capture=True)
(source.parent/'parity-output.txt').write_text(result.stdout)
output=iter(result.stdout.splitlines());seen=set();rounding_cases={}
for line in output:
    tag,name,rows,cols,names=line.split();assert tag=='R' and name not in seen
    seen.add(name);wanted,feature_names,dtype=expected[name]
    rows,cols,names=map(int,(rows,cols,names))
    actual=np.array([float(next(output)) for _ in range(rows*cols)]).reshape(rows,cols)
    assert actual.shape==wanted.shape,(name,actual.shape,wanted.shape)
    # The shared metric computes differences in Float64. sklearn's Float32
    # norm expansion can suffer catastrophic cancellation at small distances.
    # Validate every Float32 result against the pinned source on promoted input,
    # and record its discrepancy from the source's native Float32 calculation.
    tolerance=3e-6 if dtype=='float32' else 3e-12
    numerical_reference=promoted.get(name,wanted)
    np.testing.assert_allclose(actual,numerical_reference,rtol=tolerance,atol=tolerance,
                               equal_nan=True,err_msg=name)
    if name in promoted and not np.allclose(wanted,numerical_reference,rtol=tolerance,atol=tolerance,equal_nan=True):
        rounding_cases[name]=float(np.max(np.abs(wanted-numerical_reference)))
    assert [next(output) for _ in range(names)]==feature_names,name
assert seen==set(expected)
evidence=ROOT/'algorithms/knn/docs/private/knn';evidence.mkdir(parents=True,exist_ok=True)
(evidence/'parity.json').write_text(json.dumps(dict(cases=cases,seed=417,sklearn_revision=REVISION,files={f:hashlib.sha256((SOURCE/f).read_bytes()).hexdigest() for f in files},float32_promoted_tolerance=3e-6,float32_reference_rounding_cases=rounding_cases,float64_tolerance=3e-12),indent=2)+'\n')
print(f'PASS: {cases} KNNImputer differential cases ({len(seen)} outputs), including labeled tables, feature names, callbacks and in-place views')
