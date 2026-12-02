"""Parity: StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler and functions.

Tolerances. Learned statistics: Float64 rtol 1e-11 (weighted sums use serial
accumulation where sklearn calls BLAS matmul); extrema and quantiles are exact.
Transforms: Float64 rtol 1e-11 / atol 1e-12, Float32 rtol 2e-6 / atol 2e-6,
because parameters are rounded to Float32 exactly as sklearn's astype but may
differ from sklearn's in the last Float64 bit before rounding.
Weighted transforms add, per column j, the recursive-summation forward bound
n * eps64 * sum_i |w_i x_ij| / |sum_i w_i| / scale_j: sklearn's weighted sum is
a BLAS matmul whose order and FMA use are implementation-defined, so only the
rounding bound (amplified by |mean| / std on ill-conditioned columns) is valid.
"""
import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None  # The standalone preprocessing environment has no pandas dependency.

from harness import Driver, oracle

oracle()
from sklearn import config_context
from sklearn.base import clone
from sklearn.callback import FitCallback
from sklearn import preprocessing as P
from sklearn.utils.metadata_routing import MetadataRouter, MethodMapping, process_routing

rng = np.random.RandomState(42)
d = Driver('scalers')
MOJO = {np.float64: 'DType.float64', np.float32: 'DType.float32'}
STAT = dict(rtol=1e-11, atol=1e-13)
TOL = {np.float64: dict(rtol=1e-11, atol=1e-12), np.float32: dict(rtol=2e-6, atol=2e-6)}
checks = []  # (case, name, expected, kind)


def expect(case, name, value, kind='out', dtype=None):
    checks.append((case, name, value, kind, dtype))


d.prelude('''
from moxie.preprocessing._scalers import SampleCount

def emit_count(name: String, c: SampleCount) raises:
    emit(name, c.values)
    emit_int(name + "_scalar", Int(c.is_scalar))
    emit_int(name + "_integer", Int(c.is_integer))

def emit_optional(name: String, value: Optional[NDArray[DType.float64]]) raises:
    if value:
        emit(name, value.value())
    else:
        emit_int(name + "_none", 1)

def emit_optional32(name: String, value: Optional[NDArray[DType.float32]]) raises:
    if value:
        emit(name, value.value())
    else:
        emit_int(name + "_none", 1)

def fortran[d: DType](x: NDArray[d]) raises -> NDArray[d]:
    """Column-major copy of x, exposed with x's logical shape (strides (1, n))."""
    var n = x.shape[0]
    var p = x.shape[1]
    var owner = zeros[d](Shape(n * p))
    for i in range(n):
        for j in range(p):
            owner.unsafe_set(j * n + i, x.item(i, j))
    return owner.view_with_layout(Shape(n, p), nm.NDArrayStrides(1, n), 0)

def reversed_rows[d: DType](x: NDArray[d]) raises -> NDArray[d]:
    """Negative-stride view of x's rows in reverse order."""
    var n = x.shape[0]
    var p = x.shape[1]
    return x.view_with_layout(Shape(n, p), nm.NDArrayStrides(-p, 1), x.offset + (n - 1) * p)
''')


def emit_count_expected(value, features):
    # SampleCount always carries one count per feature; a scalar is broadcast.
    arr = np.broadcast_to(np.asarray(value, dtype=np.float64), (features,))
    return arr, int(np.ndim(value) == 0), int(np.asarray(value).dtype.kind == 'i')


def weighted_atol(X, w, scale):
    # Forward error bound of the weighted mean, in transformed units.
    X = X.astype(np.float64)
    w = np.asarray(w, dtype=np.float64)
    terms = np.nansum(np.abs(w[:, None] * X), axis=0) / abs(w.sum())
    return X.shape[0] * np.finfo(np.float64).eps * terms / scale


datasets = {
    'gauss': rng.randn(9, 3) * [1, 10, 1e-3] + [0, -5, 1e4],
    'nan': np.where(rng.rand(10, 4) < 0.25, np.nan, rng.randn(10, 4)),
    'allnan_col': np.column_stack([rng.randn(6), np.full(6, np.nan), np.ones(6)]),
    'constant': np.column_stack([np.full(7, 3.3), np.full(7, 1e8) + np.arange(7) * 1e-8, rng.randn(7)]),
    'single': np.array([[2.5, -1.0]]),
    'overflow': np.array([[1e308], [0], [1e308], [-1e308], [-1e308], [0], [0], [0]]),
    'tall': rng.rand(300, 2) * 1e3,
}
for dt in (np.float64, np.float32):
    for key, raw in datasets.items():
        if key == 'overflow' and dt == np.float32:
            continue
        X = raw.astype(dt)
        tag = f'std_{key}_{dt.__name__}'
        body = [f'var X = {d.input(X)}']
        for wm in (True, False):
            for ws in (True, False):
                n = f'{int(wm)}{int(ws)}'
                body += [f'var s{n} = StandardScaler[{MOJO[dt]}](with_mean={wm}, with_std={ws})',
                         f'emit("t{n}", s{n}.fit_transform(X))',
                         f'emit("i{n}", s{n}.inverse_transform(s{n}.transform(X)))',
                         f'emit_count("c{n}", s{n}.n_samples_seen_)',
                         f'emit_optional("m{n}", s{n}.mean_)', f'emit_optional("v{n}", s{n}.var_)',
                         f'emit_optional("sc{n}", s{n}.scale_)']
                ref = P.StandardScaler(with_mean=wm, with_std=ws).fit(X)
                expect(tag, f't{n}', ref.transform(X), dtype=dt)
                expect(tag, f'i{n}', ref.inverse_transform(ref.transform(X)), dtype=dt)
                expect(tag, f'c{n}', ref.n_samples_seen_, 'count', dtype=X.shape[1])
                for attr, short in (('mean_', 'm'), ('var_', 'v'), ('scale_', 'sc')):
                    expect(tag, f'{short}{n}', getattr(ref, attr), 'optional')
        if X.shape[0] > 1:
            # partial_fit in two batches, unweighted then weighted, and scalar weights
            h = X.shape[0] // 2
            w = (rng.rand(X.shape[0]) * 3).astype(dt)
            w[0] = -0.5  # signed weights are accepted
            body += [f'var A = {d.input(X[:h])}', f'var B = {d.input(X[h:])}', f'var W = {d.input(w[h:])}',
                     f'var Wfull = {d.input(w)}',
                     f'var pf = StandardScaler[{MOJO[dt]}]()', 'pf.partial_fit(A)', 'pf.partial_fit(B, sample_weight=W)',
                     'emit("pf_t", pf.transform(X))', 'emit_count("pf_c", pf.n_samples_seen_)',
                     'emit_optional("pf_v", pf.var_)',
                     f'var wf = StandardScaler[{MOJO[dt]}]()', 'wf.fit(X, sample_weight=Wfull)',
                     'emit("wf_t", wf.transform(X))', 'emit_count("wf_c", wf.n_samples_seen_)',
                     'emit_optional("wf_m", wf.mean_)', 'emit_optional("wf_v", wf.var_)',
                     f'var sw = StandardScaler[{MOJO[dt]}]()', 'sw.fit(X, sample_weight=2.5)',
                     'emit_count("sw_c", sw.n_samples_seen_)', 'emit_optional("sw_v", sw.var_)',
                     f'var fo = StandardScaler[{MOJO[dt]}]()', 'fo.fit(fortran(X))',
                     'emit("fo_t", fo.transform(fortran(X)))', 'emit_optional("fo_m", fo.mean_)',
                     f'var rv = StandardScaler[{MOJO[dt]}]()', 'rv.fit(reversed_rows(X))',
                     'emit("rv_t", rv.transform(reversed_rows(X)))']
            pf = P.StandardScaler().partial_fit(X[:h]).partial_fit(X[h:], sample_weight=w[h:])
            wpf = np.concatenate([np.ones(h, dtype=dt), w[h:]])
            expect(tag, 'pf_t', pf.transform(X), 'weighted', dtype=(dt, weighted_atol(X, wpf, pf.scale_)))
            expect(tag, 'pf_c', pf.n_samples_seen_, 'count', dtype=X.shape[1])
            expect(tag, 'pf_v', pf.var_, 'optional')
            wf = P.StandardScaler().fit(X, sample_weight=w)
            expect(tag, 'wf_t', wf.transform(X), 'weighted', dtype=(dt, weighted_atol(X, w, wf.scale_)))
            expect(tag, 'wf_c', wf.n_samples_seen_, 'count', dtype=X.shape[1])
            expect(tag, 'wf_m', wf.mean_, 'optional')
            expect(tag, 'wf_v', wf.var_, 'optional')
            sw = P.StandardScaler().fit(X, sample_weight=2.5)
            expect(tag, 'sw_c', sw.n_samples_seen_, 'count', dtype=X.shape[1])
            expect(tag, 'sw_v', sw.var_, 'optional')
            Xf = np.asfortranarray(X)
            fo = P.StandardScaler().fit(Xf)
            expect(tag, 'fo_t', fo.transform(Xf), dtype=dt)
            expect(tag, 'fo_m', fo.mean_, 'optional')
            Xr = X[::-1]
            rv = P.StandardScaler().fit(Xr)
            expect(tag, 'rv_t', rv.transform(Xr), dtype=dt)
        d.case(tag, '\n'.join(body))

        if key == 'overflow':
            continue
        # MinMax / MaxAbs / Robust
        tag = f'other_{key}_{dt.__name__}'
        body = [f'var X = {d.input(X)}']
        for k, (fr, clip) in enumerate([((0, 1), False), ((-3.0, 2.5), True), ((1e-3, 1e-3 + 1e-6), False)]):
            body += [f'var mm{k} = MinMaxScaler[{MOJO[dt]}](({float(fr[0])}, {float(fr[1])}), clip={clip})',
                     f'emit("mm{k}", mm{k}.fit_transform(X))',
                     f'emit("mmi{k}", mm{k}.inverse_transform(mm{k}.transform(X)))',
                     f'emit("mms{k}", mm{k}.scale_)', f'emit("mmn{k}", mm{k}.min_)',
                     f'emit("mmr{k}", mm{k}.data_range_)', f'emit_int("mmc{k}", mm{k}.n_samples_seen_)']
            ref = P.MinMaxScaler(feature_range=fr, clip=clip).fit(X)
            expect(tag, f'mm{k}', ref.transform(X), dtype=dt)
            expect(tag, f'mmi{k}', ref.inverse_transform(ref.transform(X)), dtype=dt)
            expect(tag, f'mms{k}', ref.scale_, dtype=dt)
            expect(tag, f'mmn{k}', ref.min_, dtype=dt)
            expect(tag, f'mmr{k}', ref.data_range_, 'exact', dtype=dt)
            expect(tag, f'mmc{k}', ref.n_samples_seen_, 'int')
        for clip in (False, True):
            body += [f'var ma{int(clip)} = MaxAbsScaler[{MOJO[dt]}](clip={clip})',
                     f'ma{int(clip)}.fit(X)',
                     f'emit("ma{int(clip)}", ma{int(clip)}.transform(X * 2))' if False else f'emit("ma{int(clip)}", ma{int(clip)}.transform(X))',
                     f'emit("mai{int(clip)}", ma{int(clip)}.inverse_transform(X))',
                     f'emit("mam{int(clip)}", ma{int(clip)}.max_abs_)']
            ref = P.MaxAbsScaler(clip=clip).fit(X)
            expect(tag, f'ma{int(clip)}', ref.transform(X), dtype=dt)
            expect(tag, f'mai{int(clip)}', ref.inverse_transform(X), dtype=dt)
            expect(tag, f'mam{int(clip)}', ref.max_abs_, 'exact', dtype=dt)
        if X.shape[0] > 1:
            h = X.shape[0] // 2
            body += [f'var pmm = MinMaxScaler[{MOJO[dt]}]()', f'pmm.partial_fit({d.input(X[:h])})',
                     f'pmm.partial_fit({d.input(X[h:])})', 'emit("pmm", pmm.transform(X))',
                     'emit_int("pmmc", pmm.n_samples_seen_)',
                     f'var pma = MaxAbsScaler[{MOJO[dt]}]()', f'pma.partial_fit({d.input(X[:h])})',
                     f'pma.partial_fit({d.input(X[h:])})', 'emit("pma", pma.transform(X))']
            ref = P.MinMaxScaler().partial_fit(X[:h]).partial_fit(X[h:])
            expect(tag, 'pmm', ref.transform(X), dtype=dt)
            expect(tag, 'pmmc', ref.n_samples_seen_, 'int')
            ref = P.MaxAbsScaler().partial_fit(X[:h]).partial_fit(X[h:])
            expect(tag, 'pma', ref.transform(X), dtype=dt)
        for k, (wc, wsc, qr, uv) in enumerate([(True, True, (25.0, 75.0), False), (False, True, (10.0, 90.0), True),
                                               (True, False, (25.0, 75.0), False), (True, True, (0.0, 100.0), True),
                                               (True, True, (40.0, 40.0), False)]):
            body += [f'var rb{k} = RobustScaler[{MOJO[dt]}](with_centering={wc}, with_scaling={wsc}, quantile_range=({qr[0]}, {qr[1]}), unit_variance={uv})',
                     f'emit("rb{k}", rb{k}.fit_transform(X))',
                     f'emit("rbi{k}", rb{k}.inverse_transform(X))',
                     f'emit_optional{"32" if dt == np.float32 else ""}("rbc{k}", rb{k}.center_)',
                     f'emit_optional("rbs{k}", rb{k}.scale_)']
            ref = P.RobustScaler(with_centering=wc, with_scaling=wsc, quantile_range=qr, unit_variance=uv).fit(X)
            expect(tag, f'rb{k}', ref.transform(X), dtype=dt)
            expect(tag, f'rbi{k}', ref.inverse_transform(X), dtype=dt)
            expect(tag, f'rbc{k}', ref.center_, 'optional')
            expect(tag, f'rbs{k}', ref.scale_, 'optional')
        d.case(tag, '\n'.join(body))

        # functions on both axes and on vectors
        tag = f'fn_{key}_{dt.__name__}'
        body = [f'var X = {d.input(X)}', f'var v = {d.input(np.ascontiguousarray(X[:, 0]))}']
        for axis in (0, 1):
            for wm, ws in ((True, True), (False, True), (True, False)):
                body.append(f'emit("sc{axis}{int(wm)}{int(ws)}", scale(X, axis={axis}, with_mean={wm}, with_std={ws}))')
                expect(tag, f'sc{axis}{int(wm)}{int(ws)}', P.scale(X, axis=axis, with_mean=wm, with_std=ws), dtype=dt)
            body += [f'emit("mm{axis}", minmax_scale(X, (-1.0, 1.0), axis={axis}))',
                     f'emit("ma{axis}", maxabs_scale(X, axis={axis}))',
                     f'emit("rb{axis}", robust_scale(X, axis={axis}, unit_variance=True))',
                     f'emit("vmm{axis}", minmax_scale(v, axis={axis}))',
                     f'emit("vma{axis}", maxabs_scale(v, axis={axis}))',
                     f'emit("vrb{axis}", robust_scale(v, axis={axis}))']
            expect(tag, f'mm{axis}', P.minmax_scale(X, (-1.0, 1.0), axis=axis), dtype=dt)
            expect(tag, f'ma{axis}', P.maxabs_scale(X, axis=axis), dtype=dt)
            expect(tag, f'rb{axis}', P.robust_scale(X, axis=axis, unit_variance=True), dtype=dt)
            v = np.ascontiguousarray(X[:, 0])
            expect(tag, f'vmm{axis}', P.minmax_scale(v, axis=axis), dtype=dt)
            expect(tag, f'vma{axis}', P.maxabs_scale(v, axis=axis), dtype=dt)
            expect(tag, f'vrb{axis}', P.robust_scale(v, axis=axis), dtype=dt)
        body.append('emit("vsc", scale(v))')
        expect(tag, 'vsc', P.scale(np.ascontiguousarray(X[:, 0])), dtype=dt)
        d.case(tag, '\n'.join(body))

# Compare native tables with sklearn's pandas output for dense and named fits.
for dt in (np.float32, np.float64):
    X = np.array([[0, 10], [2, np.nan], [5, 1], [9, -3]], dtype=dt)
    test = np.array([[7, 0], [3, 8]], dtype=dt)
    names = ['mass', 'height']
    for scaler in (P.StandardScaler, P.MinMaxScaler, P.MaxAbsScaler, P.RobustScaler):
        name = scaler.__name__
        tag = f'{name}_labeled_{dt.__name__}'
        d.case(tag, f'''
var X = {d.input(X)}
var test = {d.input(test)}
var named = ColumnTable(X, ["mass", "height"])
var named_test = ColumnTable(test, ["mass", "height"])
var model = {name}[{MOJO[dt]}]()
var dense_fit = model.fit_transform_table(X)
var dense_test = model.transform_table(test)
var named_fit = model.fit_transform_table(named)
var named_result = model.transform_table(named_test)
emit("dense_fit", dense_fit.values())
emit("dense_test", dense_test.values())
emit("named_fit", named_fit.values())
emit("named_test", named_result.values())
emit_names("dense_names", dense_test.schema().names)
emit_names("named_names", named_result.schema().names)

try:
    _ = model.transform_table(ColumnTable(test, ["height", "mass"]))
except error:
    emit_error("reordered", error)

var mixed = ColumnTable(X, ["mass", "height"])
mixed.add_strings("label", ["a", "b", "c", "d"])
try:
    _ = model.fit_transform_table(mixed)
except error:
    emit_error("mixed", error)
emit_names("names_after_failed_fit", model.get_feature_names_out())
''')
        ref = scaler()
        if pd is not None:
            ref.set_output(transform='pandas')
            dense_fit = ref.fit_transform(X)
            dense_test = ref.transform(test)
            named_fit = ref.fit_transform(pd.DataFrame(X, columns=names))
            named_test = ref.transform(pd.DataFrame(test, columns=names))
            dense_names, named_names = list(dense_test.columns), list(named_test.columns)
        else:
            dense_fit = named_fit = ref.fit_transform(X)
            dense_test = named_test = ref.transform(test)
            dense_names = list(ref.get_feature_names_out())
            named_names = list(ref.get_feature_names_out(names))
        for key, scaled in [('dense_fit', dense_fit), ('dense_test', dense_test),
                            ('named_fit', named_fit), ('named_test', named_test)]:
            expect(tag, key, np.asarray(scaled), dtype=dt)
        expect(tag, 'dense_names', dense_names, 'names')
        expect(tag, 'named_names', named_names, 'names')
        expect(tag, 'names_after_failed_fit', named_names, 'names')
        expect(tag, 'reordered', 'The feature names should match those that were passed during fit.', 'error')
        expect(tag, 'mixed', 'mixed ColumnTable', 'error')

# Runtime output selection survives clone and refit, including weighted fitting.
for dt in (np.float32, np.float64):
    tag = f'std_selected_output_{dt.__name__}'
    X = np.array([[0, 10], [2, 6], [5, 1], [9, -3]], dtype=dt)
    query = np.array([[7, 0], [3, 8]], dtype=dt)
    weights = np.array([1, 3, 2, 4], dtype=dt)
    names = ['mass', 'height']
    d.case(tag, f'''
comptime Array = NDArray[{MOJO[dt]}]
comptime Table = ColumnTable[{MOJO[dt]}]
var X = {d.input(X)}
var query = {d.input(query)}
var weights = {d.input(weights)}
var model = StandardScaler[{MOJO[dt]}]()
var default_result = model.fit_transform_output(X, sample_weight=weights)
emit("default", default_result[Array])
_ = model.set_output(transform="table")
var inferred = model.transform_output(query)
emit("inferred", inferred[Table].values())
emit_names("inferred_names", inferred[Table].schema().names)
var weighted_fit = model.fit_transform_output(X, sample_weight=weights)
emit("weighted_fit", weighted_fit[Table].values())
var fresh = clone(model)
var named_fit = fresh.fit_transform_output(Table(X, ["mass", "height"]))
emit("named_fit", named_fit[Table].values())
emit_names("named_fit_names", named_fit[Table].schema().names)
_ = fresh.set_output(transform="default")
var reset = fresh.transform_output(Table(query, ["mass", "height"]))
emit("reset", reset[Array])
''')
    ref = P.StandardScaler()
    expect(tag, 'default', ref.fit_transform(X, sample_weight=weights), dtype=dt)
    if pd is not None:
        ref.set_output(transform='pandas')
    inferred = ref.transform(query)
    expect(tag, 'inferred', np.asarray(inferred), dtype=dt)
    expect(tag, 'inferred_names', list(inferred.columns) if pd is not None
           else list(ref.get_feature_names_out()), 'names')
    expect(tag, 'weighted_fit', np.asarray(ref.fit_transform(X, sample_weight=weights)), dtype=dt)
    fresh = clone(ref)
    named_fit = fresh.fit_transform(pd.DataFrame(X, columns=names) if pd is not None else X)
    expect(tag, 'named_fit', np.asarray(named_fit), dtype=dt)
    expect(tag, 'named_fit_names', list(named_fit.columns) if pd is not None
           else list(fresh.get_feature_names_out(names)), 'names')
    fresh.set_output(transform='default')
    expect(tag, 'reset', fresh.transform(pd.DataFrame(query, columns=names)
                                         if pd is not None else query), dtype=dt)

# The other scalers select both containers for positional and named inputs.
for dt in (np.float32, np.float64):
    for scaler in (P.MinMaxScaler, P.MaxAbsScaler, P.RobustScaler):
        name = scaler.__name__
        tag = f'{name}_selected_output_{dt.__name__}'
        X = np.array([[0, 10], [2, 6], [5, np.nan], [9, -3]], dtype=dt)
        query = np.array([[7, 0], [-3, 12]], dtype=dt)
        names = ['mass', 'height']
        d.case(tag, f'''
comptime Array = NDArray[{MOJO[dt]}]
comptime Table = ColumnTable[{MOJO[dt]}]
var X = {d.input(X)}
var query = {d.input(query)}
var model = {name}[{MOJO[dt]}](copy=False)
try:
    _ = model.transform_output(query)
except error:
    emit_error("unfitted", error)
var default_fit = model.fit_transform_output(X)
emit("default_fit", default_fit[Array])
var positional_test = model.set_output(transform="table").set_output().transform_output(query)
try:
    _ = model.set_output(transform="pandas")
except error:
    emit_error("unsupported_mode", error)
emit("positional_test", positional_test[Table].values())
emit_names("positional_names", positional_test[Table].schema().names)
var fresh = clone(model)
emit_int("clone_fitted", Int(fresh.__sklearn_is_fitted__()))
var input_table = Table(X, ["mass", "height"])
var query_table = Table(query, ["mass", "height"])
var named_fit = fresh.fit_transform_output(input_table)
emit("named_fit", named_fit[Table].values())
emit_names("named_fit_names", named_fit[Table].schema().names)
_ = fresh.set_output()
var mixed = Table(X, ["mass", "height"])
mixed.add_strings("label", ["a", "b", "c", "d"])
try:
    _ = fresh.fit_transform_output(mixed)
except error:
    emit_error("mixed", error)
var reordered = Table(query, ["height", "mass"])
try:
    _ = fresh.transform_output(reordered)
except error:
    emit_error("reordered_table", error)
var named_test = fresh.transform_output(query_table)
emit("named_test", named_test[Table].values())
emit_names("named_test_names", named_test[Table].schema().names)
var copied = fresh.copy()
_ = fresh.set_output(transform="default")
emit_int("copy_kept_table", Int(copied.transform_output(query_table).isa[Table]()))
try:
    _ = fresh.transform_output(reordered)
except error:
    emit_error("reordered_default", error)
var reset_fit = fresh.fit_transform_output(input_table)
emit("reset_fit", reset_fit[Array])
var reset_test = fresh.transform_output(query_table)
emit("reset_test", reset_test[Array])
emit("borrowed_input", X)
''')
        ref = scaler()
        expect(tag, 'unfitted', 'NotFittedError', 'error')
        expect(tag, 'unsupported_mode', 'ValueError', 'error')
        expect(tag, 'clone_fitted', 0, 'int')
        expect(tag, 'copy_kept_table', 1, 'int')
        expect(tag, 'mixed', 'mixed ColumnTable', 'error')
        for key in ('reordered_table', 'reordered_default'):
            expect(tag, key, 'The feature names should match those that were passed during fit.', 'error')
        expect(tag, 'borrowed_input', X, dtype=dt)
        expect(tag, 'default_fit', ref.fit_transform(X), dtype=dt)
        if pd is not None:
            ref.set_output(transform='pandas')
        positional_test = ref.transform(query)
        expect(tag, 'positional_test', np.asarray(positional_test), dtype=dt)
        expect(tag, 'positional_names', list(positional_test.columns) if pd is not None
               else list(ref.get_feature_names_out()), 'names')
        fresh = clone(ref)
        named_input = pd.DataFrame(X, columns=names) if pd is not None else X
        named_query = pd.DataFrame(query, columns=names) if pd is not None else query
        named_fit = fresh.fit_transform(named_input)
        fresh.set_output()
        named_test = fresh.transform(named_query)
        for key, result in [('named_fit', named_fit), ('named_test', named_test)]:
            expect(tag, key, np.asarray(result), dtype=dt)
            expect(tag, key + '_names', list(result.columns) if pd is not None
                   else list(fresh.get_feature_names_out(names)), 'names')
        fresh.set_output(transform='default')
        expect(tag, 'reset_fit', fresh.fit_transform(named_input), dtype=dt)
        expect(tag, 'reset_test', fresh.transform(named_query), dtype=dt)

# Resolve independently named weights at the parent boundary, then fit a clone.
for dt in (np.float32, np.float64):
    tag = f'std_routed_weights_{dt.__name__}'
    X = np.array([[0, 10], [2, 6], [5, 1], [9, -3]], dtype=dt)
    w = np.array([1, 3], dtype=dt)
    batch_weight = np.array([2, 4], dtype=dt)
    d.case(tag, f'''
var first = {d.input(X[:2])}
var second = {d.input(X[2:])}
var weights = {d.input(w)}
var batch_weights = {d.input(batch_weight)}
var configured = StandardScaler[{MOJO[dt]}]()
_ = configured.set_fit_request(sample_weight=True)
_ = configured.set_partial_fit_request(sample_weight="batch_weight")
var model = clone(configured)
var fit_weights = model.get_metadata_routing().route({{"sample_weight": weights^}})
var partial_weights = model.get_partial_fit_request().route({{"batch_weight": batch_weights^}})
_ = model.fit(first, sample_weight=fit_weights.value())
emit_optional("fit_mean", model.mean_)
_ = model.partial_fit(second, sample_weight=partial_weights.value())
emit_optional("partial_mean", model.mean_)
emit_optional("partial_var", model.var_)
emit_count("partial_count", model.n_samples_seen_)
emit("transformed", model.transform({d.input(X)}))
''')
    with config_context(enable_metadata_routing=True):
        configured = P.StandardScaler().set_fit_request(sample_weight=True)
        configured.set_partial_fit_request(sample_weight='batch_weight')
        ref = clone(configured)
        methods = MethodMapping().add(caller='fit', callee='fit')
        methods.add(caller='partial_fit', callee='partial_fit')
        router = MetadataRouter(owner='scaler parity').add(method_mapping=methods, scaler=ref)
        ref.fit(X[:2], **process_routing(router, 'fit', sample_weight=w).scaler.fit)
        expect(tag, 'fit_mean', ref.mean_, 'optional')
        ref.partial_fit(
            X[2:], **process_routing(router, 'partial_fit', batch_weight=batch_weight).scaler.partial_fit
        )
    expect(tag, 'partial_mean', ref.mean_, 'optional')
    expect(tag, 'partial_var', ref.var_, 'optional')
    expect(tag, 'partial_count', ref.n_samples_seen_, 'count', dtype=X.shape[1])
    expect(tag, 'transformed', ref.transform(X), dtype=dt)

# Resolve transform and inverse-transform copy flags independently on a clone.
for dt in (np.float32, np.float64):
    tag = f'std_routed_copy_{dt.__name__}'
    X = np.array([[0, 10], [2, 6], [5, 1], [9, -3]], dtype=dt)
    d.case(tag, f'''
var X = {d.input(X)}
var configured = StandardScaler[{MOJO[dt]}]()
_ = configured.set_transform_request(copy=True).set_inverse_transform_request(copy="inverse_copy")
var model = clone(configured)
_ = model.fit(X)
var metadata: Dict[String, Bool] = {{"copy": False, "inverse_copy": True}}
var forward = model.get_transform_request().route(metadata)
var inverse = model.get_inverse_transform_request().route(metadata)
emit_int("forward_copy", Int(forward.value()))
emit_int("inverse_copy", Int(inverse.value()))
var Z = model.transform(X, copy=forward)
emit("transformed", Z)
emit("restored", model.inverse_transform(Z, copy=inverse))
''')
    with config_context(enable_metadata_routing=True):
        configured = P.StandardScaler().set_transform_request(copy=True)
        configured.set_inverse_transform_request(copy='inverse_copy')
        ref = clone(configured).fit(X)
        methods = MethodMapping().add(caller='transform', callee='transform')
        methods.add(caller='inverse_transform', callee='inverse_transform')
        router = MetadataRouter(owner='scaler parity').add(method_mapping=methods, scaler=ref)
        forward = process_routing(router, 'transform', copy=False).scaler.transform
        inverse = process_routing(router, 'inverse_transform', inverse_copy=True).scaler.inverse_transform
        Z = ref.transform(X.copy(), **forward)
        expect(tag, 'forward_copy', forward['copy'], 'int')
        expect(tag, 'inverse_copy', inverse['copy'], 'int')
        expect(tag, 'transformed', Z, dtype=dt)
        expect(tag, 'restored', ref.inverse_transform(Z, **inverse), dtype=dt)

# Fit and partial_fit each notify registered observers in registration order.
d.prelude("""
def observe_fit[dtype: DType, observer: String](
    model: StandardScaler[dtype], completed: Bool, X: NDArray[dtype],
    y: Optional[NDArray[dtype]], sample_weight: Optional[NDArray[dtype]],
    scalar_weight: Optional[Float64],
) raises:
    var event = observer + ("_end" if completed else "_begin")
    emit(event + "_X", X)
    if y:
        emit(event + "_y", y.value())
    if sample_weight:
        emit(event + "_weights", sample_weight.value())
    elif scalar_weight:
        var weights = zeros[dtype](Shape(X.shape[0]))
        for row in range(X.shape[0]):
            weights.unsafe_set(row, Scalar[dtype](scalar_weight.value()))
        emit(event + "_weights", weights)
    if completed:
        emit(event + "_mean", model.mean_.value())

def observe_lifecycle[dtype: DType, observer: String](
    model: StandardScaler[dtype], context: StandardScaler[dtype].FitContext,
    X: NDArray[dtype], y: Optional[NDArray[dtype]],
    sample_weight: Optional[NDArray[dtype]], scalar_weight: Optional[Float64],
) raises:
    var event = observer + "_" + String(context.phase)
    emit_names(event + "_task", [String(context.task_name)])
    emit_int(event + "_task_id", context.task_id)
    emit_int(event + "_max_subtasks", context.max_subtasks)
    if context.phase == "begin" or context.phase == "end":
        observe_fit[dtype, observer](
            model, context.phase == "end", X, y, sample_weight, scalar_weight,
        )
""")

callback_orders = {}


class Observer(FitCallback):
    def __init__(self, name, case, lifecycle):
        self.name = name
        self.case = case
        self.lifecycle = lifecycle

    def record_context(self, event, context):
        if self.lifecycle:
            key = f'{self.name}_{event}'
            for attr, value, kind in (
                ('task', [context.task_name], 'names'),
                ('task_id', context.task_id, 'int'),
                ('max_subtasks', context.max_subtasks, 'int'),
            ):
                label = f'{key}_{attr}'
                callback_orders[self.case].append(label)
                expect(self.case, label, value, kind)

    def setup(self, estimator, context):
        self.record_context('setup', context)

    def teardown(self, estimator, context):
        self.record_context('teardown', context)

    def record(self, event, X, y, weights, *, model=None):
        key = f'{self.name}_{event}'
        values = {f'{key}_X': X}
        if y is not None:
            values[f'{key}_y'] = y
        values[f'{key}_weights'] = weights
        if model is not None:
            values[f'{key}_mean'] = model.mean_
        for label, value in values.items():
            callback_orders[self.case].append(label)
            expect(self.case, label, value, 'exact', value.dtype)

    def on_fit_task_begin(self, estimator, context, *, X, y, metadata):
        self.record_context('begin', context)
        actual_weight = metadata['sample_weight']
        if np.isscalar(actual_weight):
            actual_weight = np.full(X.shape[0], actual_weight, dtype=X.dtype)
        self.record('begin', X, y, actual_weight)

    def on_fit_task_end(self, estimator, context, *, X, y, metadata):
        self.record_context('end', context)
        self.record('end', X, y, metadata['sample_weight'], model=estimator)


for dt in (np.float32, np.float64):
    X = np.array([[0, 10], [2, 6], [5, 1], [9, -3]], dtype=dt)
    y = np.array([0, 1, 2, 3], dtype=dt)
    w = np.array([1, 4, 3, 2], dtype=dt)
    for method, args, kwargs in (
        ('fit', f'X, Optional({d.input(y)}), {d.input(w)}', {'y': y, 'sample_weight': w}),
        ('partial_fit', 'X, sample_weight=2.0', {'sample_weight': 2.0}),
    ):
        for setter, observer in (
            ('set_callbacks', 'observe_fit'),
            ('set_lifecycle_callbacks', 'observe_lifecycle'),
        ):
            lifecycle = setter == 'set_lifecycle_callbacks'
            tag = f'std_{setter}_{method}_{dt.__name__}'
            d.case(tag, f"""
var configured = StandardScaler[{MOJO[dt]}]()
_ = configured.{setter}({observer}[{MOJO[dt]}, "first"], {observer}[{MOJO[dt]}, "second"])
var model = clone(configured)
_ = configured.set_callbacks()
var X = {d.input(X)}
_ = model.{method}({args})
_ = model.set_callbacks()
emit("transformed", model.fit_transform(X))
""")
            callback_orders[tag] = []
            configured = P.StandardScaler().set_callbacks(
                Observer('first', tag, lifecycle), Observer('second', tag, lifecycle),
            )
            model = clone(configured)
            configured.set_callbacks()
            getattr(model, method)(X, **kwargs)
            model.set_callbacks()
            expect(tag, 'transformed', model.fit_transform(X), dtype=dt)

    if pd is not None:
        for weight_kind, weight, weight_arg in (
            ('vector', w, d.input(w)),
            ('scalar', 1.1, '1.1'),
        ):
            tag = f'std_{weight_kind}_weighted_table_{dt.__name__}'
            callback_orders[tag] = []
            d.case(tag, f"""
var table = ColumnTable({d.input(X)}, ["width", "height"])
var model = StandardScaler[{MOJO[dt]}]()
_ = model.set_output(transform="table")
_ = model.set_lifecycle_callbacks(observe_lifecycle[{MOJO[dt]}, "table"])
var output = model.fit_transform_output(table, Optional({d.input(y)}), sample_weight={weight_arg})
if not output.isa[ColumnTable[{MOJO[dt]}]]():
    raise Error("expected a labeled result")
ref labeled = output[ColumnTable[{MOJO[dt]}]]
emit_names("names_in", model.feature_names_in_.value())
emit_names("names_out", labeled.schema().names)
emit_count("count", model.n_samples_seen_)
emit("variance", model.var_.value())
emit("transformed", labeled.values())
""")
            frame = pd.DataFrame(X, columns=['width', 'height'])
            model = P.StandardScaler().set_output(transform='pandas')
            model.set_callbacks(Observer('table', tag, lifecycle=True))
            fitted = model.fit_transform(frame, y, sample_weight=weight)
            expect(tag, 'names_in', list(model.feature_names_in_), 'names')
            expect(tag, 'names_out', list(fitted.columns), 'names')
            expect(tag, 'count', model.n_samples_seen_, 'count', X.shape[1])
            expect(tag, 'variance', model.var_, 'optional')
            expect(tag, 'transformed', fitted.to_numpy(), dtype=dt)
            callback_orders[tag].extend([
                'names_in', 'names_out', 'count', 'count_scalar', 'count_integer', 'variance',
            ])

        tag = f'std_partial_fit_table_{dt.__name__}'
        callback_orders[tag] = []
        batches = np.array([[0, 8], [2, 6], [4, 4], [6, 2]], dtype=dt)
        weights = np.array([1, 3], dtype=dt)
        target = y[2:]
        d.case(tag, f"""
var first = ColumnTable({d.input(batches[:2])}, ["width", "height"])
var second = ColumnTable({d.input(batches[2:])}, ["width", "height"])
var model = StandardScaler[{MOJO[dt]}]()
_ = model.partial_fit(first)
_ = model.set_lifecycle_callbacks(observe_lifecycle[{MOJO[dt]}, "table"])
_ = model.partial_fit(second, Optional({d.input(target)}), sample_weight={d.input(weights)})
emit_names("names_in", model.feature_names_in_.value())
emit_count("count", model.n_samples_seen_)
emit("variance", model.var_.value())
emit("transformed", model.transform_table(second).values())
""")
        frame = pd.DataFrame(batches, columns=['width', 'height'])
        model = P.StandardScaler()
        model.partial_fit(frame.iloc[:2])
        model.set_callbacks(Observer('table', tag, lifecycle=True))
        model.partial_fit(frame.iloc[2:], target, sample_weight=weights)
        expect(tag, 'names_in', list(model.feature_names_in_), 'names')
        expect(tag, 'count', model.n_samples_seen_, 'count', batches.shape[1])
        expect(tag, 'variance', model.var_, 'optional')
        expect(tag, 'transformed', model.transform(frame.iloc[2:]), dtype=dt)
        callback_orders[tag].extend(['names_in', 'count', 'count_scalar', 'count_integer', 'variance'])

# Errors and lifecycle edge cases.
err = {
    'inf': ('var s = StandardScaler()\ns.fit({inf})', ValueError),
    'quantile': ('var r = RobustScaler(quantile_range=(80.0, 20.0))\nr.fit({ok})', ValueError),
    'range': ('var m = MinMaxScaler((2.0, 1.0))\nm.fit({ok})', ValueError),
    'features': ('var s = StandardScaler()\ns.fit({ok})\n_ = s.transform({wide})', ValueError),
    'unfitted': ('var s = MaxAbsScaler()\n_ = s.transform({ok})', None),
    'weights_zero': ('var s = StandardScaler()\ns.fit({ok}, sample_weight={zw})', ValueError),
    'scale_axis': ('_ = scale({vec}, axis=1)', ValueError),
}
inputs = dict(inf=d.input(np.array([[1.0, np.inf]])), ok=d.input(np.ones((3, 2))), wide=d.input(np.ones((3, 3))),
              zw=d.input(np.zeros(3)), vec=d.input(np.ones(3)))
for name, (code, _) in err.items():
    d.case(f'err_{name}', code.format(**inputs))

out = d.run(imports='''
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, scale, minmax_scale, maxabs_scale, robust_scale
''')

for case, name, value, kind, dtype in checks:
    got = out.get(case, {})
    label = f'{case}.{name}'
    if 'error' in got:
        d.close(label, got['error'], 0)
        continue
    if kind == 'count':
        arr, scalar, integer = emit_count_expected(value, dtype)
        d.close(label, got.get(name, 'missing'), arr, **STAT)
        d.equal(label + '.scalar', got.get(name + '_scalar'), scalar)
        d.equal(label + '.integer', got.get(name + '_integer'), integer)
    elif kind == 'optional':
        if value is None:
            d.equal(label, got.get(name + '_none'), 1)
        else:
            d.close(label, got.get(name, 'missing'), value, dtype=value.dtype, **STAT)
    elif kind == 'weighted':
        dt, extra = dtype
        tol = dict(TOL[dt], atol=TOL[dt]['atol'] + extra)
        d.close(label, got.get(name, 'missing'), value, dtype=dt, **tol)
    elif kind == 'int':
        d.equal(label, got.get(name), int(value))
    elif kind == 'names':
        d.equal(label, got.get(name), value)
    elif kind == 'error':
        d.raises(label, got.get(name), value)
    elif kind == 'exact':
        d.close(label, got.get(name, 'missing'), value, dtype=dtype, rtol=0, atol=0)
    else:
        d.close(label, got.get(name, 'missing'), value, dtype=dtype, **TOL[dtype])
for case, order in callback_orders.items():
    d.equal(case + '.order', list(out[case]), [*order, 'transformed'])
for name in err:
    needle = 'NotFittedError' if name == 'unfitted' else 'ValueError'
    d.raises(f'err_{name}', out[f'err_{name}'].get('error'), needle)
d.finish()
