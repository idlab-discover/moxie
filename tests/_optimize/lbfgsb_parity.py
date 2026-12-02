"""L-BFGS-B differential parity: native Mojo vs compiled SciPy C core vs SciPy.

Every persisted fixture in tests/fixtures/lbfgsb.json runs through
  * builds/lbfgsb_driver           (native Mojo solver),
  * builds/lbfgsb-reference        (pinned SciPy 1.18.1 lbfgsb.c + wrapper logic),
  * scipy.optimize.minimize(method="L-BFGS-B", jac=True)  (installed SciPy 1.18.1).
Checked: termination status/message, nit, nfev, the full sequence of evaluated
points and values, final x/f/g, feasibility and projected-gradient KKT residual.
"""
import csv
import io
import json
import math
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / 'builds/tests/_optimize'  # native drivers, built by `pixi run parity optimize`
ORACLE = ROOT / 'references/mojo-optimize'  # tests/_optimize/reference/build.py

STATUS = {(4, 401): (1, 'CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL'),
          (4, 402): (2, 'CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH'),
          (5, 504): (3, 'STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT'),
          (5, 502): (4, 'STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT'),
          (8, 0): (9, 'ABNORMAL: ')}
# Relative agreement of evaluated coordinates / values. The native kernels use
# reference-BLAS loop order; SciPy links OpenBLAS (different dot/nrm2 rounding),
# so trajectories agree to rounding, not bitwise.
RTOL = float(os.environ.get('LBFGSB_PARITY_RTOL', '1e-9'))


def objective(case, x):
    n, kind = case['n'], case['kind']
    g = [0.0] * n
    f = 0.0
    if kind == 1:
        for i in range(n - 1):
            r = x[i + 1] - x[i] * x[i]
            s = 1.0 - x[i]
            f = f + (100.0 * r * r + s * s)
            g[i] = g[i] + (-400.0 * x[i] * r - 2.0 * s)
            g[i + 1] = g[i + 1] + 200.0 * r
    elif kind == 3:
        for i in range(n):
            f = f + 0.5 * x[i] * x[i]
            g[i] = -x[i]
    elif kind == 2 and x[0] > case['cap']:
        f = math.inf
    else:
        A, b = case['A'], case['b']
        for i in range(n):
            ax = 0.0
            for j in range(n):
                ax = ax + A[i][j] * x[j]
            g[i] = ax - b[i]
            f = f + x[i] * (0.5 * ax - b[i])
    return f, g


def argv(case):
    fmt = lambda v: v if isinstance(v, str) else repr(float(v))
    values = [case['kind'], case['n'], case['m'], case['maxiter'], case['maxfun'], case['maxls'],
              case['gtol'], case['ftol'], int(case['propagate']), case['cap']]
    values += case['x0'] + case['lower'] + case['upper'] + [v for row in case['A'] for v in row] + case['b']
    return [str(v) if isinstance(v, int) else fmt(v) for v in values]


def parse(text, n):
    evaluations, final, message = [], None, None
    for row in csv.reader(io.StringIO(text)):
        if row[0] == 'evaluation':
            evaluations.append((float(row[2]), [float(v) for v in row[3:3 + n]]))
        elif row[0] == 'final':
            final = row
        elif row[0] == 'message':
            message = ','.join(row[1:])
    return evaluations, final, message


def run_scipy(case):
    import numpy as np
    from scipy.optimize import minimize
    trace = []
    def fun(x):
        f, g = objective(case, [float(v) for v in x])
        trace.append((f, [float(v) for v in x]))
        return f, np.array(g)
    to = lambda v: float(v)
    bounds = list(zip(map(to, case['lower']), map(to, case['upper'])))
    res = minimize(fun, np.array(case['x0'], dtype=float), method='L-BFGS-B', jac=True, bounds=bounds,
                   options=dict(maxcor=case['m'], maxiter=case['maxiter'], maxfun=case['maxfun'],
                                maxls=case['maxls'], gtol=case['gtol'], ftol=case['ftol']))
    return trace, res


def close(a, b, tol):
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def verify():
    cases = json.loads((HERE / 'fixtures/lbfgsb.json').read_text())
    folder = BUILD / 'traces/lbfgsb'
    folder.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    report, failures = [], []
    for case in cases:
        n, name = case['n'], case['name']
        native_text = subprocess.check_output([str(BUILD / 'lbfgsb_driver'), *argv(case)], text=True, env=env)
        reference_text = subprocess.check_output([str(ORACLE / 'lbfgsb-reference'), *argv(case)], text=True, env=env)
        (folder / f'{name}-native.csv').write_text(native_text)
        (folder / f'{name}-reference.csv').write_text(reference_text)
        native_eval, native_final, native_message = parse(native_text, n)
        ref_eval, ref_final, _ = parse(reference_text, n)
        scipy_trace, res = run_scipy(case)
        problems = []
        tol = max(RTOL, case['trace_rtol'])
        if not hasattr(res, 'nit'):
            # SciPy's minimize short-circuits when every variable is fixed.
            res.nit = 0
        ref_status = STATUS[(int(ref_final[1]), int(ref_final[2]))]
        # The compiled core with wrapper logic must reproduce installed SciPy exactly.
        fixed = all(lo == hi for lo, hi in zip(case['lower'], case['upper']))
        if fixed:
            ref_status = (1, 'All independent variables were fixed by bounds.')
        elif (int(ref_final[3]), int(ref_final[4])) != (res.nit, res.nfev) or ref_status[1] != res.message:
            problems.append(f'reference driver differs from SciPy: {ref_final[1:5]} vs {res.nit},{res.nfev},{res.message}')
        if not fixed and (len(scipy_trace) != len(ref_eval) or any(a[1] != b[1] for a, b in zip(scipy_trace, ref_eval))):
            problems.append('reference evaluation sequence differs from SciPy')
        native_status = int(native_final[1])
        if native_status != ref_status[0] or native_message != ref_status[1]:
            problems.append(f'status {native_status} "{native_message}" vs {ref_status}')
        nit, nfev = int(native_final[3]), int(native_final[4])
        if (nit, nfev) != (res.nit, res.nfev):
            problems.append(f'nit/nfev {nit}/{nfev} vs SciPy {res.nit}/{res.nfev}')
        worst = 0.0
        for (fa, xa), (fb, xb) in zip(native_eval, scipy_trace):
            for a, b in zip([fa, *xa], [fb, *xb]):
                if not (math.isinf(a) or math.isinf(b)):
                    worst = max(worst, abs(a - b) / max(1.0, abs(b)))
                elif a != b:
                    worst = math.inf
        if len(native_eval) != len(scipy_trace) or worst > tol:
            problems.append(f'evaluation trace deviation {worst:.3g} (lengths {len(native_eval)}/{len(scipy_trace)})')
        f = float(native_final[5]); x = [float(v) for v in native_final[6:6 + n]]
        g = [float(v) for v in native_final[6 + n:6 + 2 * n]]
        reported = float(native_final[6 + 2 * n])
        if not close(reported, float(res.fun), tol) or not all(close(a, float(b), tol) for a, b in zip(x, res.x)):
            problems.append(f'final point {x} f={reported} vs {list(res.x)} f={res.fun}')
        # state.value is always the objective at state.x (SciPy's res.fun is
        # the last evaluated value, stale after an abnormal line search).
        if not close(f, objective(case, x)[0], 1e-15):
            problems.append(f'state value {f} is not f(x)')
        lower = [float(v) for v in case['lower']]; upper = [float(v) for v in case['upper']]
        if not all(lo <= xi <= hi for lo, xi, hi in zip(lower, x, upper)):
            problems.append('infeasible final point')
        projected = max((abs(xi - min(hi, max(lo, xi - gi))) for xi, gi, lo, hi in zip(x, g, lower, upper)), default=0.0)
        if native_status == 1 and not projected <= case['gtol'] * (1 + 1e-12) + 1e-300:
            # SciPy's pgtol test uses the reference's projgr (step-free form).
            problems.append(f'converged with projected gradient {projected}')
        entry = dict(fixture=name, n=n, status=native_status, message=native_message, nit=nit, nfev=nfev,
                     scipy_nit=int(res.nit), scipy_nfev=int(res.nfev), max_trace_deviation=worst,
                     projected_gradient_inf=projected, f=f, problems=problems)
        report.append(entry)
        if problems:
            failures.append(entry)
        print(f'{name}: status {native_status} nit {nit}/{res.nit} nfev {nfev}/{res.nfev} '
              f'trace dev {worst:.2g} {"OK" if not problems else "FAIL " + "; ".join(problems)}')
    (BUILD / 'lbfgsb-parity.json').write_text(json.dumps(dict(rtol=RTOL, cases=report), indent=2) + '\n')
    if failures:
        raise SystemExit(f'{len(failures)} L-BFGS-B parity failures')
    print(f'L-BFGS-B parity passed: {len(report)} fixtures against compiled SciPy core and SciPy 1.18.1.')


if __name__ == '__main__':
    verify()
