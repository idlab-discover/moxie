"""Persist deterministic inputs, compare native Mojo with compiled LAPACK and Eigen."""
import json
import math
from pathlib import Path
import random
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'builds/tests/_linalg'  # native drivers, built by `pixi run parity linalg`
ORACLE = ROOT / 'references/mojo-linalg'  # compiled LAPACK/Eigen drivers; docs/utils/linalg-validation.md
SEED = 7102026


def cast(x, bits):
    return struct.unpack('f', struct.pack('f', x))[0] if bits == 32 else float(x)


def fixtures():
    rng = random.Random(SEED)
    for bits in (32, 64):
        for n in (1, 2, 5, 16, 48):
            for cols in (1, 3):
                for lower in (False, True):
                    for trans in (False, True):
                        for unit in (False, True):
                            a = [cast(rng.uniform(-.2, .2), bits) for _ in range(n*n)]
                            for i in range(n):
                                a[i*n+i] = cast(1.5+rng.random(), bits) if not unit else 77.0
                            b = [cast(rng.uniform(-2, 2), bits) for _ in range(n*cols)]
                            yield dict(bits=bits, n=n, rhs=cols, op='triangular', lower=lower,
                                       transpose=trans, unit=unit, a=a, b=b)
                    for exponent in (-25, 0, 25) if bits == 32 else (-180, 0, 180):
                        scale = 10.0**exponent
                        l = [rng.uniform(-.2,.2) if i>j else (2+rng.random() if i==j else 0.0)
                             for i in range(n) for j in range(n)]
                        a = [cast(math.fsum(l[i*n+k]*l[j*n+k] for k in range(n))*scale, bits)
                             for i in range(n) for j in range(n)]
                        b = [cast(rng.uniform(-2,2)*scale, bits) for _ in range(n*cols)]
                        # Poison the ignored triangle with finite unrelated values.
                        for i in range(n):
                            for j in range(n):
                                if (i<j and lower) or (i>j and not lower):
                                    a[i*n+j] = cast(123*scale, bits)
                        yield dict(bits=bits, n=n, rhs=cols, op='cholesky', lower=lower,
                                   transpose=False, unit=False, a=a, b=b)
        for op in ('cholesky', 'triangular'):
            yield dict(bits=bits, n=2, rhs=1, op=op, lower=True, transpose=False, unit=False,
                       a=[1,0,0,0], b=[1,1], failure=2)
        yield dict(bits=bits, n=2, rhs=1, op='cholesky', lower=True, transpose=False, unit=False,
                   a=[1,2,2,1], b=[1,1], failure=2)


def effective(case):
    n, a = case['n'], case['a']
    matrix = []
    for i in range(n):
        for j in range(n):
            if case['op'] == 'cholesky':
                row, col = (max(i,j), min(i,j)) if case['lower'] else (min(i,j), max(i,j))
                value = a[row*n+col]
            else:
                row, col = (j,i) if case['transpose'] else (i,j)
                if row==col and case['unit']:
                    value = 1.0
                elif (row>=col if case['lower'] else row<=col):
                    value = a[row*n+col]
                else:
                    value = 0.0
            matrix.append(value)
    return matrix


def assess(case, values):
    n, cols = case['n'], case['rhs']
    tolerance = 2e-5 if case['bits']==32 else 2e-13
    expected_count = n*cols + (n*n if case['op']=='cholesky' else 0)
    assert len(values)==expected_count
    assert all(math.isfinite(v) for v in values)
    a = effective(case)
    x = values[-n*cols:]
    worst = 0.0
    for i in range(n):
        for c in range(cols):
            terms = [a[i*n+k]*x[k*cols+c] for k in range(n)]
            rhs = case['b'][i*cols+c]
            residual = abs(math.fsum(terms)-rhs)
            denom = math.fsum(abs(t) for t in terms)+abs(rhs)
            error = residual/denom if denom else residual
            assert error <= tolerance, ('backward error', error)
            worst = max(worst, error)
    if case['op']=='cholesky':
        l = values[:n*n]
        norm = max(abs(v) for v in a)
        for i in range(n):
            assert l[i*n+i]>0
            for j in range(n):
                if j>i:
                    assert l[i*n+j]==0
                reconstructed = math.fsum(l[i*n+k]*l[j*n+k] for k in range(n))
                error = abs(reconstructed-a[i*n+j])/norm
                assert error <= tolerance, ('reconstruction', error)
                worst = max(worst, error)
    return worst


def main():
    cases = list(fixtures())
    output = BUILD/'parity'
    output.mkdir(parents=True, exist_ok=True)
    (output/'fixtures.json').write_text(json.dumps({'seed':SEED, 'cases':cases}, indent=2)+'\n')
    records = []
    for index, case in enumerate(cases):
        data = ' '.join(map(str, [case['bits'],case['n'],case['rhs'],*case['a'],*case['b']]))+'\n'
        path = output/f'{index}.input'
        path.write_text(data)
        args = [case['op'], str(int(case['lower'])),str(int(case['transpose'])),str(int(case['unit']))]
        results = {}
        for backend in ('mojo','lapack','eigen'):
            cmd = ([str(BUILD/'parity_driver'), str(path), *args] if backend=='mojo'
                   else [str(ORACLE/f'reference-{backend}'), *args])
            raw = subprocess.check_output(cmd, input=data if backend!='mojo' else None, text=True)
            (output/f'{index}-{backend}.output').write_text(raw)
            fields = raw.split()
            info = int(fields[0])
            if 'failure' in case:
                assert info>0 and len(fields)==1, (index,backend,raw)
                if backend!='eigen':
                    assert info==case['failure'], (index,backend,info)
                results[backend] = []
                records.append(dict(case=index,backend=backend,info=info))
            else:
                assert info==0, (index,backend,info)
                values = list(map(float,fields[1:]))
                error = assess(case,values)
                records.append(dict(case=index,backend=backend,info=0,worst_scaled_error=error))
                results[backend] = values
        if 'failure' not in case:
            tol = 4e-5 if case['bits']==32 else 5e-13
            # Compare factor and solution with separate scales (extreme A sizes).
            cut = case['n']**2 if case['op']=='cholesky' else 0
            for backend in ('lapack','eigen'):
                for start, end in ((0,cut),(cut,len(results['mojo']))):
                    if start==end:
                        continue
                    scale = max(abs(x) for x in results[backend][start:end])
                    for actual, reference in zip(results['mojo'][start:end],results[backend][start:end]):
                        assert abs(actual-reference) <= tol*max(scale,1e-300), (index,backend,actual,reference)
    summary = {'seed':SEED,'cases':len(cases),'checks':len(records),
               'max_scaled_error':max(r.get('worst_scaled_error',0) for r in records),'records':records}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f"PASS {len(cases)} native parity cases / {len(records)} backend checks; max scaled error {summary['max_scaled_error']:.3g}")


if __name__=='__main__':
    main()
