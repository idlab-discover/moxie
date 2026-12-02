"""Compare native accepted-step traces with independent, locally compiled solvers."""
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


def analytic(kind, a, b):
    if kind == 0:
        return .5*(a-1)**2+(b-2)**2, a-1, 2*(b-2)
    if kind == 1:
        r=b-a*a
        return 100*r*r+(1-a)**2, -400*a*r+2*(a-1), 200*r
    if kind == 2:
        return .5*(a*a+10000*b*b), a, 10000*b
    da,db=a-1,b+2
    return .5*(4*da*da+2*da*db+3*db*db), 4*da+db, da+3*db


def verify_history():
    # Explicit dense inverse-BFGS products are independent of the native two-loop recursion.
    steps=[[1.,2.,-1.],[.5,-1.,2.],[-1.,1.,1.],[1.,-1.,0.]]
    def dot(a,b): return sum(x*y for x,y in zip(a,b))
    def matmul(a,b): return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    pairs=[(s,[4*s[0]+s[1],s[0]+3*s[1]+s[2],s[1]+2*s[2]]) for s in steps]
    raw=subprocess.check_output([str(BUILD / 'history_oracle')],text=True)
    (BUILD / 'traces/lbfgs/history.csv').write_text(raw)
    for dtype,index,*values in csv.reader(io.StringIO(raw)):
        end=int(index)+1;s,y=pairs[end-1];gamma=dot(s,y)/dot(y,y)
        h=[[gamma if i==j else 0. for j in range(3)] for i in range(3)]
        for s,y in pairs[max(0,end-2):end]:
            rho=1/dot(s,y)
            left=[[(1. if i==j else 0.)-rho*s[i]*y[j] for j in range(3)] for i in range(3)]
            right=[list(row) for row in zip(*left)]
            h=matmul(matmul(left,h),right)
            h=[[h[i][j]+rho*s[i]*s[j] for j in range(3)] for i in range(3)]
        expected=[-sum(h[i][j]*(j+1) for j in range(3)) for i in range(3)]
        tol=2e-6 if dtype=='float32' else 2e-12
        assert all(math.isclose(float(a),b,rel_tol=tol,abs_tol=tol) for a,b in zip(values,expected)),(values,expected)


def verify():
    fixtures=json.loads((HERE / 'fixtures/lbfgs.json').read_text())
    folder=BUILD / 'traces/lbfgs'
    folder.mkdir(parents=True,exist_ok=True)
    verify_history()
    native=subprocess.check_output([str(BUILD / 'lbfgs_driver')],text=True)
    (folder/'native.csv').write_text(native)
    rows=list(csv.DictReader(io.StringIO(native)))
    report=[]
    # Independent finite-difference cross-check of all analytic fixtures.
    for fixture in fixtures:
        a,b=fixture['x'];kind=fixture['kind'];f,g0,g1=analytic(kind,a,b)
        for axis,grad in enumerate((g0,g1)):
            plus=[a,b];minus=[a,b];h=1e-5
            plus[axis]+=h;minus[axis]-=h
            fd=(analytic(kind,*plus)[0]-analytic(kind,*minus)[0])/(2*h)
            assert math.isclose(fd,grad,rel_tol=1e-7,abs_tol=1e-7),(fixture,fd,grad)
    for index,fixture in enumerate(fixtures):
        for dtype in ('float32','float64'):
            group=[r for r in rows if int(r['fixture'])==index and r['dtype']==dtype]
            assert group and group[-1]['event']=='final'
            evaluations=[r for r in group if r['event']=='evaluation']
            accepted=[r for r in group if r['event']=='accepted']
            assert [int(r['evaluations']) for r in evaluations]==list(range(1,len(evaluations)+1))
            assert [int(r['iterations']) for r in accepted]==list(range(1,len(accepted)+1))
            previous=None
            last_evaluation=None
            for row in group:
                a,b=float(row['x0']),float(row['x1'])
                want=analytic(fixture['kind'],a,b)
                # Float32 rounding is amplified by Rosenbrock's local Hessian.
                atol=3e-4 if dtype=='float32' else 2e-10
                rtol=3e-5 if dtype=='float32' else 2e-12
                for got,expected in zip((float(row[k]) for k in ('f','g0','g1')),want):
                    assert math.isfinite(got) and math.isclose(got,expected,rel_tol=rtol,abs_tol=atol),(row,want)
                if row['event']=='evaluation':
                    last_evaluation=row
                if row['event'] in ('initial','accepted'):
                    assert last_evaluation is not None
                    assert all(row[k]==last_evaluation[k] for k in ('evaluations','x0','x1','f','g0','g1'))
                    if previous is not None:
                        step=float(row['step']);d0=float(row['slope0']);d1=float(row['slope1'])
                        f0=float(previous['f']);f1=float(row['f'])
                        slack=(2e-7 if dtype=='float32' else 2e-15)*max(1,abs(f0))
                        assert step>0 and d0<0
                        assert f1-f0<=1e-4*step*d0+slack,(row,previous)
                        assert abs(d1)<=-.9*d0*(1+1e-12),row
                    previous=row
            final=group[-1]
            assert final['status']=='1',final
            assert int(final['evaluations'])==len(evaluations)
            assert int(final['iterations'])==len(accepted)
            tol=1e-4 if dtype=='float32' else 1e-8
            gnorm=max(abs(float(final['g0'])),abs(float(final['g1'])))
            assert gnorm<=tol*(1+1e-6),final
            assert max(abs(float(final[f'x{i}'])-fixture['solution'][i]) for i in range(2))<2e-4
            report.append(dict(fixture=fixture['name'],solver='mojo',dtype=dtype,
                               iterations=len(accepted),evaluations=len(evaluations),
                               status='converged_gradient',gradient_inf=gnorm,objective=float(final['f'])))
        for solver,method in [('lbfgspp','lbfgs'),('scipy','lbfgsb')]:
            args=[method,fixture['kind'],0,*fixture['x'],-100,-100,100,100]
            text=subprocess.check_output([str(ORACLE / f'{solver}-reference'),*map(str,args)],
                                          text=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
            (folder/f'{fixture["name"]}-{solver}.csv').write_text(text)
            trace=list(csv.DictReader(io.StringIO(text)));last=trace[-1]
            count=sum(r['event']=='evaluation' for r in trace)
            assert count==int(last['evaluations'])
            steps=[r for r in trace if r['event']=='accepted']
            assert len(steps)==int(last['iterations'])
            assert max(abs(float(last[f'x{i}'])-fixture['solution'][i]) for i in range(2))<2e-6
            assert max(abs(float(last[k])) for k in ('g0','g1'))<=2e-7
            for row in trace:
                expected=analytic(fixture['kind'],float(row['x0']),float(row['x1']))
                assert all(math.isclose(float(row[k]),v,rel_tol=2e-12,abs_tol=2e-10) for k,v in zip(('f','g0','g1'),expected))
            report.append(dict(fixture=fixture['name'],solver=f'{solver}/{method}',dtype='float64',
                               iterations=len(steps),evaluations=count,status=last['status'],
                               gradient_inf=max(abs(float(last[k])) for k in ('g0','g1')),objective=float(last['f'])))
    (BUILD / 'lbfgs-parity-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('L-BFGS parity passed: 8 native runs, 8 foreign runs; analytic gradients, accepted steps, Wolfe conditions, counts, statuses.')
    for row in report:
        print(f'{row["fixture"]}: {row["solver"]} {row["dtype"]}: {row["iterations"]} steps / {row["evaluations"]} evaluations')


if __name__=='__main__':
    verify()
