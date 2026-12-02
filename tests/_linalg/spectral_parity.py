"""Source-built spectral comparisons plus scaled analytic certificates."""
import json, math, random, subprocess
from pathlib import Path
from parity import cast
ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'builds/tests/_linalg'  # native drivers, built by `pixi run parity linalg`
ORACLE = ROOT / 'references/mojo-linalg'  # compiled LAPACK/Eigen drivers; docs/utils/linalg-validation.md

def fixtures():
    rng=random.Random(91626)
    for bits in (32,64):
        for m,n in ((1,1),(1,2),(2,1),(3,3),(7,3),(3,7),(8,8),(20,12),(12,20)):
            for kind in ('random','zero','duplicate','near','repeated','scale_small','scale_large'):
                a=[rng.uniform(-1,1) for _ in range(m*n)]
                if kind=='zero': a=[0.]*(m*n)
                if kind=='duplicate': a=[float(i+1)*(1 if j%2 else 2) for i in range(m) for j in range(n)]
                if kind=='near': a=[float(i+1)+(1e-4 if bits==32 else 1e-10)*(i==j) for i in range(m) for j in range(n)]
                if kind=='repeated': a=[float(i==j)*2 for i in range(m) for j in range(n)]
                scale=10.**((-25 if bits==32 else -200) if kind=='scale_small' else ((25 if bits==32 else 200) if kind=='scale_large' else 0))
                yield dict(bits=bits,m=m,n=n,a=[cast(x*scale,bits) for x in a],kind=kind)
        scale=1e25 if bits==32 else 1e200
        yield dict(bits=bits,m=2,n=2,a=[scale,0.,0.,1/scale],kind='mixed_scale')

def assess(c,op,v):
    m,n,a=c['m'],c['n'],c['a'];k=min(m,n)
    tol=3e-5 if c['bits']==32 else 2e-11
    assert all(math.isfinite(x) for x in v)
    q=v[:m*k]
    for i in range(k):
        for j in range(k):
            assert abs(math.fsum(q[r*k+i]*q[r*k+j] for r in range(m))-(i==j))<tol,(c,op,'Q orthogonal')
    scale=max(map(abs,a),default=0) or 1
    if op=='svd':
        s=v[m*k:m*k+k];vt=v[m*k+k:]
        assert len(vt)==k*n and s==sorted(s,reverse=True) and all(x>=0 for x in s)
        for i in range(k):
            for j in range(k):
                assert abs(math.fsum(vt[i*n+r]*vt[j*n+r] for r in range(n))-(i==j))<tol,(c,'V orthogonal')
        for i in range(m):
            for j in range(n):
                rec=math.fsum(q[i*k+r]*(s[r]/scale)*vt[r*n+j] for r in range(k))
                assert abs(rec-a[i*n+j]/scale)<tol,(c,'SVD reconstruction',rec)
        return s
    r=v[m*k:m*k+k*n];p=[int(x) for x in v[m*k+k*n:]]
    assert sorted(p)==list(range(n))
    for i in range(m):
        for j in range(n):
            rec=math.fsum(q[i*k+h]*(r[h*n+j]/scale) for h in range(k))
            assert abs(rec-a[i*n+p[j]]/scale)<tol,(c,'QR reconstruction')
    return []

def main():
    path=BUILD/'spectral-cases';path.mkdir(parents=True, exist_ok=True)
    records=[]
    for idx,c in enumerate(fixtures()):
        text=' '.join(map(str,[c['bits'],c['m'],c['n'],*c['a']]))+'\n'
        inp=path/f'{idx}.txt';inp.write_text(text)
        for op in ('qr','svd'):
            values={}
            factors={}
            for impl in ('native','lapack','eigen'):
                cmd=[str(BUILD/'spectral_driver'),str(inp),op] if impl=='native' else [str(ORACLE/f'spectral-{impl}'),op]
                proc=subprocess.run(cmd,input=text,text=True,capture_output=True)
                assert proc.returncode==0,(c,op,impl,proc.stderr)
                out=list(map(float,proc.stdout.split()));assert out[0]==0,(c,op,impl,out)
                factors[impl]=out[1:]
                values[impl]=assess(c,op,out[1:])
            if op=='svd':
                scale=max(values['native'],default=1) or 1
                for impl in ('lapack','eigen'):
                    assert all(abs(x/scale-y/scale)<(3e-5 if c['bits']==32 else 2e-11) for x,y in zip(values['native'],values[impl])),(c,impl,values)
                # Only nonzero groups define unique economy singular subspaces.
                # Zero economy completions may differ for rectangular matrices.
                m,n=c['m'],c['n'];k=min(m,n);tol=3e-5 if c['bits']==32 else 2e-11
                groups=[]
                for j,singular in enumerate(values['native']):
                    if singular/scale < 50*tol:continue
                    if not groups or abs(singular-values['native'][groups[-1][-1]])/scale>50*tol:groups.append([])
                    groups[-1].append(j)
                for group in groups:
                    for side in ('u','v'):
                        dim=m if side=='u' else n
                        def project(data):
                            component=(lambda i,h:data[i*k+h]) if side=='u' else (lambda i,h:data[m*k+k+h*n+i])
                            return [math.fsum(component(i,h)*component(j,h) for h in group) for i in range(dim) for j in range(dim)]
                        expected=project(factors['native'])
                        for impl in ('lapack','eigen'):
                            assert max((abs(x-y) for x,y in zip(project(factors[impl]),expected)),default=0)<20*tol,(c,impl,side,'subspace')
            records.append(dict(case=idx,operation=op,status='pass'))
    (path/'results.json').write_text(json.dumps(records,indent=2))
    print(f'PASS {len(records)} QR/SVD cases across native, LAPACK and Eigen')
if __name__=='__main__':main()
