"""Minimum-norm checks against source-built GELSD/GELSY and Eigen SVD/COD."""
import json,math,random,subprocess
from pathlib import Path
from spectral_parity import fixtures,ROOT,BUILD,ORACLE
from parity import cast

def main():
    rng=random.Random(21726);records=[]
    path=BUILD/'least-squares-cases';path.mkdir(parents=True, exist_ok=True)
    for idx,c in enumerate(fixtures()):
        m,n,bits,a=c['m'],c['n'],c['bits'],c['a'];cols=3
        scale=max(map(abs,a)) or 1
        b=[cast(rng.uniform(-1,1)*scale,bits) for _ in range(m*cols)]
        tol=1e-5 if bits==32 else 1e-12
        if c["kind"]=="near":tol=1e-3 if bits==32 else 1e-8
        text=' '.join(map(str,[bits,m,n,cols,tol,*a,*b]))+'\n'
        inp=path/f'{idx}.txt';inp.write_text(text)
        results={}
        for impl in ('native','lapack-svd','lapack-cod','eigen-svd','eigen-cod'):
            cmd=[str(BUILD/'least_squares_driver'),str(inp)] if impl=='native' else [str(ORACLE/f"least-squares-{impl.split('-')[0]}"),impl.split('-')[1]]
            p=subprocess.run(cmd,input=text,text=True,capture_output=True)
            assert p.returncode==0,(c,impl,p.stdout,p.stderr)
            out=list(map(float,p.stdout.split()));assert out[0]==0,(c,impl,out)
            rank=int(out[1]);x=out[2:];assert len(x)==n*cols and all(math.isfinite(v) for v in x)
            # A.T(Ax-b)=0, scaled before multiplication.
            residual=[math.fsum((a[i*n+j]/scale)*x[j*cols+h] for j in range(n))-b[i*cols+h]/scale for i in range(m) for h in range(cols)]
            bound=2e-4 if bits==32 else 2e-10
            for j in range(n):
                for h in range(cols):
                    assert abs(math.fsum((a[i*n+j]/scale)*residual[i*cols+h] for i in range(m)))<bound*max(m,n),(c,impl,'normal equation')
            results[impl]=(rank,x)
        r,x=results['native']
        for impl,(rr,xx) in results.items():
            assert r==rr,(c,impl,'rank',r,rr)
            assert max((abs(v-w) for v,w in zip(x,xx)),default=0)<(2e-3 if bits==32 else 2e-9)*max(1,max(map(abs,x),default=0)),(c,impl,'minimum norm')
        records.append(dict(case=idx,status='pass'))
    (path/'results.json').write_text(json.dumps(records,indent=2))
    print(f'PASS {len(records)} minimum-norm cases across native, GELSD, GELSY, Eigen SVD/COD')
if __name__=='__main__':main()
