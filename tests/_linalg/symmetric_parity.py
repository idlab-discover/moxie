"""SYEVD/Eigen comparisons, invariant subspaces and all four Penrose identities."""
import math,random,subprocess,json
from spectral_parity import ROOT,BUILD,ORACLE
from parity import cast

def mm(a,b,n):return [math.fsum(a[i*n+k]*b[k*n+j] for k in range(n)) for i in range(n) for j in range(n)]
def transpose(a,n):return [a[j*n+i] for i in range(n) for j in range(n)]
def close(a,b,tol):assert max((abs(x-y) for x,y in zip(a,b)),default=0)<tol*max(1,max(map(abs,b),default=0))
def fixtures():
 rng=random.Random(399)
 for bits in (32,64):
  for n in (1,2,5,12):
   q=[float(i==j) for i in range(n) for j in range(n)]
   for p in range(n):
    for r in range(p+1,n):
     angle=rng.random()*4;c=math.cos(angle);s=math.sin(angle)
     for i in range(n):
      x,y=q[i*n+p],q[i*n+r];q[i*n+p]=c*x-s*y;q[i*n+r]=s*x+c*y
   for kind in ('zero','signed','repeated','deficient','clustered'):
    w=[0 if kind=='zero' else ((-2 if i%2 else 3) if kind=='repeated' else (0 if i<n//2 else i+1) if kind=='deficient' else (1+(i%2)*1e-6) if kind=='clustered' else (-i-1 if i%2 else i+1)) for i in range(n)]
    base=[math.fsum(q[i*n+k]*w[k]*q[j*n+k] for k in range(n)) for i in range(n) for j in range(n)]
    for exponent in ((-25,0,25) if bits==32 else (-200,0,200)):
     scale=10.**exponent
     for lower in (0,1):
      a=[cast(x*scale,bits) for x in base]
      yield dict(bits=bits,n=n,a=a,lower=lower,kind=kind)

def main():
 path=BUILD/'symmetric-cases';path.mkdir(parents=True, exist_ok=True);records=[]
 for idx,c in enumerate(fixtures()):
  bits,n,a,lower=c['bits'],c['n'],c['a'],c['lower'];rtol=1e-5 if bits==32 else 1e-12
  encoded=[v if (i//n>=i%n if lower else i//n<=i%n) else 77 for i,v in enumerate(a)]
  text=' '.join(map(str,[bits,n,rtol,lower,*encoded]))+'\n';inp=path/f'{idx}.txt';inp.write_text(text)
  scale=max(map(abs,a)) or 1.;an=[x/scale for x in a];outputs={};tol=2e-4 if bits==32 else 2e-10
  for impl in ('native','lapack','eigen'):
   cmd=[str(BUILD/'symmetric_driver'),str(inp)] if impl=='native' else [str(ORACLE/f'symmetric-{impl}')]
   proc=subprocess.run(cmd,input=text,text=True,capture_output=True);assert proc.returncode==0,(c,impl,proc.stdout,proc.stderr)
   out=list(map(float,proc.stdout.split()));assert out[0]==0 and len(out)==2+n+2*n*n,(c,impl,out)
   assert all(math.isfinite(x) for x in out)
   rank=int(out[1]);w=[x/scale for x in out[2:2+n]];v=out[2+n:2+n+n*n];inv=out[2+n+n*n:];pn=[x*scale for x in inv]
   assert w==sorted(w)
   close(mm(transpose(v,n),v,n),[float(i==j) for i in range(n) for j in range(n)],tol)
   close([math.fsum(v[i*n+k]*w[k]*v[j*n+k] for k in range(n)) for i in range(n) for j in range(n)],an,tol)
   ap=mm(an,pn,n);pa=mm(pn,an,n)
   close(mm(ap,an,n),an,tol)
   close(mm(pa,pn,n),pn,tol)
   close(ap,transpose(ap,n),tol);close(pa,transpose(pa,n),tol)
   outputs[impl]=(rank,w,v,pn)
  rank,w,v,pn=outputs['native']
  for impl,(rr,ww,vv,pp) in outputs.items():
   assert rank==rr,(c,impl,rank,rr)
   close(w,ww,tol);close(pn,pp,tol)
   # Compare projectors of clustered/repeated eigenspaces, not individual vectors.
   groups=[]
   for j in range(n):
    if not groups or abs(w[j]-w[groups[-1][-1]])>20*tol:groups.append([])
    groups[-1].append(j)
   for group in groups:
    project=lambda vec:[math.fsum(vec[i*n+k]*vec[j*n+k] for k in group) for i in range(n) for j in range(n)]
    close(project(v),project(vv),10*tol)
  records.append(dict(case=idx,status='pass'))
 (path/'results.json').write_text(json.dumps(records,indent=2));print(f'PASS {len(records)} symmetric eigen/pseudoinverse cases across native, SYEVD and Eigen')
if __name__=='__main__':main()
