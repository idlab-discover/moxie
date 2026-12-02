"""Indefinite solves and explicit permuted LDL.T reconstruction."""
import json,random,subprocess,math
from symmetric_parity import mm,transpose,close,fixtures as eigen_fixtures
from spectral_parity import ROOT,BUILD,ORACLE
from parity import cast

def fixtures():
 for c in eigen_fixtures():
  if c['kind']=='signed':yield c
 for bits in (32,64):
  for scale in ((1e-25,1.,1e25) if bits==32 else (1e-200,1.,1e200)):
   for lower in (0,1):
    for n in (2,3,5,8):
     # Arrow plus disjoint saddle blocks, permuted to exercise nontrivial swaps.
     a=[0.]*(n*n)
     for i in range(0,n-1,2):a[i*n+i+1]=a[(i+1)*n+i]=(i+1)*scale
     if n%2:a[-1]=-2*scale
     rng=random.Random(921+n);p=list(range(n));rng.shuffle(p)
     a=[cast(a[p[i]*n+p[j]],bits) for i in range(n) for j in range(n)]
     yield dict(bits=bits,n=n,a=a,lower=lower,kind='two_by_two')
  for a in ([0.,0.,0.,0.],[1.,1.,1.,1.]):yield dict(bits=bits,n=2,a=a,lower=1,kind='singular')

def main():
 path=BUILD/'indefinite-cases';path.mkdir(parents=True, exist_ok=True);records=[];rng=random.Random(917)
 for idx,c in enumerate(fixtures()):
  bits,n,a,lower=c['bits'],c['n'],c['a'],c['lower'];cols=3;scale=max(map(abs,a)) or 1
  b=[cast(rng.uniform(-1,1)*scale,bits) for _ in range(n*cols)]
  encoded=[v if (i//n>=i%n if lower else i//n<=i%n) else 77 for i,v in enumerate(a)]
  text=' '.join(map(str,[bits,n,cols,lower,*encoded,*b]))+'\n';inp=path/f'{idx}.txt';inp.write_text(text)
  outputs={};tol=1e-4 if bits==32 else 2e-11
  for impl in ('native','lapack','eigen'):
   cmd=[str(BUILD/'indefinite_driver'),str(inp)] if impl=='native' else [str(ORACLE/f'indefinite-{impl}')]
   proc=subprocess.run(cmd,input=text,text=True,capture_output=True);assert proc.returncode==0,(c,impl,proc.stdout,proc.stderr)
   out=list(map(float,proc.stdout.split()))
   if c['kind']=='singular':assert out[0]>0,(c,impl,out);continue
   assert out[0]==0 and all(math.isfinite(v) for v in out),(c,impl,out)
   x=out[1:1+n*cols];outputs[impl]=x
   residual=[math.fsum((a[i*n+j]/scale)*x[j*cols+h] for j in range(n))-b[i*cols+h]/scale for i in range(n) for h in range(cols)]
   close(residual,[0.]*(n*cols),tol)
   if impl=='native':
    off=1+n*cols;l=out[off:off+n*n];d=[v/scale for v in out[off+n*n:off+2*n*n]];p=[int(v) for v in out[off+2*n*n:off+2*n*n+n]];blocks=[int(v) for v in out[off+2*n*n+n:]]
    assert sorted(p)==list(range(n));assert len(blocks)==n
    if c['kind']=='two_by_two':assert 2 in blocks
    k=0
    while k<n:
     assert blocks[k] in (1,2)
     if blocks[k]==2:assert k+1<n and blocks[k+1]==0
     k+=blocks[k]
    close(mm(mm(l,d,n),transpose(l,n),n),[a[p[i]*n+p[j]]/scale for i in range(n) for j in range(n)],tol)
  for x in outputs.values():close(x,outputs['native'],tol)
  records.append(dict(case=idx,status='pass'))
 (path/'results.json').write_text(json.dumps(records,indent=2));print(f'PASS {len(records)} indefinite cases across native, SYSV and Eigen FullPivLU')
if __name__=='__main__':main()
