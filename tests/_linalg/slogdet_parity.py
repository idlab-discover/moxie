"""Factor log determinants, including scaled 2x2 pivots and analytic spectra."""
import json,math,subprocess
from indefinite_parity import fixtures as indefinite_fixtures
from spectral_parity import ROOT,BUILD,ORACLE
from parity import cast

def fixtures():
 for c in indefinite_fixtures():yield dict(c,op='indefinite')
 for bits in (32,64):
  scales=(1e-25,1.,1e25) if bits==32 else (1e-200,1.,1e200)
  for scale in scales:
   for n in (1,2,5):
    a=[cast(scale*(i+1),bits) if i==j else 0. for i in range(n) for j in range(n)]
    for op in ('spd','indefinite'):
     for lower in (0,1):yield dict(bits=bits,n=n,a=a,lower=lower,op=op,expected=(1,math.fsum(math.log(a[i*n+i]) for i in range(n))))
  scale=scales[-1]
  for op in ('spd','indefinite'):
   yield dict(bits=bits,n=2,a=[cast(scale,bits),0.,0.,cast(1/scale,bits)],lower=1,op=op,expected=(1,math.log(cast(scale,bits))+math.log(cast(1/scale,bits))))

def main():
 path=BUILD/'slogdet-cases';path.mkdir(parents=True, exist_ok=True);records=[]
 for idx,c in enumerate(fixtures()):
  bits,n,a,lower,op=c['bits'],c['n'],c['a'],c['lower'],c['op']
  encoded=[v if (i//n>=i%n if lower else i//n<=i%n) else 77 for i,v in enumerate(a)]
  text=' '.join(map(str,[bits,n,lower,*encoded]))+'\n';inp=path/f'{idx}.txt';inp.write_text(text);results={}
  for impl in ('native','lapack','eigen'):
   cmd=[str(BUILD/'slogdet_driver'),str(inp),op] if impl=='native' else [str(ORACLE/f'slogdet-{impl}'),op]
   proc=subprocess.run(cmd,input=text,text=True,capture_output=True);assert proc.returncode==0,(c,impl,proc.stdout,proc.stderr)
   out=list(map(float,proc.stdout.split()));assert len(out)==3 and out[0]==0,(c,impl,out)
   sign,log=out[1:];assert sign in (-1,0,1)
   if sign==0:assert log==-math.inf
   else:assert math.isfinite(log)
   results[impl]=(sign,log)
  expected=c.get('expected',results['native'])
  if c.get('kind')=='singular':expected=(0,-math.inf)
  for impl,(sign,log) in results.items():
   assert sign==expected[0],(c,impl,results)
   if sign:assert abs(log-expected[1])<(3e-5 if bits==32 else 2e-9)*max(1,n),(c,impl,results,expected)
  records.append(dict(case=idx,status='pass'))
 (path/'results.json').write_text(json.dumps(records,indent=2));print(f'PASS {len(records)} signed log determinant cases across native, LAPACK and Eigen')
if __name__=='__main__':main()
