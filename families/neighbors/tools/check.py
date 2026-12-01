"""Assemble the family namespace and build/run its native contracts and parity."""
from pathlib import Path
import os
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY = ROOT.parents[1]/'shared/assembly'

def env(c):
    e=os.environ.copy()
    for k,v in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        p=c/v; p.mkdir(parents=True,exist_ok=True); e[k]=str(p)
    e['PYTHONDONTWRITEBYTECODE']='1'
    e['OMP_NUM_THREADS']='1'
    e['OPENBLAS_NUM_THREADS']='1'
    return e

def run(*args,c=ROOT,capture=False,check=True,oracle=False):
    e = env(c)
    if oracle and not e.get('PYTHONPATH') and not e.get('SKLEARN_ORACLE_PYTHON'):
        e['PYTHONPATH']=str(ROOT.parents[1]/'builds/neighbors/oracle-deps')
    return subprocess.run(list(map(str,args)),cwd=c,env=e,check=check,capture_output=capture,text=True)

def assemble(c):
    run(sys.executable,ASSEMBLY/'tools/consume_family.py','--consumer',c,'--lock',c/'DEPENDENCIES.json','--tool',ASSEMBLY/'tools/assemble_family.py',c=c)

def compile_file(c,source,name):
    run('mojo','build','-O3','--fp-mode=contract=off','-I',c/'builds/deps','-I',ROOT/'examples',source,'-o',c/'builds'/name,c=c)

def build():
    assemble(ROOT)
    run('mojo','precompile',ROOT/'builds/deps/moxie','-I',ROOT/'builds/deps','-o',ROOT/'builds/package.mojoc')
    for name in ['test_contracts','test_capabilities','test_family','test_plumbing','test_estimators','test_callable_metrics','test_general_labels','test_integration','test_lof','test_kde','test_kde_sampling','test_centroid','test_nca','test_nca_solver','test_kdtree','test_balltree','evaluate_kdtree','evaluate_balltree','evaluate_estimators','evaluate_end_to_end','evaluate_callable_metrics','evaluate_nca','evaluate_nca_solver']:
        compile_file(ROOT,ROOT/'tests'/f'{name}.mojo',name)
    compile_file(ROOT,ROOT/'examples/estimator.mojo','example')
    compile_file(ROOT,ROOT/'examples/query_buffers.mojo','query_buffers')
    compile_file(ROOT,ROOT/'examples/neighbors.mojo','neighbors_example')
    compile_file(ROOT,ROOT/'examples/centroid.mojo','centroid_example')
    compile_file(ROOT,ROOT/'examples/nca.mojo','nca_example')

def test():
    for name in ['test_contracts','test_capabilities','test_family','test_plumbing','test_estimators','test_callable_metrics','test_general_labels','test_integration','test_lof','test_kde','test_kde_sampling','test_centroid','test_nca','test_nca_solver','test_kdtree','test_balltree','centroid_example','nca_example','query_buffers']:
        run(ROOT/'builds'/name)
    for file,diagnostic in [('missing_predict.mojo',"required function 'predict' is not implemented"),('sparse_neighbors.mojo','VALID_METRICS_SPARSE'),('callable_dtype.mojo','metric dtype must match estimator dtype')]:
        result=run('mojo','build','-I',ROOT/'builds/deps','-I',ROOT/'examples',ROOT/'tests/compile_fail'/file,'-o',ROOT/'builds/invalid',capture=True,check=False)
        assert result.returncode and diagnostic in result.stderr,result.stderr
    print('PASS: dense contracts and sparse/capability exclusions')

if __name__=='__main__':
    if not sys.argv[1].endswith('-only'): build()
    sys.argv[1] = sys.argv[1].removesuffix('-only')
    if sys.argv[1]=='test': test()
    elif sys.argv[1]=='parity':
        for script in ['parity_callable_metrics.py','parity_general_labels.py','parity_estimators.py','parity_end_to_end.py','parity_lof.py','parity_kde.py','parity_kde_sampling.py','parity_centroid.py','parity_nca_solver.py','parity_nca.py','parity_kdtree.py','parity_balltree.py']:
            run(os.environ.get('SKLEARN_ORACLE_PYTHON', ROOT.parents[1]/'builds/neighbors/oracle-env/bin/python'), ROOT/'tests'/script, oracle=True)
    elif sys.argv[1]=='example': run(ROOT/'builds/neighbors_example')
    elif sys.argv[1]!='build': raise ValueError(sys.argv[1])
