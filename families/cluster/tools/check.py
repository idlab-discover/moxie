"""Compile current Moxie and family sources; keep all output local."""
from pathlib import Path
import json, os, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY = ROOT.parents[1]/'shared/assembly'
AFFINITY = ROOT/'algorithms/affinity'
KMEANS = ROOT/'algorithms/kmeans'
MINIBATCH = ROOT/'algorithms/minibatch'
SPECTRAL = ROOT/'algorithms/spectral'
BICLUSTER = ROOT/'algorithms/bicluster'
FLAGS = ['-O3','--fp-mode=contract=off']
def environment(c):
    env = os.environ.copy()
    for k,v in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        path=c/v; path.mkdir(parents=True,exist_ok=True); env[k]=str(path)
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['OPENBLAS_NUM_THREADS']='1'
    env['OMP_NUM_THREADS']='1'
    return env

def run(*args,c=ROOT,capture=False,check=True):
    return subprocess.run(compiler_command(args),cwd=c,env=environment(c),text=True,capture_output=capture,check=check)

# Use the current Moxie namespace builder directly, without a pinned launcher.
sys.path.insert(0, str(ASSEMBLY / 'tools'))
from family_validator import assemble as compose_sources
sys.path.insert(0, str(ASSEMBLY.parents[1] / 'tools'))
from compiler_limits import compiler_command

def assemble(c=ROOT):
    core = ROOT.parents[1]
    lock = json.loads((core/'DEPENDENCIES.json').read_text())
    for project in lock['projects']:
        project['path'] = str((core/project['path']).resolve())
    resolved = c/'builds/resolved.json'
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(lock, indent=2)+'\n')
    compose_sources(c, resolved, c/'builds/deps')

def compile_one(c,source,name):
    run('mojo','build',*FLAGS,'-I',c/'builds/deps','-I',ROOT/'examples',source,'-o',c/'builds'/name,c=c)

def build(c=ROOT):
    assemble(c)
    run('mojo','precompile',c/'builds/deps/moxie','-I',c/'builds/deps','-o',c/'builds/moxie.mojoc',c=c)
    if c==ROOT:
        for path in sorted((ROOT/'tests').glob('test_*.mojo')): compile_one(c,path,path.stem)
        compile_one(c,AFFINITY/'tests/test_affinity.mojo','test_affinity')
        compile_one(c,KMEANS/'tests/test_kmeans.mojo','test_kmeans')
        compile_one(c,ROOT/'algorithms/birch/tests/test_birch.mojo','test_birch')
        compile_one(c,ROOT/'algorithms/birch/tests/driver.mojo','birch_driver')
        compile_one(c,ROOT/'algorithms/bisecting/tests/test_bisecting.mojo','test_bisecting')
        compile_one(c,ROOT/'algorithms/bisecting/tests/driver.mojo','bisecting_driver')
        compile_one(c,ROOT/'algorithms/mean_shift/tests/test_mean_shift.mojo','test_mean_shift')
        compile_one(c,ROOT/'algorithms/mean_shift/tests/driver.mojo','mean_shift_driver')
        compile_one(c,ROOT/'algorithms/agglomerative/tests/test_agglomerative.mojo','test_agglomerative')
        compile_one(c,ROOT/'algorithms/agglomerative/tests/driver.mojo','agglomerative_driver')
        compile_one(c,ROOT/'algorithms/optics/tests/test_optics.mojo','test_optics')
        compile_one(c,ROOT/'algorithms/optics/tests/driver.mojo','optics_driver')
        compile_one(c,ROOT/'algorithms/dbscan/tests/test_dbscan.mojo','test_dbscan')
        compile_one(c,ROOT/'algorithms/dbscan/tests/driver.mojo','dbscan_driver')
        for kind in ('estimator', 'feature', 'hierarchy', 'tree'):
            compile_one(c, ROOT/f'algorithms/hdbscan/tests/{kind}_driver.mojo', f'hdbscan_{kind}_driver')
        compile_one(c,SPECTRAL/'tests/driver.mojo','spectral_driver')
        compile_one(c,BICLUSTER/'tests/driver.mojo','coclustering_driver')
        compile_one(c,MINIBATCH/'tests/test_minibatch.mojo','test_minibatch')
        compile_one(c,MINIBATCH/'tests/driver.mojo','minibatch_driver')
        compile_one(c,KMEANS/'tests/driver.mojo','kmeans_driver')
        compile_one(c,AFFINITY/'tests/driver.mojo','affinity_driver')
        compile_one(c,AFFINITY/'examples/affinity.mojo','example_affinity')
        for path in sorted((ROOT/'examples').glob('*.mojo')): compile_one(c,path,'example_'+path.stem)

def test(c=ROOT):
    for path in sorted((ROOT/'tests').glob('test_*.mojo')): run(ROOT/'builds'/path.stem)
    run(ROOT/'builds/test_affinity')
    run(ROOT/'builds/test_kmeans')
    run(ROOT/'builds/test_minibatch')
    run(ROOT/'builds/test_birch')
    run(ROOT/'builds/test_bisecting')
    run(ROOT/'builds/test_agglomerative')
    run(ROOT/'builds/test_optics')
    run(ROOT/'builds/test_dbscan')
    run(ROOT/'builds/hdbscan_estimator_driver', 'contracts')
    run(ROOT/'builds/spectral_driver', 'contracts')
    run(ROOT/'builds/coclustering_driver', 'contracts')
    run(ROOT/'builds/test_mean_shift')
    for source,expected in [('missing_predict.mojo',"required function 'predict' is not implemented"),('dbscan_predict.mojo',"'DBSCAN' value has no attribute 'predict'"),('agglomerative_predict.mojo',"'AgglomerativeClustering' value has no attribute 'predict'"),('feature_fit_predict.mojo',"'FeatureAgglomeration' value has no attribute 'fit_predict'"),('optics_predict.mojo',"'OPTICS' value has no attribute 'predict'")]:
        proc=run('mojo','build','-I',ROOT/'builds/deps',ROOT/'tests/compile_fail'/source,'-o',ROOT/'builds/invalid',capture=True,check=False)
        assert proc.returncode and expected in proc.stderr,proc.stderr
    print('PASS: cluster native contracts and compile-fail rejection')

def check_spectral():
    assemble(ROOT)
    compile_one(ROOT,SPECTRAL/'tests/driver.mojo','spectral_driver')
    run(ROOT/'builds/spectral_driver','contracts')
    run(sys.executable,SPECTRAL/'tests/parity.py')

def check_coclustering():
    assemble(ROOT)
    compile_one(ROOT, BICLUSTER/'tests/driver.mojo', 'coclustering_driver')
    run(ROOT/'builds/coclustering_driver', 'contracts')
    run(sys.executable, BICLUSTER/'tests/parity.py')


if __name__=='__main__':
    action=sys.argv[1]
    if action in ('spectral-coclustering', 'spectral-biclustering'):
        check_coclustering()
        sys.exit(0)
    if action=='spectral':
        check_spectral()
        sys.exit(0)
    if not action.endswith('-only'): build()
    action=action.removesuffix('-only')
    if action=='test': test()
    elif action=='start': run(ROOT/'builds/example_affinity')
    elif action=='parity':
        run(sys.executable,AFFINITY/'tests/parity.py','--driver',ROOT/'builds/affinity_driver','--output-dir',ROOT/'builds')
        run(sys.executable,ROOT/'tests/feature_names_parity.py')
        run(sys.executable,KMEANS/'tests/parity.py')
        run(sys.executable,MINIBATCH/'tests/parity.py')
        run(sys.executable,ROOT/'algorithms/birch/tests/parity.py')
        run(sys.executable,ROOT/'algorithms/bisecting/tests/parity.py')
        run(sys.executable,ROOT/'algorithms/agglomerative/tests/parity.py')
        run(sys.executable,ROOT/'algorithms/optics/tests/parity.py')
        run(sys.executable,ROOT/'algorithms/dbscan/tests/parity.py')
        for kind in ('estimator', 'feature', 'hierarchy', 'tree'):
            run(sys.executable, ROOT/f'algorithms/hdbscan/tests/{kind}_parity.py')
        run(sys.executable,ROOT/'algorithms/mean_shift/tests/parity.py')
        run(sys.executable,SPECTRAL/'tests/parity.py')
        run(sys.executable,BICLUSTER/'tests/parity.py')
    elif action!='build': raise ValueError(action)
