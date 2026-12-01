"""Build/test/parity for the family, assembled from the root manifest."""
from pathlib import Path
import json, os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
ASSEMBLY=ROOT.parents[1]/'shared/assembly'
CORE = ROOT.parents[1]
sys.path.insert(0, str(CORE / 'tools'))
from compiler_limits import compiler_command
sys.path.insert(0, str(ASSEMBLY / 'tools'))
from family_validator import assemble as compose_sources
def env(root):
    e=os.environ.copy()
    for key,directory in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        p=root/directory; p.mkdir(parents=True,exist_ok=True); e[key]=str(p)
    e['PYTHONDONTWRITEBYTECODE']='1'
    e['OPENBLAS_NUM_THREADS']='1'
    e['OMP_NUM_THREADS']='1'
    return e

def run(*args,root=ROOT,check=True,capture=False):
    return subprocess.run(compiler_command(args),cwd=root,env=env(root),check=check,capture_output=capture,text=True)
def assemble(root=ROOT):
    data = json.loads((CORE / 'DEPENDENCIES.json').read_text())
    for project in data['projects']:
        project['path'] = str((CORE / project['path']).resolve())
    resolved = root / 'builds/resolved.json'
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(data, indent=2) + '\n')
    compose_sources(root, resolved, root / 'builds/deps')

def compile_file(source,dest):
    run('mojo','build','-O3','--fp-mode=contract=off','-I',ROOT/'builds/deps','-I',ROOT/'examples',source,'-o',dest)
def native_tests():
    return sorted((ROOT/'tests').glob('test_*.mojo')) + sorted((ROOT/'algorithms/c_svm/tests').glob('test_*.mojo'))

def build():
    assemble()
    run('mojo','precompile','-I',ROOT/'builds/deps',ROOT/'builds/deps/moxie','-o',ROOT/'builds/moxie.mojoc')
    for src in native_tests() + sorted((ROOT/'tests').glob('*_driver.mojo')):
        compile_file(src,ROOT/'builds'/src.stem)
    compile_file(ROOT/'examples/estimator.mojo',ROOT/'builds/example')
    compile_file(ROOT/'examples/plumbing.mojo',ROOT/'builds/plumbing')
def test():
    for src in native_tests(): run(ROOT/'builds'/src.stem)
    p=run('mojo','build','-I',ROOT/'builds/deps',ROOT/'tests/compile_fail/missing_predict.mojo','-o',ROOT/'builds/invalid',check=False,capture=True)
    assert p.returncode and "required function 'predict' is not implemented" in p.stderr,p.stderr
    print('PASS family native tests and capability rejection')
if __name__=='__main__':
    action=sys.argv[1]
    if action not in ('build','test','test-only','parity','parity-only','start'): raise ValueError(action)
    children = ('shared/liblinear', 'algorithms/linear', 'shared/libsvm')
    if action in ('build','test','parity','start'):
        build()
        for child in children:
            run(sys.executable, ROOT / child / 'tools/check.py', 'build')
    if action in ('test','test-only'):
        test()
        for child in children:
            run(sys.executable, ROOT / child / 'tools/check.py', 'test-only')
    if action in ('parity','parity-only'):
        for child in children:
            run(sys.executable, ROOT / child / 'tools/check.py', 'parity-only')
        run(sys.executable, ROOT / 'tests/public_kernel_parity.py')
        run(sys.executable, ROOT / 'tests/metadata_composition_parity.py')
        run(sys.executable, ROOT / 'tests/classifier_array_targets_parity.py')
        run(sys.executable, ROOT / 'tests/callable_array_targets_parity.py')
        run(sys.executable, ROOT / 'tests/nu_svc_multiclass_parity.py')
        run(sys.executable, ROOT / 'tests/typed_calibration_parity.py')
    if action == 'start':
        run(ROOT / 'builds/plumbing')
        run(ROOT / 'algorithms/linear/builds/linear')
