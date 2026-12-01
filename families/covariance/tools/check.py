"""Family checks through Moxie's shared assembler over current local sources."""
from pathlib import Path
import ast,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
MOXIE=ROOT.parents[1]
ASSEMBLY=MOXIE/'shared/assembly'
ALGORITHMS = ('empirical', 'shrinkage', 'robust', 'graphical')
SCHEMAS = {'EmpiricalCovarianceSchema', 'ShrunkCovarianceSchema', 'LedoitWolfSchema', 'OASSchema',
           'MinCovDetSchema', 'EllipticEnvelopeSchema', 'GraphicalLassoSchema', 'GraphicalLassoCVSchema'}
def environment(c):
    env=os.environ.copy()
    for key,folder in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        p=c/folder;p.mkdir(parents=True,exist_ok=True);env[key]=str(p)
    env['PYTHONDONTWRITEBYTECODE']='1'
    return env

def run(*args,c=ROOT,capture=False,check=True):
    return subprocess.run([str(a) for a in args],cwd=c,env=environment(c),check=check,capture_output=capture,text=True)

def assemble(c,lock=None):
    lock=lock or MOXIE/'DEPENDENCIES.json'
    return run(sys.executable,ASSEMBLY/'tools/consume_family.py','--consumer',c,'--lock',lock,'--tool',ASSEMBLY/'tools/assemble_family.py',c=c)

def compile_file(c,source,name):
    run('mojo','build','-O3','--fp-mode=contract=off','-I',c/'builds/deps','-I',ROOT/'examples','-I',ROOT/'tests/support',source,'-o',c/'builds'/name,c=c)

def build_serialization():
    compile_file(ROOT, ROOT/'tests/test_serialization.mojo', 'test_serialization')

def test_serialization():
    run(sys.executable, ROOT/'tests/serialization_parity.py')

def build():
    c=ROOT
    assemble(c)
    run('mojo','precompile',c/'builds/deps/moxie','-I',c/'builds/deps','-o',c/'builds/moxie.mojoc',c=c)
    for name in ['test_contracts','test_capabilities','test_family','test_plumbing','test_engines']:
        compile_file(c,ROOT/'tests'/f'{name}.mojo',name)
    compile_file(c,ROOT/'examples/estimator.mojo','example')
    compile_file(c,ROOT/'examples/ownership.mojo','ownership')
    compile_file(c,ROOT/'tests/test_public.mojo','test_public')
    compile_file(c,ROOT/'tests/test_params.mojo','test_params')
    compile_file(c,ROOT/'tests/test_fluent.mojo','test_fluent')
    build_serialization()
    compile_file(c,ROOT/'tests/audit_driver.mojo','audit_driver')
    compile_file(c,ROOT/'tests/shrinkage_boundary_driver.mojo','shrinkage_boundary_driver')
    compile_file(c,ROOT/'tests/singular_driver.mojo','singular_driver')
    compile_file(c,ROOT/'algorithms/graphical/tests/parity_driver.mojo','audit_graphical_driver')
    compile_file(c,ROOT/'algorithms/graphical/tests/cv_parity_driver.mojo','audit_cv_driver')
    for algorithm in ALGORITHMS:
        for source in sorted((ROOT/'algorithms'/algorithm/'tests').glob('*contracts.mojo')):
            compile_file(c,source,f'{algorithm}_{source.stem}')

def test_exports():
    # Public export surface must match the scikit-learn reference __all__.
    reference = MOXIE.parent/'scikit-learn/sklearn/covariance/__init__.py'
    tree = ast.parse(reference.read_text())
    public = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in node.targets))
    exports = json.loads((ROOT/'EXPORTS.json').read_text())['packages']['moxie.covariance']
    assert set(exports) == set(public) | {'CovarianceEstimator', 'RobustCovarianceDetector'} | SCHEMAS
    assert all(exports[name] == 'moxie.covariance._serialization' for name in SCHEMAS)
    assert all(exports[name] != 'moxie.covariance._api' for name in public)

def test():
    test_exports()
    run(ROOT/'builds/test_public')
    run(ROOT/'builds/test_fluent')
    test_serialization()
    run(sys.executable, ROOT/'tests/test_diagnostics.py')
    run(sys.executable, ROOT/'tests/test_likelihood.py')
    run(sys.executable, ROOT/'tests/singular_boundaries.py')
    result = run(ROOT/'builds/test_params', capture=True)
    (ROOT/'builds/params-contracts.txt').write_text(result.stdout)
    print('PASS: keyword parameter contracts (Float64/Float32)')
    for algorithm in ALGORITHMS:
        for source in sorted((ROOT/'algorithms'/algorithm/'tests').glob('*contracts.mojo')):
            run(ROOT/'builds'/f'{algorithm}_{source.stem}')
    for name in ['test_contracts','test_capabilities','test_family','test_plumbing','test_engines','ownership']:
        run(ROOT/'builds'/name)
    for source,expected in [('tests/compile_fail/missing_predict.mojo',"required function 'predict'")]:
        result=run('mojo','build','-I',ROOT/'builds/deps',ROOT/source,'-o',ROOT/'builds/invalid',capture=True,check=False)
        assert result.returncode and expected in result.stderr,result.stderr
    print('PASS: covariance native contracts and unsupported capability checks')

if __name__=='__main__':
    if sys.argv[1] == 'serialization':
        assemble(ROOT)
        build_serialization()
        test_exports()
        test_serialization()
        sys.exit(0)
    if not sys.argv[1].endswith('-only'): build()
    if sys.argv[1] in ('test', 'test-only'): test()
    elif sys.argv[1]=='start': run(ROOT/'builds/ownership')
    elif sys.argv[1] in ('parity', 'parity-only'):
        for algorithm in ALGORITHMS:
            run(sys.executable, ROOT/'algorithms'/algorithm/'tools/check.py', 'parity')
        for name in ('params_parity', 'gaps_parity'):
            run(sys.executable, ROOT/'tests'/f'{name}.py')
    elif sys.argv[1]!='build': raise ValueError(sys.argv[1])
