"""Family checks against the live local sources of Moxie and other dependencies."""
from pathlib import Path
import hashlib, json, os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
MOXIE=ROOT.parents[1]
sys.path.insert(0, str(MOXIE / "tools"))
from compiler_limits import compiler_command
FLAGS=['-O3','--fp-mode=contract=off']
def environment(root):
    env=os.environ.copy()
    for key,folder in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache',
        'MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        path=root/folder; path.mkdir(parents=True,exist_ok=True); env[key]=str(path)
    env['PYTHONDONTWRITEBYTECODE']='1'
    return env

def run(*args, root=ROOT, check=True):
    return subprocess.run(compiler_command(args),cwd=root,env=environment(root),check=check,text=True,capture_output=True)
def execute(*args,root=ROOT):
    p=run(*args,root=root)
    if p.stdout: print(p.stdout,end='',flush=True)
    return p

def resolve(root):
    """Resolve the current Moxie dependency manifest to absolute owner paths."""
    lock=json.loads((MOXIE/'DEPENDENCIES.json').read_text())
    for project in lock['projects']:
        project['path']=str((MOXIE/project['path']).resolve())
    path=root/'builds/resolved.json'; path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(lock,indent=2)+'\n')
    return path,lock

def assemble(root):
    path,lock=resolve(root)
    owner=Path(next(p for p in lock['projects'] if p['id']=='assembly')['path'])
    execute(sys.executable,owner/'tools/consume_family.py','--consumer',root,'--lock',path,
            '--tool',owner/'tools/assemble_family.py',root=root)

def compile_file(source,output,root=ROOT):
    execute('mojo','build',*FLAGS,'-I',root/'builds/deps','-I',ROOT/'examples',source,'-o',output,root=root)

def build():
    assemble(ROOT)
    execute('mojo','precompile',ROOT/'builds/deps/moxie','-I',ROOT/'builds/deps','-o',ROOT/'builds/moxie.mojoc')
    for p in sorted((ROOT/'tests').glob('test_*.mojo')):
        compile_file(p,ROOT/'builds'/p.stem)
    for driver in ('sampling_driver','forest_driver','public_forest_driver','public_edge_driver',
                   'hgb_binning_driver','hgb_histograms_driver','hgb_splitting_driver',
                   'hgb_grower_driver','hgb_losses_driver','hgb_classification_driver',
                   'hgb_regressor_driver','hgb_classifier_driver','gb_regressor_driver','gb_classifier_driver'):
        compile_file(ROOT/'tests'/(driver+'.mojo'),ROOT/'builds'/driver)
    compile_file(ROOT/'examples/estimator.mojo',ROOT/'builds/example')
    compile_file(ROOT/'examples/plumbing.mojo',ROOT/'builds/plumbing_example')
    compile_file(ROOT/'examples/forest_engine.mojo',ROOT/'builds/forest_engine_example')

def negative_compile(file,needle):
    p=run('mojo','build','-I',ROOT/'builds/deps',ROOT/file,'-o',ROOT/'builds/invalid',check=False)
    assert p.returncode and needle in p.stderr,p.stderr

def test():
    for p in sorted((ROOT/'tests').glob('test_*.mojo')): execute(ROOT/'builds'/p.stem)
    negative_compile('tests/compile_fail/missing_predict.mojo',"required function 'predict' is not implemented")
    negative_compile('tests/compile_fail/dense_path.mojo','decision_path')
    print('PASS: dense contracts and compile-fail capability exclusions')

def pinned_oracle():
    provenance = json.loads((ROOT/'docs/private/forest_engine/oracle-build.json').read_text())
    revision = json.loads((ROOT/'PROVENANCE.json').read_text())['sklearn_revision']
    assert provenance['revision'] == revision
    archive = subprocess.check_output(['git', '-C', str(MOXIE.parent/'scikit-learn'), 'archive', revision])
    assert hashlib.sha256(archive).hexdigest() == provenance['archive_sha256']
    assert Path(provenance['source']).resolve() == ROOT/'builds/reference'
    oracle = ROOT/'builds/oracle-env/bin/python'
    if not oracle.exists():
        raise SystemExit('missing builds/oracle-env: run `pixi run ensemble-prepare-oracle` first')
    return oracle


def check_component(stem):
    assemble(ROOT)
    for name in (f'test_{stem}', f'{stem}_driver'):
        compile_file(ROOT/'tests'/f'{name}.mojo', ROOT/'builds'/name)
    execute(ROOT/'builds'/f'test_{stem}')
    execute(pinned_oracle(), ROOT/'tests'/f'{stem}_parity.py')


def check_named(stem):
    assemble(ROOT)
    binary = ROOT/'builds'/f'test_{stem}'
    compile_file(ROOT/'tests'/f'test_{stem}.mojo', binary)
    execute(binary)
    execute(pinned_oracle(), ROOT/'tests'/f'{stem}_parity.py')


def public_forests():
    assemble(ROOT)
    for name in ('test_public_forests', 'public_forest_driver'):
        compile_file(ROOT/'tests'/f'{name}.mojo', ROOT/'builds'/name)
    execute(ROOT/'builds/test_public_forests')
    execute(pinned_oracle(), ROOT/'tests/public_forest_parity.py')


def main():
    try:
        if sys.argv[1] in ('gb-regressor', 'gb-classifier', 'adaboost-classifier', 'adaboost-regressor', 'bagging-regressor', 'bagging-classifier', 'isolation-forest', 'random-trees-embedding'):
            check_component(sys.argv[1].replace('-', '_'))
            return
        if sys.argv[1] in ('hgb-named', 'gb-named', 'voting-regressor', 'voting-classifier', 'stacking-regressor', 'stacking-classifier'):
            check_named(sys.argv[1].replace('-', '_'))
            return
        if sys.argv[1] == 'public-forests':
            public_forests()
            return
        if sys.argv[1] in ('hgb-binning', 'hgb-histograms', 'hgb-splitting', 'hgb-grower', 'hgb-losses', 'hgb-classification', 'hgb-regressor', 'hgb-classifier'):
            check_component(sys.argv[1].replace('-', '_'))
            return
        if not sys.argv[1].endswith('-only'): build()
        if sys.argv[1] in ('test','test-only'): test()
        elif sys.argv[1] in ('parity','parity-only'):
            oracle = pinned_oracle()
            for script in ('sampling_parity.py','forest_parity.py','public_forest_parity.py',
                           'public_edge_parity.py','hgb_binning_parity.py','hgb_histograms_parity.py',
                           'hgb_splitting_parity.py','hgb_grower_parity.py','hgb_losses_parity.py',
                           'hgb_classification_parity.py','hgb_regressor_parity.py','hgb_classifier_parity.py','gb_regressor_parity.py','gb_classifier_parity.py'):
                execute(oracle, ROOT/'tests'/script)
        elif sys.argv[1]=='start': execute(ROOT/'builds/example')
        elif sys.argv[1]!='build': raise ValueError(sys.argv[1])
    except subprocess.CalledProcessError as exc:
        print(exc.stdout or '',end=''); print(exc.stderr or '',file=sys.stderr,end=''); raise
if __name__=='__main__': main()
