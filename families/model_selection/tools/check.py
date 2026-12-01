"""Assemble the family namespace and build/run its native contracts."""
from pathlib import Path
import os, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
MOXIE = ROOT.parents[1]
ASSEMBLY = MOXIE / 'shared/assembly'
INTEGRATION_TESTS = {'test_threshold_curve.mojo', 'test_threshold_fit.mojo'}
def env(root):
    result = os.environ.copy()
    for key, directory in {'XDG_CACHE_HOME':'.pixi/cache', 'PIXI_CACHE_DIR':'.pixi/pixi-cache', 'MODULAR_CACHE_DIR':'.pixi/modular-cache', 'TMPDIR':'builds/tmp'}.items():
        path=root/directory; path.mkdir(parents=True, exist_ok=True); result[key]=str(path)
    result['PYTHONDONTWRITEBYTECODE']='1'
    return result

def run(*args, root=ROOT, check=True):
    return subprocess.run(list(map(str,args)), cwd=root, env=env(root), check=check, text=True, capture_output=not check)

def assemble(root):
    run(sys.executable, ASSEMBLY/'tools/consume_family.py', '--consumer', root, '--lock', root/'DEPENDENCIES.json', '--tool', ASSEMBLY/'tools/assemble_family.py', root=root)

def compile_file(source, name, root=ROOT, optimization='-O0', *, deps=None):
    imports = root / 'builds/deps' if deps is None else deps
    run(
        'mojo', 'build', optimization, '--fp-mode=contract=off',
        '-I', imports, '-I', ROOT / 'examples',
        source, '-o', root / 'builds' / name, root=root,
    )

def main():
    action=sys.argv[1]
    assemble(ROOT)
    run('mojo','precompile','-I',ROOT/'builds/deps',ROOT/'builds/deps/moxie','-o',ROOT/'builds/package.mojoc')
    # These fixtures fit concrete estimators owned by other Moxie families.
    # Compile them with the live root namespace.
    assemble(MOXIE)
    for source in sorted((ROOT/'tests').glob('*.mojo')):
        if source.name in INTEGRATION_TESTS:
            compile_file(source, source.stem, optimization='-O1', deps=MOXIE / 'builds/deps')
        elif source.name == 'test_threshold_selection.mojo':
            # NuMojo astype needs constant folding for masked gather on Mojo 1.0.
            compile_file(source, source.stem, optimization='-O3')
        else:
            compile_file(source, source.stem)
    compile_file(ROOT/'algorithms/search/tests/capabilities.mojo', 'test_search_api')
    compile_file(ROOT/'algorithms/validation/tests/prediction_lifecycle.mojo', 'test_prediction_api', optimization='-O3')
    compile_file(ROOT/'algorithms/validation/tests/permutation_lifecycle.mojo', 'test_permutation_api', optimization='-O3')
    compile_file(ROOT/'algorithms/validation/tests/learning_lifecycle.mojo', 'test_learning_api', optimization='-O3')
    # Match the validation child's O3 build: NuMojo reshape triggers a
    # Mojo 1.0 masked-gather lowering error at O0.
    compile_file(ROOT/'algorithms/validation/tests/curve_lifecycle.mojo', 'test_curve_api', optimization='-O3')
    for source in sorted((ROOT/'examples').glob('*.mojo')): compile_file(source, 'example_'+source.stem)
    if action=='test':
        run(ROOT/'builds/test_search_api')
        run(ROOT/'builds/test_curve_api')
        run(ROOT/'builds/test_learning_api')
        run(ROOT/'builds/test_permutation_api')
        run(ROOT/'builds/test_prediction_api')
        for source in sorted((ROOT/'tests').glob('*.mojo')): run(ROOT/'builds'/source.stem)
        for name, diagnostic in [('missing_predict',"required function 'predict' is not implemented")]:
            proc=run('mojo','build','-I',ROOT/'builds/deps',ROOT/f'tests/compile_fail/{name}.mojo','-o',ROOT/'builds/invalid',check=False)
            assert proc.returncode and diagnostic in proc.stderr,proc.stderr
        compile_file(ROOT/'tests/compile_fail/future_algorithm.mojo', 'integrated_splitter')
        run(ROOT/'builds/integrated_splitter')
        run(ROOT/'builds/example_plumbing')
    elif action=='start': run(ROOT/'builds/example_estimator')
    elif action!='build': raise ValueError(action)
    print('PASS', action)
if __name__=='__main__': main()
