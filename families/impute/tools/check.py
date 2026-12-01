"""Family validation runner against live local Moxie sources via the shared assembler."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ['-O3', '--fp-mode=contract=off']
SIMPLE = ROOT/'algorithms/simple'
KNN = ROOT/'algorithms/knn'
ITERATIVE = ROOT/'algorithms/iterative'

def environment(consumer):
    env = os.environ.copy()
    for key, folder in {'XDG_CACHE_HOME':'.pixi/cache', 'PIXI_CACHE_DIR':'.pixi/pixi-cache',
                        'MODULAR_CACHE_DIR':'.pixi/modular-cache', 'TMPDIR':'builds/tmp'}.items():
        path = consumer/folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    return env

def run(*args, consumer=ROOT, check=True, capture=False):
    return subprocess.run([str(a) for a in args], cwd=consumer, env=environment(consumer),
                          check=check, capture_output=capture, text=True)

def assemble(consumer, lock=None, check=True):
    lock = lock or consumer/'DEPENDENCIES.json'
    from assembly import assemble as assemble_live
    return assemble_live(consumer, lock, environment(consumer), check=check, capture=not check)

def compile_source(source, output, consumer=ROOT):
    run('mojo', 'build', *FLAGS, '-I', consumer/'builds/deps', '-I', ROOT/'examples',
        source, '-o', output, consumer=consumer)

def build():
    assemble(ROOT)
    run('mojo', 'precompile', ROOT/'builds/deps/moxie', '-I', ROOT/'builds/deps',
        '-o', ROOT/'builds/moxie.mojoc')
    for source in sorted((ROOT/'tests').glob('*.mojo')):
        compile_source(source, ROOT/'builds'/source.stem)
    for source in sorted((ROOT/'examples').glob('*.mojo')):
        compile_source(source, ROOT/'builds'/source.stem)
    for algorithm in (SIMPLE, KNN, ITERATIVE):
        output = ROOT/'builds'/algorithm.name
        output.mkdir(exist_ok=True)
        for folder in ('tests', 'examples'):
            for source in sorted((algorithm/folder).glob('*.mojo')):
                compile_source(source, output/source.stem)

def negative_compilation():
    for name, expected in [('missing_predict', "required function 'predict' is not implemented"),
                           ('unsupported_matrix', 'missing_mask')]:
        proc = run('mojo', 'build', '-I', ROOT/'builds/deps',
                   ROOT/'tests/compile_fail'/f'{name}.mojo', '-o', ROOT/'builds/invalid',
                   check=False, capture=True)
        (ROOT/'builds'/f'{name}.log').write_text(proc.stdout+proc.stderr)
        assert proc.returncode != 0 and expected in proc.stderr, proc.stderr

def test():
    for source in sorted((ROOT/'tests').glob('*.mojo')):
        run(ROOT/'builds'/source.stem)
    for algorithm in (SIMPLE, KNN, ITERATIVE):
        for source in sorted((algorithm/'tests').glob('test_*.mojo')):
            run(ROOT/'builds'/algorithm.name/source.stem)
    negative_compilation()
    print('PASS: inherited contracts, dense plumbing and negative compilation')

def main():
    action = sys.argv[1]
    if action not in ('test-only', 'parity-only'):
        build()
    if action in ('test', 'test-only'):
        test()
    elif action == 'start':
        run(ROOT/'builds/simple/simple')
    elif action in ('parity', 'parity-only'):
        run(sys.executable, SIMPLE/'tests/parity.py', '--build-dir', ROOT/'builds')
        run(sys.executable, SIMPLE/'tests/integer_parity.py', '--build-dir', ROOT/'builds')
        run(sys.executable, SIMPLE/'tests/string_parity.py', '--build-dir', ROOT/'builds')
        run(sys.executable, KNN/'tests/parity.py')
        run(sys.executable, ITERATIVE/'tests/parity.py')
    elif action != 'build':
        raise ValueError(action)
    print(f'PASS: {action}')

if __name__ == '__main__':
    main()
