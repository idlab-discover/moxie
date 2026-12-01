"""Assemble the family namespace, then build and run its native contracts."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY = ROOT.parents[1]/'shared/assembly'
CORE = ROOT.parents[1]
sys.path.insert(0, str(CORE / 'tools'))
from compiler_limits import compiler_command

FLAGS = ['-O3', '--fp-mode=contract=off']

def environment(consumer):
    env = os.environ.copy()
    for key, folder in {'PIXI_CACHE_DIR':'.pixi/cache', 'XDG_CACHE_HOME':'.pixi/xdg',
                        'MODULAR_CACHE_DIR':'.pixi/modular', 'TMPDIR':'builds/tmp'}.items():
        path = consumer/folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    return env

def run(*args, consumer=ROOT, check=True, capture=False):
    return subprocess.run(compiler_command(args), cwd=consumer, env=environment(consumer),
                          check=check, capture_output=capture, text=True)

def assembly(consumer, manifest=None, check=True):
    # Current shared assembler; reads live declared sources on every build.
    return run(sys.executable, ASSEMBLY/'tools/assemble_family.py', '--consumer', consumer,
               '--lock', manifest or consumer/'DEPENDENCIES.json',
               '--output', consumer/'builds/deps', consumer=consumer, check=check,
               capture=not check)

def compile_file(consumer, source, target):
    run('mojo', 'build', *FLAGS, '-I', consumer/'builds/deps', '-I', ROOT/'examples',
        source, '-o', consumer/'builds'/target, consumer=consumer)

def build(consumer):
    assembly(consumer)
    run('mojo', 'precompile', '-I', consumer/'builds/deps', consumer/'builds/deps/moxie',
        '-o', consumer/'builds/moxie.mojoc', consumer=consumer)
    compile_file(ROOT, ROOT/'examples/estimator.mojo', 'example')
    compile_file(ROOT, ROOT/'examples/layers.mojo', 'layers')
    for name in ('contracts', 'capabilities', 'family', 'plumbing'):
        compile_file(ROOT, ROOT/f'tests/test_{name}.mojo', 'test_'+name)

def negative_compile(source, message):
    result = run('mojo','build',*FLAGS,'-I',ROOT/'builds/deps',source,
                 '-o',ROOT/'builds/invalid',check=False,capture=True)
    assert result.returncode and message in result.stderr, result.stderr

def test(consumer):
    run(ROOT/'builds/layers')
    for name in ('contracts','capabilities','family','plumbing'):
        run(ROOT/'builds'/('test_'+name))
    negative_compile(ROOT/'tests/compile_fail/missing_predict.mojo', "required function 'predict' is not implemented")
    negative_compile(ROOT/'tests/compile_fail/integer_matrix.mojo', 'comptime assert')
    print('PASS native contracts and compile-fail capability checks')

def main():
    action = sys.argv[1]
    consumer = ROOT
    build(consumer)
    if action == 'test':
        test(consumer)
    elif action == 'example':
        run(ROOT/'builds/example')
    elif action != 'build':
        raise ValueError(action)
    print('PASS', action)

if __name__ == '__main__':
    main()
