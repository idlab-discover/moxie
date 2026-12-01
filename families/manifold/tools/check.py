"""Local checks invoking the current Moxie assembler and live source dependencies."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parents[1]
ASSEMBLY = CORE / 'shared/assembly'
sys.path.insert(0, str(CORE / 'tools'))
from compiler_limits import compiler_command
FLAGS = ['-O3', '--fp-mode=contract=off']
CONTRACTS = ('contracts', 'capabilities', 'family', 'plumbing', 'trustworthiness',
             'classical_mds', 'tsne', 'isomap', 'mds', 'lle', 'spectral')

def environment(consumer):
    env = os.environ.copy()
    for name, folder in {'XDG_CACHE_HOME': '.pixi/cache', 'PIXI_CACHE_DIR': '.pixi/pixi-cache',
                         'MODULAR_CACHE_DIR': '.pixi/modular-cache', 'TMPDIR': 'builds/tmp'}.items():
        path = consumer / folder
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env

def run(*args, consumer=ROOT, check=True):
    return subprocess.run(compiler_command(args), cwd=consumer, env=environment(consumer),
                          check=check, text=True, capture_output=not check)

def assemble(consumer=ROOT, check=True):
    """Assemble the integrated Moxie namespace (root manifest) into builds/deps."""
    assert consumer == ROOT, consumer
    return run(sys.executable, ASSEMBLY / 'tools/assemble_family.py', '--consumer', ROOT,
               '--lock', CORE / 'DEPENDENCIES.json', '--output', ROOT / 'builds/deps', check=check)

def compile_file(source, output, consumer=ROOT):
    run('mojo', 'build', *FLAGS, '-I', consumer / 'builds/deps', '-I', ROOT / 'examples', '-I', ROOT / 'tests',
        source, '-o', output, consumer=consumer)

def build():
    assemble(ROOT)
    run('mojo', 'precompile', ROOT / 'builds/deps/moxie', '-I', ROOT / 'builds/deps',
        '-o', ROOT / 'builds/moxie.mojoc')
    compile_file(ROOT / 'examples/estimator.mojo', ROOT / 'builds/example')
    compile_file(ROOT / 'examples/dense_embedding_contract.mojo', ROOT / 'builds/dense_example')
    for name in CONTRACTS:
        compile_file(ROOT / f'tests/test_{name}.mojo', ROOT / f'builds/test_{name}')
    compile_file(ROOT / 'examples/classical_mds.mojo', ROOT / 'builds/classical_example')

def test():
    for name in CONTRACTS:
        run(ROOT / f'builds/test_{name}')
    for name, message in [('missing_predict', "required function 'predict' is not implemented")]:
        result = run('mojo', 'build', '-I', ROOT / 'builds/deps',
                     ROOT / f'tests/compile_fail/{name}.mojo', '-o', ROOT / 'builds/invalid', check=False)
        assert result.returncode and message in result.stderr, result.stderr
    print('PASS: native contracts and negative capabilities')

if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'tsne':
        # Compile authored modules and the shared trustworthiness entry point.
        assemble(ROOT)
        target = ROOT / 'builds/test_tsne'
        compile_file(ROOT / 'tests/test_tsne.mojo', target)
        run(target)
        target = ROOT / 'builds/test_trustworthiness'
        compile_file(ROOT / 'tests/test_trustworthiness.mojo', target)
        run(target)
    elif action in ('classical_mds', 'isomap', 'mds', 'lle', 'spectral'):
        assemble(ROOT)
        target = ROOT / f'builds/test_{action}'
        compile_file(ROOT / f'tests/test_{action}.mojo', target)
        run(target)
        if action != 'classical_mds':
            run('mojo', 'precompile', ROOT / 'src/moxie/manifold',
                '-I', ROOT / 'builds/deps', '-o', ROOT / 'builds/manifold.mojoc')
    else:
        build()
        if action == 'test':
            test()
        elif action == 'start':
            run(ROOT / 'builds/classical_example')
        elif action != 'build':
            raise ValueError(action)
