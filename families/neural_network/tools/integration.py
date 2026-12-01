"""Validate the supported neural-network subset in the full Moxie assembly."""
from pathlib import Path
import os
import subprocess
import sys

FAMILY = Path(__file__).resolve().parents[1]
CORE = FAMILY.parents[1]
sys.path.insert(0, str(CORE / 'tools'))
from compiler_limits import compiler_command
DEPS = FAMILY / 'builds/deps'
RBM = FAMILY / 'algorithms/rbm'
ENGINE = FAMILY / 'shared/mlp_engine'
FLAGS = ['-O3', '--fp-mode=contract=off', '-I', str(DEPS)]
RBM_TESTS = ('test_estimator', 'test_kernels', 'test_composition', 'test_serialization')
RBM_PARITY = ('kernel', 'estimator', 'lifecycle')
MLP_TESTS = ('test_mlp', 'test_mlp_composition', 'mlp_dump')
MLP_INCREMENTAL_TESTS = ('test_mlp_incremental', 'mlp_incremental_dump')


def run(*args, cwd=CORE):
    subprocess.run(compiler_command(args), cwd=cwd, check=True)


def assemble():
    run(sys.executable, CORE / 'shared/assembly/tools/assemble_family.py',
        '--consumer', FAMILY, '--lock', CORE / 'DEPENDENCIES.json', '--output', DEPS)


def build_public_mlp(names=MLP_TESTS):
    for name in names:
        run('mojo', 'build', *FLAGS, '-I', FAMILY / 'tests', FAMILY / 'tests' / f'{name}.mojo',
            '-o', FAMILY / 'builds' / name)


def test_public_mlp():
    for name in MLP_TESTS[:2]:
        run(FAMILY / 'builds' / name)


def parity_public_mlp():
    run(sys.executable, FAMILY / 'tests/mlp_parity.py',
        '--composition-binary', FAMILY / 'builds/test_mlp_composition')


def build_rbm():
    (RBM / 'builds').mkdir(parents=True, exist_ok=True)
    for name in (*RBM_TESTS, *(f'{case}_dump' for case in RBM_PARITY)):
        run('mojo', 'build', *FLAGS, '-I', RBM / 'tests', RBM / 'tests' / f'{name}.mojo',
            '-o', RBM / 'builds' / name)
    run('mojo', 'build', *FLAGS, RBM / 'examples/rbm.mojo', '-o', RBM / 'builds/example')


def test_rbm():
    for name in (*RBM_TESTS, 'example'):
        run(RBM / 'builds' / name, cwd=RBM if name == 'test_serialization' else CORE)


def parity_rbm():
    for name in RBM_PARITY:
        run(sys.executable, RBM / f'tests/{name}_parity.py')


def build():
    assemble()
    run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', FAMILY / 'builds/core.mojoc')
    build_rbm()
    sources = [ENGINE / 'tests/parameters.mojo', ENGINE / 'tests/parameter_dump.mojo',
               ENGINE / 'tests/objective_dump.mojo', ENGINE / 'tests/lbfgs_dump.mojo',
               ENGINE / 'tests/stochastic_dump.mojo', ENGINE / 'examples/parameters.mojo']
    (ENGINE / 'builds').mkdir(parents=True, exist_ok=True)
    for source in sources:
        target = ENGINE / 'builds' / (source.stem if source.parent.name == 'tests' else 'example')
        run('mojo', 'build', *FLAGS, '-I', RBM / 'tests', source, '-o', target)
    build_public_mlp(MLP_TESTS + MLP_INCREMENTAL_TESTS)


def test():
    test_rbm()
    for name in ('parameters', 'example'):
        run(ENGINE / 'builds' / name)
    subprocess.run([ENGINE / 'builds/objective_dump'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([ENGINE / 'builds/lbfgs_dump'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([ENGINE / 'builds/stochastic_dump'], check=True, stdout=subprocess.DEVNULL)
    test_public_mlp()
    run(FAMILY / 'builds/test_mlp_incremental')
    run(sys.executable, FAMILY / 'tools/check.py', 'test')


def parity():
    parity_rbm()
    for path in [ENGINE / 'tests/parameter_parity.py', ENGINE / 'tests/objective_parity.py',
                 ENGINE / 'tests/lbfgs_parity.py', ENGINE / 'tests/stochastic_parity.py']:
        run(sys.executable, path)
    parity_public_mlp()
    run(sys.executable, FAMILY / 'tests/mlp_incremental_parity.py')
    print('PASS supported neural-network subset parity', flush=True)


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    action = sys.argv[1]
    if action == 'rbm':
        assemble()
        build_rbm()
        test_rbm()
        parity_rbm()
    if action == 'mlp':
        assemble()
        build_public_mlp()
        test_public_mlp()
        parity_public_mlp()
    if action == 'mlp-incremental':
        assemble()
        build_public_mlp(MLP_INCREMENTAL_TESTS)
        run(FAMILY / 'builds/test_mlp_incremental')
        run(sys.executable, FAMILY / 'tests/mlp_incremental_parity.py')
    if action in ('build', 'test', 'parity', 'all'):
        build()
    if action in ('test', 'all'):
        test()
    if action in ('parity', 'all'):
        parity()
    if action not in ('build', 'test', 'parity', 'all', 'rbm', 'mlp', 'mlp-incremental'):
        raise ValueError(action)
