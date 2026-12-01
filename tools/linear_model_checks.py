"""Validate integrated linear models and the local sklearn oracle."""
from pathlib import Path
import os
import subprocess
import sys

from compiler_limits import compiler_command

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ROOT / 'families/linear_model'
DEPS = ROOT / 'builds/deps'


def run(*args):
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    subprocess.run(compiler_command(args), cwd=ROOT, env=env, check=True)


LOGISTIC_COMPOSITION = 'algorithms/logistic/tests/composition.mojo'


def assemble_public_namespace():
    run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
        '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)


def check_public_programs(*programs):
    for relative in programs:
        source = FAMILY / relative
        binary = ROOT / 'builds/linear_model-public' / source.stem
        binary.parent.mkdir(parents=True, exist_ok=True)
        run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS, source, '-o', binary)
        run(binary)


def public_namespace():
    assemble_public_namespace()
    run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/linear_model-public.mojoc')
    check_public_programs(
        'examples/dense_estimators.mojo', 'tests/test_fluent.mojo', 'tests/test_composition.mojo',
        'algorithms/bayesian/examples/bayesian_ridge.mojo', LOGISTIC_COMPOSITION,
    )
    print('PASS: all supported estimators compile and execute through the complete Moxie namespace', flush=True)


def main(action):
    if action == 'logistic-composition':
        assemble_public_namespace()
        check_public_programs(LOGISTIC_COMPOSITION)
        return
    if action not in ('build', 'test', 'parity', 'start', 'namespace', 'test-only', 'parity-only'):
        raise SystemExit('expected build, test, parity, start or namespace')
    if not action.endswith('-only'):
        public_namespace()
    if action != 'namespace':
        run(sys.executable, FAMILY / 'tools/check.py', action)


if __name__ == '__main__':
    main(sys.argv[1])
