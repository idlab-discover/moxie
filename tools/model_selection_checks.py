"""Validate model selection through Moxie's assembled public namespace."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
from compiler_limits import compiler_command

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ROOT / 'families/model_selection'
DEPS = ROOT / 'builds/deps'


def run(*args, cwd=ROOT):
    subprocess.run(compiler_command(args), cwd=cwd, check=True)


def main():
    action = sys.argv[1]
    if action not in ('build', 'test', 'parity', 'all'):
        raise ValueError(action)
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
        '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
    run('mojo', 'precompile', '-I', DEPS, DEPS / 'moxie', '-o', ROOT / 'builds/model-selection.mojoc')
    for child in (sys.argv[2:] or ('splitters', 'search', 'validation')):
        project = FAMILY / 'algorithms' / child
        build = project / 'builds'
        build.mkdir(exist_ok=True)
        shutil.copytree(DEPS, build / 'deps', dirs_exist_ok=True)
        for source in sorted((project / 'tests').glob('*.mojo')) + sorted((project / 'examples').glob('*.mojo')):
            binary = build / source.stem
            run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS,
                '-I', project / 'tests', source, '-o', binary)
            if action in ('test', 'all'):
                run(binary, cwd=project)
        if child == 'search' and action in ('test', 'all'):
            probe = project / 'tests/compile_fail/probability.mojo'
            result = subprocess.run(compiler_command(['mojo', 'build', '-I', DEPS,
                '-I', project / 'tests', probe, '-o', build / 'invalid_probability']),
                text=True, capture_output=True)
            assert result.returncode and 'violated constraint' in result.stderr, result.stderr
            print('PASS search probability capability rejected at compile time')
        if action in ('parity', 'all'):
            run(sys.executable, project / 'tests/parity.py', cwd=project)
            if child == 'search':
                run(sys.executable, project / 'tests/search_parity.py', cwd=project)
                run(sys.executable, project / 'tests/search_parity.py',
                    '--fit-time-cv', build / 'fit_time_cv', cwd=project)
                # The SVC composition uses the root-assembled namespace.
                binary = build / 'iris_search'
                run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS,
                    project / 'tests/svc/iris_search.mojo', '-o', binary)
                run(sys.executable, project / 'tests/search_parity.py', '--svc-only', binary, cwd=project)
    print('PASS model_selection', action)


if __name__ == '__main__':
    main()
