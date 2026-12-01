"""Assemble the family from the root manifest and compile/run its native contracts."""
from pathlib import Path
import os
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from compiler_limits import compiler_command

ROOT = Path(__file__).resolve().parents[1]

def environment(root):
    env = os.environ.copy()
    for key, folder in {'XDG_CACHE_HOME': '.pixi/cache', 'PIXI_CACHE_DIR': '.pixi/pixi-cache',
                        'MODULAR_CACHE_DIR': '.pixi/modular-cache', 'TMPDIR': 'builds/tmp'}.items():
        path = root / folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env

def run(*args, root=ROOT, check=True):
    return subprocess.run(compiler_command(args), cwd=root, env=environment(root), check=check,
                          capture_output=True, text=True)

def assemble(root, check=True):
    core = ROOT.parents[1]
    return run(sys.executable, core / 'shared/assembly/tools/assemble_family.py',
               '--consumer', root, '--lock', core / 'DEPENDENCIES.json',
               '--output', root / 'builds/deps', root=root, check=check)

def compile_file(root, source, name):
    run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', root/'builds/deps',
        '-I', ROOT/'examples', source, '-o', root/'builds'/name, root=root)

def build():
    assemble(ROOT)
    run('mojo', 'precompile', ROOT/'builds/deps/moxie/semi_supervised',
        '-I', ROOT/'builds/deps', '-o', ROOT/'builds/semi_supervised.mojoc')
    for test in ('test_contracts', 'test_capabilities', 'test_family', 'test_plumbing', 'test_estimators', 'test_fluent'):
        compile_file(ROOT, ROOT/'tests'/f'{test}.mojo', test)
    compile_file(ROOT, ROOT/'examples/estimator.mojo', 'example')
    compile_file(ROOT, ROOT/'examples/semi_supervised.mojo', 'semi_supervised_example')
    print('PASS build: family and inherited contracts')

def test():
    for name in ('test_contracts', 'test_capabilities', 'test_family', 'test_plumbing', 'test_estimators', 'test_fluent', 'example', 'semi_supervised_example'):
        print(run(ROOT/'builds'/name).stdout, end='')
    for name, diagnostic in [('missing_predict', "required function 'predict'"),
                             ('missing_affinity', "required function 'affinity'"),
                             ('missing_decision', 'decision_function')]:
        result = run('mojo', 'build', '-I', ROOT/'builds/deps',
                     ROOT/'tests/compile_fail'/f'{name}.mojo', '-o', ROOT/'builds/invalid', check=False)
        assert result.returncode != 0 and diagnostic in result.stderr, result.stderr
    print('PASS test: class encoding and negative capabilities')

if __name__ == '__main__':
    try:
        build()
        if sys.argv[1] == 'test':
            test()
        elif sys.argv[1] == 'start':
            print(run(ROOT/'builds/semi_supervised_example').stdout, end='')
    except subprocess.CalledProcessError as error:
        print(error.stdout, error.stderr, file=sys.stderr)
        raise
