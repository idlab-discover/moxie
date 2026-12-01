"""Family gates assembling live Moxie HEAD with the current shared assembler."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parents[1]
ASSEMBLY = CORE / 'shared/assembly'
sys.path.insert(0, str(ROOT.parents[1]/'tools'))
from compiler_limits import compiler_command
FLAGS = ['-O3', '--fp-mode=contract=off']


def environment(consumer):
    env = os.environ.copy()
    for key, folder in {'XDG_CACHE_HOME': '.pixi/cache', 'PIXI_CACHE_DIR': '.pixi/pixi-cache',
                        'MODULAR_CACHE_DIR': '.pixi/modular-cache', 'TMPDIR': 'builds/tmp'}.items():
        path = consumer/folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return env


def run(*args, consumer=ROOT, check=True):
    result = subprocess.run(compiler_command(args), cwd=consumer,
        env=environment(consumer), capture_output=True, text=True)
    if check and result.returncode:
        print(result.stdout, result.stderr, file=sys.stderr)
        raise subprocess.CalledProcessError(result.returncode, args)
    return result


def assemble(consumer=ROOT, check=True):
    return run(sys.executable, ASSEMBLY/'tools/assemble_family.py', '--consumer', consumer,
        '--lock', CORE/'DEPENDENCIES.json', '--output', consumer/'builds/deps', consumer=consumer, check=check)


def compile_main(consumer, source, output):
    run('mojo', 'build', *FLAGS, '-I', consumer/'builds/deps', '-I', ROOT/'examples',
        source, '-o', output, consumer=consumer)


def build():
    assemble(ROOT)
    run('mojo', 'precompile', ROOT/'builds/deps/moxie', '-I', ROOT/'builds/deps',
        '-o', ROOT/'builds/moxie.mojoc')
    for source in sorted((ROOT/'tests').glob('test_*.mojo')):
        compile_main(ROOT, source, ROOT/'builds'/source.stem)
    for source in sorted((ROOT/'examples').glob('*.mojo')):
        compile_main(ROOT, source, ROOT/'builds'/source.stem)
    print('PASS: build')


def negative_imports():
    imports = [('moxie._sparse', 'CSR')]
    for module, symbol in imports:
        path = ROOT/'builds'/f'negative_{symbol}.mojo'
        path.write_text(f'from {module} import {symbol}\n\ndef main():\n    pass\n')
        result = run('mojo', 'build', '-I', ROOT/'builds/deps', path,
                     '-o', ROOT/'builds/negative', check=False)
        assert result.returncode and (symbol in result.stderr or module.split('.')[-1] in result.stderr), result.stderr
    result = run('mojo', 'build', '-I', ROOT/'builds/deps',
        ROOT/'tests/compile_fail/missing_predict.mojo', '-o', ROOT/'builds/negative', check=False)
    assert result.returncode and "required function 'predict' is not implemented" in result.stderr, result.stderr


def test():
    for source in sorted((ROOT/'tests').glob('test_*.mojo')):
        print(run(ROOT/'builds'/source.stem).stdout, end='')
    negative_imports()
    print('PASS: test; native contracts and unavailable capabilities')


def main():
    action = sys.argv[1]
    build()
    if action == 'test':
        test()
    elif action == 'start':
        print(run(ROOT/'builds/plumbing').stdout, end='')
    elif action != 'build':
        raise ValueError(action)


if __name__ == '__main__':
    main()
