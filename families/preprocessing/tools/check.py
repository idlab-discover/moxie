"""Live foundation assembly and native family checks."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
from dependencies import assembly_command
def env(c):
    e=os.environ.copy()
    for key,folder in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        p=c/folder; p.mkdir(parents=True,exist_ok=True); e[key]=str(p)
    e['PYTHONDONTWRITEBYTECODE']='1'
    return e

def run(*args,c=ROOT,check=True):
    return subprocess.run([str(a) for a in args],cwd=c,env=env(c),check=check,text=True,capture_output=True)
def assemble(c):
    manifest = ROOT.parents[1]/'DEPENDENCIES.json' if c == ROOT else None
    run(*assembly_command(c, manifest), c=c)
def compile_file(c,source,name):
    run('mojo','build','-O3','--fp-mode=contract=off','-I',c/'builds/deps','-I',ROOT/'examples',source,'-o',c/'builds'/name,c=c)
def build():
    assemble(ROOT)
    run('mojo','precompile',ROOT/'builds/deps/moxie','-I',ROOT/'builds/deps','-o',ROOT/'builds/moxie.mojoc')
    for test in ROOT.glob('tests/test_*.mojo'): compile_file(ROOT,test,test.stem)
    for example in ROOT.glob('examples/*.mojo'): compile_file(ROOT,example,example.stem)
    print('PASS build: complete assembled package, contracts, examples')
def test():
    print(run(sys.executable, ROOT/'tests/api_surface.py').stdout, end='')
    print(run(sys.executable, ROOT/'tests/deferred_surface.py', '--require-complete').stdout, end='')
    for test in ROOT.glob('tests/test_*.mojo'):
        result=run(ROOT/'builds'/test.stem); print(result.stdout,end='')
    for file,expected in [('missing_predict.mojo',"required function 'predict' is not implemented"),('sparse_input.mojo','validate_dense')]:
        result=run('mojo','build','-I',ROOT/'builds/deps',ROOT/'tests/compile_fail'/file,'-o',ROOT/'builds/rejected',check=False)
        assert result.returncode and expected in result.stderr,result.stderr
    print('PASS test: native contracts, public API surface and compile-time rejections')
if __name__=='__main__':
    try:
        if not sys.argv[1].endswith('-only'): build()
        if sys.argv[1] in ('test', 'test-only'): test()
        elif sys.argv[1]=='start': print(run(ROOT/'builds/plumbing').stdout,end='')
        elif sys.argv[1] in ('parity', 'parity-only'):
            # Each script compiles its own native driver against builds/deps.
            selected = sys.argv[2:] or sorted(p.stem.removeprefix('test_') for p in ROOT.glob('tests/parity/test_*.py'))
            for group in selected:
                result=subprocess.run([sys.executable, str(ROOT/'tests/parity'/f'test_{group}.py')],cwd=ROOT,env=env(ROOT),text=True)
                if result.returncode: raise SystemExit(f'parity failed: {group}')
        elif sys.argv[1]=='memory':
            # Peak-RSS acceptance of public scaler operations (algorithms/scalers/docs/memory.md).
            result=subprocess.run([sys.executable, str(ROOT/'algorithms/scalers/tests/memory/acceptance.py'), str(ROOT/'builds/deps'), *sys.argv[2:]],cwd=ROOT,env=env(ROOT),text=True)
            if result.returncode: raise SystemExit('memory acceptance failed: scalers')
        elif sys.argv[1] not in ('build',): raise ValueError(sys.argv[1])
    except subprocess.CalledProcessError as e:
        print(e.stdout or '',e.stderr or '',file=sys.stderr); raise
