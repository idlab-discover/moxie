"""Compile current Moxie and family sources; keep all output local."""
from pathlib import Path
import json, os, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY = ROOT.parents[3]/'shared/assembly'
FLAGS = ['-O3','--fp-mode=contract=off']
def environment(c):
    env = os.environ.copy()
    for k,v in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        path=c/v; path.mkdir(parents=True,exist_ok=True); env[k]=str(path)
    env['PYTHONDONTWRITEBYTECODE']='1'
    return env

def run(*args,c=ROOT,capture=False,check=True):
    return subprocess.run(compiler_command(args),cwd=c,env=environment(c),text=True,capture_output=capture,check=check)

# Use the current Moxie namespace builder directly, without a pinned launcher.
sys.path.insert(0, str(ASSEMBLY / 'tools'))
from family_validator import assemble as compose_sources, AssemblyError
sys.path.insert(0, str(ASSEMBLY.parents[1] / 'tools'))
from compiler_limits import compiler_command

def assemble(c, manifest=None, check=True):
    try:
        compose_sources(c, manifest or c/'DEPENDENCIES.json', c/'builds/deps')
    except (AssemblyError, OSError, ValueError, TypeError) as exc:
        if check:
            raise
        return subprocess.CompletedProcess([], 1, '', str(exc))
    return subprocess.CompletedProcess([], 0, '', '')

def compile_one(c,source,name):
    run('mojo','build',*FLAGS,'-I',c/'builds/deps','-I',ROOT/'examples',source,'-o',c/'builds'/name,c=c)

def build(c=ROOT):
    assemble(c)
    run('mojo','precompile',c/'builds/deps/moxie','-I',c/'builds/deps','-o',c/'builds/moxie.mojoc',c=c)
    for path in sorted((ROOT/'tests').glob('*.mojo')): compile_one(c,path,path.stem)
    for path in sorted((ROOT/'examples').glob('*.mojo')): compile_one(c,path,'example_'+path.stem)

def test(c=ROOT):
    for path in sorted((ROOT/'tests').glob('test_*.mojo')): run(ROOT/'builds'/path.stem)
    for source,expected in [('sparse.mojo','_sparse')]:
        proc=run('mojo','build','-I',ROOT/'builds/deps',ROOT/'tests/compile_fail'/source,'-o',ROOT/'builds/invalid',capture=True,check=False)
        assert proc.returncode and expected in proc.stderr,proc.stderr
    print('PASS: affinity native contracts and compile-fail rejection')

if __name__=='__main__':
    action=sys.argv[1]
    build()
    if action=='test': test()
    elif action=='start': run(ROOT/'builds/example_affinity')
    elif action=='parity': run(sys.executable,ROOT/'tests/parity.py')
    elif action!='build': raise ValueError(action)
