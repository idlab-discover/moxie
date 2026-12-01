"""Image gates assembling live Moxie HEAD with the current shared assembler."""
from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]/'tools'))
sys.path.insert(0, str(ROOT.parents[3]/'tools'))
from compiler_limits import compiler_command
FLAGS=['-O3','--fp-mode=contract=off']
def env():
    e=os.environ.copy()
    for k,v in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        p=ROOT/v;p.mkdir(parents=True,exist_ok=True);e[k]=str(p)
    e.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return e
def run(*args):
    return subprocess.run(compiler_command(args),cwd=ROOT,env=env(),check=True)
def assemble():
    core = ROOT.parents[3]
    return run(sys.executable,core/'shared/assembly/tools/assemble_family.py','--consumer',ROOT,'--lock',core/'DEPENDENCIES.json','--output',ROOT/'builds/deps')
def build():
    assemble()
    run('mojo','precompile',ROOT/'builds/deps/moxie','-I',ROOT/'builds/deps','-o',ROOT/'builds/moxie.mojoc')
    for s in [*ROOT.glob('tests/test_*.mojo'),*ROOT.glob('examples/*.mojo')]:
        run('mojo','build',*FLAGS,'-I',ROOT/'builds/deps',s,'-o',ROOT/'builds'/s.stem)
if __name__=='__main__':
    action=sys.argv[1]
    if action not in ('build','test','parity'):raise ValueError(action)
    build()
    if action=='test':
        for s in ROOT.glob('tests/test_*.mojo'):run(ROOT/'builds'/s.stem)
    if action=='parity':run(sys.executable,ROOT/'tests/parity.py')
