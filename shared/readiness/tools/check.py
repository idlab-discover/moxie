"""Build, native contracts and sklearn parity for the shared readiness helpers."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
ASSEMBLY=ROOT.parent/'assembly'
PROBE=ROOT/'builds/probe'
FLAGS=['-O3','--fp-mode=contract=off']
def environment(consumer):
    env=os.environ.copy()
    for key,folder in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache',
        'MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        path=consumer/folder; path.mkdir(parents=True,exist_ok=True); env[key]=str(path)
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['OMP_NUM_THREADS']='1'; env['OPENBLAS_NUM_THREADS']='1'
    return env

def run(*args, consumer=ROOT, capture=False):
    return subprocess.run([str(a) for a in args],cwd=consumer,env=environment(consumer),
        check=True,capture_output=capture,text=True)

def assemble(consumer):
    run(sys.executable,ASSEMBLY/'tools/consume.py','--consumer',consumer,
        '--lock',consumer/'DEPENDENCIES.lock.json','--tool',ASSEMBLY/'tools/assemble.py',consumer=consumer)

def build():
    assemble(ROOT)
    run('mojo','precompile',ROOT/'builds/deps/moxie','-I',ROOT/'builds/deps','-o',ROOT/'builds/owned.mojoc')
    run('mojo','build',*FLAGS,'-I',ROOT/'builds/deps',ROOT/'examples/seeded.mojo','-o',ROOT/'builds/example')
    run('mojo','build',*FLAGS,'-I',ROOT/'builds/deps',ROOT/'tests/probe/readiness_probe.mojo','-o',PROBE)

def test():
    outputs=[run(PROBE,42,10,'stratified',1,0,2,capture=True).stdout for _ in range(2)]
    # Repeated integer calls reset, mutable state within a call advances.
    assert outputs[0]==outputs[1]
    bad=subprocess.run(['mojo','build','-I',str(ROOT/'builds/deps'),str(ROOT/'tests/negative.mojo'),
        '-o',str(ROOT/'builds/unsupported')],env=environment(ROOT),cwd=ROOT,capture_output=True,text=True)
    assert bad.returncode and '_random_choice_csc' in bad.stderr
    assert not (ROOT/'builds/deps/moxie/_sparse.mojo').exists()
    print('PASS: native contracts, repeatable probe output and missing sparse helper')

def main():
    action=sys.argv[1]
    build()
    if action=='test': test()
    elif action=='parity': run(sys.executable,ROOT/'tests/parity.py')
    elif action!='build': raise ValueError(action)
    print(f'PASS: {action}')
if __name__=='__main__': main()
