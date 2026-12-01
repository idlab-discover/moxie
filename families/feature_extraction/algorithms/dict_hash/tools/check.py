"""Local gates assembling live Moxie HEAD with the current shared assembler."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]/'tools'))
ASSEMBLY=ROOT.parents[3]/'shared/assembly'
sys.path.insert(0, str(ROOT.parents[3]/'tools'))
from compiler_limits import compiler_command
FLAGS=['-O3','--fp-mode=contract=off']
def env():
    e=os.environ.copy()
    for key,folder in {'XDG_CACHE_HOME':'.pixi/cache','PIXI_CACHE_DIR':'.pixi/pixi-cache','MODULAR_CACHE_DIR':'.pixi/modular-cache','TMPDIR':'builds/tmp'}.items():
        p=ROOT/folder;p.mkdir(parents=True,exist_ok=True);e[key]=str(p)
    e.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return e
def run(*args,check=True):
    r=subprocess.run(compiler_command(args),cwd=ROOT,env=env(),text=True,capture_output=True)
    if check and r.returncode:
        print(r.stdout,r.stderr,file=sys.stderr);raise RuntimeError(f'command failed: {args}')
    return r

def assemble():
    core = ROOT.parents[3]
    return run(sys.executable,ASSEMBLY/'tools/assemble_family.py','--consumer',ROOT,'--lock',core/'DEPENDENCIES.json','--output',ROOT/'builds/deps')
def compile(source,output,consumer=ROOT):
    run('mojo','build',*FLAGS,'-I',consumer/'builds/deps',source,'-o',output)
def build():
    assemble()
    run('mojo','precompile','-I',ROOT/'builds/deps',ROOT/'builds/deps/moxie','-o',ROOT/'builds/moxie.mojoc')
    for s in [*sorted((ROOT/'tests').glob('test_*.mojo')),*sorted((ROOT/'examples').glob('*.mojo')), ROOT/'tools/benchmark.mojo']:
        compile(s,ROOT/'builds'/s.stem)
    print('PASS: build')
def negative():
    cases = {
        'sparse': 'from moxie._sparse import CSR\n',
        'nested': 'from moxie.feature_extraction._dict_vectorizer import FeatureValue\ndef bad():\n    var v = FeatureValue(Dict[String, Int]())\n',
        'iterable': 'from moxie.feature_extraction._dict_vectorizer import FeatureValue\ndef bad():\n    var v = FeatureValue(List[Int]([1,2]))\n',
    }
    for name,body in cases.items():
        path=ROOT/'builds'/f'negative_{name}.mojo'
        path.write_text(body+'\ndef main():\n    pass\n')
        result=run('mojo','build','-I',ROOT/'builds/deps',path,'-o',ROOT/'builds/negative',check=False)
        assert result.returncode,name

def main():
    action=sys.argv[1];build()
    if action=='test':
        for s in sorted((ROOT/'tests').glob('test_*.mojo')):
            print(run(ROOT/'builds'/s.stem).stdout,end='')
        negative()
        print('PASS: test')
    elif action=='parity':
        print(run(sys.executable,ROOT/'tests/parity.py').stdout,end='')
    elif action!='build': raise ValueError(action)
if __name__=='__main__':main()
