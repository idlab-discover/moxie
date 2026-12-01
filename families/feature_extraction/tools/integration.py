"""Focused checks against the assembled public Moxie namespace."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parents[1]
sys.path.insert(0, str(CORE / 'tools'))
from compiler_limits import compiler_command

def run(*args, cwd=CORE):
    subprocess.run(compiler_command(args), cwd=cwd, check=True)

def main():
    action = sys.argv[1]
    if action in ('build', 'test'):
        for project in [ROOT, ROOT / 'algorithms/dict_hash', ROOT / 'algorithms/image']:
            run(sys.executable, project / 'tools/check.py', action)
    elif action == 'parity':
        for child in ('dict_hash', 'image', 'text'):
            project = ROOT / 'algorithms' / child
            run(sys.executable, CORE / 'shared/assembly/tools/assemble_family.py',
                '--consumer', project, '--lock', CORE / 'DEPENDENCIES.json',
                '--output', project / 'builds/deps')
            run(sys.executable, project / 'tests/parity.py')
            if child == 'text':
                run(sys.executable, project / 'tests/windows_parity.py')
                run(sys.executable, project / 'tests/iso8859_parity.py')
                run(sys.executable, project / 'tests/legacy_codecs_parity.py')
                run(sys.executable, project / 'tests/shift_jis_parity.py')
                run(sys.executable, project / 'tests/count_parity.py')
                run(sys.executable, project / 'tests/vectorizer_parity.py')
                run(sys.executable, project / 'tests/named_capture_parity.py')
                run(sys.executable, project / 'tests/backreference_parity.py')
    elif action == 'start':
        for project, name in [(ROOT, 'plumbing'), (ROOT / 'algorithms/dict_hash', 'cities'),
                              (ROOT / 'algorithms/image', 'patches')]:
            run(project / 'builds' / name)
    else:
        raise ValueError(action)
if __name__ == '__main__':
    main()
