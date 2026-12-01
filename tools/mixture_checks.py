"""Mixture contracts and sklearn comparisons."""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/mixture'
DEPS = ROOT / 'builds/deps'


def sources():
    return sorted(TESTS.glob('*.mojo')) + sorted(TESTS.glob('gaussian/*.mojo')) + sorted(TESTS.glob('bayesian/*.mojo'))


def examples():
    return [ROOT / 'examples' / name for name in
            ('gaussian_mixture.mojo', 'bayesian_mixture.mojo', 'mixture_plumbing.mojo')]


def test(run, executable):
    for source in sources():
        if source.stem.startswith('test_'):
            run(executable(source))
    for source in examples():
        run(executable(source))
    for name, marker in [('missing_predict', "required function 'predict'"),
                         ('bayesian_information_criteria', 'InformationCriteria'),
                         ('private_base', 'BaseMixture')]:
        result = subprocess.run(['mojo', 'build', '-I', str(DEPS),
            str(TESTS / 'compile_fail' / f'{name}.mojo'), '-o', str(ROOT / 'builds/invalid-mixture')],
            capture_output=True, text=True)
        (ROOT / f'builds/mixture-{name}.log').write_text(result.stderr)
        assert result.returncode and marker in result.stderr, result.stderr
    print('PASS: mixture contracts, public estimators and rejection checks')


def parity(run):
    run(sys.executable, TESTS / 'verbose_parity.py')
    run(sys.executable, TESTS / 'sampling_warning_parity.py')
    run(sys.executable, TESTS / 'random_state_parity.py')
    known = json.loads((TESTS / 'known_float32_exceptions.json').read_text())
    for name in ('gaussian', 'bayesian'):
        run(sys.executable, TESTS / name / 'parity.py')
        report_path = Path(os.environ.get('MOXIE_PARITY_REPORT', ROOT / f'builds/mixture/{name}/parity/report.json'))
        report = json.loads(report_path.read_text())
        expected = known[name]
        counts = report['counts']
        assert counts['ok'] + counts[expected['exception_counter']] == expected['numerical_cases']
        assert counts['error'] == expected['error_cases']
        actual = {case['case'] for case in report['diverged']}
        assert actual <= set(expected['cases']), f'New {name} numerical exceptions: {actual - set(expected["cases"])}'
        print(f'{name}: {counts["ok"]} strict numerical passes; {counts["error"]} error-path passes; {len(actual)} known Float32 exceptions')


if __name__ == '__main__':
    import check
    action = sys.argv[1]
    if action in ('build', 'test', 'parity'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
            '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        check.run('mojo', 'precompile', DEPS / 'moxie', '-I', DEPS, '-o', ROOT / 'builds/moxie.mojoc')
        for source in sources() + examples():
            binary = check.executable(source)
            binary.parent.mkdir(parents=True, exist_ok=True)
            check.run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS, source, '-o', binary)
    if action in ('test', 'test-only'):
        test(check.run, check.executable)
    elif action in ('parity', 'parity-only'):
        parity(check.run)
    elif action != 'build':
        raise ValueError(action)
