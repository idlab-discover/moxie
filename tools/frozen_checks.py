"""FrozenEstimator contracts against the assembled Moxie namespace."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests/frozen'
EXAMPLES = ROOT / 'examples/frozen'
DEPS = ROOT / 'builds/deps'


def sources():
    return sorted(TESTS.glob('*.mojo')) + [EXAMPLES / 'frozen.mojo']


def test(run, executable):
    receipt = json.loads((DEPS / 'ASSEMBLY.json').read_text())
    for name in ('_base', '_frozen'):
        assert receipt['modules'][f'moxie.frozen.{name}'] == ['moxie']
    for source in sorted(TESTS.glob('test_*.mojo')):
        run(executable(source))
    run(executable(EXAMPLES / 'frozen.mojo'))
    for name, diagnostic in [
        ('nested_params', "no matching method in call to 'set_params'"),
        ('inner_params', "no matching method in call to 'set_params'"),
        ('mutation', "operand mutability 'False' doesn't match expected mutability 'True'"),
        ('param_mutation', "operand mutability 'False' doesn't match expected mutability 'True'"),
        ('fit_predict', "has no attribute 'fit_predict'"),
        ('fit_transform', "has no attribute 'fit_transform'"),
        ('proba', "expected 'conforms_to(E, ProbabilityPredictor)'"),
        ('transform', "expected 'conforms_to(E, TransformerMixin)'"),
        ('partial_fit', "no matching method in call to 'partial_fit'"),
        ('step_bounds', "pipeline step index out of range"),
        ('step_mutation', "operand mutability 'False' doesn't match expected mutability 'True'"),
        ('named_step_mutation', "operand mutability 'False' doesn't match expected mutability 'True'"),
        ('slice_stride', "pipeline slicing only supports a step of 1"),
        ('slice_mutation', "operand mutability 'False' doesn't match expected mutability 'True'"),
    ]:
        result = subprocess.run(
            ['mojo', 'build', '-I', str(DEPS), '-I', str(TESTS), '-I', str(EXAMPLES),
             str(TESTS / 'negative' / f'frozen_{name}.mojo'),
             '-o', str(ROOT / 'builds/invalid-frozen')],
            cwd=ROOT, capture_output=True, text=True)
        (ROOT / f'builds/frozen-{name}.log').write_text(result.stderr)
        if result.returncode == 0 or diagnostic not in result.stderr:
            raise RuntimeError(f'Unexpected negative compilation result for {name}: {result.stderr}')
    print('PASS: Frozen contracts, shared ownership and capability restrictions')


def parity(run):
    run(sys.executable, TESTS / 'compare_reference.py')
    run(sys.executable, TESTS / 'compare_frozen_updates.py',
        '--sklearn-root', ROOT.parent / 'scikit-learn',
        '--native', ROOT / 'builds/tests/frozen/test_frozen_updates')
    run(sys.executable, TESTS / 'compare_metadata_routing.py')
    run(sys.executable, TESTS / 'compare_composition_width.py')
    run(sys.executable, TESTS / 'compare_cv_search.py')
    run(sys.executable, TESTS / 'compare_fixed_threshold.py')


def main(action):
    """Focused entry point: refresh the assembly, then build, test or parity only this family."""
    import check
    if action in ('build', 'all'):
        check.run(sys.executable, ROOT / 'shared/assembly/tools/assemble_family.py',
                  '--consumer', ROOT, '--lock', ROOT / 'DEPENDENCIES.json', '--output', DEPS)
        for source in sources():
            binary = check.executable(source)
            binary.parent.mkdir(parents=True, exist_ok=True)
            check.run('mojo', 'build', '-O3', '--fp-mode=contract=off', '-I', DEPS,
                      '-I', TESTS, '-I', EXAMPLES, source, '-o', binary)
    if action in ('test', 'all'):
        test(check.run, check.executable)
    if action in ('parity', 'all'):
        parity(check.run)
    if action not in ('build', 'test', 'parity', 'all'):
        raise SystemExit(f'unknown action {action!r}; use build, test, parity or all')


if __name__ == '__main__':
    main(sys.argv[1])
