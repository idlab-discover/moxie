"""Generate the Mojo fixture modules that the trace drivers import.

usage: pixi run python tests/_optimize/fixture_modules.py [--write]

`fixtures/problems.json` -> `persisted_fixtures.mojo` (fixture_driver.mojo) and
`fixtures/lbfgs.json` -> `lbfgs_fixtures.mojo` (lbfgs_driver.mojo). Same
generator as mojo-optimize e8c7a09 `tools/native.py`. Without `--write` it
fails when a tracked module is stale; `pixi run parity optimize` runs it first.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = {'persisted_fixtures': 'problems', 'lbfgs_fixtures': 'lbfgs'}


def render(source: str) -> str:
    fixtures = json.loads((HERE / f'fixtures/{source}.json').read_text())
    lines = [f'# Generated from fixtures/{source}.json by fixture_modules.py; do not edit.',
             'from numojo import NDArray, Item', f'comptime fixture_count = {len(fixtures)}',
             'def fill_point[dtype: DType](index: Int, mut x: NDArray[dtype]) raises:']
    for i, fixture in enumerate(fixtures):
        lines += [f'    if index == {i}:']
        lines += [f'        x[Item({j})] = {value!r}' for j, value in enumerate(fixture['x'])]
    lines += ['def fixture_kind(index: Int) -> Int:']
    for i, fixture in enumerate(fixtures):
        lines += [f'    if index == {i}:', f'        return {fixture["kind"]}']
    lines += ['    return -1']
    return '\n'.join(lines) + '\n'


def main():
    stale = []
    for module, source in MODULES.items():
        path = HERE / f'{module}.mojo'
        text = render(source)
        if '--write' not in sys.argv:
            if not path.exists() or path.read_text() != text:
                stale.append(path.name)
        else:
            path.write_text(text)
    if stale:
        sys.exit(f'stale generated fixture modules: {", ".join(stale)}; rerun with --write')
    print('fixture modules written' if '--write' in sys.argv else 'fixture modules current')


if __name__ == '__main__':
    main()
