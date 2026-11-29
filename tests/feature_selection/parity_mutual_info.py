"""Check public mutual-information scores against the pinned sklearn build."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import sklearn
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / path) for path in ("tools", "families/linear_model/tools")]
from compiler_limits import compiler_command
from parity_io import REVISION, verify_reference


def oracle():
    sources = verify_reference([
        "sklearn/feature_selection/_mutual_info.py",
        "sklearn/neighbors/_base.py",
        "sklearn/preprocessing/_data.py",
    ])
    installed = Path(sklearn.__file__).resolve().parents[1]
    for path, expected_hash in sources.items():
        actual_hash = hashlib.sha256((installed / path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"{path} differs from scikit-learn {REVISION}"
    return {"mutual_info_classif": mutual_info_classif, "mutual_info_regression": mutual_info_regression}


def main():
    scorers = oracle()
    generator = np.random.RandomState(1729)
    cases = []
    for dtype in [np.float32, np.float64]:
        for task in ['classif', 'regression']:
            for mode in ['auto', 'all', 'mixed']:
                for k in [1, 3, 7]:
                    x = generator.normal(size=(24, 4)).astype(dtype)
                    y = (np.arange(24) % 3).astype(dtype) if task == 'classif' else (x[:, 0]**2 + .1 * generator.normal(size=24)).astype(dtype)
                    if mode == 'all':
                        x[:] = generator.randint(0, 4, size=x.shape)
                        discrete = True
                    elif mode == 'mixed':
                        x[:, 1] = np.arange(24) % 3
                        x[:, 3] = 1
                        discrete = [1, 3]
                    else:
                        discrete = 'auto'
                    cases.append((task, x, y, discrete, k, False))
        # Ties/constants, singleton labels, near-zero variance, large offset,
        # negative-stride ownership, mixed input/target dtype, and one-row DD.
        for task in ['classif', 'regression']:
            x = generator.randint(0, 4, size=(20, 3)).astype(dtype)
            x[:, 0] = 1
            y = (np.arange(20) % 3).astype(dtype)
            if task == 'classif':
                y[-1] = 9
            cases.append((task, x, y, False, 3, False))
            cases.append((task, x[::-1, ::-1], y[::-1], [False, True, False], 2, True))
        x = generator.normal(size=(24, 3)).astype(dtype)
        x[:, 0] = 0
        x[:, 1] *= 1e-18
        x[:, 2] += 1e4
        cases.append(('regression', x, generator.normal(size=24).astype(np.float64), False, 4, False))
        tiny_y = (generator.normal(size=24) * 1e-18).astype(dtype)
        cases.append(('regression', generator.normal(size=(24, 2)).astype(dtype), tiny_y, False, 3, False))
    cases.append(('classif', np.array([[3., 0.]]), np.array([2.]), True, 999, False))
    header = ['import numojo as nm', 'from std.sys import argv', 'from moxie.feature_selection import mutual_info_classif, mutual_info_regression, DiscreteFeatures, MutualInfoScorer']
    expected, metadata, bodies = [], [], []
    for index, (task, x, y, discrete, k, reverse) in enumerate(cases):
        dt, yt = x.dtype.name, y.dtype.name
        body = [f'@no_inline\ndef case_{index}(jobs: Int) raises:']
        def array(name, value, dtype):
            body.append(f'    var {name} = nm.zeros[DType.{dtype}](nm.Shape({", ".join(map(str, value.shape))}))')
            for i, v in enumerate(value.flat):
                body.append(f'    {name}.unsafe_set({i}, SIMD[DType.{dtype}, 1]({repr(float(v))}))')
        backing = x[::-1, ::-1].copy() if reverse else x.copy()
        array('backing', backing, dt)
        array('y', y, yt)
        if reverse:
            body.append(f'    var x = backing.view_with_layout(nm.Shape({x.shape[0]}, {x.shape[1]}), nm.NDArrayStrides(-{x.shape[1]}, -1), {x.size-1})')
        else:
            body.append('    var x = backing.view()')
        if isinstance(discrete, str):
            expression = 'DiscreteFeatures(String("auto"))'
        elif isinstance(discrete, bool):
            expression = f'DiscreteFeatures({discrete})'
        else:
            dtype = 'Bool' if isinstance(discrete[0], bool) else 'Int'
            body.append(f'    var discrete: List[{dtype}] = [{", ".join(map(str, discrete))}]')
            expression = 'DiscreteFeatures(discrete^)'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            reference_x = x.copy()
            scores = scorers[f"mutual_info_{task}"](reference_x, y.copy(), discrete_features=discrete, n_neighbors=k, random_state=42, copy=False)
        if task == 'regression' and k == 3 and discrete == 'auto':
            values = ', '.join(repr(float(v)) for v in y)
            body += [
                f'    var list_y: List[Scalar[DType.{yt}]] = [{values}]',
                f'    var scorer = MutualInfoScorer[DType.{dt}, DType.{yt}, List[Scalar[DType.{yt}]]](classification=False, random_state=42, n_jobs=jobs)',
                '    var list_result = scorer.score(backing, list_y^)',
            ]
            for j, score in enumerate(scores):
                body.append(f'    print(list_result.scores.unsafe_get({j}))')
                expected.append(float(score))
                metadata.append((index, task, dt, 'list score'))
        body.append(f'    var scores = mutual_info_{task}(x, y, discrete_features={expression}, n_neighbors={k}, random_state=42, copy=False, n_jobs=jobs)')
        for j in range(x.shape[1]):
            body.append(f'    print(scores.unsafe_get({j}))')
            expected.append(float(scores[j]))
            metadata.append((index, task, dt, 'score'))
        # Verify copy=False storage semantics as well as seeded jitter itself.
        body.extend([
            '    for i in range(x.shape[0]):',
            '        for j in range(x.shape[1]):',
            '            print(Float64(x.unsafe_get(i * Int(x.strides[0]) + j * Int(x.strides[1]))))',
        ])
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                expected.append(float(reference_x[i, j] if dt == 'float64' else x[i, j]))
                metadata.append((index, task, dt, 'input'))
        bodies.append('\n'.join(body))
    output = ROOT / 'builds/mutual-info-parity'
    output.mkdir(parents=True, exist_ok=True)
    source = output / 'parity.mojo'
    main_body = ['def main() raises:', '    var jobs = 2 if argv()[1] == "parallel" else 1']
    main_body.extend(f'    case_{i}(jobs)' for i in range(len(cases)))
    source.write_text('\n\n'.join(header + bodies + ['\n'.join(main_body)]))
    binary = output / 'parity'
    subprocess.run(compiler_command([
        "mojo", "build", "-O1",
        "-I", ROOT / "builds/deps", source, "-o", binary,
    ]), check=True)
    serial = subprocess.check_output([binary, 'serial'], text=True)
    parallel = subprocess.check_output([binary, 'parallel'], text=True)
    assert parallel == serial, 'serial and parallel results differ'
    (output / 'native.txt').write_text(serial)
    values = np.asarray([float(line) for line in serial.splitlines()])
    assert len(values) == len(expected), (len(values), len(expected))
    failures = []
    for got, want, meta in zip(values, expected, metadata):
        if not np.isclose(got, want, rtol=1e-11, atol=2e-12):
            failures.append((meta, got, want))
    (output / 'results.json').write_text(json.dumps(dict(cases=len(cases), values=len(values), failures=failures, revision=REVISION), indent=2))
    assert not failures, failures[:20]
    print(f'PASS mutual information parity: {len(cases)} cases, {len(values)} scores/input values, exact serial/parallel agreement')


if __name__ == '__main__':
    main()
