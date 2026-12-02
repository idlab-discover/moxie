"""Compile the SciPy C reference drivers for `pixi run parity optimize`.

usage: pixi run python tests/_optimize/reference/build.py SCIPY_CHECKOUT

SCIPY_CHECKOUT is a scipy/scipy clone at e4e854eaa8f18d807cd3496028e257e36caa93cc
(SciPy 1.18.1 sources, BSD-3-Clause, LICENSES/SciPy.txt); mojo-optimize's
`references/scipy` is one. Commands and flags follow mojo-optimize e8c7a09
`tools/build_references.py`; they link the pixi environment's LAPACK/BLAS.
Outputs go to the ignored references/mojo-optimize/, never into the package.
The LBFGSpp driver (`driver.cpp` without -DSCIPY_REFERENCE) also needs Eigen and
an instrumented LBFGSpp header; it is not built here (see docs/utils/optimize-validation.md).
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'references/mojo-optimize'
REVISION = 'e4e854eaa8f18d807cd3496028e257e36caa93cc'
FLAGS = ['-O2', '-fno-fast-math', '-ffp-contract=off']


def run(command):
    print(' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True)


def main():
    scipy_root = Path(sys.argv[1]).resolve()
    revision = subprocess.check_output(['git', '-C', scipy_root, 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        sys.exit(f'{scipy_root} is at {revision}, expected {REVISION}')
    src = scipy_root / 'scipy/optimize/src'
    include = ['-I' + str(scipy_root / 'scipy/_build_utils/src'), '-I' + str(src)]
    lib = Path(sys.prefix) / 'lib'
    link = ['-L' + str(lib), '-Wl,-rpath,' + str(lib), '-llapack', '-lblas', '-lm']
    OUT.mkdir(parents=True, exist_ok=True)
    run(['cc', *FLAGS, *include, '-c', src / 'lbfgsb.c', '-o', OUT / 'lbfgsb.o'])
    run(['c++', '-std=c++17', *FLAGS, '-DSCIPY_REFERENCE', *include, HERE / 'driver.cpp',
         OUT / 'lbfgsb.o', *link, '-o', OUT / 'scipy-reference'])
    run(['c++', '-std=c++17', *FLAGS, *include, HERE / 'lbfgsb_driver.cpp',
         OUT / 'lbfgsb.o', *link, '-o', OUT / 'lbfgsb-reference'])
    run(['cc', *FLAGS, *include, '-c', src / 'nnls.c', '-o', OUT / 'nnls.o'])
    run(['cc', *FLAGS, *include, HERE / 'nnls_driver.c', OUT / 'nnls.o', *link, '-o', OUT / 'nnls-reference'])
    metadata = dict(platform=platform.platform(), flags=FLAGS, scipy=REVISION,
                    compiler=subprocess.check_output(['c++', '--version'], text=True),
                    linked=subprocess.check_output(['ldd', OUT / 'scipy-reference'], text=True),
                    thread_policy='OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1',
                    purpose='correctness only, no timings')
    (OUT / 'reference-environment.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
