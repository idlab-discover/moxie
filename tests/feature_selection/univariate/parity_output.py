"""Compare native univariate output containers against pinned scikit-learn."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.feature_selection import (
    GenericUnivariateSelect,
    SelectFdr,
    SelectFpr,
    SelectFwe,
    SelectKBest,
    SelectPercentile,
    chi2,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / path) for path in ("tools", "families/linear_model/tools")]
from compiler_limits import compiler_command
from parity_io import REVISION, verify_reference

HEADER = """\
import numojo as nm
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.feature_selection import BuiltinScorer, GenericUnivariateSelect, SelectFdr, SelectFpr, SelectFwe, SelectKBest, SelectPercentile
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler
from std.testing import assert_equal, assert_false, assert_raises, assert_true

def dump[dtype: DType](values: nm.NDArray[dtype]) raises:
    for i in range(values.size):
        print(values.unsafe_get(i))
"""

CASES = [
    (SelectKBest, {"k": 2}, "k=2"),
    (SelectPercentile, {"percentile": 50}, "percentile=50"),
    (SelectFpr, {"alpha": 0.05}, "alpha=0.05"),
    (SelectFdr, {"alpha": 0.05}, "alpha=0.05"),
    (SelectFwe, {"alpha": 0.05}, "alpha=0.05"),
    (GenericUnivariateSelect, {"mode": "k_best", "param": 0}, 'mode="k_best", param=0'),
]


def fixture(dtype):
    name = np.dtype(dtype).name
    y = np.repeat([0, 1], 16).astype(dtype)
    X = np.column_stack([y, np.tile(np.array([0, 1], dtype=dtype), 16), 1 - y, np.ones_like(y)])
    columns = ["signal", "noise", "reverse", "constant"]
    frame = pd.DataFrame(X, columns=columns)
    lines = [
        "def main() raises:",
        f"    comptime dt = DType.{name}",
        "    comptime Table = ColumnTable[dt]",
        "    comptime Matrix = nm.NDArray[dt]",
        "    comptime Scorer = BuiltinScorer[dt]",
        f"    var X = nm.array[dt]({X.ravel().tolist()}, {list(X.shape)})",
        f"    var y = nm.array[dt]({y.tolist()}, [{len(y)}])",
        f"    var named = Table(X, {json.dumps(columns)})",
        '    var reordered = Table(X, ["noise", "signal", "reverse", "constant"])',
    ]
    expected = []

    def check_output(label, expression, oracle):
        table = isinstance(oracle, pd.DataFrame)
        values = oracle.to_numpy() if table else oracle
        arm = "Table" if table else "Matrix"
        assert values.shape[1] == 0 or values.dtype == dtype
        lines.extend([
            f"    var {label} = {expression}",
            f"    assert_true({label}.isa[{arm}]())",
        ])
        matrix = f"{label}[Matrix]"
        if table:
            lines.extend([
                f"    var {label}_names: List[String] = {json.dumps(oracle.columns.tolist())}",
                f"    assert_equal({label}[Table].schema().names, {label}_names)",
                f"    assert_equal({label}[Table].rows(), {len(oracle)})",
            ])
            matrix = f"{label}[Table].values()"
        lines.extend([
            f"    assert_equal({matrix}.shape[0], {values.shape[0]})",
            f"    assert_equal({matrix}.shape[1], {values.shape[1]})",
            f"    dump({matrix})",
        ])
        expected.extend(values.ravel())

    for index, (kind, kwargs, arguments) in enumerate(CASES):
        selector = kind(chi2, **kwargs)
        native = f"selector_{index}"
        lines += [
            f'    var {native} = {kind.__name__}(Scorer("chi2"), {arguments})',
            '    with assert_raises(contains="NotFittedError"):',
            f"        _ = {native}.transform_output(named)",
        ]
        check_output(f"raw_{index}", f"{native}.fit_transform_output(X, y.copy())",
                     selector.fit_transform(X, y))
        selector.set_output(transform="pandas")
        lines.append(f'    _ = {native}.set_output(transform="table")')
        check_output(f"generated_{index}", f"{native}.transform_output(X)", selector.transform(X))
        check_output(f"named_{index}", f"{native}.fit_transform_output(named, y.copy())",
                     selector.fit_transform(frame, y))
        lines += [
            f"    assert_equal({native}.feature_names_in_(), {json.dumps(columns)})",
            '    with assert_raises(contains="feature names"):',
            f"        _ = {native}.transform_output(reordered)",
            '    with assert_raises(contains="output must be"):',
            f'        _ = {native}.set_output(transform="pandas")',
            f"    _ = {native}.set_output()",
            f"    var cloned_{index} = clone({native})",
            f"    assert_false(cloned_{index}.__sklearn_is_fitted__())",
        ]
        check_output(f"cloned_output_{index}", f"cloned_{index}.fit_transform_output(named, y.copy())",
                     clone(selector).fit_transform(frame, y))
        selector.set_output(transform="default")
        lines += [
            f'    _ = {native}.set_output(transform="default")',
            '    with assert_raises(contains="feature names"):',
            f"        _ = {native}.transform_output(reordered)",
        ]
        check_output(f"reset_{index}", f"{native}.transform_output(named)", selector.transform(frame))
        lines.append(
            f"    assert_equal({native}.fit_transform_table(named, y.copy()).schema().names, "
            f"named_{index}_names)"
        )

    pipeline = make_pipeline(MinMaxScaler(), SelectKBest(chi2, k=2)).set_output(transform="pandas")
    lines += [
        '    var pipeline = make_pipeline(MinMaxScaler[dt](), SelectKBest(Scorer("chi2"), k=2))',
        '    _ = pipeline.set_output(transform="table")',
    ]
    check_output("training", "pipeline.fit_transform_output(X, y.copy())", pipeline.fit_transform(X, y))
    check_output("replay", "pipeline.transform_output(X)", pipeline.transform(X))
    return lines, expected


def main():
    sources = verify_reference([
        "sklearn/base.py",
        "sklearn/feature_selection/_base.py",
        "sklearn/feature_selection/_univariate_selection.py",
        "sklearn/pipeline.py",
        "sklearn/preprocessing/_data.py",
        "sklearn/utils/_set_output.py",
    ])
    installed = Path(sklearn.__file__).resolve().parents[1]
    for path, expected_hash in sources.items():
        actual_hash = hashlib.sha256((installed / path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"{path} differs from scikit-learn {REVISION}"

    folder = ROOT / "builds/univariate-output-parity"
    folder.mkdir(exist_ok=True)
    for dtype in (np.float32, np.float64):
        name = np.dtype(dtype).name
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No features were selected")
            lines, expected = fixture(dtype)
        source = folder / f"{name}.mojo"
        source.write_text("\n".join([HEADER, *lines]) + "\n")
        binary = source.with_suffix("")
        subprocess.run(compiler_command([
            "mojo", "build", "-O1", "--fp-mode=contract=off",
            "-I", ROOT / "builds/deps", source, "-o", binary,
        ]), check=True)
        actual = np.fromstring(subprocess.check_output([binary], text=True), sep=" ")
        np.testing.assert_array_equal(actual, expected)
        print(f"PASS {name} six selectors, Pipeline and {len(expected)} exact values")


if __name__ == "__main__":
    main()
