"""Compare SelectFromModel output containers with pinned scikit-learn."""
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
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / path) for path in ("tools", "families/linear_model/tools")]
from compiler_limits import compiler_command
from parity_io import REVISION, verify_reference


HEADER = """\
import numojo as nm
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.feature_selection import LinearRegressionImportance, ModelThreshold, SelectFromModel
from moxie.linear_model import LinearRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import MinMaxScaler
from std.testing import assert_equal, assert_false, assert_raises, assert_true

def dump[dtype: DType](values: nm.NDArray[dtype]) raises:
    for i in range(values.size):
        print(values.unsafe_get(i))
"""


def fixture(dtype):
    name = np.dtype(dtype).name
    X = np.array([[a, b, c, a * b] for a in (-1, 1) for b in (-1, 1)
                  for c in (-1, 1)], dtype=dtype)
    y = 2 * X[:, 0] - 4 * X[:, 2]
    columns = ["a", "b", "c", "d"]
    frame = pd.DataFrame(X, columns=columns)
    selector = SelectFromModel(LinearRegression(), threshold=1.0)
    lines = [
        f"def check_{name}() raises:",
        f"    comptime dt = DType.{name}",
        "    comptime Matrix = nm.NDArray[dt]",
        "    comptime Table = ColumnTable[dt]",
        "    comptime Model = LinearRegression[dt]",
        "    comptime Adapter = LinearRegressionImportance[dt]",
        f"    var X = nm.array[dt]({X.ravel().tolist()}, {list(X.shape)})",
        f"    var y = nm.array[dt]({y.tolist()}, [{len(y)}])",
        f"    var named = Table(X, {json.dumps(columns)})",
        '    var reordered = Table(X, ["c", "b", "a", "d"])',
        "    var selector = SelectFromModel(Adapter(Model()), threshold=ModelThreshold(Float64(1)))",
        '    with assert_raises(contains="NotFittedError"):',
        "        _ = selector.transform_output(named)",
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
        if table:
            lines.extend([
                f"    var {label}_names: List[String] = {json.dumps(oracle.columns.tolist())}",
                f"    assert_equal({label}[Table].schema().names, {label}_names)",
                f"    assert_equal({label}[Table].rows(), {len(oracle)})",
                f"    assert_equal({label}[Table].values().shape[1], {values.shape[1]})",
                f"    dump({label}[Table].values())",
            ])
        else:
            lines.extend([
                f"    assert_equal({label}[Matrix].shape[0], {values.shape[0]})",
                f"    assert_equal({label}[Matrix].shape[1], {values.shape[1]})",
                f"    dump({label}[Matrix])",
            ])
        expected.extend(values.ravel())

    check_output("raw", "selector.fit_transform_output(X, y.copy())", selector.fit_transform(X, y))
    selector.set_output(transform="pandas")
    lines.append('    _ = selector.set_output(transform="table")')
    check_output("generated", "selector.transform_output(X)", selector.transform(X))
    check_output("fitted", "selector.fit_transform_output(named, y.copy())",
                 selector.fit_transform(frame, y))
    lines.extend([
        '    assert_equal(selector.feature_names_in_(), ["a", "b", "c", "d"])',
        '    assert_equal(selector.fit_transform_table(named, y.copy()).schema().names, ["a", "c"])',
        '    with assert_raises(contains="feature names"):',
        "        _ = selector.transform_output(reordered)",
        '    with assert_raises(contains="output must be"):',
        '        _ = selector.set_output(transform="pandas")',
        "    _ = selector.set_output()",
        "    var cloned = clone(selector)",
        "    assert_false(cloned.__sklearn_is_fitted__())",
    ])
    check_output("cloned_result", "cloned.fit_transform_output(named, y.copy())",
                 clone(selector).fit_transform(frame, y))
    weights = np.arange(1, len(y) + 1, dtype=dtype)
    selector.fit(frame, y, sample_weight=weights)
    lines.extend([
        f"    var weights = nm.array[dt]({weights.tolist()}, [{len(weights)}])",
        "    _ = selector.fit(named, y.copy(), sample_weight=weights^)",
        "    var wrong_weights = nm.zeros[dt](nm.Shape(1))",
        "    with assert_raises():",
        "        _ = selector.fit(reordered, y.copy(), sample_weight=wrong_weights^)",
    ])
    check_output("weighted", "selector.transform_output(named)", selector.transform(frame))
    selector.set_params(threshold=100)
    lines.append("    _ = selector.set_params(threshold=ModelThreshold(Float64(100)))")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No features were selected")
        check_output("empty", "selector.transform_output(named)", selector.transform(frame))
    selector.set_output(transform="default").set_params(threshold=1.0)
    lines.extend([
        '    _ = selector.set_output(transform="default").set_params(threshold=ModelThreshold(Float64(1)))',
        '    with assert_raises(contains="feature names"):',
        "        _ = selector.transform_output(reordered)",
        '    assert_equal(fitted[Table].schema().names, ["a", "c"])',
        "    var fitted_model = selector.estimator_()",
        "    var prefit = SelectFromModel(fitted_model^, prefit=True, threshold=ModelThreshold(Float64(1)))",
        '    assert_equal(prefit.set_output(transform="table").transform_output(X)[Table].schema().names, ["x0", "x2"])',
    ])
    check_output("reset", "selector.transform_output(named)", selector.transform(frame))
    lines.extend([
        "    var prefix = MinMaxScaler[dt]()",
        "    var pipeline = make_pipeline(prefix^, SelectFromModel(Adapter(Model()), threshold=ModelThreshold(Float64(2))))",
        '    var training = pipeline.set_output(transform="table").fit_transform_output(X, y.copy())',
        '    assert_equal(training[Table].schema().names, ["x0", "x2"])',
        "    var replay = pipeline.transform_output(X)",
        "    assert_equal(replay[Table].rows(), training[Table].rows())",
        "    for i in range(training[Table].values().size):",
        "        assert_equal(replay[Table].values().unsafe_get(i), training[Table].values().unsafe_get(i))",
    ])
    return lines, expected


def main():
    sources = verify_reference([
        "sklearn/base.py",
        "sklearn/feature_selection/_base.py",
        "sklearn/feature_selection/_from_model.py",
        "sklearn/linear_model/_base.py",
        "sklearn/utils/_set_output.py",
    ])
    installed = Path(sklearn.__file__).resolve().parents[1]
    for path, expected_hash in sources.items():
        actual_hash = hashlib.sha256((installed / path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"{path} differs from scikit-learn {REVISION}"

    folder = ROOT / "builds/from-model-output-parity"
    folder.mkdir(exist_ok=True)
    for dtype in (np.float32, np.float64):
        name = np.dtype(dtype).name
        lines, expected = fixture(dtype)
        source = folder / f"{name}.mojo"
        source.write_text("\n".join([HEADER, *lines, "def main() raises:", f"    check_{name}()"]) + "\n")
        binary = source.with_suffix("")
        subprocess.run(compiler_command([
            "mojo", "build", "-O1", "--fp-mode=contract=off",
            "-I", ROOT / "builds/deps", source, "-o", binary,
        ]), check=True)
        actual = np.fromstring(subprocess.check_output([binary], text=True), sep=" ")
        np.testing.assert_array_equal(actual, expected)
        print(f"PASS {name} containers, names, row counts, Pipeline and {len(expected)} exact values")


if __name__ == "__main__":
    main()
