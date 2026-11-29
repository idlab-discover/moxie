"""Compare VarianceThreshold's native containers with pinned sklearn output."""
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
from sklearn.feature_selection import VarianceThreshold

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / path) for path in ("tools", "families/linear_model/tools")]
from compiler_limits import compiler_command
from parity_io import REVISION, verify_reference


def main():
    sources = verify_reference([
        "sklearn/base.py",
        "sklearn/feature_selection/_base.py",
        "sklearn/feature_selection/_variance_threshold.py",
        "sklearn/utils/_set_output.py",
    ])
    installed = Path(sklearn.__file__).resolve().parents[1]
    for path, expected_hash in sources.items():
        actual_hash = hashlib.sha256((installed / path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"{path} differs from scikit-learn {REVISION}"

    lines = [
        "import numojo as nm",
        "from moxie.base import clone",
        "from moxie.compose import ColumnTable",
        "from moxie.feature_selection import VarianceThreshold",
        "from std.testing import assert_equal, assert_true",
    ]
    expected = []
    calls = []
    for dtype in (np.float32, np.float64):
        name = np.dtype(dtype).name
        X = np.array([[0, 3, 0, 2], [0, 1, 0, 7], [0, 2, 0, -4]], dtype=dtype)
        frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
        selector = VarianceThreshold().set_output(transform="pandas")
        calls.append(f"    check_{name}()")
        lines += [
            f"def check_{name}() raises:",
            f"    comptime dt = DType.{name}",
            "    comptime Table = ColumnTable[dt]",
            f"    var X = nm.array[dt]({X.ravel().tolist()}, {list(X.shape)})",
            '    var named = Table(X, ["a", "b", "c", "d"])',
            "    var selector = VarianceThreshold[dt]()",
            '    _ = selector.set_output(transform="table")',
        ]

        def check_table(label, expression, oracle):
            values = oracle.to_numpy()
            assert values.shape[1] == 0 or values.dtype == dtype
            columns = json.dumps(oracle.columns.tolist())
            lines.extend([
                f"    var {label} = {expression}",
                f"    var {label}_names: List[String] = {columns}",
                f"    assert_equal({label}[Table].schema().names, {label}_names)",
                f"    assert_equal({label}[Table].rows(), {len(oracle)})",
                f"    ref {label}_values = {label}[Table].values()",
                f"    for i in range({label}_values.size):",
                f"        print({label}_values.unsafe_get(i))",
            ])
            expected.extend(values.ravel())

        check_table("generated", "selector.fit_transform_output(X)", selector.fit_transform(X))
        check_table("fitted", "selector.fit_transform_output(named)", selector.fit_transform(frame))
        lines.append("    var cloned = clone(selector)")
        check_table("cloned_result", "cloned.fit_transform_output(named)", clone(selector).fit_transform(frame))
        selector.set_params(threshold=100)
        lines.append("    _ = selector.set_params(threshold=100)")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No features were selected")
            check_table("empty", "selector.transform_output(named)", selector.transform(frame))
        selector.set_output(transform="default").set_params(threshold=0)
        default = selector.transform(frame)
        assert isinstance(default, np.ndarray) and default.dtype == dtype
        lines += [
            '    _ = selector.set_output(transform="default").set_params(threshold=0)',
            "    var default_result = selector.transform_output(named)",
            "    assert_true(default_result.isa[nm.NDArray[dt]]())",
            "    for i in range(default_result[nm.NDArray[dt]].size):",
            "        print(default_result[nm.NDArray[dt]].unsafe_get(i))",
        ]
        expected.extend(default.ravel())

    folder = ROOT / "builds/variance-output-parity"
    folder.mkdir(exist_ok=True)
    source = folder / "check.mojo"
    source.write_text("\n".join([*lines, "def main() raises:", *calls]) + "\n")
    binary = folder / "check"
    subprocess.run(compiler_command([
        "mojo", "build", "-O1", "--fp-mode=contract=off",
        "-I", ROOT / "builds/deps", source, "-o", binary,
    ]), check=True)
    actual = np.fromstring(subprocess.check_output([binary], text=True), sep=" ")
    np.testing.assert_array_equal(actual, expected)
    print(f"PASS Float32 and Float64 output containers, names, row counts and {len(expected)} exact values")


if __name__ == "__main__":
    main()
