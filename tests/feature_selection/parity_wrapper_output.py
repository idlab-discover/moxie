"""Check RFE, RFECV and sequential selector output against pinned scikit-learn."""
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
from sklearn.feature_selection import RFE, RFECV, SequentialFeatureSelector
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / path) for path in ("tools", "families/linear_model/tools")]
from compiler_limits import compiler_command
from parity_io import REVISION, verify_reference


HEADER = """\
import numojo as nm
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.feature_selection import (
    DenseSupervisedCV, FeatureCount, LassoImportance, RFE, RFECV,
    SequentialCount, SequentialCV, SequentialFeatureSelector,
)
from moxie.linear_model import Lasso
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from std.testing import assert_equal, assert_false, assert_raises, assert_true

def dump[dtype: DType](values: nm.NDArray[dtype]) raises:
    for i in range(values.size):
        print(values.unsafe_get(i))
"""


def fixture(dtype, kind):
    block = [[a, b, c, a * b] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    X = np.array(block * 3, dtype=dtype)
    y = 4 * X[:, 0] + 2 * X[:, 2]
    columns = ["a", "b", "c", "d"]
    frame = pd.DataFrame(X, columns=columns)
    model = Lasso(alpha=0.125, fit_intercept=False)
    native_model = "Model(alpha=0.125, fit_intercept=False)"
    if kind == "rfe":
        selector = RFE(model, n_features_to_select=2)
        native = f"RFE(Importance({native_model}), n_features_to_select=FeatureCount(2))"
    elif kind == "rfecv":
        selector = RFECV(model, cv=3, min_features_to_select=2)
        native = (
            f"RFECV[DenseSupervisedCV[Importance, dt]](Importance({native_model}), "
            "cv=SequentialCV(3), min_features_to_select=2)"
        )
    else:
        count = 0.125 if kind == "empty" else 2
        selector = SequentialFeatureSelector(model, n_features_to_select=count, cv=3)
        native = (
            f"SequentialFeatureSelector[DenseSupervisedCV[Model, dt]]({native_model}, "
            f"n_features_to_select=SequentialCount({count}), cv=SequentialCV(3))"
        )

    lines = [
        HEADER,
        "def main() raises:",
        f"    comptime dt = DType.{np.dtype(dtype).name}",
        "    comptime Matrix = nm.NDArray[dt]",
        "    comptime Table = ColumnTable[dt]",
        "    comptime Model = Lasso[dt]",
        "    comptime Importance = LassoImportance[dt]",
        f"    var X = nm.array[dt]({X.ravel().tolist()}, {list(X.shape)})",
        f"    var y = nm.array[dt]({y.tolist()}, [{len(y)}])",
        f"    var named = Table(X, {json.dumps(columns)})",
        '    var reordered = Table(X, ["c", "b", "a", "d"])',
        f"    var selector = {native}",
        '    with assert_raises(contains="NotFittedError"):',
        "        _ = selector.transform_output(named)",
    ]
    expected = []

    def add(line):
        lines.append("    " + line)

    def check(label, expression, oracle):
        table = isinstance(oracle, pd.DataFrame)
        values = oracle.to_numpy() if table else oracle
        assert values.shape[1] == 0 or values.dtype == dtype
        arm = "Table" if table else "Matrix"
        add(f"var {label} = {expression}")
        add(f"assert_true({label}.isa[{arm}]())")
        if table:
            add(f"var {label}_names: List[String] = {json.dumps(oracle.columns.tolist())}")
            add(f"assert_equal({label}[Table].schema().names, {label}_names)")
            add(f"assert_equal({label}[Table].rows(), {len(oracle)})")
        matrix = f"{label}[Table].values()" if table else f"{label}[Matrix]"
        for axis, size in enumerate(values.shape):
            add(f"assert_equal({matrix}.shape[{axis}], {size})")
        add(f"dump({matrix})")
        expected.extend(values.ravel())

    check("raw", "selector.fit_transform_output(X, y.copy())", selector.fit_transform(X, y))
    selector.set_output(transform="pandas")
    add('_ = selector.set_output(transform="table")')
    check("generated", "selector.transform_output(X)", selector.transform(X))
    check("named_fit", "selector.fit_transform_output(named, y.copy())",
          selector.fit_transform(frame, y))
    add(f"assert_equal(selector.feature_names_in_(), {json.dumps(columns)})")
    add('with assert_raises(contains="feature names"):')
    add("    _ = selector.transform_table(reordered)")
    add('with assert_raises(contains="output must be"):')
    add('    _ = selector.set_output(transform="pandas")')
    add("_ = selector.set_output()")
    check("replay", "selector.transform_output(named)", selector.transform(frame))
    add("var cloned = clone(selector)")
    add("assert_false(cloned.__sklearn_is_fitted__())")
    check("clone_fit", "cloned.fit_transform_output(named, y.copy())",
          clone(selector).fit_transform(frame, y))
    add('_ = selector.set_output(transform="default")')
    check("reset", "selector.transform_output(named)",
          selector.set_output(transform="default").transform(frame))
    add('with assert_raises(contains="feature names"):')
    add("    _ = selector.transform_output(reordered)")
    names = json.dumps(selector.get_feature_names_out().tolist())
    add(f"var selected_names: List[String] = {names}")
    add("assert_equal(selector.fit_transform_table(named, y.copy()).schema().names, selected_names)")
    add("assert_equal(named_fit[Table].schema().names, selected_names)")
    add("assert_equal(selector.fit_transform(X, y.copy()).shape[1], len(selected_names))")

    if kind != "empty":
        pipeline = make_pipeline(StandardScaler(), clone(selector)).set_output(transform="pandas")
        add(f"var pipeline = make_pipeline(StandardScaler[dt](), {native})")
        add('_ = pipeline.set_output(transform="table")')
        check("pipeline_fit", "pipeline.fit_transform_output(X, y.copy())", pipeline.fit_transform(X, y))
        check("pipeline_replay", "pipeline.transform_output(X)", pipeline.transform(X))
        if kind == "sequential":
            add("_ = pipeline.fit(X, y.copy())")
            check("pipeline_refit", "pipeline.transform_output(X)", pipeline.fit(X, y).transform(X))

    return "\n".join(lines) + "\n", expected


def main():
    hashes = verify_reference([
        "sklearn/base.py",
        "sklearn/feature_selection/_base.py",
        "sklearn/feature_selection/_rfe.py",
        "sklearn/feature_selection/_sequential.py",
        "sklearn/linear_model/_coordinate_descent.py",
        "sklearn/pipeline.py",
        "sklearn/utils/_set_output.py",
        "sklearn/utils/validation.py",
    ])
    installed = Path(sklearn.__file__).resolve().parents[1]
    for path, expected_hash in hashes.items():
        assert hashlib.sha256((installed / path).read_bytes()).hexdigest() == expected_hash, path

    output = ROOT / "builds/wrapper-output-parity"
    output.mkdir(exist_ok=True)
    for dtype in (np.float32, np.float64):
        for kind in ("rfe", "rfecv", "sequential", "empty"):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="No features were selected")
                program, expected = fixture(dtype, kind)
            name = np.dtype(dtype).name
            source = output / f"{kind}-{name}.mojo"
            source.write_text(program)
            binary = source.with_suffix("")
            subprocess.run(compiler_command([
                "mojo", "build", "-O1", "--fp-mode=contract=off",
                "-I", ROOT / "builds/deps", source, "-o", binary,
            ]), check=True)
            actual = np.fromstring(subprocess.check_output([binary], text=True), sep=" ")
            np.testing.assert_array_equal(actual, expected)
            print(f"PASS {kind} {name}: {len(expected)} exact values plus container and schema checks ({REVISION})")


if __name__ == "__main__":
    main()
