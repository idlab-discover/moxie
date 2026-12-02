"""Check native multi-task coefficient selection against pinned scikit-learn."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT.parent / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
OUTPUT = ROOT / "builds/multitask-importance"
sys.path.insert(0, str(ROOT / "tools"))
from compiler_limits import compiler_command


def reference_module(package, module):
    source = REFERENCE / "sklearn" / package / f"{module}.py"
    assert not subprocess.check_output(
        ["git", "-C", REFERENCE, "diff", "HEAD", "--", source], text=True
    )
    spec = importlib.util.spec_from_file_location(
        f"sklearn.{package}._moxie_reference{module}", source
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


HEADER = """\
import numojo as nm
from moxie.base import clone, WeightedSupervisedEstimator
from moxie.feature_selection import (
    DenseSupervisedCV, FeatureCount, MultiTaskElasticNetImportance,
    MultiTaskLassoImportance, RFE, RFECV, SelectFromModel, SequentialCV,
)
from moxie.linear_model import MultiTaskElasticNet, MultiTaskLasso
from std.testing import assert_equal, assert_false, assert_raises
from std.sys import argv

def dump[dtype: DType](values: nm.NDArray[dtype]) raises:
    print(values.ndim)
    for axis in range(values.ndim):
        print(values.shape[axis])
    for i in range(values.size):
        print(values.unsafe_get(i))
"""


def fixture(dtype, model_class, from_model, rfe):
    rng = np.random.RandomState(34)
    X = rng.normal(size=(36, 4)).astype(dtype)
    noise = rng.normal(0, 0.1, len(X))
    # Every column carries signal so that the RFECV maximum is separated
    # from paths with the same zeroed coefficients and rounded fold scores.
    y = np.column_stack((
        1.2 + 0.4 * X[:, 0] + 4 * X[:, 1] - 0.7 * X[:, 2] - 2 * X[:, 3] + noise,
        -0.8 - 0.3 * X[:, 0] + 3 * X[:, 1] + 0.6 * X[:, 2] + 2 * X[:, 3] - 2 * noise,
    )).astype(dtype)
    weights = np.linspace(0.3, 1.7, len(X)).astype(dtype)
    name = model_class.__name__
    tolerance = 1e-6 if dtype == "float32" else 1e-10
    kwargs = {"l1_ratio": 1.0} if name == "MultiTaskElasticNet" else {}
    model = model_class(alpha=0.15, tol=tolerance, max_iter=5000, **kwargs)
    select = from_model.SelectFromModel(model, importance_getter="coef_").fit(
        X, y, sample_weight=weights
    )
    recursive = rfe.RFE(model, n_features_to_select=2).fit(X, y, sample_weight=weights)
    validated = rfe.RFECV(model, cv=3).fit(X, y)
    code = [
        HEADER,
        f"comptime dtype = DType.{dtype}",
        f"comptime E = {name}Importance[dtype]",
        "comptime CV = DenseSupervisedCV[E, dtype]",
        "def main() raises:",
        "    comptime assert conforms_to(E, WeightedSupervisedEstimator)",
    ]
    expected = []
    exact = 0

    def add(line):
        code.append("    " + line)

    def array(name, values, dt):
        shape = ", ".join(map(str, values.shape))
        strides = f"-{values.shape[1]}, -1" if values.ndim == 2 else "-1"
        add(f"var {name}_backing = nm.zeros[{dt}](nm.Shape({values.size + 1}))")
        add(
            f"var {name} = {name}_backing.view_with_layout(nm.Shape({shape}), "
            f"nm.NDArrayStrides({strides}), {values.size})"
        )
        for index in np.ndindex(values.shape):
            item = ", ".join(map(str, index))
            add(f"{name}[nm.Item({item})] = {float(values[index])!r}")

    def dump(expression, values):
        values = np.asarray(values)
        add(f"dump({expression})")
        expected.extend([values.ndim, *values.shape, *values.flat])

    def equal(expression, value):
        nonlocal exact
        add(f"assert_equal({expression}, {value})")
        exact += np.size(value) if not isinstance(value, str) else 1

    array("X", X, "dtype")
    array("y", y, "dtype")
    array("weights", weights, "dtype")
    ratio = ", l1_ratio=1.0" if kwargs else ""
    add(f"var adapter = E({name}[dtype](alpha=0.15, tol={tolerance}, max_iter=5000{ratio}))")
    add('with assert_raises(contains="NotFittedError"):')
    add("    _ = adapter.feature_importances()")
    add('with assert_raises(contains="requires y"):')
    add("    adapter.fit_selection(X, None, None)")
    add("_ = adapter.fit(X, y, sample_weight=weights)")
    dump("adapter.predict(X)", select.estimator_.predict(X))
    add('with assert_raises(contains="expose coef_"):')
    add('    _ = adapter.selection_importances("feature_importances_")')
    add('var coefficients = adapter.selection_importances("auto")')
    add("coefficients[nm.Item(0, 1)] = 42")
    dump("adapter.feature_importances()", select.estimator_.coef_.astype(dtype))
    add("var prefit = SelectFromModel(adapter.copy(), prefit=True)")
    equal("prefit.get_support()[List[Bool]]", select.get_support().tolist())
    add("var configuration = adapter.get_params()")
    add("configuration.alpha = 0.4")
    add("var fresh = clone(adapter)")
    add("_ = fresh.set_params(configuration)")
    add("assert_false(fresh.__sklearn_is_fitted__())")
    equal("fresh.get_params().alpha", 0.4)
    equal("adapter.get_params().alpha", 0.15)

    for name, constructor, fit, reference in (
        ("select", 'SelectFromModel(adapter.copy(), importance_getter="coef_")',
         "select.fit(X, y.copy(), sample_weight=weights)", select),
        ("recursive", "RFE(adapter.copy(), n_features_to_select=FeatureCount(2))",
         "recursive.fit(X, y, sample_weight=weights)", recursive),
        ("validated", "RFECV[CV](adapter.copy(), cv=SequentialCV(3), n_jobs=Int(argv()[1]))",
         "validated.fit(X, y)", validated),
    ):
        add(f"var {name} = {constructor}")
        add(f"_ = {fit}")
        add(f"assert_false(clone({name}).__sklearn_is_fitted__())")
        equal(f"{name}.get_support()[List[Bool]]", reference.get_support().tolist())
        dump(f"{name}.transform(X)", reference.transform(X))
        dump(f'{name}.estimator_().selection_importances("auto")', reference.estimator_.coef_)
        if name != "select":
            equal(f"{name}.ranking_()", reference.ranking_.tolist())
            dump(f"{name}.predict(X)", reference.predict(X))
            if name == "recursive":
                add("print(recursive.score(X, y, weights.copy()))")
                expected.append(reference.score(X, y, sample_weight=weights))
            else:
                add("print(validated.score(X, y))")
                expected.append(reference.score(X, y))
        else:
            add("print(select.threshold_())")
            expected.append(reference.threshold_)
    add("var results = validated.cv_results_()")
    for key in ("n_features", "mean_test_score", "std_test_score",
                "split0_test_score", "split1_test_score", "split2_test_score"):
        values = validated.cv_results_[key]
        if key == "n_features":
            equal(f'results["{key}"][List[Int]]', values.tolist())
        else:
            dump(f'results["{key}"][nm.NDArray[DType.float64]]', values)
    add('with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples"):')
    add("    _ = validated.fit(X, nm.zeros[dtype](nm.Shape(1, 2)))")
    equal("validated.get_support()[List[Bool]]", validated.support_.tolist())
    add("_ = validated.fit(X, y)")
    equal("validated.get_support()[List[Bool]]", validated.support_.tolist())
    return "\n".join(code) + "\n", expected, exact


def main():
    oracle = ROOT / "families/ensemble/builds/oracle-env"
    receipt = ROOT / "families/ensemble/docs/private/forest_engine/oracle-build.json"
    if sklearn.__version__ != "1.9.1":
        assert oracle in Path(sklearn.__file__).resolve().parents
        assert json.loads(receipt.read_text())["revision"] == REVISION
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    coordinate = reference_module("linear_model", "_coordinate_descent")
    from_model = reference_module("feature_selection", "_from_model")
    rfe = reference_module("feature_selection", "_rfe")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for dtype in ("float32", "float64"):
        for model in (coordinate.MultiTaskLasso, coordinate.MultiTaskElasticNet):
            code, expected, exact = fixture(dtype, model, from_model, rfe)
            binary = OUTPUT / f"{model.__name__}-{dtype}"
            source = binary.with_suffix(".mojo")
            source.write_text(code)
            subprocess.run(compiler_command([
                "mojo", "build", "-O1", "--fp-mode=contract=off",
                "-I", ROOT / "builds/deps", source, "-o", binary,
            ]), cwd=ROOT, check=True)
            for jobs in ("1", "2"):
                result = subprocess.run([binary, jobs], text=True, stdout=subprocess.PIPE)
                if result.returncode:
                    print(result.stdout)
                    result.check_returncode()
                # Coordinate-descent solver and reduction roundoff scales with dtype.
                rtol, atol = (5e-5, 3e-6) if dtype == "float32" else (3e-8, 2e-9)
                np.testing.assert_allclose(
                    np.asarray(result.stdout.split(), dtype=float), expected, rtol=rtol, atol=atol
                )
                total += len(expected) + exact
    print(f"PASS multi-task selection parity ({total} comparisons across models, dtypes and worker counts)")


if __name__ == "__main__":
    main()
