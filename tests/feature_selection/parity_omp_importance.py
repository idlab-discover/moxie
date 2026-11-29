"""Compare dense pursuit selector adapters with the pinned scikit-learn source."""

from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "families/linear_model/tools"))
from compiler_limits import compiler_command
import parity_io as oracle

HEADER = """\
import numojo as nm
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import WeightedSupervisedEstimator, clone
from moxie.feature_selection import (
    DenseSupervisedCV, FeatureCount, OrthogonalMatchingPursuitCVImportance,
    OrthogonalMatchingPursuitImportance, RFE, RFECV, SelectFromModel, SequentialCV,
)
from moxie.linear_model import OMPCV, OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV

def dump[dt: DType](value: nm.NDArray[dt]) raises:
    print(value.ndim)
    for axis in range(value.ndim):
        print(value.shape[axis])
    for i in range(value.size):
        print(value.unsafe_get(i))
"""


def pinned_estimators():
    pursuit = "sklearn/linear_model/_omp.py"
    base = "sklearn/feature_selection/_base.py"
    selection = "sklearn/feature_selection/_from_model.py"
    recursive = "sklearn/feature_selection/_rfe.py"
    oracle.verify_reference([pursuit, base, selection, recursive])
    models = oracle.load_pinned(pursuit, register=True)
    shared = oracle.load_pinned(base, register=True)
    selection_module = oracle.load_pinned(selection)
    recursive_module = oracle.load_pinned(recursive)
    for method, source in (
        (models.OrthogonalMatchingPursuit.fit, pursuit),
        (models.OrthogonalMatchingPursuitCV.fit, pursuit),
        (selection_module.SelectFromModel.fit, selection),
        (recursive_module.RFE.fit, recursive),
        (recursive_module.RFECV.fit, recursive),
    ):
        oracle.pinned_code(method, source)
    assert selection_module._get_feature_importances is shared._get_feature_importances
    assert recursive_module._get_feature_importances is shared._get_feature_importances
    return models, selection_module.SelectFromModel, recursive_module


def fixture(dtype, model, select_from_model, elimination):
    name = type(model).__name__
    nested = name.endswith("CV")
    config = "cv=OMPCV(3), n_jobs=Int(argv()[1])" if nested else "n_nonzero_coefs=2"
    rng = np.random.default_rng(71)
    X = rng.normal(size=(36, 5)).astype(dtype)
    coefficients = np.array(
        [[4, -2.2], [-1.4, 3.9], [0.7, 0.45], [-0.35, 0.6], [0, 0]], dtype=dtype
    )
    y = X @ coefficients + rng.normal(0, 0.08, size=(36, 2)).astype(dtype)
    if nested:
        y = y[:, 0].copy()
    weights = np.linspace(0.25, 1.75, len(X), dtype=dtype)
    code = [HEADER, f"comptime dtype = DType.{dtype}", "def main() raises:"]
    expected = []
    exact = 0

    def add(line):
        code.append("    " + line)

    def dump(expression, values, expected_dtype=dtype):
        values = np.asarray(values)
        assert values.dtype == np.dtype(expected_dtype)
        add(f"dump[DType.{expected_dtype}]({expression})")
        expected.extend([values.ndim, *values.shape, *values.flat])

    def equal(expression, values):
        nonlocal exact
        values = np.asarray(values)
        add(f"assert_equal({expression}, {values.tolist()!r})")
        exact += values.size

    for label, values in (("X", X), ("y", y), ("weights", weights)):
        flat = ", ".join(repr(float(v)) for v in values.flat)
        add(f"var {label} = nm.array[dtype]([{flat}], {list(values.shape)})")
    # Construction infers Float32 or Float64 from the wrapped estimator.
    add(f"var adapter = {name}Importance({name}[dtype]({config}))")
    add(f"comptime E = {name}Importance[dtype]")
    add("comptime assert not conforms_to(E, WeightedSupervisedEstimator)")
    add('with assert_raises(contains="NotFittedError"):')
    add("    _ = adapter.feature_importances()")
    add('with assert_raises(contains="requires y"):')
    add("    adapter.fit_selection(X, None, None)")
    add("_ = adapter.fit(X, y)")
    model.fit(X, y)
    equal("adapter.n_features()", model.n_features_in_)
    active_count = (
        "adapter.model.n_nonzero_coefs_" if nested
        else "adapter.model.n_nonzero_coefs_.or_else(0)"
    )
    equal(active_count, model.n_nonzero_coefs_)
    dump("adapter.predict(X)", model.predict(X))
    add('var snapshot = adapter.importances("coef_")')
    add("snapshot.unsafe_set(0, 42)")
    dump('adapter.importances("auto")', model.coef_)
    add('with assert_raises(contains="coef_"):')
    add('    _ = adapter.importances("feature_importances_")')
    add("var fresh = clone(adapter)")
    add("assert_false(fresh.__sklearn_is_fitted__())")
    add("var params = fresh.get_params()")
    add("params.fit_intercept = False")
    add("_ = fresh.set_params(params)")
    add("assert_equal(adapter.get_params().fit_intercept, True)")
    add("_ = fresh.fit(X, y)")
    changed = type(model)(**{**model.get_params(), "fit_intercept": False}).fit(X, y)
    dump("fresh.feature_importances()", changed.coef_)
    dump("adapter.feature_importances()", model.coef_)

    fitted = select_from_model(model).fit(X, y)
    add("var prefit = SelectFromModel(adapter.copy(), prefit=True)")
    add("adapter.model.coef_.unsafe_set(0, 0)")
    equal("prefit.get_support()[List[Bool]]", fitted.get_support())
    if nested:
        add("var too_small = RFE(adapter.copy(), n_features_to_select=FeatureCount(1))")
        add('with assert_raises(contains="at least two features"):')
        add("    _ = too_small.fit(X, y)")
    recursive = elimination.RFE(model, n_features_to_select=2, importance_getter="coef_")
    validated = elimination.RFECV(model, cv=3, min_features_to_select=2)
    cases = (
        ("selector", 'SelectFromModel(adapter.copy(), importance_getter="coef_")', fitted),
        (
            "recursive", "RFE(adapter.copy(), n_features_to_select=FeatureCount(2))",
            recursive.fit(X, y),
        ),
        (
            "validated",
            "RFECV[DenseSupervisedCV[E, dtype]](adapter.copy(), cv=SequentialCV(3), "
            "min_features_to_select=2, n_jobs=Int(argv()[1]))",
            validated.fit(X, y),
        ),
    )
    for variable, constructor, reference in cases:
        add(f"var {variable} = {constructor}")
        target = "y.copy()" if variable == "selector" else "y"
        add(f"_ = {variable}.fit(X, {target})")
        add(f"assert_false(clone({variable}).__sklearn_is_fitted__())")
        equal(f"{variable}.get_support()[List[Bool]]", reference.get_support())
        dump(f"{variable}.transform(X)", reference.transform(X))
        dump(f'{variable}.estimator_().importances("coef_")', reference.estimator_.coef_)
        if variable == "selector":
            add("print(selector.threshold_())")
            expected.append(reference.threshold_)
            continue
        equal(f"{variable}.ranking_()", reference.ranking_)
        dump(f"{variable}.predict(X)", reference.predict(X))
        add(f"print({variable}.score(X, y, weights.copy()))")
        expected.append(reference.estimator_.score(reference.transform(X), y, sample_weight=weights))

    add("var results = validated.cv_results_()")
    equal('results["n_features"][List[Int]]', validated.cv_results_["n_features"])
    score_keys = ("mean_test_score", "std_test_score", *(f"split{i}_test_score" for i in range(3)))
    for key in score_keys:
        dump(
            f'results["{key}"][nm.NDArray[DType.float64]]',
            validated.cv_results_[key], "float64",
        )
    add('with assert_raises(contains="does not support sample_weight"):')
    add("    _ = selector.fit(X, y.copy(), sample_weight=weights)")
    equal("selector.get_support()[List[Bool]]", fitted.get_support())
    add("_ = selector.fit(X, y.copy())")
    equal("selector.get_support()[List[Bool]]", fitted.get_support())
    return "\n".join(code) + "\n", expected, exact


def main():
    models, selection, elimination = pinned_estimators()
    output = ROOT / "builds/omp-importance"
    output.mkdir(parents=True, exist_ok=True)
    total = 0
    for dtype in ("float32", "float64"):
        for model in (
            models.OrthogonalMatchingPursuit(n_nonzero_coefs=2),
            models.OrthogonalMatchingPursuitCV(cv=3),
        ):
            code, expected, exact = fixture(dtype, model, selection, elimination)
            binary = output / f"{type(model).__name__}-{dtype}"
            source = binary.with_suffix(".mojo")
            source.write_text(code)
            subprocess.run(compiler_command([
                "mojo", "build", "-O1", "--fp-mode=contract=off",
                "-I", ROOT / "builds/deps", source, "-o", binary,
            ]), cwd=ROOT, check=True)
            rtol, atol = (5e-5, 3e-6) if dtype == "float32" else (1e-9, 1e-10)
            for jobs in ("1", "2"):
                actual = subprocess.check_output([binary, jobs], text=True).split()
                oracle.close(np.asarray(actual, dtype=float), expected, rtol, atol, binary.name)
                total += len(expected) + exact
    print(f"PASS orthogonal matching pursuit selection parity ({total} comparisons)")


if __name__ == "__main__":
    main()
