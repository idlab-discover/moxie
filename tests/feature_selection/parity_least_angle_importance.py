"""Validate least-angle estimator adapters in the three dense model selectors."""
import argparse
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
from std.testing import assert_equal, assert_false, assert_raises
from std.sys import argv
from moxie.base import clone, WeightedSupervisedEstimator
from moxie.feature_selection import (
    DenseSupervisedCV, FeatureCount, LarsImportance, LassoLarsImportance,
    RFE, RFECV, SelectFromModel, SequentialCV,
)
from moxie.linear_model import Lars, LarsCV, LassoLars, LassoLarsCV, LassoLarsIC, LinearCV
from moxie.feature_selection import LarsCVImportance, LassoLarsCVImportance, LassoLarsICImportance

def dump[dtype: DType](values: nm.NDArray[dtype]) raises:
    print(values.ndim)
    for axis in range(values.ndim):
        print(values.shape[axis])
    for i in range(values.size):
        print(values.unsafe_get(i))
"""


def pinned_estimators():
    linear = "sklearn/linear_model/_least_angle.py"
    base = "sklearn/feature_selection/_base.py"
    from_model = "sklearn/feature_selection/_from_model.py"
    elimination = "sklearn/feature_selection/_rfe.py"
    oracle.verify_reference([linear, base, from_model, elimination])
    shared = oracle.load_pinned(base, register=True)
    models = oracle.load_pinned(linear, register=True)
    selection = oracle.load_pinned(from_model)
    recursive = oracle.load_pinned(elimination)
    oracle.pinned_code(models.Lars.fit, linear)
    oracle.pinned_code(models.LassoLars.fit, linear)
    oracle.pinned_code(models.LarsCV.fit, linear)
    oracle.pinned_code(models.LassoLarsCV.fit, linear)
    oracle.pinned_code(models.LassoLarsIC.fit, linear)
    oracle.pinned_code(selection.SelectFromModel.fit, from_model)
    oracle.pinned_code(recursive.RFE.fit, elimination)
    oracle.pinned_code(recursive.RFECV.fit, elimination)
    assert selection._get_feature_importances is shared._get_feature_importances
    assert recursive._get_feature_importances is shared._get_feature_importances
    return (models.Lars, models.LassoLars, models.LarsCV, models.LassoLarsCV, models.LassoLarsIC), selection.SelectFromModel, recursive


def fixture(dtype, model_class, select_from_model, elimination, criterion=None):
    name = model_class.__name__
    cross_validated = name.endswith("CV")
    information_criterion = name == "LassoLarsIC"
    if cross_validated:
        config = "cv=LinearCV(3)"
        model = model_class(cv=3)
    elif information_criterion:
        config = f'criterion="{criterion}"'
        model = model_class(criterion=criterion)
    elif name == "LassoLars":
        config = "alpha=0.04"
        model = model_class(alpha=0.04)
    else:
        config = "n_nonzero_coefs=4"
        model = model_class(n_nonzero_coefs=4)
    rng = np.random.default_rng(71)
    X = rng.normal(size=(36, 4)).astype(dtype)
    coefficients = np.array([[4, -2.2], [-1.4, 3.9], [0.7, 0.45], [-0.35, 0.6]], dtype=dtype)
    if information_criterion:
        coefficients[-1, 0] = 0
    y = X @ coefficients
    y += rng.normal(0, 0.08, y.shape).astype(dtype)
    if name != "LassoLars":
        y = y[:, 0].copy()
    weights = np.linspace(0.25, 1.75, len(X), dtype=dtype)
    lines = [
        HEADER, f"comptime dtype = DType.{dtype}", f"comptime E = {name}Importance[dtype]",
        "def main() raises:", "    comptime assert not conforms_to(E, WeightedSupervisedEstimator)",
    ]
    expected = []
    exact = 0

    def add(line):
        lines.append("    " + line)

    def dump(expression, values, dt="dtype"):
        values = np.asarray(values)
        assert values.dtype == np.dtype(dtype if dt == "dtype" else "float64")
        add(f"dump[{dt}]({expression})")
        expected.extend([values.ndim, *values.shape, *values.flat])

    def equal(expression, values):
        nonlocal exact
        add(f"assert_equal({expression}, {values.tolist()!r})")
        exact += values.size

    for label, values in (("X", X), ("y", y), ("weights", weights)):
        flat = ", ".join(repr(float(v)) for v in values.flat)
        add(f"var {label} = nm.array[dtype]([{flat}], {list(values.shape)})")
    add(f"var adapter = {name}Importance({name}[dtype]({config}))")
    add('with assert_raises(contains="NotFittedError"):')
    add("    _ = adapter.feature_importances()")
    add('with assert_raises(contains="requires y"):')
    add("    adapter.fit_selection(X, None, None)")

    model.fit(X, y)
    add("_ = adapter.fit(X, y)")
    dump("adapter.predict(X)", model.predict(X))
    add('var coefficients = adapter.importances("coef_")')
    add("coefficients.unsafe_set(0, 42)")
    dump('adapter.importances("auto")', model.coef_)
    add('with assert_raises(contains="coef_"):')
    add('    _ = adapter.importances("feature_importances_")')
    add("var fresh = clone(adapter)")
    add("assert_false(fresh.__sklearn_is_fitted__())")
    add("var params = fresh.get_params()")
    add("params.fit_intercept = False")
    add("_ = fresh.set_params(params)")
    add("assert_false(fresh.get_params().fit_intercept)")
    add("assert_equal(adapter.get_params().fit_intercept, True)")
    if cross_validated or information_criterion:
        dump("adapter.model.coef_", model.coef_)
        add("print(adapter.model.alpha_)")
        expected.append(model.alpha_)
        add("var multioutput = nm.zeros[dtype](nm.Shape(X.shape[0], 2))")
        add('with assert_raises(contains="one-column"):')
        add("    _ = adapter.fit(X, multioutput)")
        dump('adapter.importances("coef_")', model.coef_)
    if information_criterion:
        add("var wide = nm.ones[dtype](nm.Shape(2, 4))")
        add("var short_target = nm.ones[dtype](nm.Shape(2))")
        add('with assert_raises(contains="noise_variance"):')
        add("    _ = adapter.fit(wide, short_target)")
        dump('adapter.importances("coef_")', model.coef_)
        add(f'assert_equal(fresh.get_params().criterion, "{criterion}")')

    selection = select_from_model(model).fit(X, y)
    add("var prefit = SelectFromModel(adapter.copy(), prefit=True)")
    add("adapter.model.coef_.unsafe_set(0, 0)")
    equal("prefit.get_support()[List[Bool]]", selection.get_support())
    cases = (
        ("model_selector", "SelectFromModel(adapter.copy())", selection),
        ("recursive", 'RFE(adapter.copy(), n_features_to_select=FeatureCount(2), importance_getter="coef_")',
         elimination.RFE(model, n_features_to_select=2, importance_getter="coef_").fit(X, y)),
        ("validated", "RFECV[DenseSupervisedCV[E, dtype]](adapter.copy(), cv=SequentialCV(3), n_jobs=Int(argv()[1]))",
         elimination.RFECV(model, cv=3).fit(X, y)),
    )
    for selector, expression, reference in cases:
        add(f"var {selector} = {expression}")
        target = "y.copy()" if selector == "model_selector" else "y"
        add(f"_ = {selector}.fit(X, {target})")
        add(f"assert_false(clone({selector}).__sklearn_is_fitted__())")
        equal(f"{selector}.get_support()[List[Bool]]", reference.get_support())
        dump(f"{selector}.transform(X)", reference.transform(X))
        dump(f'{selector}.estimator_().importances("coef_")', reference.estimator_.coef_)
        if selector == "model_selector":
            add("print(model_selector.threshold_())")
            expected.append(reference.threshold_)
            continue
        equal(f"{selector}.ranking_()", reference.ranking_)
        dump(f"{selector}.predict(X)", reference.predict(X))
        add(f"print({selector}.score(X, y, weights.copy()))")
        expected.append(reference.estimator_.score(reference.transform(X), y, sample_weight=weights))

    add("var results = validated.cv_results_()")
    equal('results["n_features"][List[Int]]', cases[-1][2].cv_results_["n_features"])
    for key in ("mean_test_score", "std_test_score", "split0_test_score", "split1_test_score", "split2_test_score"):
        dump(f'results["{key}"][nm.NDArray[DType.float64]]', cases[-1][2].cv_results_[key], "DType.float64")
    add('with assert_raises(contains="does not support sample_weight"):')
    add("    _ = model_selector.fit(X, y.copy(), sample_weight=weights)")
    equal("model_selector.get_support()[List[Bool]]", selection.get_support())
    add("_ = model_selector.fit(X, y.copy())")
    equal("model_selector.get_support()[List[Bool]]", selection.get_support())
    return "\n".join(lines) + "\n", expected, exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lasso-lars-ic-only", action="store_true")
    args = parser.parse_args()
    models, selection, elimination = pinned_estimators()
    cases = [(model, None) for model in models[:-1]]
    if args.lasso_lars_ic_only:
        cases = []
    cases.extend((models[-1], criterion) for criterion in ("aic", "bic"))
    output = ROOT / "builds/least-angle-importance"
    output.mkdir(parents=True, exist_ok=True)
    total = 0
    for dtype in ("float32", "float64"):
        for model, criterion in cases:
            code, expected, exact = fixture(dtype, model, selection, elimination, criterion)
            name = f"{model.__name__}-{criterion}" if criterion else model.__name__
            binary = output / f"{name}-{dtype}"
            source = binary.with_suffix(".mojo")
            source.write_text(code)
            subprocess.run(compiler_command([
                "mojo", "build", "-O1", "--fp-mode=contract=off",
                "-I", ROOT / "builds/deps", source, "-o", binary,
            ]), cwd=ROOT, check=True)
            for jobs in ("1", "2"):
                actual = subprocess.check_output([binary, jobs], text=True).split()
                # Allow for solver and reduction roundoff without relaxing masks or rankings.
                rtol, atol = (5e-5, 3e-6) if dtype == "float32" else (1e-9, 1e-10)
                oracle.close(np.asarray(actual, dtype=float), expected, rtol, atol, binary.name)
                total += len(expected) + exact
    print(f"PASS least-angle selection parity ({total} comparisons across models, dtypes and worker counts)")


if __name__ == "__main__":
    main()
