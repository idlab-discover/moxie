"""Compare three dense coefficient-selector compositions to pinned scikit-learn."""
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
from moxie.base import clone
from moxie.feature_selection import (
    BayesianRidgeImportance, DenseSupervisedCV, FeatureCount, LinearRegressionImportance,
    LinearSVRImportance, RFE, RFECV, SelectFromModel, SequentialCV,
)
from moxie.linear_model import BayesianRidge, LinearRegression
from moxie.svm import LinearSVR

def dump[dtype: DType](array: nm.NDArray[dtype]) raises:
    print(array.ndim)
    for axis in range(array.ndim):
        print(array.shape[axis])
    for i in range(array.size):
        print(array.unsafe_get(i))
"""


def pinned_estimators(regressor_name):
    base, from_model, rfe = [
        f"sklearn/feature_selection/{name}.py" for name in ("_base", "_from_model", "_rfe")
    ]
    linear = "sklearn/linear_model/_base.py"
    bayes = "sklearn/linear_model/_bayes.py"
    svm = "sklearn/svm/_classes.py"
    svm_base = "sklearn/svm/_base.py"
    regressor_source = {"BayesianRidge": bayes, "LinearSVR": svm}.get(regressor_name, linear)
    dependencies = {svm_base} if regressor_source == svm else set()
    oracle.verify_reference(sorted({base, from_model, rfe, linear, regressor_source} | dependencies))
    common = oracle.load_pinned(base, register=True)
    linear_module = oracle.load_pinned(linear, register=regressor_source != linear)
    if regressor_source == svm:
        liblinear = oracle.load_pinned(svm_base, register=True)
        oracle.pinned_code(liblinear._fit_liblinear, svm_base)
    module = linear_module if regressor_source == linear else oracle.load_pinned(regressor_source)
    regressor = getattr(module, regressor_name)
    model = oracle.load_pinned(from_model)
    elimination = oracle.load_pinned(rfe)
    oracle.pinned_code(regressor.fit, regressor_source)
    oracle.pinned_code(regressor.predict, linear if regressor_source == svm else regressor_source)
    oracle.pinned_code(model.SelectFromModel.fit, from_model)
    oracle.pinned_code(elimination.RFE.fit, rfe)
    oracle.pinned_code(elimination.RFECV.fit, rfe)
    assert model._get_feature_importances is common._get_feature_importances
    assert elimination._get_feature_importances is common._get_feature_importances
    return regressor, (model.SelectFromModel, elimination.RFE, elimination.RFECV)


def fixture(dtype, multioutput, regressor, selectors, typed_coefficients=False):
    svr = regressor.__name__ == "LinearSVR"
    rng = np.random.default_rng(146)
    X = rng.normal(size=(24, 4)).astype(dtype)
    y = X @ (np.array([[5, 0.4], [1.7, -3], [-0.5, 2.1], [0.2, 0.1]], dtype=dtype))
    y += rng.normal(0, 0.14, y.shape).astype(dtype)
    if not multioutput:
        y = y[:, 0].copy()
    weights = np.linspace(0.25, 2.0, len(y), dtype=dtype)
    lines = [f'def check_{int(multioutput)}() raises:']
    expected = {}
    exact_count = 0

    def add(line):
        lines.append("    " + line)

    def array(name, values):
        if svr:
            # Use reversed views with a nonzero offset to catch linear reads during casts.
            strides = ", ".join(map(str, (-values.shape[1], -1) if values.ndim == 2 else (-1,)))
            shape = ", ".join(map(str, values.shape))
            add(f"var {name}_backing = nm.zeros[dtype](nm.Shape({values.size + 1}))")
            add(f"var {name} = {name}_backing.view_with_layout(nm.Shape({shape}), "
                f"nm.NDArrayStrides({strides}), {values.size})")
            for index in np.ndindex(values.shape):
                item = ", ".join(map(str, index))
                add(f"{name}[nm.Item({item})] = {float(values[index])!r}")
            return
        flat = ", ".join(repr(float(value)) for value in values.flat)
        add(f"var {name} = nm.array[dtype]([{flat}], {list(values.shape)})")

    def exact(expression, reference):
        nonlocal exact_count
        if isinstance(reference, np.ndarray):
            reference = reference.tolist()
        literal = repr(reference)
        add(f"assert_equal({expression}, {literal})")
        exact_count += np.size(reference)

    def dump(key, expression, values, array_dtype="dtype"):
        add(f'print("{key}")')
        if np.ndim(values) == 0:
            add("print(0)")
            add(f"print({expression})")
        else:
            reference_dtype = (
                dtype if array_dtype == "dtype"
                or (array_dtype == "Adapter.selection_importance_dtype" and multioutput)
                else np.float64
            )
            assert np.asarray(values).dtype == reference_dtype
            add(f"dump[{array_dtype}]({expression})")
        expected[key] = np.asarray(values)

    array("X", X)
    array("y", y)
    array("weights", weights)
    if svr:
        options = dict(C=0.7, epsilon=0.15, dual=False, tol=1e-9, max_iter=5000, random_state=11,
                       loss="squared_epsilon_insensitive")
        model = ('E(LinearSVR(C=0.7, epsilon=0.15, dual=False, tol=1e-9, max_iter=5000, '
                 'random_state=11, loss="squared_epsilon_insensitive"))')
        add(f"var direct = {model}")
        add('with assert_raises(contains="NotFittedError"):')
        add("    _ = direct.selection_importances()")
        add('with assert_raises(contains="NotFittedError"):')
        add("    _ = direct.predict(X)")
        add('with assert_raises(contains="LinearSVR requires y"):')
        add("    direct.fit_selection(X, None, None)")
        add('with assert_raises(contains="ValueError"):')
        add("    _ = direct.fit(X, nm.zeros[dtype](nm.Shape(1)))")
        add("var params = direct.get_params()")
        add("params.C = 0.9")
        add("_ = direct.set_params(params)")
        add("_ = direct.fit(X, y)")
        add("var cloned = clone(direct)")
        add("assert_false(cloned.__sklearn_is_fitted__())")
        exact("cloned.get_params().C", 0.9)
        add("_ = direct.fit(X, y, sample_weight=weights)")
        direct_reference = regressor(**(options | {"C": 0.9})).fit(X, y, sample_weight=weights)
        dump("direct:repeat", "direct.predict(X)", direct_reference.predict(X), "DType.float64")
        dump("direct:weighted-score", "direct.score(X, y, weights.copy())",
             direct_reference.score(X, y, sample_weight=weights))
        add('with assert_raises(contains="ValueError"):')
        add('    _ = direct.selection_importances("feature_importances_")')
        prefit_reference = selectors[0](direct_reference, prefit=True)
        add("var prefit = SelectFromModel(direct.copy(), prefit=True)")
        add("direct.model.coef_.fill(0.0)")
        exact("prefit.get_support()[List[Bool]]", prefit_reference.get_support())
    elif typed_coefficients:
        options = {}
        accessor = "coefficients" if multioutput else "wide_coefficients"
        coefficient_dtype = "dtype" if multioutput else "DType.float64"
        adapter = (
            f"DenseFeatureImportance[E, dtype, coefficient_dtype={coefficient_dtype}, "
            f"coefficients={accessor}]"
        )
        add(f"comptime Adapter = {adapter}")
        add(f"comptime assert Adapter.selection_importance_dtype == {coefficient_dtype}")
        model = "Adapter(E())"
        add(f"var direct = {model}")
        add('with assert_raises(contains="NotFittedError"):')
        add("    _ = direct.selection_importances()")
        add("_ = direct.fit(X, y, sample_weight=weights)")
        add("assert_false(clone(direct).__sklearn_is_fitted__())")
        exact("direct.n_features()", X.shape[1])
        add('with assert_raises(contains="expects auto or coef_"):')
        add('    _ = direct.importances("feature_importances_")')
        direct_reference = regressor().fit(X, y, sample_weight=weights)
        add('var exported = direct.importances("coef_")')
        dump("direct:input-dtype-export", "exported", direct_reference.coef_)
        add("exported.fill(0.0)")
        add("var prefit = SelectFromModel(direct.copy(), prefit=True)")
        exact("prefit.get_support()[List[Bool]]",
              selectors[0](direct_reference, prefit=True).get_support())
        if not multioutput:
            add("comptime L1 = DenseFeatureImportance[Lasso[dtype], dtype, "
                "coefficients=lasso_coefficients, l1_default=lasso_default]")
            add("var l1 = SelectFromModel(L1(Lasso[dtype](alpha=1e6)))")
            add("_ = l1.fit(X, y.copy())")
            # The pinned SelectFromModel uses 1e-5 for Lasso. All coefficients are zero.
            exact("l1.threshold_()", 1e-5)
            exact("l1.get_support()[List[Bool]]", [False] * X.shape[1])
    else:
        options = {}
        model = f"E({regressor.__name__}[dtype]())"
    cases = (
        ("sfm", f"SelectFromModel({model})", {}, True),
        ("rfe", f'RFE({model}, n_features_to_select=FeatureCount(2), importance_getter="coef_")',
         {"n_features_to_select": 2, "importance_getter": "coef_"}, True),
        ("rfecv", f"RFECV[DenseSupervisedCV[{'Adapter' if typed_coefficients else 'E'}, dtype]]"
         f"({model}, cv=SequentialCV(3))",
         {"cv": 3}, False),
    )
    for (name, constructor, selection_options, weighted), selector in zip(cases, selectors, strict=True):
        reference = selector(regressor(**options), **selection_options)
        fit_options = {"sample_weight": weights} if weighted else {}
        reference.fit(X, y, **fit_options)
        add(f"var {name} = {constructor}")
        add(f"_ = {name}.fit(X, y.copy(){', sample_weight=weights' if weighted else ''})")
        add(f"assert_false({name}.estimator.__sklearn_is_fitted__())")
        exact(f"{name}.get_support()[List[Bool]]", reference.get_support())
        dump(f"{name}:transform", f"{name}.transform(X)", reference.transform(X))
        add(f"var {name}_fitted = {name}.estimator_()")
        if svr:
            dump(f"{name}:coef", f'{name}_fitted.selection_importances("coef_")',
                 reference.estimator_.coef_, "DType.float64")
            dump(f"{name}:input-dtype-importances", f"{name}_fitted.feature_importances()",
                 reference.estimator_.coef_.astype(dtype))
            add(f"var {name}_export = {name}_fitted.selection_importances()")
            add(f"{name}_export[nm.Item(0)] = 12345.0")
            dump(f"{name}:owned-export", f"{name}_fitted.model.coef_",
                 reference.estimator_.coef_, "DType.float64")
            add(f"{name}_fitted.model.coef_[nm.Item(0)] = 12345.0")
            dump(f"{name}:owned-coef", f"{name}.estimator_().selection_importances()",
                 reference.estimator_.coef_, "DType.float64")
        elif typed_coefficients:
            native_dtype = dtype if multioutput else np.float64
            dump(f"{name}:coef", f'{name}_fitted.selection_importances("coef_")',
                 reference.estimator_.coef_.astype(native_dtype), "Adapter.selection_importance_dtype")
        else:
            dump(f"{name}:coef", f'{name}_fitted.importances("coef_")', reference.estimator_.coef_)
        if name == "sfm":
            dump("sfm:threshold", "sfm.threshold_()", reference.threshold_)
            continue
        exact(f"{name}.ranking_()", reference.ranking_)
        dump(f"{name}:predict", f"{name}.predict(X)", reference.predict(X),
             "DType.float64" if svr else "dtype")
        score_weight = ", weights.copy()" if weighted else ""
        dump(f"{name}:score", f"{name}.score(X, y{score_weight})", reference.score(X, y, **fit_options))
        if name == "rfecv":
            add("var results = rfecv.cv_results_()")
            for key, values in reference.cv_results_.items():
                if key == "n_features":
                    exact(f'results["{key}"][List[Int]]', values)
                elif key.endswith(("_support", "_ranking")):
                    item = "Bool" if key.endswith("_support") else "Int"
                    exact(f'results["{key}"][List[List[{item}]]]', values)
                else:
                    dump(f"rfecv:{key}", f'results["{key}"][nm.NDArray[DType.float64]]',
                         values, array_dtype="DType.float64")
    return "\n".join(lines), expected, exact_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--bayesian-ridge", action="store_true")
    models.add_argument("--linear-svr", action="store_true")
    models.add_argument("--typed-coefficients", action="store_true")
    args = parser.parse_args()
    model, stem = (
        ("LinearSVR", "linear-svr") if args.linear_svr else
        ("BayesianRidge", "bayesian-ridge") if args.bayesian_ridge else
        ("LinearRegression", "typed-coefficients" if args.typed_coefficients else "linear-regression")
    )
    output = ROOT / "builds" / f"{stem}-importance-parity"
    regressor, selectors = pinned_estimators(model)
    output.mkdir(parents=True, exist_ok=True)
    targets = [False, True] if model == "LinearRegression" else [False]
    for dtype in (np.float32, np.float64):
        name = np.dtype(dtype).name
        fixtures = [fixture(dtype, multi, regressor, selectors, args.typed_coefficients)
                    for multi in targets]
        source = output / f"{name}.mojo"
        binary = source.with_suffix("")
        header = HEADER + f"\ncomptime dtype = DType.{name}\n"
        if args.typed_coefficients:
            header += """\
from moxie.feature_selection import DenseFeatureImportance
from moxie.linear_model import Lasso

comptime E = LinearRegression[dtype]

def coefficients(model: E) raises -> nm.NDArray[dtype]:
    return model.coef_.copy()

def wide_coefficients(model: E) raises -> nm.NDArray[DType.float64]:
    return model.coef_.astype[DType.float64]()

def lasso_coefficients(model: Lasso[dtype]) raises -> nm.NDArray[dtype]:
    return model.coef_.copy()

def lasso_default(model: Lasso[dtype]) -> Bool:
    return True
"""
        else:
            header += f"comptime E = {model}Importance[dtype]\n"
        main_body = "def main() raises:\n" + "".join(f"    check_{int(multi)}()\n" for multi in targets)
        source.write_text("\n\n".join([header, *(code for code, _, _ in fixtures), main_body]))
        flags = ["-O1", "--fp-mode=contract=off"] if args.linear_svr or args.typed_coefficients else ["-O3"]
        subprocess.run(compiler_command([
            "mojo", "build", *flags, "-I", ROOT / "builds/deps", source, "-o", binary,
        ]), check=True)
        actual = iter(subprocess.check_output([binary], text=True).splitlines())
        for multi, (_, expected, exact_count) in enumerate(fixtures):
            # LinearSVR uses a widened native liblinear solve.
            # Linear model fixtures compare native and LAPACK rounding.
            if args.linear_svr:
                tolerance = 1e-7
            else:
                tolerance = 3e-4 if dtype == np.float32 else (1e-7 if args.bayesian_ridge else 1e-8)
            for key, value in expected.items():
                assert next(actual) == key
                ndim = int(next(actual))
                assert ndim == value.ndim, key
                shape = tuple(int(next(actual)) for _ in range(ndim))
                assert shape == value.shape, key
                result = np.array([float(next(actual)) for _ in range(value.size)]).reshape(shape)
                np.testing.assert_allclose(result, value, rtol=tolerance, atol=tolerance, err_msg=key)
            count = exact_count + sum(value.size for value in expected.values())
            print(f"PASS {name}/{['vector', 'multioutput'][multi]} ({count} comparisons)", flush=True)
        assert next(actual, None) is None
    print(f"PASS {model} selector parity against scikit-learn {oracle.REVISION}")


if __name__ == "__main__":
    main()
