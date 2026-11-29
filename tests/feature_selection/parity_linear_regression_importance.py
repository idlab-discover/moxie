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
from pinned_coordinate import load as load_coordinate

MULTITASK_CV = ("MultiTaskLassoCV", "MultiTaskElasticNetCV")
COORDINATE_CV = ("LassoCV", "ElasticNetCV", *MULTITASK_CV)

HEADER = """\
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.feature_selection import (
    BayesianRidgeImportance, DenseSupervisedCV, ElasticNetCVImportance, FeatureCount,
    LassoCVImportance, LinearRegressionImportance, LinearSVRImportance,
    MultiTaskElasticNetCVImportance, MultiTaskLassoCVImportance,
    RFE, RFECV, RidgeCVImportance, SelectFromModel, SequentialCV,
)
from moxie.linear_model import (
    BayesianRidge, ElasticNetCV, LassoCV, LinearRegression,
    MultiTaskElasticNetCV, MultiTaskLassoCV, RidgeCV,
)
from moxie.svm import LinearSVR

def dump[dtype: DType](array: nm.NDArray[dtype]) raises:
    print(array.ndim)
    for axis in range(array.ndim):
        print(array.shape[axis])
    for i in range(array.size):
        print(array.unsafe_get(i))
"""


def pinned_estimators(regressor_name, output):
    base, from_model, rfe = [
        f"sklearn/feature_selection/{name}.py" for name in ("_base", "_from_model", "_rfe")
    ]
    linear = "sklearn/linear_model/_base.py"
    bayes = "sklearn/linear_model/_bayes.py"
    ridge = "sklearn/linear_model/_ridge.py"
    coordinate = "sklearn/linear_model/_coordinate_descent.py"
    svm = "sklearn/svm/_classes.py"
    svm_base = "sklearn/svm/_base.py"
    regressor_source = {
        "BayesianRidge": bayes, "LinearSVR": svm, "RidgeCV": ridge,
        **dict.fromkeys(COORDINATE_CV, coordinate),
    }.get(regressor_name, linear)
    dependencies = {svm_base} if regressor_source == svm else set()
    oracle.verify_reference(sorted({base, from_model, rfe, linear, regressor_source} | dependencies))
    common = oracle.load_pinned(base, register=True)
    if regressor_source == coordinate:
        module, _ = load_coordinate(
            output, initialize_multitask_workspace=regressor_name in MULTITASK_CV,
        )
        oracle.pinned_code(module.LinearModelCV.fit, coordinate)
    else:
        linear_module = oracle.load_pinned(linear, register=regressor_source != linear)
        if regressor_source == svm:
            liblinear = oracle.load_pinned(svm_base, register=True)
            oracle.pinned_code(liblinear._fit_liblinear, svm_base)
        module = linear_module if regressor_source == linear else oracle.load_pinned(regressor_source)
    regressor = getattr(module, regressor_name)
    model = oracle.load_pinned(from_model)
    elimination = oracle.load_pinned(rfe)
    oracle.pinned_code(regressor.fit, regressor_source)
    predict_source = linear if regressor_source in (svm, coordinate) else regressor_source
    oracle.pinned_code(regressor.predict, predict_source)
    oracle.pinned_code(model.SelectFromModel.fit, from_model)
    oracle.pinned_code(elimination.RFE.fit, rfe)
    oracle.pinned_code(elimination.RFECV.fit, rfe)
    assert model._get_feature_importances is common._get_feature_importances
    assert elimination._get_feature_importances is common._get_feature_importances
    return regressor, (model.SelectFromModel, elimination.RFE, elimination.RFECV)


def fixture(dtype, multioutput, regressor, selectors, typed_coefficients=False):
    svr = regressor.__name__ == "LinearSVR"
    ridge_cv = regressor.__name__ == "RidgeCV"
    coordinate_cv = regressor.__name__ in COORDINATE_CV
    multitask_cv = regressor.__name__ in MULTITASK_CV
    rng = np.random.default_rng(146)
    X = rng.normal(size=(24, 4)).astype(dtype)
    y = X @ (np.array([[5, 0.4], [1.7, -3], [-0.5, 2.1], [0.2, 0.1]], dtype=dtype))
    y += rng.normal(0, 0.7 if ridge_cv else 0.14, y.shape).astype(dtype)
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
    elif ridge_cv:
        alphas = [0.01, 0.1, 0.4, 1.0, 3.0, 10.0]
        options = dict(alphas=alphas, cv=None if multioutput else 3, alpha_per_target=multioutput)
        cv_options = "alpha_per_target=True" if multioutput else "cv=3"
        add(f"var alphas: List[Float64] = {alphas}")
        model = f"E(RidgeCV[dtype](alphas.copy(), {cv_options}))"
        add(f"var direct = {model}")
        add('with assert_raises(contains="NotFittedError"):')
        add('    _ = direct.importances("coef_")')
        add('with assert_raises(contains="requires y"):')
        add("    direct.fit_selection(X, None, None)")
        add('with assert_raises(contains="ValueError"):')
        add("    _ = direct.fit(X, nm.zeros[dtype](nm.Shape(1)))")
        add("_ = direct.fit(X, y, sample_weight=weights)")
        add('with assert_raises(contains="expects auto or coef_"):')
        add('    _ = direct.importances("feature_importances_")')
        add("var params = direct.get_params()")
        add("params.alphas = 0.5")
        add('params.scoring = String("accuracy")')
        add("_ = direct.set_params(params)")
        add('with assert_raises(contains="unsupported RidgeCV regression scorer"):')
        add("    _ = direct.fit(X, y)")
        add('params.scoring = String("neg_mean_squared_error")')
        add("_ = direct.set_params(params)")
        add("var cloned = clone(direct)")
        add("assert_false(cloned.__sklearn_is_fitted__())")
        exact("cloned.get_params().alphas[Float64]", 0.5)
        add("var narrowed = X.view_with_layout(nm.Shape(X.shape[0], 2), nm.NDArrayStrides(4, 1), 0)")
        add("_ = direct.fit(narrowed, y)")
        exact("direct.n_features()", 2)
        reference = regressor(
            **(options | {"alphas": [0.5], "scoring": "neg_mean_squared_error"})
        ).fit(X[:, :2], y)
        dump("direct:refit", "direct.predict(narrowed)", reference.predict(X[:, :2]))
        add("var exported = direct.feature_importances()")
        add("exported.fill(0.0)")
        dump("direct:owned-coef", "direct.feature_importances()", reference.coef_)
    elif coordinate_cv:
        alphas = [0.2, 0.6, 1.0]
        tol = 1e-6 if dtype == np.float32 else 1e-8
        options = dict(alphas=alphas, cv=3, tol=tol)
        precompute_argument = ""
        if not multitask_cv:
            options["precompute"] = False
            precompute_argument = ", precompute=False"
        add(f"var alphas: List[Float64] = {alphas}")
        ratio_argument = ""
        if regressor.__name__ == "ElasticNetCV":
            # Exercise both learned threshold branches with a searched ratio.
            ratios = [0.45, 1.0 if dtype == np.float64 else 0.85]
        elif regressor.__name__ == "MultiTaskElasticNetCV":
            # With a pure L1 fit the pinned multi-task class still uses "mean".
            ratios = [0.45, 0.85] if dtype == np.float32 else [1.0]
        if regressor.__name__ in ("ElasticNetCV", "MultiTaskElasticNetCV"):
            options["l1_ratio"] = ratios
            add(f"var ratios: List[Float64] = {ratios}")
            ratio_argument = ", l1_ratio=ratios.copy()"
        model = (f"E({regressor.__name__}[dtype](alphas=alphas.copy(), cv=3, "
                 f"tol={tol}{precompute_argument}{ratio_argument}))")
        add(f"var direct = {model}")
        add('with assert_raises(contains="NotFittedError"):')
        add('    _ = direct.importances("coef_")')
        add('with assert_raises(contains="requires y"):')
        add("    direct.fit_selection(X, None, None)")
        add("_ = direct.fit(X, y, sample_weight=weights)")
        add("var unfitted = clone(direct)")
        add("assert_false(unfitted.__sklearn_is_fitted__())")
        exact("unfitted.get_params().alphas[List[Float64]]", alphas)
        add('with assert_raises(contains="expects auto or coef_"):')
        add('    _ = direct.importances("feature_importances_")')
        reference = regressor(**options).fit(X, y, sample_weight=weights)
        add("var prefit = SelectFromModel(direct.copy(), prefit=True)")
        add("var exported = direct.feature_importances()")
        add("exported.fill(0.0)")
        dump("direct:owned-coef", "direct.feature_importances()", reference.coef_)
        exact("prefit.get_support()[List[Bool]]", selectors[0](reference, prefit=True).get_support())
        add("var params = direct.get_params()")
        add("var new_alphas: List[Float64] = [0.4]")
        add("params.alphas = new_alphas^")
        add("_ = direct.set_params(params)")
        add('with assert_raises(contains="ValueError"):')
        add("    _ = direct.fit(X, nm.zeros[dtype](nm.Shape(1)))")
        dump("direct:failed-refit-coef", "direct.feature_importances()", reference.coef_)
        add("var narrowed = X.view_with_layout(nm.Shape(X.shape[0], 2), nm.NDArrayStrides(4, 1), 0)")
        add("_ = direct.fit(narrowed, y)")
        exact("direct.n_features()", 2)
        exact("direct.model.alpha_", 0.4)
        reference = regressor(**(options | {"alphas": [0.4]})).fit(X[:, :2], y)
        dump("direct:refit", "direct.predict(narrowed)", reference.predict(X[:, :2]))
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
    selected_alphas = []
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
        if ridge_cv:
            alpha = reference.estimator_.alpha_
            selected_alphas.append(np.asarray(alpha))
            arm = "List[Float64]" if multioutput else "Float64"
            exact(f"{name}_fitted.model.alpha_[{arm}]", alpha.tolist())
        if coordinate_cv:
            exact(f"{name}_fitted.model.alpha_", float(reference.estimator_.alpha_))
            ratio = float(getattr(reference.estimator_, "l1_ratio_", 1.0))
            exact(f"{name}_fitted.model.l1_ratio_", ratio)
        if name == "sfm":
            if regressor.__name__ == "ElasticNetCV":
                assert (ratio == 1.0) == (dtype == np.float64)
                expected_threshold = (
                    1e-5 if ratio == 1.0 else np.abs(reference.estimator_.coef_).mean().item()
                )
                # sklearn threshold_ uses the configured template, while its mask uses the fitted ratio.
                exact("sfm.estimator_().uses_l1_threshold()", ratio == 1.0)
                np.testing.assert_array_equal(
                    reference.get_support(), np.abs(reference.estimator_.coef_) >= expected_threshold,
                )
            if regressor.__name__ == "MultiTaskElasticNetCV":
                if dtype == np.float64:
                    assert ratio == 1.0
                exact("sfm.estimator_().uses_l1_threshold()", False)
            if regressor.__name__ in ("LassoCV", "MultiTaskLassoCV"):
                exact("sfm.threshold_()", reference.threshold_)
            else:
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
    if ridge_cv:
        # Both fits use the same rows and weights. Removing features changes alpha.
        assert not np.array_equal(*selected_alphas[:2])
    return "\n".join(lines), expected, exact_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--bayesian-ridge", action="store_true")
    models.add_argument("--linear-svr", action="store_true")
    models.add_argument("--ridge-cv", action="store_true")
    models.add_argument("--lasso-cv", action="store_true")
    models.add_argument("--elastic-net-cv", action="store_true")
    models.add_argument("--multi-task-lasso-cv", action="store_true")
    models.add_argument("--multi-task-elastic-net-cv", action="store_true")
    models.add_argument("--typed-coefficients", action="store_true")
    args = parser.parse_args()
    model, stem = (
        ("LinearSVR", "linear-svr") if args.linear_svr else
        ("RidgeCV", "ridge-cv") if args.ridge_cv else
        ("LassoCV", "lasso-cv") if args.lasso_cv else
        ("ElasticNetCV", "elastic-net-cv") if args.elastic_net_cv else
        ("MultiTaskLassoCV", "multi-task-lasso-cv") if args.multi_task_lasso_cv else
        ("MultiTaskElasticNetCV", "multi-task-elastic-net-cv") if args.multi_task_elastic_net_cv else
        ("BayesianRidge", "bayesian-ridge") if args.bayesian_ridge else
        ("LinearRegression", "typed-coefficients" if args.typed_coefficients else "linear-regression")
    )
    output = ROOT / "builds" / f"{stem}-importance-parity"
    output.mkdir(parents=True, exist_ok=True)
    regressor, selectors = pinned_estimators(model, output)
    targets = [False, True] if model == "LinearRegression" else [model in MULTITASK_CV]
    for dtype in (np.float32, np.float64):
        name = np.dtype(dtype).name
        dtype_targets = [dtype == np.float64] if args.ridge_cv else targets
        fixtures = [fixture(dtype, multi, regressor, selectors, args.typed_coefficients)
                    for multi in dtype_targets]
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
        main_body = "def main() raises:\n" + "".join(f"    check_{int(multi)}()\n" for multi in dtype_targets)
        source.write_text("\n\n".join([header, *(code for code, _, _ in fixtures), main_body]))
        flags = ["-O1", "--fp-mode=contract=off"] if (
            args.linear_svr or args.ridge_cv or model in COORDINATE_CV
            or args.typed_coefficients
        ) else ["-O3"]
        subprocess.run(compiler_command([
            "mojo", "build", *flags, "-I", ROOT / "builds/deps", source, "-o", binary,
        ]), check=True)
        actual = iter(subprocess.check_output([binary], text=True).splitlines())
        for multi, (_, expected, exact_count) in zip(dtype_targets, fixtures, strict=True):
            # LinearSVR uses a widened native liblinear solve.
            # Linear model fixtures compare native and LAPACK rounding.
            if args.linear_svr:
                tolerance = 1e-7
            else:
                tolerance = 3e-4 if dtype == np.float32 else (
                    1e-7 if args.bayesian_ridge or model in COORDINATE_CV else 1e-8
                )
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
