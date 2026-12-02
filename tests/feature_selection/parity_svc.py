"""Compare linear-kernel SVC and NuSVC selectors to pinned sklearn and LIBSVM."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "builds/svc-importance-parity"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "families/linear_model/tools"))
from compiler_limits import compiler_command
import parity_io as oracle

HEADER = """\
import numojo as nm
from std.testing import assert_equal, assert_raises
from moxie.base import ClassifierClasses, ProbabilityAvailability, clone
from moxie.feature_selection import (
    DenseFeatureImportance, DenseSupervisedCV, FeatureCount, NuSVCImportance,
    RFE, RFECV, SVCImportance, SelectFromModel, SequentialCV,
)
from moxie.svm import NuSVC, SVC

def dump[dtype: DType](values: nm.NDArray[dtype]) raises:
    print(values.ndim)
    for axis in range(values.ndim):
        print(values.shape[axis])
    for i in range(values.size):
        print(values.unsafe_get(i))
"""


def pinned_estimators(model_name):
    base, model, elimination = [
        f"sklearn/feature_selection/{name}.py" for name in ("_base", "_from_model", "_rfe")
    ]
    oracle.verify_reference([base, model, elimination])
    common = oracle.load_pinned(base, register=True)
    from_model = oracle.load_pinned(model)
    rfe = oracle.load_pinned(elimination)
    assert from_model._get_feature_importances is common._get_feature_importances
    assert rfe._get_feature_importances is common._get_feature_importances

    # Reuse the SVM owner's bridge that builds and executes the pinned C++ engine.
    path = ROOT / "families/svm/tests/public_kernel_parity.py"
    spec = importlib.util.spec_from_file_location("pinned_kernel_estimators", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    svc = module.reference_classes()[model_name]
    oracle.pinned_code(svc.fit, "sklearn/svm/_base.py")
    return svc, (from_model.SelectFromModel, rfe.RFE, rfe.RFECV)


def fixture(dtype, labels, selector_type, svc, typed_coefficients, *, near_tie=False):
    if near_tie:
        # The first coefficient is larger in Float64 but both round to the
        # same Float32 value. An early cast erases the selection boundary.
        next_one = np.nextafter(np.float32(1), np.float32(2))
        X = np.tile(np.array([[-1, -1], [next_one, 1]], dtype=dtype), (6, 1))
        groups = np.tile(np.arange(2), 6)
        weights = np.ones(len(X), dtype=dtype)
    else:
        rng = np.random.default_rng(118)
        groups = rng.permutation(np.tile(np.arange(len(labels)), 12))
        X = rng.normal(scale=0.22, size=(len(groups), 4))
        X[:, 2] += 2.7 * groups
        X[:, 0] += 1.2 * (groups != 0)
        X = X.astype(dtype)
        weights = np.linspace(0.5, 1.5, len(X)).astype(dtype)
    y = np.array(labels)[groups]
    name = selector_type.__name__
    weighted = name != "RFECV"
    getter = "auto" if name == "SelectFromModel" else "coef_"
    feature_count = 1 if near_tie else 2
    options = {"RFE": {"n_features_to_select": feature_count}, "RFECV": {"cv": 3}}.get(name, {})
    model_name = svc.__name__
    parameter = {"nu": 0.3} if model_name == "NuSVC" else {"C": 0.0045 if near_tie else 0.7}
    model = svc(kernel="linear", **parameter, tol=1e-7, random_state=11, probability=True)
    reference = selector_type(model, importance_getter=getter, **options)
    reference.fit(X, y, **({"sample_weight": weights} if weighted else {}))
    if near_tie:
        np.testing.assert_array_equal(reference.get_support(), [True, False])
        if name == "SelectFromModel":
            first, second = reference.estimator_.coef_[0]
            assert first > second and np.float32(first) == np.float32(second)

    label = "String" if isinstance(labels[0], str) else "Int64"
    model_type = f"{model_name}[{label}]"
    parameter_arg = ", ".join(f"{key}={value}" for key, value in parameter.items())
    lines = [HEADER, f"comptime dtype = DType.{np.dtype(dtype).name}"]
    if typed_coefficients:
        lines.extend([
            f"comptime Model = {model_type}",
            "def coefficients(model: Model) raises -> nm.NDArray[dtype]:",
            "    return model.coef_()",
            "comptime E = DenseFeatureImportance[Model, dtype, coefficients=coefficients]",
        ])
    elif model_name == "NuSVC":
        lines.append(f"comptime E = NuSVCImportance[{label}, dtype]")
    else:
        lines.append(f"comptime E = SVCImportance[{label}, dtype]")
    lines.append("def main() raises:")
    numbers = []
    exact_count = 0

    def add(line):
        lines.append("    " + line)

    def exact(expression, expected):
        nonlocal exact_count
        # JSON and Mojo share list syntax but spell boolean literals differently.
        literal = json.dumps(np.asarray(expected).tolist(), ensure_ascii=False)
        if np.asarray(expected).dtype == np.bool_:
            literal = literal.replace("true", "True").replace("false", "False")
        add(f"assert_equal({expression}, {literal})")
        exact_count += np.size(expected)

    def dump(expression, expected, expected_dtype=None):
        values = np.asarray(expected)
        if expected_dtype is not None:
            add(f"comptime assert type_of({expression}) == nm.NDArray[{expected_dtype}]")
        add(f"dump({expression})")
        numbers.extend([values.ndim, *values.shape, *values.flat])

    def emit_strided(name, values):
        reversed_values = ", ".join(repr(float(value)) for value in values.ravel()[::-1])
        # Leading unused element keeps the live view at a nonzero offset.
        add(f"var {name}_backing = nm.array[dtype]([0.0, {reversed_values}], [{values.size + 1}])")
        shape = ", ".join(map(str, values.shape))
        strides = f"-{values.shape[1]}, -1" if values.ndim == 2 else "-1"
        add(f"var {name} = {name}_backing.view_with_layout(nm.Shape({shape}), "
            f"nm.NDArrayStrides({strides}), {values.size})")

    emit_strided("X", X)
    add(f"var y: List[{label}] = {json.dumps(y.tolist(), ensure_ascii=False)}")
    if weighted:
        emit_strided("weights", weights)
    add(f'var estimator = E({model_type}(kernel="linear", {parameter_arg}, tol=1e-7, '
        'random_state=11, probability=True))')
    constructors = {
        "SelectFromModel": "SelectFromModel(estimator^)",
        "RFE": f'RFE(estimator^, n_features_to_select=FeatureCount({feature_count}), importance_getter="coef_")',
        "RFECV": 'RFECV[DenseSupervisedCV[E, dtype]](estimator^, cv=SequentialCV(3), importance_getter="coef_")',
    }
    add(f"var selector = {constructors[name]}")
    if name == "SelectFromModel":
        add("comptime assert conforms_to(E, ProbabilityAvailability)")
        exact("selector.estimator.has_predict_proba()", True)
        if typed_coefficients or model_name == "NuSVC":
            add(f'var nonlinear = E({model_type}(kernel="rbf", {parameter_arg}))')
            exact("nonlinear.has_predict_proba()", False)
            add("with assert_raises(contains=\"NotFittedError\"):")
            add("    _ = nonlinear.selection_importances()")
            add("_ = nonlinear.fit(X, y)")
            add('with assert_raises(contains="only available when using a linear kernel"):')
            add("    _ = nonlinear.selection_importances()")
    else:
        add("comptime assert conforms_to(type_of(selector), ProbabilityAvailability)")
        add("comptime assert conforms_to(type_of(selector), ClassifierClasses)")
        add('with assert_raises(contains="NotFittedError"):')
        add("    _ = selector.get_classes()")
        exact("selector.has_predict_proba()", True)
    target = "y.copy()" if name == "SelectFromModel" else "y"
    add(f'_ = selector.fit(X, {target}{", sample_weight=weights" if weighted else ""})')
    exact("selector.get_support()[List[Bool]]", reference.get_support())
    dump("selector.transform(X)", reference.transform(X), "dtype")
    add("var fitted = selector.estimator_()")
    exact("fitted.classes_()", reference.estimator_.classes_)
    # Read outputs before the next sklearn fit replaces the bridge's native state.
    dump('fitted.importances("coef_")', reference.estimator_.coef_.astype(dtype), "dtype")
    if not typed_coefficients:
        dump('fitted.selection_importances("coef_")', reference.estimator_.coef_, "DType.float64")
    component = "fitted" if name == "SelectFromModel" else "selector"
    predictor = reference.estimator_ if component == "fitted" else reference
    exact(f"{component}.predict(X)", predictor.predict(X))
    dump(f"{component}.decision_function(X)", predictor.decision_function(X), "DType.float64")
    dump(f"{component}.predict_proba(X)", predictor.predict_proba(X), "DType.float64")
    dump(f"{component}.predict_log_proba(X)", predictor.predict_log_proba(X), "DType.float64")
    add(f'print({component}.score(X, y{", weights.copy()" if weighted else ""}))')
    numbers.append(predictor.score(X, y, **({"sample_weight": weights} if weighted else {})))
    if name == "SelectFromModel":
        add("print(selector.threshold_())")
        numbers.append(reference.threshold_)
    else:
        exact("selector.ranking_()", reference.ranking_)
        exact("selector.get_classes()", reference.classes_)
        exact("selector.classes_()", reference.classes_)
    if name == "RFECV":
        add("var results = selector.cv_results_()")
        for key, values in reference.cv_results_.items():
            if key == "n_features":
                exact(f'results["{key}"][List[Int]]', values)
            elif key.endswith(("_support", "_ranking")):
                typ = "Bool" if key.endswith("_support") else "Int"
                add(f'var {key} = results["{key}"][List[List[{typ}]]].copy()')
                for row, entries in enumerate(values):
                    exact(f"{key}[{row}]", entries)
            else:
                dump(f'results["{key}"][nm.NDArray[DType.float64]]', values)
    if model_name == "NuSVC" and name == "SelectFromModel":
        add("var classes = fitted.classes_()")
        add("classes.clear()")
        exact("fitted.classes_()", reference.estimator_.classes_)
        add("var fresh = clone(fitted)")
        exact("fresh.__sklearn_is_fitted__()", False)
        add("assert_equal(fresh.get_params().nu, 0.3)")
        add("var params = fresh.get_params()")
        add("params.nu = 0.4")
        add("assert_equal(fresh.set_params(params).get_params().nu, 0.4)")
        add("assert_equal(fitted.get_params().nu, 0.3)")
        add('with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples"):')
        add(f"    _ = fitted.fit(X, List[{label}]())")
        exact("fitted.classes_()", reference.estimator_.classes_)
    if name != "SelectFromModel":
        add(f'selector.estimator = E({model_type}(kernel="linear", {parameter_arg}, probability=False))')
        exact("selector.has_predict_proba()", True)
        add("var cloned = clone(selector)")
        exact("cloned.has_predict_proba()", False)
        add("_ = selector.fit(X, y)")
        exact("selector.has_predict_proba()", False)
        add('with assert_raises(contains="probability=True"):')
        add("    _ = selector.predict_proba(X)")
    return "\n".join(lines) + "\n", numbers, exact_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--typed-coefficients", action="store_true", help="test the generic Float64 SVC adapter")
    variants.add_argument("--nu-svc", action="store_true", help="test the public Float32 and Float64 NuSVC adapter")
    variants.add_argument("--near-tie", action="store_true", help="run only the Float32 SVC precision regression")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    svc, selector_types = pinned_estimators("NuSVC" if args.nu_svc else "SVC")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    count = 0
    datasets = [(np.float64, [2**53 + 1, 2**53], False)]
    if not args.typed_coefficients:
        datasets.append((np.float32, ["é", "alpha", "z"], False))
    if args.nu_svc:
        datasets.append((np.float64, ["é", "alpha", "z"], False))
    elif not args.typed_coefficients:
        near_tie = (np.float32, [1, 2], True)
        datasets = [near_tie] if args.near_tie else [*datasets, near_tie]
    prefix = "nu-" if args.nu_svc else ("typed-" if args.typed_coefficients else "")
    for selector_type in selector_types:
        for dtype, labels, near_tie in datasets:
            code, expected, comparisons = fixture(
                dtype, labels, selector_type, svc, args.typed_coefficients, near_tie=near_tie,
            )
            label_type = "-string" if isinstance(labels[0], str) else ""
            suffix = "-near-tie" if near_tie else label_type
            source = OUTPUT / f"{prefix}{selector_type.__name__}-{np.dtype(dtype).name}{suffix}.mojo"
            source.write_text(code)
            binary = source.with_suffix("")
            log = source.with_suffix(".log")
            with log.open("w") as output:
                command = compiler_command(["mojo", "build", "-O3", "--fp-mode=contract=off",
                                            "-I", ROOT / "builds/deps", source, "-o", binary])
                if subprocess.run(command, stdout=output, stderr=output).returncode:
                    raise RuntimeError(f"compiler log at {log}")
            actual = np.array(subprocess.check_output([binary], text=True).split(), dtype=float)
            # Use the kernel owner's tolerances for solver and calibration output.
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-5, err_msg=source.stem)
            count += comparisons + len(expected)
            print(f"PASS {source.stem} ({comparisons + len(expected)} comparisons)", flush=True)
    print(f"PASS linear-kernel {svc.__name__} selector parity ({count} comparisons)")


if __name__ == "__main__":
    main()
