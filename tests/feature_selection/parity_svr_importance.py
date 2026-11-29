"""Check dense linear-kernel SVR and NuSVR selectors against pinned sklearn."""

import json
import subprocess

import numpy as np

from parity_svc import ROOT, compiler_command, pinned_estimators


HEADER = """\
import numojo as nm
from std.testing import assert_equal, assert_raises
from moxie.base import RegressorMixin, WeightedSupervisedEstimator, clone
from moxie.feature_selection import (
    DenseSupervisedCV, FeatureCount, NuSVRImportance, RFE, RFECV,
    SelectFromModel, SequentialCV, SVRImportance,
)
from moxie.svm import NuSVR, SVR


def dump[dt: DType](values: nm.NDArray[dt]) raises:
    print(values.ndim)
    for axis in range(values.ndim):
        print(values.shape[axis])
    for i in range(values.size):
        print(values.unsafe_get(i))
"""


def fixture(model, selector_type, dtype):
    rng = np.random.default_rng(118)
    X = rng.uniform(-2, 2, size=(36, 4)).astype(dtype)
    y = 3.5 * X[:, 2].astype(np.float64) - 1.5 * X[:, 0] + 0.45 * X[:, 1]
    y += 0.14 * X[:, 3] + rng.normal(0, 0.08, size=len(X))
    weights = np.linspace(0.5, 1.5, len(y)).astype(dtype)
    name = selector_type.__name__
    weighted = name != "RFECV"
    model_name = model.__name__
    options = dict(kernel="linear", C=0.7, tol=1e-8)
    if model_name == "SVR":
        options["epsilon"] = 0.04
    else:
        options["nu"] = 0.35
    constructor = ", ".join(f"{key}={json.dumps(value)}" for key, value in options.items())
    getter = "auto" if name == "SelectFromModel" else "coef_"
    selector_options = {
        "SelectFromModel": {},
        "RFE": {"n_features_to_select": 2},
        "RFECV": {"cv": 3},
    }
    reference = selector_type(
        model(**options), importance_getter=getter, **selector_options[name],
    )
    weight_args = {"sample_weight": weights} if weighted else {}
    reference.fit(X, y, **weight_args)

    lines = [
        HEADER, f"comptime dtype = DType.{np.dtype(dtype).name}",
        f"comptime E = {model_name}Importance[dtype]", "def main() raises:",
    ]
    numbers = []
    exact_count = 0

    def add(line):
        lines.append(f"    {line}")

    def exact(expression, expected):
        nonlocal exact_count
        values = np.asarray(expected)
        literal = repr(values.tolist())
        add(f"assert_equal({expression}, {literal})")
        exact_count += values.size

    def dump(expression, expected, expected_dtype="DType.float64"):
        values = np.asarray(expected)
        add(f"comptime assert type_of({expression}) == nm.NDArray[{expected_dtype}]")
        add(f"dump({expression})")
        numbers.extend([values.ndim, *values.shape, *values.flat])

    def scalar(expression, expected):
        add(f"print({expression})")
        numbers.append(expected)

    def strided_array(name, values, dt):
        backing = [0.0, *values.ravel()[::-1].tolist()]
        add(f"var {name}_backing = nm.array[{dt}]({backing!r}, [{len(backing)}])")
        shape = ", ".join(map(str, values.shape))
        strides = f"-{values.shape[1]}, -1" if values.ndim == 2 else "-1"
        add(
            f"var {name} = {name}_backing.view_with_layout(nm.Shape({shape}), "
            f"nm.NDArrayStrides({strides}), {values.size})"
        )

    add("comptime assert conforms_to(E, RegressorMixin)")
    add("comptime assert conforms_to(E, WeightedSupervisedEstimator)")
    strided_array("X", X, "dtype")
    strided_array("y", y, "DType.float64")
    if weighted:
        strided_array("weights", weights, "dtype")
    add(f"var estimator = E({model_name}({constructor}))")
    constructors = {
        "SelectFromModel": "SelectFromModel(estimator^)",
        "RFE": 'RFE(estimator^, n_features_to_select=FeatureCount(2), importance_getter="coef_")',
        "RFECV": 'RFECV[DenseSupervisedCV[E, dtype]](estimator^, cv=SequentialCV(3), importance_getter="coef_")',
    }
    add(f"var selector = {constructors[name]}")
    add("with assert_raises(contains=\"NotFittedError\"):")
    add("    _ = selector.estimator.selection_importances()")
    target = "y.view()" if name == "SelectFromModel" else "y"
    fit_weights = ", sample_weight=weights" if weighted else ""
    add(f"_ = selector.fit(X, {target}{fit_weights})")
    exact("selector.get_support()[List[Bool]]", reference.get_support())
    dump("selector.transform(X)", reference.transform(X), "dtype")

    add("var fitted = selector.estimator_()")
    dump('fitted.selection_importances("coef_")', reference.estimator_.coef_)
    dump("fitted.feature_importances()", reference.estimator_.coef_.astype(dtype), "dtype")
    if name == "SelectFromModel":
        scalar("selector.threshold_()", reference.threshold_)
        dump("fitted.predict(X)", reference.estimator_.predict(X))
        scalar("fitted.score(X, y, weights.view())", reference.estimator_.score(X, y, **weight_args))
        add("var prefit = SelectFromModel(fitted.copy(), prefit=True)")
        exact("prefit.get_support()[List[Bool]]", reference.get_support())
        add('with assert_raises(contains="expects auto or coef_"):')
        add('    _ = fitted.selection_importances("feature_importances_")')
        add("var fresh = clone(fitted)")
        exact("fresh.__sklearn_is_fitted__()", False)
        add("assert_equal(fresh.get_params().C, 0.7)")
        add("var params = fresh.get_params()")
        add("params.C = 1.2")
        add("assert_equal(fresh.set_params(params).get_params().C, 1.2)")
        add("assert_equal(fitted.get_params().C, 0.7)")
        add('with assert_raises(contains="ValueError"):')
        add("    _ = selector.fit(X, nm.zeros[DType.float64](nm.Shape(1)))")
        add('with assert_raises(contains="requires y"):')
        add("    _ = selector.fit(X)")
        exact("selector.get_support()[List[Bool]]", reference.get_support())
        add(f'var nonlinear = SelectFromModel(E({model_name}(kernel="rbf")))')
        add("_ = nonlinear.fit(X, y.view())")
        add('with assert_raises(contains="only available when using a linear kernel"):')
        add("    _ = nonlinear.get_support()[List[Bool]]")
        replacement_y = 3 * X[:, 1].astype(np.float64) + rng.normal(0, 0.08, size=len(X))
        strided_array("replacement_y", replacement_y, "DType.float64")
        reference.fit(X, replacement_y, **weight_args)
        add("_ = selector.fit(X, replacement_y.view(), sample_weight=weights)")
        exact("selector.get_support()[List[Bool]]", reference.get_support())
        scalar("selector.threshold_()", reference.threshold_)
        add("_ = selector.fit(X.contiguous(), replacement_y.contiguous(), sample_weight=weights.contiguous())")
        exact("selector.get_support()[List[Bool]]", reference.get_support())
        dump('selector.estimator_().selection_importances("coef_")', reference.estimator_.coef_)
    else:
        dump("selector.predict(X)", reference.predict(X))
        score_weights = ", weights.view()" if weighted else ""
        scalar(f"selector.score(X, y{score_weights})", reference.score(X, y, **weight_args))
        exact("selector.ranking_()", reference.ranking_)

    if name == "RFECV":
        add("var results = selector.cv_results_()")
        for key, values in reference.cv_results_.items():
            if key == "n_features":
                exact(f'results["{key}"][List[Int]]', values)
            elif key.endswith(("_support", "_ranking")):
                item_type = "Bool" if key.endswith("_support") else "Int"
                add(f'var {key} = results["{key}"][List[List[{item_type}]]].copy()')
                for row, entries in enumerate(values):
                    exact(f"{key}[{row}]", entries)
            else:
                dump(f'results["{key}"][nm.NDArray[DType.float64]]', values)

    return "\n".join(lines) + "\n", numbers, exact_count


def main():
    output = ROOT / "builds/svr-importance-parity"
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for model_name in ("SVR", "NuSVR"):
        model, selector_types = pinned_estimators(model_name)
        for selector_type in selector_types:
            for dtype in (np.float64, np.float32):
                code, expected, comparisons = fixture(model, selector_type, dtype)
                source = output / f"{model_name}-{selector_type.__name__}-{np.dtype(dtype).name}.mojo"
                source.write_text(code)
                binary = source.with_suffix("")
                log = source.with_suffix(".log")
                with log.open("w") as stream:
                    command = compiler_command([
                        "mojo", "build", "-O3", "--fp-mode=contract=off",
                        "-I", ROOT / "builds/deps", source, "-o", binary,
                    ])
                    if subprocess.run(command, stdout=stream, stderr=stream).returncode:
                        raise RuntimeError(f"compiler log at {log}")
                actual = np.array(subprocess.check_output([binary], text=True, timeout=30).split(), dtype=float)
                np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-5, err_msg=source.stem)
                count += comparisons + len(expected)
                print(f"PASS {source.stem} ({comparisons + len(expected)} comparisons)", flush=True)
    print(f"PASS linear-kernel SVR and NuSVR selector parity ({count} comparisons)")


if __name__ == "__main__":
    main()
