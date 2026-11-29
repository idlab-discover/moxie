"""Compare named RFECV and SFS scoring with the source-built sklearn oracle."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import sklearn
from sklearn.feature_selection import RFECV, SequentialFeatureSelector
from sklearn.linear_model import Lasso, RidgeClassifier
from sklearn.metrics import get_scorer as oracle_scorer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / path) for path in ("tools", "families/linear_model/tools")]
from compiler_limits import compiler_command
from parity_io import REVISION, verify_reference

HEADER = """\
import numojo as nm
from moxie.base import clone
from moxie.feature_selection import (
    DenseSupervisedCV, LassoImportance, RFECV, RidgeClassifierImportance,
    SequentialCount, SequentialCV, SequentialFeatureSelector,
)
from moxie.linear_model import Lasso, RidgeClassifier
from moxie.metrics import NamedScorer, get_scorer
from std.testing import assert_equal, assert_false, assert_raises
"""


def compare(output, classifier):
    dtype = "float64" if classifier else "float32"
    label_dtype = "int64" if classifier else dtype
    metric = "roc_auc" if classifier else "neg_mean_squared_error"
    rng = np.random.default_rng(551)
    X = rng.normal(size=(36, 5)).astype(dtype)
    y = 2.5 * X[:, 3] - X[:, 0] + 0.4 * X[:, 4] + 0.7 * rng.normal(size=len(X))
    model = RidgeClassifier(alpha=0.7) if classifier else Lasso(alpha=0.03, tol=1e-6)
    model_name = "RidgeClassifierImportance[dt]" if classifier else "LassoImportance[dt]"
    native = "RidgeClassifier[dt](alpha=0.7)" if classifier else "Lasso[dt](alpha=0.03, tol=1e-6)"
    y = (y > 0).astype(label_dtype) if classifier else y.astype(label_dtype)
    rfe = RFECV(model, cv=3, scoring=metric).fit(X, y)
    count = 3 if classifier else 2
    sfs = SequentialFeatureSelector(model, n_features_to_select=count, cv=3, scoring=metric).fit(X, y)
    if classifier:
        default = SequentialFeatureSelector(model, n_features_to_select=count, cv=3).fit(X, y)
        assert not np.array_equal(sfs.get_support(), default.get_support())
    weights = np.linspace(0.5, 1.5, len(y), dtype=dtype)

    lines = [
        HEADER,
        f"comptime dt = DType.{dtype}",
        f"comptime Model = {model_name}",
        "comptime Scorer = NamedScorer[Model, dt]",
        "comptime CV = DenseSupervisedCV[Model, dt, Scorer]",
        "def main() raises:",
    ]

    def add(line):
        lines.append("    " + line)

    def array(name, values, element_dtype):
        add(f"var {name} = nm.array[DType.{element_dtype}]({values.ravel().tolist()}, {list(values.shape)})")

    def exact_list(expression, expected):
        add(f"assert_equal({expression}, {expected.tolist()})")

    array("X", X, dtype)
    array("y", y, label_dtype)
    array("weights", weights, dtype)
    add(f"var model = Model({native})")
    add('with assert_raises(contains="unknown scorer"):')
    add('    _ = RFECV[CV](model.copy(), scoring="invalid")')
    if classifier:
        add('with assert_raises(contains="requires predict_proba"):')
        add('    _ = SequentialFeatureSelector[CV](model.copy(), scoring="neg_log_loss")')
    add("var missing = RFECV[CV](model.copy(), cv=SequentialCV(3))")
    add('with assert_raises(contains="requires an explicit scorer"):')
    add("    _ = missing.fit(X, y)")
    add(f'var recursive = RFECV[CV](model.copy(), scoring="{metric}", cv=SequentialCV(3), n_jobs=2)')
    add("_ = recursive.fit(X, y)")
    exact_list("recursive.support_()", rfe.support_)
    exact_list("recursive.ranking_()", rfe.ranking_)
    add("var results = recursive.cv_results_()")
    exact_list('results["n_features"][List[Int]]', rfe.cv_results_["n_features"])
    expected = []
    for key in ("split0_test_score", "split1_test_score", "split2_test_score", "mean_test_score", "std_test_score"):
        add(f'ref {key} = results["{key}"][nm.NDArray[DType.float64]]')
        add(f"for i in range({key}.size):")
        add(f"    print({key}.unsafe_get(i))")
        expected.extend(rfe.cv_results_[key])
    add("print(recursive.score(X, y))")
    expected.append(rfe.score(X, y))
    add("print(recursive.score(X, y, weights.copy()))")
    expected.append(oracle_scorer(metric)(rfe.estimator_, rfe.transform(X), y, sample_weight=weights))
    add("var reconfigured = clone(recursive)")
    add("assert_false(reconfigured.__sklearn_is_fitted__())")
    add("_ = reconfigured.set_params(recursive.get_params())")
    add("_ = reconfigured.fit(X, y)")
    exact_list("reconfigured.support_()", rfe.support_)
    add(
        f'var greedy = SequentialFeatureSelector[CV](model.copy(), scoring="{metric}", '
        f"n_features_to_select=SequentialCount({count}), cv=SequentialCV(3), n_jobs=2)"
    )
    add("_ = greedy.fit(X, y)")
    exact_list("greedy.support_()", sfs.get_support())
    add("var greedy_clone = clone(greedy)")
    add("assert_false(greedy_clone.__sklearn_is_fitted__())")
    add("var config = greedy_clone.get_params()")
    add(f'config.scoring = get_scorer[Model, dt]("{metric}")')
    add("_ = greedy_clone.set_params(config)")
    add("_ = greedy_clone.fit(X, y)")
    exact_list("greedy_clone.support_()", sfs.get_support())

    source = output / f"{metric}.mojo"
    source.write_text("\n".join(lines) + "\n")
    binary = source.with_suffix("")
    log = source.with_suffix(".log")
    with log.open("w") as compiler_log:
        command = ["mojo", "build", "-O1", "--fp-mode=contract=off", "-I", ROOT / "builds/deps", source, "-o", binary]
        result = subprocess.run(compiler_command(command), stdout=compiler_log, stderr=compiler_log)
    if result.returncode:
        raise RuntimeError(f"Mojo compilation failed. See {log}")
    actual = np.fromstring(subprocess.check_output([binary], text=True), sep=" ")
    # Float32 coordinate descent can differ in its stopping point. The ROC AUC
    # fixture has no tied responses and compares the rankings exactly.
    tolerance = 1e-14 if classifier else 2e-5
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
    print(f"PASS {metric}: {len(expected)} scores and exact supports, RFECV rankings, and path counts", flush=True)


def main():
    verify_reference([
        "sklearn/feature_selection/_rfe.py",
        "sklearn/feature_selection/_sequential.py",
        "sklearn/linear_model/_coordinate_descent.py",
        "sklearn/linear_model/_ridge.py",
        "sklearn/metrics/_scorer.py",
    ])
    owner = ROOT / "families/ensemble"
    assert owner / "builds/oracle-env" in Path(sklearn.__file__).absolute().parents
    receipt = owner / "docs/private/forest_engine/oracle-build.json"
    assert json.loads(receipt.read_text())["revision"] == REVISION
    output = ROOT / "builds/named-selector-scorer-parity"
    output.mkdir(exist_ok=True)
    compare(output, classifier=True)
    compare(output, classifier=False)


if __name__ == "__main__":
    main()
