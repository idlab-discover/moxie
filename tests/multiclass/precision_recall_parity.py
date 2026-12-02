"""Compare the noisy Iris multilabel precision-recall composition to sklearn.

Uses the gallery's features and classifier with a standalone split and an
integer LinearSVC seed. Python supplies Iris and the split indices. The native
driver builds the noise and indicators and runs the estimator and metrics.
"""

from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import LinearSVC

from ovr_parity import OUT, REFERENCE, REVISION, ROOT, driver, matrix, parse


def native(iris, labels, train, test):
    header = driver([]).split("def main() raises:")[0]
    source = OUT / "precision_recall_driver.mojo"
    binary = OUT / "precision_recall_driver"
    source.write_text(header + '''
from moxie.utils._random import RandomState
from moxie.base import clone
from moxie.metrics import average_precision_score, precision_recall_curve
from moxie.multiclass import BinaryAdapter
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler, label_binarize
from moxie.svm import LinearSVC
from std.testing import assert_equal, assert_false, assert_raises


def emit_curve(
    key: String, truth: NDArray[DType.int64], scores: NDArray[DType.float64],
) raises:
    var curve = precision_recall_curve(truth, scores)
    emit(key + "_precision", curve.precision)
    emit(key + "_recall", curve.recall)
    emit(key + "_thresholds", curve.thresholds)


def main() raises:
''' + f'''
    var iris = mat({matrix(iris)})
    var labels = vec[DType.int64]({labels.tolist()})
    var train = vec[DType.int]({train.tolist()})
    var test = vec[DType.int]({test.tolist()})
''' + '''
    var stream = RandomState(0)
    var noise = NDArray[DType.float64](Shape(iris.shape[0], 200 * iris.shape[1]))
    for row in range(noise.shape[0]):
        for feature in range(noise.shape[1]):
            noise[Item(row, feature)] = stream.standard_normal()
    var X = nm.hstack(iris, noise)
    var Y = label_binarize(labels, classes=vec[DType.int64]([0, 1, 2]))
    var X_train = X.take(train, 0)
    var Y_train = Y.take(train, 0)
    var X_test = X.take(test, 0)
    var Y_test = Y.take(test, 0)

    var component = make_pipeline(StandardScaler(), LinearSVC(random_state=0))
    var model = OneVsRestClassifier(BinaryAdapter(component^))
    with assert_raises(contains="NotFittedError"):
        _ = model.decision_function(X_test)
    _ = model.fit(X_train, Y_train)
    var scores = model.decision_function(X_test)
    comptime assert type_of(scores) == NDArray[DType.float64]
    var prediction = model.predict(X_test)
    comptime assert type_of(prediction) == NDArray[DType.int64]
    assert_equal(len(model.estimators_), Y.shape[1])
    for label in range(Y.shape[1]):
        ref adapter = model.estimators_[label].estimator()
        var native_classes = adapter.estimator.get_classes()
        assert_equal(len(native_classes), 2)
        assert_equal(native_classes[0], 0.0)
        assert_equal(native_classes[1], 1.0)
        var codes = adapter.get_classes()
        assert_equal(codes.ndim, 1)
        assert_equal(codes.size, 2)
        assert_equal(codes[Item(0)], Int64(0))
        assert_equal(codes[Item(1)], Int64(1))
    var unfitted = clone(model)
    assert_false(unfitted.__sklearn_is_fitted__())
    _ = unfitted.fit(X_train, Y_train)
    var cloned_scores = unfitted.decision_function(X_test)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = model.fit(X_train, Y_test.take(vec[DType.int]([0]), 0))
    var preserved_scores = model.decision_function(X_test)
    for row in range(scores.shape[0]):
        for column in range(scores.shape[1]):
            var position = Item(row, column)
            assert_equal(cloned_scores[position], scores[position])
            assert_equal(preserved_scores[position], scores[position])

    print("{")
    emit("classes", model.classes_)
    emit("scores", scores)
    emit("predict", prediction)
    print('"subset_accuracy":', model.score(X_test, Y_test), ',')
    for label in range(Y.shape[1]):
        var column = vec[DType.int]([Float64(label)])
        var truth = Y_test.take(column, 1).flatten()
        var margins = scores.take(column, 1).flatten()
        var key = String(label)
        emit_curve(key, truth, margins)
        print(String('"') + key + '_ap":', average_precision_score(truth, margins), ',')
    emit_curve("micro", Y_test.flatten(), scores.flatten())
    print('"micro_ap":', average_precision_score(Y_test, scores, average="micro"), ',')
    print('"end": 0}')
''')
    subprocess.run([
        "mojo", "build", "-O3", "--fp-mode=contract=off",
        "-I", ROOT / "builds/deps", "-I", ROOT / "tests/multiclass",
        source, "-o", binary,
    ], check=True)
    result, = parse(subprocess.check_output([binary], text=True))
    return result


def main():
    installed = Path(sklearn.__file__).parent
    for module in ("metrics/_ranking.py", "pipeline.py", "preprocessing/_data.py",
                   "preprocessing/_label.py", "svm/_classes.py"):
        pinned = subprocess.check_output([
            "git", "-C", REFERENCE, "show", f"{REVISION}:sklearn/{module}",
        ])
        assert (REFERENCE / "sklearn" / module).read_bytes() == pinned, module
        assert (installed / module).read_bytes() == pinned, module

    iris, labels = load_iris(return_X_y=True)
    rng = np.random.RandomState(0)
    X = np.concatenate([iris, rng.randn(len(iris), 200 * iris.shape[1])], axis=1)
    Y = label_binarize(labels, classes=[0, 1, 2])
    train, test = train_test_split(np.arange(len(iris)), test_size=0.5, random_state=rng)
    model = OneVsRestClassifier(make_pipeline(StandardScaler(), LinearSVC(random_state=0)))
    model.fit(X[train], Y[train])
    scores = model.decision_function(X[test])
    truth = Y[test]
    got = native(iris, labels, train, test)

    np.testing.assert_array_equal(got["classes"], model.classes_)
    np.testing.assert_array_equal(got["predict"], model.predict(X[test]))
    assert got["subset_accuracy"] == model.score(X[test], truth)
    # Allow Float64 rounding from the scaler and liblinear reduction orders.
    margin_atol = 1e-11
    np.testing.assert_allclose(got["scores"], scores, rtol=0, atol=margin_atol)
    targets = [*zip(truth.T, scores.T), (truth.ravel(), scores.ravel())]
    for key, (target, margins) in zip(("0", "1", "2", "micro"), targets, strict=True):
        precision, recall, thresholds = precision_recall_curve(target, margins)
        np.testing.assert_array_equal(got[f"{key}_precision"], precision, err_msg=key)
        np.testing.assert_array_equal(got[f"{key}_recall"], recall, err_msg=key)
        np.testing.assert_allclose(
            got[f"{key}_thresholds"], thresholds, rtol=0, atol=margin_atol, err_msg=key,
        )
        ap = (average_precision_score(truth, scores, average="micro") if key == "micro"
              else average_precision_score(target, margins))
        np.testing.assert_allclose(got[f"{key}_ap"], ap, rtol=0, atol=1e-15, err_msg=key)
    print(f"PASS: 75 noisy Iris test rows, three label curves and micro-average "
          f"against scikit-learn {REVISION}; maximum margin error "
          f"{np.max(np.abs(got['scores'] - scores)):.3g}")


if __name__ == "__main__":
    main()
