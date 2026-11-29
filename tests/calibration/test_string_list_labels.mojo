# SPDX-License-Identifier: BSD-3-Clause
"""Exercise native string-list children through the public string calibrator."""
import numojo as nm
from std.testing import assert_equal, assert_raises
from moxie._labels import StringTarget
from moxie.base import ClassifierClasses, clone
from moxie.calibration import CalibratedStringClassifierCV
from moxie.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.svm import LinearSVC, SVC


def features(start: Int, size: Int) raises -> nm.NDArray[DType.float64]:
    var X = nm.NDArray[DType.float64](nm.Shape(size, 2))
    for row in range(size):
        var i = start + row
        X[nm.Item(row, 0)] = Float64(3 * (i % 3) + i % 11) / 4.0
        X[nm.Item(row, 1)] = Float64(2 * (i % 3) + (i * i) % 17) / 4.0
    return X^


def labels(start: Int, size: Int) -> List[String]:
    var classes = ["éland", "ant", "yak"]
    var target = List[String](capacity=size)
    for i in range(start, start + size):
        target.append(classes[i % 3].copy())
    return target^


def report[E: ClassifierClasses & Deinitable](
    name: String, model: CalibratedStringClassifierCV[E],
    X: nm.NDArray[DType.float64], y: StringTarget,
) raises:
    var classes = model.get_classes()
    assert_equal(classes.values(), ["ant", "yak", "éland"])
    classes.set(0, "other")
    assert_equal(model.get_classes().get(0), "ant")
    assert_equal(clone(model).__sklearn_is_fitted__(), False)
    var proba = model.predict_proba(X)
    var predicted = model.predict(X)
    assert_equal(proba.shape, nm.Shape(y.rows(), 3))
    print(name, model.score(X, y))
    for i in range(X.shape[0]):
        print(predicted.get(i), proba.item(i, 0), proba.item(i, 1), proba.item(i, 2))


def main() raises:
    var X = features(0, 48)
    var y = StringTarget(labels(0, 48))
    var query = features(48, 15)
    var expected = StringTarget(labels(48, 15))

    var lda = CalibratedStringClassifierCV(LinearDiscriminantAnalysis[L=String](), cv=3)
    with assert_raises():
        _ = lda.get_classes()
    _ = lda.fit(X, y)
    var before = lda.predict_proba(query)
    with assert_raises():
        _ = lda.fit(X, StringTarget(labels(0, 48), 48, 1))
    var after = lda.predict_proba(query)
    for i in range(15):
        for j in range(3):
            assert_equal(after.item(i, j), before.item(i, j))
    report("lda", lda, query, expected)

    var original_predictions = lda.predict(query)
    var renamed = List[String](capacity=y.rows())
    for i in range(y.rows()):
        renamed.append("new " + y.get(i))
    _ = lda.fit(X, StringTarget(renamed))
    assert_equal(lda.get_classes().values(), ["new ant", "new yak", "new éland"])
    var renamed_predictions = lda.predict(query)
    for i in range(query.shape[0]):
        assert_equal(renamed_predictions.get(i), "new " + original_predictions.get(i))

    var base = QuadraticDiscriminantAnalysis[dtype=DType.float32, L=String]()
    _ = base.fit(features(0, 24).astype[DType.float32](), labels(0, 24))
    var qda = CalibratedStringClassifierCV(FrozenEstimator(base^), method="isotonic", cv=3)
    _ = qda.fit(features(24, 24).astype[DType.float32](), StringTarget(labels(24, 24)))
    assert_equal(len(qda._model.calibrated_classifiers_), 1)
    report("qda", qda, query, expected)

    var weights = nm.NDArray[DType.float64](nm.Shape(48))
    for i in range(48):
        weights[nm.Item(i)] = Float64(1 + i % 5)
    var linear = CalibratedStringClassifierCV(
        LinearSVC[String](random_state=0, tol=1e-10), cv=3, ensemble=False,
    )
    _ = linear.fit(X, y, sample_weight=weights)
    report("linear_svc", linear, query, expected)

    var svc = CalibratedStringClassifierCV(SVC[String](), method="temperature", cv=3)
    _ = svc.fit(X, y)
    report("svc", svc, query, expected)
    var ovo = CalibratedStringClassifierCV(SVC[String](decision_function_shape="ovo"), cv=3)
    with assert_raises(contains="multiclass SVC calibration requires ovr scores"):
        _ = ovo.fit(X, y)
