from std.testing import assert_equal, assert_raises, assert_true
from moxie.base import clone
from moxie.kernel_ridge import KernelRidge
from moxie.multiclass import OneVsOneClassifier, OneVsRestClassifier
from numojo import NDArray, Item, Shape, zeros


def test_kernel_ridge_component[dtype: DType]() raises:
    var X = zeros[dtype](Shape(6, 3))
    var y = zeros[DType.int64](Shape(6))
    var new_labels = zeros[DType.int64](Shape(6))
    for row in range(6):
        var label = row % 3
        X[Item(row, label)] = 1
        y[Item(row)] = Int64(7 - 3 * label)
        new_labels[Item(row)] = Int64(10 + label)

    var ovr = OneVsRestClassifier[KernelRidge[dtype], dtype](KernelRidge[dtype]())
    var ovo = OneVsOneClassifier[KernelRidge[dtype], dtype](
        KernelRidge[dtype](), n_jobs=2
    )
    with assert_raises(contains="NotFittedError"):
        _ = ovr.predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = ovo.predict(X)
    _ = ovr.fit(X, y)
    _ = ovo.fit(X, y)
    assert_equal(ovr.score(X, y), 1.0)
    # Exact zero predictions cast votes for the pair's first class in sklearn.
    assert_equal(ovo.score(X, y), 4.0 / 6.0)
    var predicted = ovo.predict(X)
    for row in range(6):
        assert_equal(predicted[Item(row)], Int64(4 if row % 3 == 1 else 1))
    for k in range(3):
        assert_equal(ovr.classes_[Item(k)], Int64(1 + 3 * k))
        assert_equal(ovo.classes_[Item(k)], ovr.classes_[Item(k)])

    var ovr_component = ovr.estimators_[0].estimator().predict(X)
    var ovo_component = ovo.estimators_[0].predict(X)
    assert_true(ovr_component.isa[NDArray[dtype]]())
    assert_true(ovo_component.isa[NDArray[dtype]]())

    var ovr_clone = clone(ovr)
    var ovo_clone = clone(ovo)
    with assert_raises(contains="NotFittedError"):
        _ = ovr_clone.predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = ovo_clone.predict(X)

    _ = ovr.fit(X, new_labels)
    _ = ovo.fit(X, new_labels)
    assert_equal(ovr.score(X, new_labels), 1.0)
    assert_equal(ovo.score(X, new_labels), 4.0 / 6.0)

    var short_target = zeros[DType.int64](Shape(2))
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = ovr.fit(X, short_target)
    with assert_raises(contains="inconsistent numbers of samples"):
        _ = ovo.fit(X, short_target)
    assert_equal(ovr.score(X, new_labels), 1.0)
    assert_equal(ovo.score(X, new_labels), 4.0 / 6.0)

    var indicators = zeros[DType.int64](Shape(6, 3))
    for row in range(6):
        indicators[Item(row, row % 3)] = 1
    _ = ovr.fit(X, indicators)
    assert_equal(ovr.score(X, indicators), 1.0)


def main() raises:
    test_kernel_ridge_component[DType.float32]()
    test_kernel_ridge_component[DType.float64]()
