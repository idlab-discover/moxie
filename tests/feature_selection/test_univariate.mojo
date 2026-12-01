"""Exercise the public family namespace across variance and univariate stages."""
import numojo as nm
from std.testing import assert_equal, assert_false, assert_raises
from moxie.base import clone
from moxie.feature_selection import (
    VarianceThreshold, SelectKBest, SelectFpr, GenericUnivariateSelect,
    BuiltinScorer, SelectionParameter,
    chi2, f_classif, f_oneway, f_regression, r_regression,
)

def check[dtype: DType]() raises:
    var X = nm.zeros[dtype](nm.Shape(6, 3))
    var y = nm.zeros[dtype](nm.Shape(6))
    for i in range(6):
        X.unsafe_set(3 * i, 7)
        X.unsafe_set(3 * i + 1, SIMD[dtype, 1](i))
        X.unsafe_set(3 * i + 2, SIMD[dtype, 1](i % 2))
        y.unsafe_set(i, SIMD[dtype, 1](i))
    var variance = VarianceThreshold[dtype]()
    variance.fit_named(X, None, [String("constant"), String("trend"), String("alternating")])
    var varying = variance.transform(X)
    var selector = SelectKBest(BuiltinScorer[dtype]("r_regression"), k=SelectionParameter(1))
    selector.fit_named(varying, y.copy(), variance.get_feature_names_out())
    assert_equal(selector.get_feature_names_out()[0], "trend")
    assert_equal(selector.get_support(True)[List[Int]][0], 0)
    var selected: nm.NDArray[dtype] = selector.transform(varying)
    var restored = variance.inverse_transform(selector.inverse_transform(selected))
    for i in range(6):
        assert_equal(selected.unsafe_get(i), SIMD[dtype, 1](i))
        assert_equal(restored.unsafe_get(3 * i), 0)
        assert_equal(restored.unsafe_get(3 * i + 1), SIMD[dtype, 1](i))
        assert_equal(restored.unsafe_get(3 * i + 2), 0)
    selected.unsafe_set(0, 99)
    assert_equal(varying.unsafe_get(0), 0)
    assert_equal(X.unsafe_get(1), 0)
    var fresh = clone(selector)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises():
        _ = fresh.transform(varying)
    # The function exports must resolve to implementations too.
    assert_equal(r_regression(varying, y).shape[0], 2)
    assert_equal(f_regression(varying, y).scores.shape[0], 2)
    var labels = nm.zeros[dtype](nm.Shape(6))
    for i in range(3, 6):
        labels.unsafe_set(i, 1)
    assert_equal(chi2(varying, labels).scores.shape[0], 2)
    assert_equal(f_classif(varying, labels).scores.shape[0], 2)
    var groups = List[nm.NDArray[dtype]]()
    groups.append(nm.zeros[dtype](nm.Shape(3, 2)))
    groups.append(nm.ones[dtype](nm.Shape(3, 2)))
    assert_equal(f_oneway(groups).scores.shape[0], 2)

def check_warnings[dtype: DType]() raises:
    # Column 0 is globally constant, column 2 is constant within each class.
    var X = nm.array[dtype]([0, 1, 0, 0, 2, 0, 0, 4, 1, 0, 6, 1], [4, 3])
    var y = nm.array[dtype]([0, 0, 1, 1], [4])
    var scores = f_classif(X, y)
    assert_equal(len(scores.warnings), 1)
    assert_equal(scores.warnings[0].category, "UserWarning")
    assert_equal(scores.warnings[0].message, "Features [0 2] are constant.")

    var selector = SelectKBest(BuiltinScorer[dtype](), k=SelectionParameter(4))
    assert_equal(len(selector.fit_warnings), 0)
    assert_equal(selector.fit_transform(X, y.copy()).shape[1], 3)
    assert_equal(len(selector.fit_warnings), 2)
    assert_equal(selector.fit_warnings[0].category, "UserWarning")
    assert_equal(selector.fit_warnings[0].message, "k=4 is greater than n_features=3. All the features will be returned.")
    assert_equal(selector.fit_warnings[1].message, scores.warnings[0].message)
    for warning in selector.fit_warnings:
        print("warning", String(dtype), warning.category, warning.message)

    var snapshot = selector.copy()
    snapshot.fit_warnings.clear()
    assert_equal(len(selector.fit_warnings), 2)
    assert_equal(len(clone(selector).fit_warnings), 0)
    with assert_raises():
        _ = selector.fit(X)
    with assert_raises():
        selector.fit_named(X, y.copy(), [String("wrong-width")])
    assert_equal(len(selector.fit_warnings), 2)
    assert_equal(selector.get_support(True)[List[Int]][2], 2)

    # A column with zero within-class variance and nonzero between-class
    # variance alone does not trigger the reference warning.
    var clean = nm.array[dtype]([1, 0, 2, 0, 4, 1, 6, 1], [4, 2])
    assert_equal(len(f_classif(clean, y).warnings), 0)
    _ = selector.set_params(k=SelectionParameter(2)).fit(clean, y.copy())
    assert_equal(len(selector.fit_warnings), 0)
    _ = selector.set_params(k=SelectionParameter(String("all"))).fit(clean, y.copy())
    assert_equal(len(selector.fit_warnings), 0)

    var generic = GenericUnivariateSelect(
        BuiltinScorer[dtype](), mode="k_best", param=SelectionParameter(4),
    )
    _ = generic.fit(X, y.copy())
    assert_equal(len(generic.fit_warnings), 2)
    for warning in generic.fit_warnings:
        print("generic", String(dtype), warning.category, warning.message)

    _ = selector.set_params(k=SelectionParameter(Int.MAX))
    assert_equal(selector.fit_transform(X, y.copy()).shape[1], 3)
    assert_equal(selector.get_support()[List[Bool]], [True, True, True])
    for warning in selector.fit_warnings:
        print("warning-max", String(dtype), warning.category, warning.message)

    _ = generic.set_params(param=SelectionParameter(Int.MAX))
    assert_equal(generic.fit_transform(X, y.copy()).shape[1], 3)
    assert_equal(generic.get_support()[List[Bool]], [True, True, True])
    for warning in generic.fit_warnings:
        print("generic-max", String(dtype), warning.category, warning.message)

    var fpr = SelectFpr(BuiltinScorer[dtype]())
    _ = fpr.fit(X, y.copy())
    assert_equal(len(fpr.fit_warnings), 1)
    assert_equal(fpr.fit_warnings[0].message, scores.warnings[0].message)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_warnings[DType.float32]()
    check_warnings[DType.float64]()
    print("public variance/univariate composition passed")
