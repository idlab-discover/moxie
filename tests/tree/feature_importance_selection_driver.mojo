"""Exercise the shared importance adapter through all four dense tree types."""
import numojo as nm
from std.testing import assert_equal, assert_true, assert_raises
from moxie.base import clone
from moxie.feature_selection import DenseFeatureImportance, MaxFeatures, SelectFromModel
from moxie.tree import BaseDecisionTree


def run[classifier: Bool, extra: Bool, dt: DType]() raises:
    comptime Model = BaseDecisionTree[classifier, extra, feature_dtype=dt]
    comptime Adapter = DenseFeatureImportance[Model, dt, allow_nan=True]
    comptime Array = nm.NDArray[dt]
    var data = nm.zeros[dt](nm.Shape(32))
    var X = data.view_with_layout(nm.Shape(8, 3), nm.NDArrayStrides(-4, 1), 28)
    var weight_data = nm.zeros[dt](nm.Shape(16))
    var weights = weight_data.view_with_layout(nm.Shape(8), nm.NDArrayStrides(2), 1)
    var y = nm.zeros[DType.float64](nm.Shape(8))
    for row in range(8):
        X[nm.Item(row, 0)] = SIMD[dt, 1](row // 4)
        X[nm.Item(row, 1)] = SIMD[dt, 1](Float64("nan") if row % 4 == 3 else Float64(row % 4))
        weights[nm.Item(row)] = SIMD[dt, 1](row % 3 + 1)
        y[nm.Item(row)] = Float64(2 * (row // 4) + row % 4 // 2)
    var adapter = Adapter(Model(random_state=0, max_features=3, max_depth=3))
    assert_true(not adapter.__sklearn_is_fitted__())
    with assert_raises():
        _ = adapter.feature_importances()
    var selector = SelectFromModel(adapter.copy(), max_features=MaxFeatures(2))
    with assert_raises():
        _ = selector.fit(X)
    _ = selector.fit(X, y.copy(), sample_weight=weights)
    assert_true(not adapter.__sklearn_is_fitted__())
    var fitted = selector.estimator_()
    assert_equal(fitted.n_features(), 3)
    var fitted_clone = clone(fitted)
    assert_true(not fitted_clone.__sklearn_is_fitted__())
    assert_true(fitted_clone.allows_nan())
    comptime key = Int(classifier) * 4 + Int(extra) * 2 + Int(dt == DType.float64)
    var importances = fitted.model.get_feature_importances()
    print("IMPORTANCE", key, importances.item(0), importances.item(1), importances.item(2))
    print("THRESHOLD", key, selector.threshold_())
    var support = selector.get_support()[List[Bool]].copy()
    print("MASK", key, Int(support[0]), Int(support[1]), Int(support[2]))

    var prefit = SelectFromModel(fitted.copy(), prefit=True, max_features=MaxFeatures(2))
    comptime if classifier and not extra and dt == DType.float64:
        var finite_only = SelectFromModel(
            DenseFeatureImportance[Model, dt](fitted.model.copy()), prefit=True,
        )
        with assert_raises():
            _ = finite_only.transform(X)
    var selected: Array = selector.transform(X)
    var selected_prefit: Array = prefit.transform(X)
    assert_true(prefit.get_support()[List[Bool]] == support)
    assert_true(selected_prefit.shape == selected.shape)
    print("SHAPE", key, selected.shape[0], selected.shape[1])
    for row in range(selected.shape[0]):
        for column in range(selected.shape[1]):
            print("DATA", key, selected.item(row, column), selected_prefit.item(row, column))

    # Changing the tree configuration through the adapter affects the next fit.
    var params = adapter.get_params()
    params.max_depth = 1
    _ = adapter.set_params(params)
    var selector_params = selector.get_params()
    selector_params.estimator = adapter.copy()
    _ = selector.set_params(selector_params)
    _ = selector.fit(X, y.copy())
    var refit = selector.estimator_().model.get_feature_importances()
    print("REFIT", key, refit.item(0), refit.item(1), refit.item(2))


def run_dtype[dt: DType]() raises:
    run[True, False, dt]()
    run[True, True, dt]()
    run[False, False, dt]()
    run[False, True, dt]()


def main() raises:
    run_dtype[DType.float32]()
    run_dtype[DType.float64]()
