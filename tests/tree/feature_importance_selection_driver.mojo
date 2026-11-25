"""Exercise the shared importance adapter with dense trees and forests."""
import numojo as nm
from std.testing import assert_equal, assert_true, assert_raises
from moxie.base import FeatureImportancesProvider, SupervisedEstimator, clone
from moxie.ensemble._forest import Forest
from moxie.feature_selection import DenseFeatureImportance, MaxFeatures, SelectFromModel
from moxie.tree import BaseDecisionTree


def run[
    Model: FeatureImportancesProvider & SupervisedEstimator & Copyable & Deinitable, //,
    dt: DType, key: Int,
](var model: Model, shallow: Model.Params) raises where conforms_to(Model.Target, Copyable & Deinitable):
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
    ref target = rebind[Model.Target](y)
    var adapter = Adapter(model^)
    assert_true(not adapter.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = adapter.feature_importances()
    var selector = SelectFromModel(adapter.copy(), max_features=MaxFeatures(2))
    with assert_raises():
        _ = selector.fit(X)
    _ = selector.fit(X, target.copy(), sample_weight=weights)
    assert_true(not adapter.__sklearn_is_fitted__())
    var fitted = selector.estimator_()
    assert_equal(fitted.n_features(), 3)
    var fitted_clone = clone(fitted)
    assert_true(not fitted_clone.__sklearn_is_fitted__())
    assert_true(fitted_clone.allows_nan())
    var importances = rebind_var[nm.NDArray[DType.float64]](fitted.model.get_feature_importances())
    var snapshot = rebind_var[nm.NDArray[DType.float64]](fitted.model.get_feature_importances())
    snapshot[nm.Item(0)] = -1
    var reread = rebind_var[nm.NDArray[DType.float64]](fitted.model.get_feature_importances())
    assert_equal(reread.item(0), importances.item(0))
    assert_true(reread.item(0) != snapshot.item(0))
    print("IMPORTANCE", key, importances.item(0), importances.item(1), importances.item(2))
    print("THRESHOLD", key, selector.threshold_())
    var support = selector.get_support()[List[Bool]].copy()
    print("MASK", key, Int(support[0]), Int(support[1]), Int(support[2]))

    var prefit = SelectFromModel(fitted.copy(), prefit=True, max_features=MaxFeatures(2))
    comptime if key == 5:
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

    # Changing configuration through the adapter affects the next fit.
    _ = adapter.set_params(shallow)
    var selector_params = selector.get_params()
    selector_params.estimator = adapter.copy()
    _ = selector.set_params(selector_params)
    _ = selector.fit(X, target.copy())
    var refit = rebind_var[nm.NDArray[DType.float64]](selector.estimator_().model.get_feature_importances())
    print("REFIT", key, refit.item(0), refit.item(1), refit.item(2))


def run_tree[classifier: Bool, extra: Bool, dt: DType]() raises:
    var model = BaseDecisionTree[classifier, extra, feature_dtype=dt](
        random_state=0, max_features=3, max_depth=3,
    )
    var shallow = model.get_params()
    shallow.max_depth = 1
    comptime key = Int(classifier) * 4 + Int(extra) * 2 + Int(dt == DType.float64)
    run[dt, key](model^, shallow)


def run_forest[classifier: Bool, extra: Bool, dt: DType]() raises:
    var model = Forest[classifier, extra, feature_dtype=dt](
        n_estimators=5, bootstrap=False, random_state=0, max_features=3, max_depth=3,
    )
    var shallow = model.get_params()
    shallow.max_depth = 1
    comptime key = 8 + Int(classifier) * 4 + Int(extra) * 2 + Int(dt == DType.float64)
    run[dt, key](model^, shallow)


def main() raises:
    run_tree[False, False, DType.float32]()
    run_tree[False, True, DType.float32]()
    run_tree[True, False, DType.float32]()
    run_tree[True, True, DType.float32]()
    run_tree[False, False, DType.float64]()
    run_tree[False, True, DType.float64]()
    run_tree[True, False, DType.float64]()
    run_tree[True, True, DType.float64]()
    run_forest[False, False, DType.float64]()
    run_forest[False, True, DType.float32]()
    run_forest[True, False, DType.float32]()
    run_forest[True, True, DType.float32]()
