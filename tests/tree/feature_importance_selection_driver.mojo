"""Exercise the shared importance adapter with dense trees and forests."""
import numojo as nm
from std.testing import assert_equal, assert_true, assert_raises
from moxie.base import FeatureImportancesProvider, SupervisedEstimator, clone
from moxie.ensemble._forest import Forest
from moxie.feature_selection import (
    DecisionTreeClassifierImportance, DenseFeatureImportance, DenseSupervisedCV, ForestImportance,
    MaxFeatures, ModelThreshold, RFE, RFECV, SelectFromModel, SelectionEstimator, SequentialCV,
)
from moxie.tree import BaseDecisionTree, DecisionTreeClassifier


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


def run_near_tie[Adapter: SelectionEstimator, //, key: Int](var adapter: Adapter) raises:
    var X = nm.zeros[DType.float32](nm.Shape(4, 2))
    var y = nm.zeros[DType.float64](nm.Shape(4))
    for row in range(4):
        X[nm.Item(row, 0)] = Float32(row // 2)
        X[nm.Item(row, 1)] = Float32(row % 2)
        y[nm.Item(row)] = Float64(row // 2) + (1 + Float64(1) / 134217728) * Float64(row % 2)
    var rfe = RFE(adapter.copy(), importance_getter="feature_importances_")
    # RFE removes the first feature on a tie, so place the stronger feature first.
    var reversed = X.view_with_layout(X.shape, nm.NDArrayStrides(2, -1), 1)
    _ = rfe.fit(rebind[RFE[Adapter].Input](reversed), rebind[Adapter.Target](y))
    var support = rfe.support_()
    var ranking = rfe.ranking_()
    print("RFE_MASK", key, Int(support[0]), Int(support[1]))
    print("RFE_RANK", key, ranking[0], ranking[1])

    var selector = SelectFromModel(adapter^, threshold=ModelThreshold(Float64(0.5)))
    _ = selector.fit(rebind[SelectFromModel[Adapter].Input](X), rebind[Adapter.Target](y).copy())
    var fitted = selector.estimator_()
    var rounded = fitted.feature_importances()
    assert_equal(Float64(rounded.item(0)), 0.5)
    assert_equal(Float64(rounded.item(1)), 0.5)
    var threshold_mask = selector.get_support()[List[Bool]].copy()
    print("THRESHOLD_MASK", key, Int(threshold_mask[0]), Int(threshold_mask[1]))

    var prefit = SelectFromModel(
        fitted^, prefit=True, threshold=ModelThreshold(Float64("-inf")), max_features=MaxFeatures(1),
    )
    var top_mask = prefit.get_support()[List[Bool]].copy()
    print("TOP_MASK", key, Int(top_mask[0]), Int(top_mask[1]))
    var selected = prefit.transform(rebind[SelectFromModel[Adapter].Input](X))
    for row in range(selected.shape[0]):
        print("TOP_DATA", key, selected.item(row, 0))


def run_rfecv_near_tie() raises:
    comptime Key = 24
    comptime Adapter = ForestImportance[False, False]
    var X = nm.zeros[DType.float32](nm.Shape(12, 2))
    var y = nm.zeros[DType.float64](nm.Shape(12))
    for row in range(12):
        var strong = row % 2
        var weak = (row % 4) // 2
        X[nm.Item(row, 0)] = Float32(strong)
        X[nm.Item(row, 1)] = Float32(weak)
        y[nm.Item(row)] = (1 + Float64(1) / 134217728) * Float64(strong) + Float64(weak)
    var model = Adapter(Forest[False](n_estimators=5, bootstrap=False, max_features=2, random_state=0))
    var selector = RFECV[DenseSupervisedCV[Adapter, DType.float32]](model^, cv=SequentialCV(3))
    _ = selector.fit(X, y)
    var results = selector.cv_results_()
    for fold in range(3):
        var prefix = "split" + String(fold)
        ref support = results[prefix + "_support"][List[List[Bool]]]
        ref ranking = results[prefix + "_ranking"][List[List[Int]]]
        print("RFECV_MASK", Key, Int(support[0][0]), Int(support[0][1]))
        print("RFECV_RANK", Key, ranking[0][0], ranking[0][1])


def run_classifier_threshold() raises:
    var X = nm.zeros[DType.float32](nm.Shape(4, 2))
    var y = nm.zeros[DType.int64](nm.Shape(4))
    for row in range(4):
        X[nm.Item(row, 0)] = Float32(row // 2)
        X[nm.Item(row, 1)] = Float32(row % 2)
    y[nm.Item(3)] = 1
    var adapter = DecisionTreeClassifierImportance[DType.float32](
        DecisionTreeClassifier[DType.int64](random_state=0, max_features=2),
    )
    # The true largest importance is 2/3, just below this threshold.
    var selector = SelectFromModel(
        adapter^, threshold=ModelThreshold(Float64(0.66666667)),
        importance_getter="feature_importances_",
    )
    _ = selector.fit(X, y^)
    var support = selector.get_support()[List[Bool]].copy()
    var selected = selector.transform(X)
    print("THRESHOLD_MASK", 22, Int(support[0]), Int(support[1]))
    print("SHAPE", 22, selected.shape[0], selected.shape[1])


def run_float64_categories() raises:
    comptime Key = 23
    comptime Matrix = nm.NDArray[DType.float64]
    comptime Tree = DecisionTreeClassifier[DType.int64, feature_dtype=DType.float64]
    comptime Adapter = DecisionTreeClassifierImportance[model_feature_dtype=DType.float64]
    var backing = Matrix(nm.Shape(16))
    var X = backing.view_with_layout(nm.Shape(4, 2), nm.NDArrayStrides(-4, 2), 12)
    var y = nm.zeros[DType.int64](nm.Shape(4))
    var weights = Matrix(nm.Shape(4))
    var step = Float64(1) / 1073741824
    for row in range(4):
        X[nm.Item(row, 0)] = 1 + Float64(row % 2) * step
        X[nm.Item(row, 1)] = 0
        y[nm.Item(row)] = Int64(7 + row % 2)
        weights[nm.Item(row)] = Float64(row + 1)
    var categorical: List[Int] = [0]
    var adapter = Adapter(Tree(random_state=0, categorical_features=categorical^))
    var selector = SelectFromModel(adapter^, threshold=ModelThreshold(Float64(0.5)))
    _ = selector.fit(X, y.copy(), sample_weight=weights)
    var mask = selector.get_support()[List[Bool]].copy()
    print("MASK", Key, Int(mask[0]), Int(mask[1]))
    var selected: Matrix = selector.transform(X)
    print("SHAPE", Key, selected.shape[0], selected.shape[1])
    for row in range(4):
        assert_equal(selected.item(row, 0), X.item(row, 0))

    var fitted = selector.estimator_()
    assert_equal(fitted.model.tree_.n_categories[0], 2)
    var unfitted = clone(fitted)
    assert_true(not unfitted.__sklearn_is_fitted__())
    print("SCORE", Key, fitted.score(X, y, weights.copy()))
    var query = X.contiguous()
    query[nm.Item(2, 0)] = 1 + 2 * step
    query[nm.Item(3, 0)] = Float64("nan")
    var predicted = fitted.predict(query)
    var probabilities = fitted.predict_proba(query)
    var log_probabilities = fitted.predict_log_proba(query)
    for row in range(4):
        print("PREDICT", Key, selected.item(row, 0), predicted.item(row))
        print("PROBA", Key, probabilities.item(row, 0), probabilities.item(row, 1))
        print("LOG_PROBA", Key, log_probabilities.item(row, 0), log_probabilities.item(row, 1))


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
    comptime Tree = BaseDecisionTree[False, False]
    comptime ExtraTree = BaseDecisionTree[False, True]
    comptime RandomForest = Forest[False, False]
    comptime ExtraTrees = Forest[False, True]
    run_near_tie[16](DenseFeatureImportance[Tree, DType.float32](
        Tree(max_features=2, random_state=0),
    ))
    run_near_tie[17](DenseFeatureImportance[ExtraTree, DType.float32](
        ExtraTree(max_features=2, random_state=0),
    ))
    var forest = RandomForest(n_estimators=5, bootstrap=False, max_features=2, random_state=0)
    var extra_forest = ExtraTrees(n_estimators=5, bootstrap=False, max_features=2, random_state=0)
    run_near_tie[18](DenseFeatureImportance[RandomForest, DType.float32](forest.copy()))
    run_near_tie[19](DenseFeatureImportance[ExtraTrees, DType.float32](extra_forest.copy()))
    run_near_tie[20](ForestImportance[False, False](forest^))
    run_near_tie[21](ForestImportance[False, True](extra_forest^))
    run_classifier_threshold()
    run_float64_categories()
    run_rfecv_near_tie()
