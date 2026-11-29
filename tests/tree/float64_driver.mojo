"""Native contracts and sklearn comparison output for Float64 tree features."""
import numojo as nm
from std.testing import assert_equal, assert_true, assert_raises
from moxie.base import FeatureImportancesProvider, clone
from moxie.tree import (
    BaseDecisionTree, DecisionTreeClassifier, DecisionTreeRegressor,
    ExtraTreeClassifier, ExtraTreeRegressor, export_graphviz, export_text,
    export_treelite, plot_tree,
)

comptime Matrix = nm.NDArray[DType.float64]

def read_importances[E: FeatureImportancesProvider](model: E) raises -> E.FeatureImportances:
    return model.get_feature_importances()

def run[classifier: Bool, extra: Bool](categorical: Bool, layout: Int) raises:
    var buffer = nm.zeros[DType.float64](nm.Shape(36))
    var X: Matrix
    if layout == 0:
        X = buffer.view_with_layout(nm.Shape(8, 2), nm.NDArrayStrides(2, 1), 1)
    elif layout == 1:
        X = buffer.view_with_layout(nm.Shape(8, 2), nm.NDArrayStrides(1, 8), 1)
    else:
        X = buffer.view_with_layout(nm.Shape(8, 2), nm.NDArrayStrides(-4, 2), 31)
    var y = Matrix(nm.Shape(8))
    var weights = Matrix(nm.Shape(8))
    for i in range(8):
        var step = Float64(i % 2) / 1073741824
        var first = 1 + step if categorical else Float64(i // 4) + step
        var second = Float64("nan") if i % 4 == 3 else Float64(i % 4)
        X.unsafe_set(i * Int(X.strides[0]), first)
        X.unsafe_set(i * Int(X.strides[0]) + Int(X.strides[1]), second)
        var high = (i % 2 == 1) if categorical else (i >= 4)
        y.unsafe_set(i, (8.0 if high else 3.0) if classifier else (5.25 if high else 0.5))
        weights.unsafe_set(i, Float64(1 + i % 3))
    var model = BaseDecisionTree[classifier, extra, feature_dtype=DType.float64](
        random_state=0, max_features=2, max_depth=2,
        categorical_features=[0] if categorical else List[Int](),
    )
    with assert_raises():
        _ = model.predict(X)
    with assert_raises():
        _ = read_importances(model)
    var prepared = model.prepare_fit(X, y, sample_weight=weights)
    _ = model.fit(X, y, sample_weight=weights)
    var copied = clone(model)
    assert_true(not copied.__sklearn_is_fitted__())
    with assert_raises():
        _ = read_importances(copied)
    _ = copied.fit_prepared(prepared)
    assert_equal(copied.tree_.node_count, model.tree_.node_count)
    if categorical:
        assert_equal(model.tree_.n_categories[0], 2)
    assert_true(export_text(model).byte_length() > 0)
    assert_true(export_graphviz(model).byte_length() > 0)
    assert_true(plot_tree(model).byte_length() > 0)
    if not categorical:
        _ = export_treelite(model)

    var query = X.contiguous()
    # An unknown category retains its identity. A numerical value adjacent to
    # the best split threshold rounds to the threshold before traversal.
    query.unsafe_set(0, (1 + Float64(2) / 1073741824) if categorical else (0.5 + Float64(1) / 1073741824))
    query.unsafe_set(1, Float64("nan"))
    var encoded = model.input_encoder().encode(query)
    var leaves = model.apply(query)
    var encoded_leaves = model.apply_encoded(encoded)
    var predicted = model.predict(query)
    var encoded_predicted = model.predict_encoded(encoded)
    var path = model.cost_complexity_pruning_path(X, y, weights.copy())
    var key = Int(classifier) * 6 + Int(extra) * 3 + layout + 12 * Int(categorical)
    print("FIT", key, model.tree_.node_count, model.score(X, y, weights.copy()))
    var importances: Matrix = read_importances(model)
    assert_equal(importances.ndim, 1)
    assert_equal(importances.shape[0], model.n_features_in_)
    print("IMPORTANCE", key, importances.item(0), importances.item(1))
    importances[nm.Item(0)] = -1
    assert_equal(read_importances(model).item(0), copied.feature_importances_.item(0))
    var direct_training = model.predict(X)
    var prepared_training = copied.predict(X)
    for i in range(8):
        assert_equal(leaves.unsafe_get(i), encoded_leaves.unsafe_get(i))
        assert_equal(predicted.unsafe_get(i), encoded_predicted.unsafe_get(i))
        assert_equal(direct_training.unsafe_get(i), prepared_training.unsafe_get(i))
        print("PRED", key, leaves.unsafe_get(i), predicted.unsafe_get(i))
    for i in range(path.ccp_alphas.size):
        print("PATH", key, path.ccp_alphas.unsafe_get(i), path.impurities.unsafe_get(i))
    comptime if classifier:
        var proba = model.predict_proba(query)
        var logs = model.predict_log_proba(query)
        for i in range(8):
            print("PROBA", key, proba[0].item(i, 0), proba[0].item(i, 1))
            print("LOG", key, logs[0].item(i, 0), logs[0].item(i, 1))

    var overflow = X.contiguous()
    overflow.unsafe_set(1, 1e40)
    with assert_raises():
        _ = model.fit(overflow, y)
    with assert_raises():
        _ = model.predict(overflow)
    with assert_raises():
        _ = model.fit(Matrix(nm.Shape(0, 2)), y)
    with assert_raises():
        _ = model.apply(Matrix(nm.Shape(8, 1)))
    assert_equal(model.tree_.node_count, copied.tree_.node_count)
    assert_equal(read_importances(model).item(0), copied.feature_importances_.item(0))
    # Ordinary refits replace learned state while preserving the specialization.
    _ = model.fit(X, nm.full[DType.float64](nm.Shape(8), 2))
    assert_equal(model.get_n_leaves(), 1)
    assert_equal(model.predict(X).item(0), 2)
    var refit_importances = read_importances(model)
    print("REFIT_IMPORTANCE", key, refit_importances.item(0), refit_importances.item(1))

def main() raises:
    comptime assert DecisionTreeClassifier[feature_dtype=DType.float64].Input == Matrix
    comptime assert DecisionTreeRegressor[DType.float64].Input == Matrix
    comptime assert ExtraTreeClassifier[feature_dtype=DType.float64].Input == Matrix
    comptime assert ExtraTreeRegressor[DType.float64].Input == Matrix
    var modes: List[Bool] = [False, True]
    for layout in range(3):
        for categorical in modes:
            run[True, False](categorical, layout)
            run[True, True](categorical, layout)
            run[False, False](categorical, layout)
            run[False, True](categorical, layout)
