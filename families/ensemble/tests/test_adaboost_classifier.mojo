from std.testing import assert_equal, assert_raises, assert_true

import numojo as nm
from numojo import Item, Shape, Strides

from moxie.utils.multiclass import StringTarget
from moxie.utils._random import RandomState, seed_global_random_state
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.ensemble import AdaBoostClassifier
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.tree import DecisionTreeClassifier


def test_named_features() raises:
    var X = nm.zeros[DType.float32](Shape(6, 2))
    var y = nm.zeros[DType.int64](Shape(6))
    for row in range(6):
        X[Item(row, 0)] = Float32(row)
        y[Item(row)] = Int64(row >= 3)
    var table = ColumnTable(X, ["signal", "constant"])
    var reordered = ColumnTable(X, ["constant", "signal"])
    var renamed = ColumnTable(X, ["signal", "other"])
    var model = AdaBoostClassifier[feature_dtype=DType.float32, label_dtype=DType.int64](
        random_state=99,
    )
    assert_true(not model.feature_names_in_)
    with assert_raises(contains="NotFittedError: This AdaBoostClassifier instance is not fitted yet."):
        _ = model.predict(table)

    var stream = RandomState(17)
    var weights = nm.ones[DType.float64](Shape(6))
    weights[Item(0)] = 0.0
    _ = model.fit_with_random_state(table, y, stream, sample_weight=weights)
    var dense = clone(model)
    assert_true(not dense.feature_names_in_)
    var dense_stream = RandomState(17)
    _ = dense.fit_with_random_state(X, y, dense_stream, sample_weight=weights)
    assert_equal(model[0].get_params().random_state, dense[0].get_params().random_state)
    assert_equal(model.score(table, y), 1.0)
    assert_equal(model.score(X, y), 1.0)
    assert_true(Bool(model.feature_names_in_))
    assert_equal(model.feature_names_in_.value(), List[String](["signal", "constant"]))
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.predict(reordered)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):
        _ = model.staged_predict_proba(renamed)
    with assert_raises(contains="sample weights"):
        _ = model.fit(renamed, y, sample_weight=nm.zeros[DType.float64](Shape(6)))
    assert_equal(model.score(table, y), 1.0)
    var copied = model.copy()
    _ = model.fit(renamed, y)
    assert_equal(model.score(renamed, y), 1.0)
    assert_equal(copied.score(table, y), 1.0)
    _ = model.fit(X, y)
    assert_true(not model.feature_names_in_)
    assert_equal(model.score(table, y), 1.0)
    var stream_again = RandomState(17)
    _ = model.fit_with_random_state(table, y, stream_again)
    assert_equal(model[0].get_params().random_state, dense[0].get_params().random_state)
    print("PASS: AdaBoostClassifier named schemas, weighted fits, borrowed seeds, clone and refit")


def main() raises:
    test_named_features()
    var X = nm.zeros[DType.float64](Shape(6, 1))
    var y = nm.zeros[DType.float64](Shape(6))
    for row in range(6):
        X[Item(row, 0)] = Float64(row)
        y[Item(row)] = Float64(row >= 3)

    var model = AdaBoostClassifier(n_estimators=8, random_state=17)
    try:
        _ = model.predict(X)
        raise Error("test failed: accepted unfitted prediction")
    except error:
        assert_true(String(error).startswith("NotFittedError: This AdaBoostClassifier instance"))
    _ = model.fit(X, y)
    assert_equal(len(model), 1)
    assert_equal(model.n_classes_, 2)
    assert_equal(model.estimator_weights_.item(0), 1.0)
    assert_equal(model.estimator_weights_.item(1), 0.0)
    assert_equal(model.estimator_errors_.item(0), 0.0)
    assert_equal(model.estimator_errors_.item(1), 1.0)
    assert_equal(model[-1].get_params().max_depth.or_else(-1), 1)
    assert_equal(model.decision_function(X).ndim, 1)
    assert_equal(model.staged_predict(X)[0].item(5), 1.0)
    assert_equal(model.staged_score(X, y)[0], 1.0)
    assert_equal(model.feature_importances_().item(0), 1.0)
    var copied = model.copy()
    var unfitted = clone(model)
    assert_equal(len(unfitted), 0)
    assert_equal(unfitted.get_params().n_estimators, 8)

    var params = model.get_params()
    params.n_estimators = 3
    _ = model.set_params(params)
    assert_equal(model.estimator_errors_.size, 8)
    var bad = nm.zeros[DType.float64](Shape(6))
    try:
        _ = model.fit(X, y, sample_weight=bad)
        raise Error("test failed: accepted zero sample weights")
    except error:
        assert_true(String(error).startswith("ValueError"))
    assert_equal(len(model), 1)
    var no_split = nm.zeros[DType.float64](Shape(6, 1))
    try:
        _ = model.fit(no_split, y)
        raise Error("test failed: accepted a first stage at random guessing")
    except error:
        assert_true(String(error).startswith("ValueError"))
    assert_equal(model.score(X, y), 1.0)
    var singleton = StringTarget(["salmon", "salmon", "salmon", "salmon", "salmon", "salmon"])
    var string_model = AdaBoostClassifier[string_labels=True](random_state=17)
    _ = string_model.fit(X, singleton)
    assert_equal(string_model.predict(X).get(0), "salmon")
    assert_equal(string_model.predict_proba(X)[Item(0, 0)], 1.0)
    assert_equal(string_model.staged_decision_function(X)[0][Item(0, 0)], 0.0)
    assert_equal(string_model.staged_score(X, singleton)[0], 1.0)

    var y_weights = nm.ones[DType.float64](Shape(6))
    y_weights[Item(0)] = 0.0
    var rng = RandomState(17)
    _ = model.fit_with_random_state(X, y, rng, sample_weight=y_weights)
    assert_equal(model[0].get_params().random_state, copied[0].get_params().random_state)
    assert_equal(model.estimator_errors_.size, 3)
    assert_equal(copied.estimator_errors_.size, 8)
    assert_equal(y_weights.item(0), 0.0)
    assert_equal(y_weights.item(1), 1.0)

    var custom = AdaBoostClassifier(
        DecisionTreeClassifier[feature_dtype=DType.float64](max_depth=2),
        n_estimators=2,
        random_state=3,
    )
    var pipeline = make_pipeline(StandardScaler(), custom^)
    _ = pipeline.fit(X, y)
    assert_equal(pipeline.predict(X).item(5), 1.0)

    var X32 = X.astype[DType.float32]()
    seed_global_random_state(17)
    var model32 = AdaBoostClassifier[feature_dtype=DType.float32]()
    _ = model32.fit(X32, y)
    assert_equal(model32[0].get_params().random_state, copied[0].get_params().random_state)
    assert_equal(model32.score(X32, y), 1.0)
    var reversed = X32.view_with_layout(Shape(6, 1), Strides(-1, 1), 5)
    assert_equal(model32.predict(reversed).item(0), 1.0)
    assert_equal(model32.predict(reversed).item(5), 0.0)
    print("PASS: AdaBoostClassifier lifecycle, error paths, seeds, labels and pipeline")
