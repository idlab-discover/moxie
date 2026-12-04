from numojo import NDArray, Shape, NDArrayStrides, array, zeros
from std.math import nan, isnan
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import clone, TransformerMixin, FitTransformer
from moxie.pipeline._composition import StepMode
from moxie.frozen import FrozenEstimator
from moxie.preprocessing import StandardScaler
from moxie.pipeline import FeatureUnion, UnionPair, UnionSentinel, union_step, make_union, Pipeline
from moxie.dummy import DummyRegressor
from moxie.feature_selection import BuiltinScorer, SelectKBest, SelectionParameter
from union_fixtures import TestTransformer, SupervisedOnly, FusedOnly
from test_real_pipeline import CopyStep


def check[dtype: DType]() raises:
    var X = zeros[dtype](Shape(2, 2))
    for i in range(4):
        X.itemset(i, Scalar[dtype](i + 1))
    var y = zeros[dtype](Shape(2))
    y.itemset(0, 2)
    y.itemset(1, 4)
    var weights: Dict[String, Float64] = {"double": 0.5, "fused": -2.0}
    var union = FeatureUnion(UnionPair(
        union_step[dtype]("double", TestTransformer[dtype](2)),
        union_step[dtype]("fused", TestTransformer[dtype, True](3, 1))), transformer_weights=weights.copy())
    assert_false(union.__sklearn_is_fitted__())
    with assert_raises():
        _ = union.transform(X)
    _ = union.fit(X, y.copy())
    assert_equal(union.transformer_list.first.estimator.fit_calls, 1)
    assert_equal(union.transformer_list.second.estimator.fit_calls, 1)
    assert_equal(union.transformer_list.second.estimator.fused_calls, 0)
    assert_equal(union.transformer_list.second.estimator.target_sum, 6.0)
    assert_true(union.__sklearn_is_fitted__())
    var result = union.transform(X)
    assert_equal(result.shape[0], 2)
    assert_equal(result.shape[1], 3)
    assert_equal(Float64(result.item(0, 0)), 1.0)
    assert_equal(Float64(result.item(0, 1)), 2.0)
    assert_equal(Float64(result.item(0, 2)), -6.0)
    var trained = union.fit_transform(X, y.copy())
    assert_equal(union.transformer_list.second.estimator.fused_calls, 1)
    assert_equal(Float64(trained.item(0, 2)), -26.0)
    assert_equal(Float64(X.item(0, 0)), 1.0)
    var copied = clone(union)
    assert_false(copied.__sklearn_is_fitted__())
    assert_equal(copied.transformer_list.first.estimator.fit_calls, 0)
    var params = copied.get_params()
    params.transformer_weights.value()["double"] = 4
    params.transformer_list.first.estimator.factor = 5
    _ = copied.set_params(params)
    params.transformer_weights.value()["double"] = 9
    assert_equal(copied.transformer_weights.value()["double"], 4.0)
    assert_equal(union.transformer_weights.value()["double"], 0.5)
    assert_equal(union.transformer_list.first.estimator.factor, 2.0)
    params.transformer_list.second.name = "double"
    with assert_raises():
        _ = copied.set_params(params)
    assert_equal(copied.transformer_list.second.name, "fused")
    var names = union.get_feature_names_out()
    assert_equal(names[0], "double__x0")
    assert_equal(names[2], "fused__x0")
    union.verbose_feature_names_out = False
    with assert_raises():
        _ = union.get_feature_names_out()
    # All-drop keeps the statically selected dtype, including Float32.
    var dropped = FeatureUnion(UnionPair(UnionSentinel[dtype]("a", StepMode.drop), UnionSentinel[dtype]("b", StepMode.drop)))
    assert_true(dropped.__sklearn_is_fitted__())
    var empty = dropped.transform(X)
    assert_equal(empty.shape[0], 2)
    assert_equal(empty.shape[1], 0)
    assert_equal(len(dropped.get_feature_names_out()), 0)
    var sentinel_params = dropped.get_params()
    sentinel_params.transformer_list.first.mode = StepMode.passthrough
    _ = dropped.set_params(sentinel_params)
    var passed = dropped.fit_transform(X)
    assert_equal(Float64(passed.item(1, 1)), 4.0)
    passed.itemset(0, 99)
    assert_equal(Float64(X.item(0)), 1.0)
    names = dropped.get_feature_names_out()
    assert_equal(names[1], "a__x1")
    var bad_names: List[String] = ["bad"]
    with assert_raises():
        _ = dropped.get_feature_names_out(bad_names.copy())

    assert_equal(union.n_features_in_(), 2)
    # Feature count delegates to the first branch, including external child refits.
    var three_cols = zeros[dtype](Shape(2, 3))
    _ = union.transformer_list.first.estimator.fit(three_cols)
    assert_equal(union.n_features_in_(), 3)
    with assert_raises():
        _ = FeatureUnion(UnionPair(UnionSentinel[dtype]("x"), UnionSentinel[dtype]("x")))
    with assert_raises():
        _ = FeatureUnion(UnionSentinel[dtype]("verbose"))
    with assert_raises():
        _ = FeatureUnion(UnionSentinel[dtype]("x__y"))
    with assert_raises():
        _ = FeatureUnion(UnionSentinel[dtype]("ok"), n_jobs=2)
    with assert_raises():
        _ = FeatureUnion(UnionSentinel[dtype]("ok"), transformer_weights=weights.copy())
    with assert_raises():
        _ = UnionSentinel[dtype]("bad", 99)
    # Shape validation occurs after branch execution, as in sklearn's hstack.
    var bad = FeatureUnion(UnionPair(union_step[dtype]("bad", TestTransformer[dtype](1, 2)),
                                    union_step[dtype]("later", TestTransformer[dtype]())))
    with assert_raises():
        _ = bad.fit_transform(X)
    assert_true(bad.transformer_list.second.estimator.fitted)
    bad.transformer_list.first.estimator.kind = 3
    with assert_raises():
        _ = bad.fit_transform(X)
    bad.transformer_list.first.estimator.kind = 4
    with assert_raises():
        _ = bad.fit(X)
    assert_false(bad.__sklearn_is_fitted__())
    bad.transformer_list.first.estimator.kind = 0
    _ = bad.fit(X)
    assert_true(bad.__sklearn_is_fitted__())
    bad.transformer_list.second.estimator.kind = 4
    with assert_raises():
        _ = bad.fit(X)
    assert_true(bad.transformer_list.first.estimator.fitted)
    assert_false(bad.transformer_list.second.estimator.fitted)
    # A recursive branch tree is a flat ordered list, including drop positions.
    var many = FeatureUnion(UnionPair(UnionSentinel[dtype]("drop", StepMode.drop),
        UnionPair(UnionSentinel[dtype]("raw"), union_step[dtype]("scaled", TestTransformer[dtype](3)))))
    var many_out = many.fit_transform(X)
    assert_equal(many_out.shape[1], 4)
    assert_equal(Float64(many_out.item(1, 3)), 12.0)
    with assert_raises():
        _ = many.n_features_in_()  # first declared branch is drop
    var rank_one = zeros[dtype](Shape(2))
    with assert_raises():
        _ = many.transform(rank_one)
    var zero_rows = zeros[dtype](Shape(0, 2))
    assert_equal(many.transform(zero_rows).shape[0], 0)
    var zero_cols = zeros[dtype](Shape(3, 0))
    assert_equal(many.transform(zero_cols).shape[1], 0)
    var one = FeatureUnion(union_step[dtype]("one", TestTransformer[dtype](1)))
    var independent_output = one.fit_transform(X)
    independent_output.itemset(0, 99)
    assert_equal(Float64(X.item(0)), 1.0)
    var base = zeros[dtype](Shape(3, 4))
    for i in range(12):
        base.itemset(i, Scalar[dtype](i + 1))
    var reversed_view = base.view_with_layout(Shape(2, 2), NDArrayStrides(-4, 2), 8)
    var views = FeatureUnion(UnionPair(UnionSentinel[dtype]("a"), UnionSentinel[dtype]("b")))
    var view_out = views.transform(reversed_view)
    assert_equal(Float64(view_out.item(0, 0)), 9.0)
    assert_equal(Float64(view_out.item(0, 1)), 11.0)
    assert_equal(Float64(view_out.item(1, 3)), 7.0)
    view_out.itemset(0, -1)
    assert_equal(Float64(base.item(8)), 9.0)
    # Nonfinite features are forwarded; the union does not impose estimator validation.
    X.itemset(0, nan[dtype]())
    var nonfinite = views.transform(X)
    assert_true(isnan(nonfinite.item(0)))
    # A union is a real prefix for the implemented Pipeline and DummyRegressor.
    X.itemset(0, 1)
    var model = Pipeline(views^, DummyRegressor[dtype]())
    _ = model.fit(X, y)
    var prediction = model.predict(X)
    assert_equal(prediction.shape[0], 2)
    assert_equal(Float64(prediction.item(0)), 3.0)
    assert_false(clone(model).__sklearn_is_fitted__())
    var supervised = FeatureUnion(union_step[dtype]("supervised", SupervisedOnly[dtype]()))
    with assert_raises():
        _ = supervised.fit(X)
    _ = supervised.fit(X, y.copy())
    assert_equal(Float64(supervised.transform(X).item(0)), 1.0)
    var fused_only = FeatureUnion(union_step[dtype]("fused", FusedOnly[dtype]()))
    with assert_raises():
        _ = fused_only.fit(X)
    assert_equal(Float64(fused_only.fit_transform(X).item(0)), 1.0)
    var no_names = FeatureUnion(union_step[dtype]("no_names", CopyStep[dtype]()))
    with assert_raises():
        _ = no_names.get_feature_names_out()
    with assert_raises():
        _ = no_names.n_features_in_()
    # Nested unions are also native transformer constituents.
    var nested = FeatureUnion(union_step[dtype]("nested", FeatureUnion(UnionSentinel[dtype]("raw"))))
    assert_equal(Float64(nested.fit_transform(X).item(0)), 1.0)
    assert_equal(nested.get_feature_names_out()[0], "nested__raw__x0")
    var silent = FeatureUnion(UnionSentinel[dtype]("raw"), n_jobs=1, verbose_feature_names_out=False)
    _ = silent.fit(X)
    assert_equal(silent.get_feature_names_out()[0], "x0")
    var all_dropped = FeatureUnion(UnionSentinel[dtype]("drop", StepMode.drop), verbose_feature_names_out=False)
    with assert_raises():
        _ = all_dropped.get_feature_names_out()
    print("FeatureUnion Float", 32 if dtype == DType.float32 else 64, "contracts passed")


def check_list_target() raises:
    comptime Labels = List[String]
    comptime Scorer = BuiltinScorer[target_type=Labels]
    var X = zeros[DType.float64](Shape(6, 2))
    for row in range(6):
        X.itemset(row * 2, Float64(row % 3))
        X.itemset(row * 2 + 1, Float64(row))
    var y: Labels = ["z", "z", "z", "a", "a", "a"]
    var inner = make_union[target_type=Labels](
        TestTransformer[DType.float64](),
        SelectKBest(Scorer("f_classif"), k=SelectionParameter(1)),
        TestTransformer[DType.float64, True](),
    )
    var nested = FeatureUnion[target_type=Labels](UnionPair(
        UnionSentinel("raw"), union_step("nested", inner^),
    ))
    var unfitted = clone(nested)
    assert_false(unfitted.__sklearn_is_fitted__())
    with assert_raises(contains="requires"):
        _ = unfitted.fit(X)
    with assert_raises(contains="requires"):
        _ = unfitted.fit_transform(X)
    _ = nested.fit(X, y.copy())
    assert_true(nested.__sklearn_is_fitted__())
    ref branches = nested.transformer_list.second.estimator.transformer_list
    assert_equal(branches.first.estimator.target_sum, 0.0)
    assert_equal(branches.second.first.estimator.get_support(True)[List[Int]][0], 1)
    assert_equal(nested.transform(X).shape[1], 7)
    var alternating: Labels = ["z", "a", "a", "z", "a", "a"]
    var refitted = nested.fit_transform(X, alternating^)
    assert_equal(refitted.shape[1], 7)
    ref refitted_branches = nested.transformer_list.second.estimator.transformer_list
    assert_equal(refitted_branches.second.first.estimator.get_support(True)[List[Int]][0], 0)
    assert_equal(refitted_branches.second.second.estimator.target_sum, 0.0)
    assert_equal(len(y), 6)

def check_transform_copy[dtype: DType]() raises:
    var X = array[dtype]([99, 2, 99, 6], [2, 2])
    var view = X.view_with_layout(Shape(2, 1), NDArrayStrides(-2, 1), 3)
    comptime Probe = TestTransformer[dtype, routed_copy=True]
    var first = Probe()
    var second = Probe()
    first.copy_request.set("first_copy")
    _ = first.fit(view)
    _ = second.fit(view)
    var nested = FeatureUnion(union_step[dtype]("first", FrozenEstimator(first^)))
    var union = FeatureUnion(UnionPair(
        union_step[dtype]("nested", nested^),
        UnionPair(union_step[dtype]("second", second^), UnionSentinel[dtype]("raw")),
    ))
    assert_equal(union.transform(view, metadata={}).tolist(), [6, 6, 6, 2, 2, 2])
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = union.transform(view, metadata={"copy": False})
    with assert_raises(contains="TypeError: FeatureUnion.transform"):
        _ = union.transform(view, metadata={"copy": False, "unknown": True})
    ref probe = union.transformer_list.second.first.estimator
    probe.copy_request.set(False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = union.transform(view, metadata={"copy": False})
    assert_equal(
        union.transform(view, metadata={"first_copy": True}).tolist(),
        [16, 6, 6, 12, 2, 2],
    )
    probe.copy_request.set("first_copy")
    assert_equal(
        union.transform(view, metadata={"first_copy": False}).tolist(),
        [106, 106, 6, 2, 2, 2],
    )
    assert_equal(X.tolist(), [99, 2, 99, 6])
    print("FeatureUnion transform copy routing passed for", dtype)


def check_training_copy[dtype: DType]() raises:
    var X = array[dtype]([99, 2, 99, 6], [2, 2])
    var view = X.view_with_layout(Shape(2, 1), NDArrayStrides(-2, 1), 3)
    var y = array[dtype]([1, 3], [2])
    var frozen_child = TestTransformer[dtype, routed_copy=True]()
    frozen_child.copy_request.set("branch_copy")
    _ = frozen_child.fit(view)
    var direct = TestTransformer[dtype, routed_copy=True]()
    var fused = TestTransformer[dtype, fused=True, routed_copy=True]()
    fused.copy_request.set("inference_only")
    var nested = FeatureUnion(union_step[dtype]("frozen", FrozenEstimator(frozen_child^)))
    var union = FeatureUnion(UnionPair(
        union_step[dtype]("nested", nested^),
        UnionPair(union_step[dtype]("direct", direct^), UnionPair(
            union_step[dtype]("fused", fused^), UnionSentinel[dtype]("raw"),
        )),
    ))
    ref probe = union.transformer_list.second.first.estimator
    ref fused_probe = union.transformer_list.second.second.first.estimator
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = union.fit_transform(view, y.copy(), metadata={"copy": False})
    with assert_raises(contains="TypeError: FeatureUnion.fit_transform"):
        _ = union.fit_transform(view, metadata={"branch_copy": True, "inference_only": True})
    assert_equal(probe.fit_calls, 0)
    assert_equal(fused_probe.fused_calls, 0)

    probe.copy_request.set("branch_copy")
    assert_equal(
        union.fit_transform(view, y.copy(), metadata={"branch_copy": True}).tolist(),
        [16, 16, 16, 6, 12, 12, 12, 2],
    )
    assert_equal(
        union.fit_transform(view, y.copy(), metadata={"branch_copy": False}).tolist(),
        [106, 106, 16, 6, 2, 2, 12, 2],
    )
    assert_equal(
        union.fit_transform(view, metadata={}).tolist(), [6, 6, 16, 6, 2, 2, 12, 2],
    )
    assert_equal(probe.fit_calls, 3)
    assert_equal(fused_probe.fused_calls, 3)
    assert_equal(fused_probe.fit_calls, 0)
    assert_equal(X.tolist(), [99, 2, 99, 6])
    print("FeatureUnion training copy routing passed for", dtype)


def check_weighted_training_copy[dtype: DType]() raises:
    var X = array[dtype]([2, 6], [2, 1])
    var sample_weight = array[dtype]([1, 3], [2])
    var scaler = StandardScaler[dtype](with_std=False)
    _ = scaler.set_fit_request(sample_weight="branch_weight")
    var probe = TestTransformer[dtype, routed_copy=True]()
    probe.copy_request.set("branch_copy")
    var union = FeatureUnion(UnionPair(
        union_step[dtype]("scaled", scaler^), union_step[dtype]("copy", probe^),
    ))
    var metadata = {"branch_weight": sample_weight.copy()}
    with assert_raises(contains="TypeError: FeatureUnion.fit_transform"):
        _ = union.fit_transform(X, metadata=metadata, copy_metadata={"unknown": False})
    with assert_raises(contains="TypeError: FeatureUnion.fit_transform"):
        _ = union.fit_transform(X, metadata={"unknown": sample_weight.copy()})
    assert_false(union.transformer_list.first.estimator.__sklearn_is_fitted__())
    assert_equal(union.transformer_list.second.estimator.fit_calls, 0)
    assert_equal(union.fit_transform(X, metadata=metadata).tolist(), [-3, 2, 1, 6])
    assert_equal(
        union.fit_transform(X, metadata=metadata, copy_metadata={"branch_copy": False}).tolist(),
        [-3, 102, 1, 6],
    )
    assert_equal(
        union.fit_transform(X, metadata=metadata, copy_metadata={"branch_copy": True}).tolist(),
        [-3, 12, 1, 16],
    )
    assert_equal(X.tolist(), [2, 6])
    _ = union.transformer_list.first.estimator.set_fit_request(sample_weight=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = union.fit_transform(X, metadata={"sample_weight": sample_weight.copy()})
    print("FeatureUnion joint fit-weight and copy routing passed for", dtype)


def check_weighted_fit[dtype: DType]() raises:
    var X = array[dtype]([2, 6], [2, 1])
    var y = array[dtype]([2, 4], [2])
    var weights = array[dtype]([1, 3], [2])
    var scaler = StandardScaler[dtype](with_std=False)
    _ = scaler.set_fit_request(sample_weight="outer_weight")
    var nested = FeatureUnion(UnionPair(
        union_step[dtype]("inner", StandardScaler[dtype](with_std=False)),
        union_step[dtype]("probe", TestTransformer[dtype, True]()),
    ))
    var union = FeatureUnion(UnionPair(
        union_step[dtype]("outer", scaler^), union_step[dtype]("nested", nested^),
    ))
    with assert_raises(contains="TypeError: FeatureUnion.fit"):
        _ = union.fit(X, metadata={"outer_weight": weights.copy(), "unknown": weights.copy()})
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = union.fit(X, metadata={"outer_weight": weights.copy(), "sample_weight": weights.copy()})
    assert_false(union.transformer_list.first.estimator.__sklearn_is_fitted__())
    ref inner = union.transformer_list.second.estimator.transformer_list
    assert_equal(inner.second.estimator.fit_calls, 0)
    _ = inner.first.estimator.set_fit_request(sample_weight="inner_weight")
    var metadata = {"outer_weight": weights.copy(), "inner_weight": array[dtype]([3, 1], [2])}
    var result = union.fit(X, y.copy(), metadata=metadata).transform(X)
    assert_equal(result.tolist(), [-3, -1, 2, 1, 3, 6])
    assert_equal(inner.second.estimator.fit_calls, 1)
    assert_equal(inner.second.estimator.fused_calls, 0)
    assert_equal(inner.second.estimator.target_sum, 6.0)
    _ = union.fit(X, metadata={"outer_weight": weights.copy()})
    assert_equal(union.transform(X).tolist(), [-3, -2, 2, 1, 2, 6])
    _ = union.fit(X, metadata={})
    assert_equal(union.transform(X).tolist(), [-2, -2, 2, 2, 2, 6])
    print("FeatureUnion fit-only weight routing passed for", dtype)


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_list_target()
    check_transform_copy[DType.float32]()
    check_transform_copy[DType.float64]()
    check_training_copy[DType.float32]()
    check_training_copy[DType.float64]()
    check_weighted_training_copy[DType.float32]()
    check_weighted_training_copy[DType.float64]()
    check_weighted_fit[DType.float32]()
    check_weighted_fit[DType.float64]()
    print("FeatureUnion list-target contracts passed")
